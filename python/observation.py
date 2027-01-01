"""Turning a worker's raw observation into what the actor and oracle read.

Everything between "ml-agents handed us a decision batch" and "the actor has
its input tensors" lives here: unpacking the flat observation, sampling the
one neighbour message a single-receiver robot could actually have heard,
advancing each robot's belief filter, and assembling the per-actor state
(database rows for the DeepSet actor, the split observation for the recurrent
one). actor_io.act() drives all of it; simple_oracle.py reuses the same
primitives so its own view can never disagree with the actor's.

Nothing here decides anything -- no steering, no targets, no motor commands.
Those live in actor_io.py (the act
loop). Names still resolve from actor_io for backward compatibility.
"""

from collections import OrderedDict
import math
import numpy as np
import torch

from belief import (belief_init, belief_predict, belief_update, belief_read, belief_track_anchor,
                    ANCHOR_STATE_SIZE, BELIEF_PARTICLES, ARENA_HALF, belief_conf,
                    LOCALIZED_CONF_THRESHOLD, SEED_LAYOUTS, TRIANGULATE_MIN_READINGS,
                    HEADING_NOISE_SCALE, IR_RANGE, WALL_SPACING, _matched_generator,
                    HEADING_FIX_STATE_SIZE, heading_fix_advance, heading_fix_apply, cloud_loglik)
from kilobot_gnn import SEED_SIZE, WALL_SIZE, MESSAGE_SIZE, MOTOR_SIZE, DB_ROW_SIZE, DB_CAPACITY, NODE_FEATURES, priv_cols, SPLIT_SEED_OFFSET, SPLIT_WALL_OFFSET, PROP_CONF_POS, PEER_RECENCY_SIZE, TALK_RECENCY_SIZE
from kinematics import dead_reckon, split_tick_motion, split_track_update, split_track_read
import evidence
import peak_fix
from spatial_hash import hilbert_order, mix_hash, assign_target_index


STRENGTH_COL = MESSAGE_SIZE + 1


# Number of points sampled from a formation
# before ordering them along the Hilbert curve for target assignment.
# Duplicated from simple_oracle.py's own original constant of the same
# name and value (300), not re-derived -- ensure_target below replaces
# that module's own inline copy of this whole mechanism, so the constant
# moved here with it.
TARGET_POOL_SIZE = 300


def ensure_target(worker, a, l, image_id, formation_pool):
    # The one shared, stateful path for a robot's assigned target point. Both
    # simple_oracle.py's steering and gather_split_state's relative target
    # vector read the same worker.simple_target cache, so the two can never
    # disagree about which point a robot was assigned. Resolved once per robot
    # per episode, then reused from the cache.
    if not hasattr(worker, "simple_target"):
        worker.simple_target = {}
    if not hasattr(worker, "simple_hilbert_order"):
        worker.simple_hilbert_order = {}
    worker.simple_target.setdefault(a, {})
    if l in worker.simple_target[a]:
        return worker.simple_target[a][l]
    form = formation_pool[image_id % len(formation_pool)]
    points = form.sample_points(TARGET_POOL_SIZE)
    cached = worker.simple_hilbert_order.get(a)
    if cached is None or len(cached) != len(points):
        worker.simple_hilbert_order[a] = hilbert_order(points)
    order = worker.simple_hilbert_order[a]
    idx = assign_target_index(order, l, image_id)
    worker.simple_target[a][l] = points[idx]
    return worker.simple_target[a][l]



def split_obs(obs, device):
    vector = None
    rows = None
    for ob in obs:
        if ob.ndim == 2:
            vector = ob
        elif ob.ndim == 3:
            rows = ob
    vector = torch.tensor(vector, dtype = torch.float32, device = device)
    rows = torch.tensor(rows, dtype = torch.float32, device = device)
    return vector, rows


def gather_databases(worker, arena_ids, locals_, device):
    n = arena_ids.shape[0]
    rows = torch.zeros(n, DB_CAPACITY, DB_ROW_SIZE, device = device)
    valid = torch.zeros(n, DB_CAPACITY, dtype = torch.bool, device = device)
    for i in range(n):
        entry = worker.databases[int(arena_ids[i])].get(int(locals_[i]))
        if entry is not None:
            rows[i] = entry[0].to(device)
            valid[i] = entry[1].to(device)
    return rows, valid


def hop_flood_update(worker, arena_ids, locals_, rows, valid, strength_col, direct_seed):
    """Min-relaxation flood update for the hop-count protocol (config.hop_comms).

    Each robot maintains hop_k[s] = its communication-graph distance in IR hops
    to corner seed s (-1 = unknown). This tick it folds in: direct seed
    sightings (strength-scaled one-hot direct_seed > 0 makes that seed's hop 0)
    and every physically-received row whose content slots carry a sender's
    slot value v >= 1 (slot = sender_k + 1, so the receiver's candidate k is v).
    The per-seed minima converge to the true graph distance under any flooding;
    stale rows cannot corrupt the bound (a larger k is still a valid upper
    bound). Broadcast encoding lives in actor_io (slot = k+1, 0 = silent).

    Mutates worker.hop ({arena: {local: [SEED_SIZE] int}}); returns the same
    state as a [n, SEED_SIZE] long tensor for belief_update's hop_k argument.
    """
    n = arena_ids.shape[0]
    out = torch.full((n, SEED_SIZE), -1, dtype = torch.long)
    BIG = 10 ** 9
    if not hasattr(worker, "hop"):
        worker.hop = {}
    for i in range(n):
        a = int(arena_ids[i]); l = int(locals_[i])
        cur = worker.hop.get(a, {}).get(l)
        k1 = [cur[s] if cur is not None and cur[s] >= 0 else BIG for s in range(SEED_SIZE)]
        ds = direct_seed[i] if direct_seed is not None else None
        if ds is not None:
            for s in range(SEED_SIZE):
                if float(ds[s]) > 0:
                    k1[s] = 0
        if rows is not None and valid is not None:
            r = rows[i]
            v = valid[i]
            for c in range(r.shape[0]):
                if not bool(v[c]) or float(r[c, strength_col]) <= 0:
                    continue
                for s in range(SEED_SIZE):
                    slot_v = float(r[c, s])
                    if slot_v >= 1 and int(slot_v) < k1[s]:
                        k1[s] = int(slot_v)
        for s in range(SEED_SIZE):
            if k1[s] == BIG:
                k1[s] = -1
        worker.hop.setdefault(a, {})[l] = list(k1)
        out[i, :] = torch.tensor(k1, dtype = torch.long)
    return out


def gather_nodes(worker, arena_ids, locals_, n, device):
    # Per decision-robot node feature row, aligned with decision order.
    out = torch.zeros((n, NODE_FEATURES))
    cache = {}
    for idx in range(n):
        a = int(arena_ids[idx])
        if a not in cache:
            snap = worker.snapshot(a)
            cache[a] = snap["node"] if snap is not None else None
        nd = cache[a]
        l = int(locals_[idx])
        if nd is not None and l < nd.shape[0]:
            out[idx] = nd[l]
    return out.to(device)


def gather_gru_state(worker, arena_ids, locals_, cfg):
    # Returns h_prev (n,HIDDEN), prop_b (n,PROP_SIZE) dead-reckoned from the command each
    # robot held since its last decision, and raw_path (n,) the interval path length used
    # to advance each robot's cumulative-distance odometer.
    n = arena_ids.shape[0]
    device = cfg.device
    hidden = cfg.gru_hidden
    h_prev = torch.zeros(n, hidden, device=device)
    last_motor = torch.zeros(n, 2, device=device)
    steps = torch.zeros(n, device=device)
    cum = torch.zeros(n, device=device)
    for i in range(n):
        a = int(arena_ids[i]); l = int(locals_[i])
        hv = worker.hidden[a].get(l)
        if hv is not None:
            h_prev[i] = hv.to(device)
        lm = worker.last_motor[a].get(l)
        if lm is not None:
            last_motor[i] = lm.to(device)
        steps[i] = float(worker.step_count[a] - worker.last_dec_step[a].get(l, worker.step_count[a]))
        cum[i] = worker.odometer[a].get(l, 0.0)
    prop_b = dead_reckon(last_motor, steps, cum, cfg.prop_max_speed,
                         cfg.prop_wheelbase, cfg.dt_fixed, cfg.prop_scale,
                         cfg.prop_time_scale, cfg.prop_cum_scale)
    v = 0.5 * (last_motor[:, 0] + last_motor[:, 1]) * cfg.prop_max_speed
    raw_path = v * steps * cfg.dt_fixed
    return h_prev, prop_b, raw_path


# Minimum ticks between one anchor event and the next, so gather_split_state's
# rising-edge check treats a nonzero walls_b reading as a genuine new wall
# approach rather than the same reception-lottery-subject signal blipping to
# zero mid-turn.
#
# Ticks rather than a count of consecutive zero-decisions: no fixed count is
# safe against a long enough streak of lost lottery draws, whereas an elapsed
# time only has to outlast a real turn, whose duration is fixed by physics
# (~33 ticks for pi/2 at TURN_MOTOR's rate). 40 clears that comfortably while
# staying under heartbeat_ticks' 48. Raising it to 60 does not improve matters;
# the residual error is config.py's documented signed-angle-vs-turn_accum
# limitation, not a re-anchoring timing issue.
TURN_ANCHOR_REFRACTORY_TICKS = 40
# fix_path_proprio's scaling: raw units per 1.0, and its clamp
FIX_PATH_UNIT = 100.0
FIX_PATH_CLAMP = 2.0
# peak_obs_proprio's two columns (offset, alpha_now): raw units per 1.0 of the
# offset, and the angle's clamp (rad)
PEAK_OBS_COLS = 2
PEAK_OFFSET_UNIT = 10.0
PEAK_ALPHA_CLAMP = 1.0
# The tick refractory alone is not sufficient. An oracle turn takes exactly 35
# ticks, so during BC the anchor is latched for every turn it ever sees -- it
# physically cannot re-fire mid-turn, and every training sample carries a clean
# monotonic rotation ramp.
#
# At deployment nothing ends the turn at 35 ticks. A turn overrunning 40 gets
# re-anchored by the next wall reading, its implied rotation snaps back toward
# zero, and the actor sees "just started turning" again -- a one-way trap the
# first overshoot makes inescapable.
#
# The latch re-arms only once rotation since the anchor reaches the oracle's
# turn target, which is what simple_oracle.py itself does: it checks the wall
# condition once on the way OUT of go_north and never re-checks it inside
# turning. Deliberately a no-op on the BC training distribution -- it diverges
# from the tick-only rule only for a turn past 40 ticks, which the oracle never
# produces -- which is what makes it safe on an already-trained actor.
# See docs/research/code-history.md.
TURN_ANCHOR_LATCH_RAD = math.pi / 2.0
# Escape hatch. If the belief heading is bad enough that the implied rotation
# never reaches the target, a pure rotation latch would hold the anchor
# forever and a genuine later turn could never anchor at all. After this many
# ticks the anchor re-arms regardless. Generous on purpose -- roughly five
# times a real turn -- since it exists only to bound a pathological case.
TURN_ANCHOR_MAX_LATCH_TICKS = 200


def _credit_info(worker, arena_ids, locals_, p_without, p_with, heard, sender_id, cfg):
    """Reception-attributed counterfactual information credit (training only;
    docs/research/credit_assignment_design.md 3a). For every robot whose single drawn
    reception this tick was a fused peer claim: its TRUE position error with
    the claim fused minus without it, in u, clipped to +-info_reward_clip,
    credited to the sender (senderId - 1) in worker.pending_info[arena][local],
    which the trainer pays out and the buffer attributes to the sender's
    on-air message. Reads true positions from the trainer's snapshot -- the
    same privilege the critic has; the deployed robot never sees it."""
    idx = [int(i) for i in torch.nonzero(heard).view(-1).tolist()]
    if not idx or not hasattr(worker, "snapshot"):
        return
    if not hasattr(worker, "pending_info"):
        worker.pending_info = {}
    clip = float(getattr(cfg, "info_reward_clip", 5.0))
    ll = getattr(cfg, "info_credit", "loglik") == "loglik"
    e0 = belief_read(p_without[idx])[:, :2].detach().cpu().numpy() * ARENA_HALF
    e1 = belief_read(p_with[idx])[:, :2].detach().cpu().numpy() * ARENA_HALF
    snaps = {}
    for j, i in enumerate(idx):
        a = int(arena_ids[i])
        s = int(round(float(sender_id[i]))) - 1
        if s < 0 or s == int(locals_[i]):
            continue
        if a not in snaps:
            snap = worker.snapshot(a)
            node = None if snap is None else snap.get("node")
            snaps[a] = None if node is None else (node.cpu().numpy() if hasattr(node, "cpu") else np.asarray(node))
        node = snaps[a]
        l = int(locals_[i])
        if node is None or l >= node.shape[0] or s >= node.shape[0]:
            continue
        tp = node[l, 0:2] * ARENA_HALF
        if ll:
            g = cloud_loglik(p_with[i], tp) - cloud_loglik(p_without[i], tp)
        else:
            g = float(np.linalg.norm(e0[j] - tp) - np.linalg.norm(e1[j] - tp))
        g = max(-clip, min(clip, g))
        per = worker.pending_info.setdefault(a, {})
        per[s] = per.get(s, 0.0) + g


def _log_filter_error(worker, arena_ids, locals_, particles, tag = "FILTER_ERR"):
    """DIAGNOSTIC (cfg.filter_err_log; reads true pose): the actor filter's
    true position error and conf, accumulated per robot-tick, printed as
    FILTER_ERR every 1000 ticks (median error, frac conf>0.4, and error
    among conf>0.4)."""
    bp = belief_read(particles)[:, :2].detach().cpu().numpy() * ARENA_HALF
    cf = belief_conf(particles).detach().cpu().numpy().reshape(-1)
    acc = worker.__dict__.setdefault("_ferr_" + tag, {"err": [], "conf": [], "herr": []})
    hd = torch.atan2(torch.sin(particles[:, :, 2]).mean(dim = 1),
                     torch.cos(particles[:, :, 2]).mean(dim = 1)).detach().cpu().numpy()
    snaps = {}
    for i in range(len(arena_ids)):
        a, l = int(arena_ids[i]), int(locals_[i])
        if a not in snaps:
            snap = worker.snapshot(a)
            node = None if snap is None else snap.get("node")
            snaps[a] = None if node is None else (node.cpu().numpy() if hasattr(node, "cpu") else np.asarray(node))
        node = snaps[a]
        if node is None or l >= node.shape[0]:
            continue
        acc["err"].append(float(np.linalg.norm(bp[i] - node[l, 0:2] * ARENA_HALF)))
        acc["conf"].append(float(cf[i]))
        dh = float(hd[i]) - math.atan2(float(node[l, 3]), float(node[l, 2]))
        acc["herr"].append(abs((dh + math.pi) % (2 * math.pi) - math.pi))
    now = int(worker.step_count.get(int(arena_ids[0]), 0)) if len(arena_ids) else 0
    if now % 1000 == 0 and acc["err"] and worker.__dict__.get("_ferr_last_" + tag) != now:
        worker.__dict__["_ferr_last_" + tag] = now
        e, c = np.array(acc["err"]), np.array(acc["conf"])
        hi = c > 0.4
        he = np.degrees(np.array(acc["herr"])) if acc.get("herr") else np.array([np.nan])
        hf = worker.__dict__.get("_hfix", {"n": 0, "before": [], "after": []})
        fb = np.degrees(np.median(hf["before"])) if hf["before"] else float("nan")
        fa = np.degrees(np.median(hf["after"])) if hf["after"] else float("nan")
        print(f"{tag} tick={now} n={len(e)} med_err_u={np.median(e):.2f} mean_err_u={e.mean():.2f} "
              f"frac_conf_gt0.4={hi.mean():.3f} med_err_confident_u={np.median(e[hi]) if hi.any() else float('nan'):.2f} "
              f"med_head_err_deg={np.median(he):.1f} hfix_n={hf['n']} hfix_before_deg={fb:.1f} hfix_after_deg={fa:.1f}",
              flush=True)


def gather_split_state(worker, arena_ids, locals_, seeds_b, walls_b, cfg, rng, rows = None, valid = None,
                       wall_seed_xy = None, arrived_claim = None, peer_event = None):
    n = arena_ids.shape[0]
    device = cfg.device
    hidden = cfg.split_gru_hidden
    h_prev = torch.zeros(n, hidden, device=device)
    last_motor = torch.zeros(n, 2, device=device)
    steps = torch.zeros(n, device=device)
    track_neighbor = torch.zeros(n, 4, device=device)
    track_seed = torch.zeros(n, 4, device=device)
    for i in range(n):
        a = int(arena_ids[i]); l = int(locals_[i])
        hv = worker.hidden[a].get(l)
        if hv is not None:
            h_prev[i] = hv.to(device)
        lm = worker.last_motor[a].get(l)
        if lm is not None:
            last_motor[i] = lm.to(device)
        steps[i] = float(worker.step_count[a] - worker.last_dec_step[a].get(l, worker.step_count[a]))
        tn = worker.track_neighbor[a].get(l)
        if tn is not None:
            track_neighbor[i] = tn.to(device)
        ts = worker.track_seed[a].get(l)
        if ts is not None:
            track_seed[i] = ts.to(device)
    particles = torch.zeros(n, BELIEF_PARTICLES, 3, device = device)
    known_start_heading = getattr(cfg, "oracle_known_start_heading", False)
    fresh = belief_init(n, rng, device = device, known_start_heading = known_start_heading)
    if not hasattr(worker, "belief_fit"):
        worker.belief_fit = {}
    if not hasattr(worker, "belief_anchor"):
        worker.belief_anchor = {}
    fit_batch = torch.ones(n, 2, device = device)   # 1.0 = uninitialized sentinel, see belief_update
    anchor_batch = torch.zeros(n, ANCHOR_STATE_SIZE, device = device)   # [valid, anchor_x, anchor_y, af_x, af_y, rel_theta, n_readings, probe_accum...] -- see belief_triangulate
    for i in range(n):
        a = int(arena_ids[i]); l = int(locals_[i])
        bp = worker.belief[a].get(l)
        if bp is None and known_start_heading and hasattr(worker, "spawn_heading"):
            # belief_init's known_start_heading path sets every row to the
            # same KNOWN_START_HEADING; this robot-specific overwrite is what
            # applies the per-robot draw from belief.CARDINAL_HEADINGS instead,
            # mirroring simple_oracle.py's overwrite for its own cloud. Left at
            # belief_init's single value when spawn_heading reports nothing.
            sh = worker.spawn_heading(a, l)
            if sh is not None:
                fresh[i, :, 2] = sh
        particles[i] = fresh[i] if bp is None else bp.to(device)
        bf = worker.belief_fit.get(a, {}).get(l)
        if bf is not None:
            fit_batch[i] = bf.to(device)
        ba = worker.belief_anchor.get(a, {}).get(l)
        if ba is not None:
            anchor_batch[i] = ba.to(device)
    x_local, y_local, dtheta, t = split_tick_motion(last_motor, steps, cfg.prop_max_speed,
                                                     cfg.prop_wheelbase, cfg.dt_fixed)
    track_neighbor = split_track_update(track_neighbor, x_local, y_local, dtheta, t)
    track_seed = split_track_update(track_seed, x_local, y_local, dtheta, t)
    # evidence_comms: move every stored claim's ring by this tick's own
    # motion and advance the homing controllers, so stored claims and
    # reception histories stay live constraints in the receiver's current
    # odometry frame. Same rotate-then-accumulate semantics as the trackers
    # above, per claim / per controller (evidence.py).
    if getattr(cfg, "evidence_comms", False):
        evidence.propagate_claims(worker, arena_ids, locals_, x_local, y_local, dtheta)
        evidence.update_homing(worker, arena_ids, locals_, rows, valid, x_local, y_local,
                               dtheta, cfg, device)
    anchor_batch = belief_track_anchor(anchor_batch, x_local, y_local, dtheta)
    debug_on = getattr(cfg, "oracle_debug_wall_log", False)
    if debug_on:
        pre_predict_mean = particles[:, :, :2].mean(dim=1).clone()
        pre_predict_heading = particles[:, :, 2].clone()
    hfix_on = bool(getattr(cfg, "heading_fix", False))
    if hfix_on:
        # the displacement heading fix's dead reckoning, at the heading this
        # tick's motion started from (belief.heading_fix_advance)
        if not hasattr(worker, "heading_fix_state"):
            worker.heading_fix_state = {}
        hfix = torch.zeros(n, HEADING_FIX_STATE_SIZE, device = device)
        for i in range(n):
            hs = worker.heading_fix_state.get(int(arena_ids[i]), {}).get(int(locals_[i]))
            if hs is not None:
                hfix[i] = hs.to(device)
        h0 = torch.atan2(torch.sin(particles[:, :, 2]).mean(dim = 1), torch.cos(particles[:, :, 2]).mean(dim = 1))
        hfix = heading_fix_advance(hfix, h0, x_local, y_local)
    h_noise = wall_twist_heading_noise(
        _actor_heading_noise(cfg), walls_b, seeds_b, last_motor,
        float(getattr(cfg, "filter_wall_twist_noise", 0.0) or 0.0))
    bias_kf_on = bool(getattr(cfg, "filter_bias_kf", False))
    if bias_kf_on:
        if not hasattr(worker, "bias_kf"):
            worker.bias_kf = {}
        sig_b = float(getattr(cfg, "filter_bias_sigma", math.sqrt(2.0) * 0.001))
        db_l = [0.0] * n
        c_th = float(cfg.prop_max_speed) / float(cfg.prop_wheelbase)
        dt_l = (steps.to(torch.float32) * float(cfg.dt_fixed)).tolist()
        lm_l = last_motor.detach().cpu().tolist()
        a_bk, l_bk = arena_ids.tolist(), locals_.tolist()
        for i in range(n):
            st = worker.bias_kf.setdefault(a_bk[i], {}).get(l_bk[i])
            if st is None:
                st = worker.bias_kf[a_bk[i]][l_bk[i]] = [0.0, sig_b * sig_b, 0.0]
            db_l[i] = st[0]
            st[2] += 0.5 * (lm_l[i][0] + lm_l[i][1]) * c_th * dt_l[i]
        db_t = torch.tensor(db_l, dtype = last_motor.dtype, device = device).unsqueeze(1)
        eff_motor = torch.cat([last_motor[:, 0:1] * (1.0 - 0.5 * db_t),
                               last_motor[:, 1:2] * (1.0 + 0.5 * db_t)], dim = 1)
        xp, yp, dthp, _ = split_tick_motion(eff_motor, steps, cfg.prop_max_speed,
                                            cfg.prop_wheelbase, cfg.dt_fixed)
        particles = belief_predict(particles, xp, yp, dthp, rng, heading_noise_scale = h_noise)
    else:
        particles = belief_predict(particles, x_local, y_local, dtheta, rng,
                                   heading_noise_scale = h_noise)
    # cfg.filter_pos_noise > 0 (phase 176 diagnostic, default 0 = inert): the
    # renewal oracle's position process noise per unit of travel, applied to
    # the shared filter -- unmodelled motion (contact, slip) the cloud must
    # be able to follow
    fpn = float(getattr(cfg, "filter_pos_noise", 0.0) or 0.0)
    if fpn > 0.0:
        mv = torch.sqrt(x_local * x_local + y_local * y_local)
        gen = rng if (rng is not None and rng.device == particles.device) else None
        jit = torch.randn(particles.shape[0], particles.shape[1], 2, device = particles.device, generator = gen)
        particles = particles.clone()
        particles[:, :, :2] = particles[:, :, :2] + jit * (fpn * mv / ARENA_HALF).view(-1, 1, 1)
    if debug_on:
        post_predict_mean = particles[:, :, :2].mean(dim=1).clone()
        post_predict_heading = particles[:, :, 2].clone()
        # Diagnostic for whether the filter's tracked heading matches reality,
        # not merely internal consistency. Reconstructs what heading would have
        # been needed at the start of this tick's motion to turn the known
        # local-frame displacement into the observed global displacement.
        # Comparing that against the filter's pre-tick heading measures
        # accumulated drift using true POSITION alone, differenced across two
        # ticks -- no privileged true_heading required. Every particle shares
        # one heading when heading_noise_scale is active, so
        # pre_predict_heading[i, 0] IS that shared value.
        import math as _math
        if not hasattr(worker, "_drift_debug_last_true_pos"):
            worker._drift_debug_last_true_pos = {}
            worker._drift_debug_cum_dtheta = {}
        for i in range(n):
            a = int(arena_ids[i]); l = int(locals_[i])
            true_pos_now = None
            try:
                snap = worker.snapshot(a)
                if snap is not None and snap.get("node") is not None and l < snap["node"].shape[0]:
                    node_arr = snap["node"]
                    node_arr = node_arr.cpu().numpy() if hasattr(node_arr, "cpu") else np.asarray(node_arr)
                    true_pos_now = node_arr[l, 0:2] * ARENA_HALF
            except Exception:
                true_pos_now = None
            cache = worker._drift_debug_last_true_pos.setdefault(a, {})
            cum = worker._drift_debug_cum_dtheta.setdefault(a, {})
            cum[l] = cum.get(l, 0.0) + abs(float(dtheta[i]))
            if true_pos_now is not None and l in cache:
                true_delta = true_pos_now - cache[l]
                true_speed = float(np.linalg.norm(true_delta))
                xl, yl = float(x_local[i]), float(y_local[i])
                local_speed = _math.hypot(xl, yl)
                # both must be genuinely moving -- near-zero vectors make
                # atan2 numerically meaningless, not just noisy
                if true_speed > 0.05 and local_speed > 1e-4:
                    true_angle = _math.atan2(true_delta[1], true_delta[0])
                    local_angle = _math.atan2(yl, xl)
                    implied_heading = true_angle - local_angle
                    filter_heading = float(pre_predict_heading[i, 0])
                    drift_err = ((filter_heading - implied_heading) + _math.pi) % (2 * _math.pi) - _math.pi
                    is_turning = bool(getattr(worker, "oracle_ex_turning", {}).get(a, {}).get(l, False))
                    lock = getattr(worker, "oracle_lock", {}).get(a, {}).get(l)
                    conf_now = float(belief_conf(particles[i].unsqueeze(0))[0])
                    print("HEADING_DRIFT_DEBUG tick=%s arena=%d robot=%d filter_heading=%.4f implied_heading=%.4f "
                          "drift_err_deg=%.2f dtheta_this=%.4f cum_dtheta_mag=%.3f true_speed=%.3f local_speed=%.3f "
                          "is_turning=%s lock=%s belief_conf=%.4f" % (
                              int(worker.step_count.get(a, 0)), a, l, filter_heading, implied_heading,
                              _math.degrees(drift_err), float(dtheta[i]), cum[l], true_speed, local_speed,
                              is_turning, lock, conf_now))
            if true_pos_now is not None:
                cache[l] = true_pos_now
        # A second, independent diagnostic, deliberately not built on the same
        # mechanism as the one above: that one reconstructs heading indirectly
        # from two position snapshots and was shown to give wildly inconsistent
        # results on otherwise-clean examples. This reads true heading DIRECTLY
        # (node[:, 2:4]) -- no reconstruction, no two-snapshot timing to get
        # wrong. Purely diagnostic, never fed into steering or the belief
        # update. Reads the same snapshot object the diagnostic above already
        # fetched, so the two cannot disagree about which tick they describe.
        if not hasattr(worker, "_true_heading_debug_last"):
            worker._true_heading_debug_last = {}
        if true_pos_now is not None:
            true_heading_now = float(_math.atan2(node_arr[l, 3], node_arr[l, 2]))
            tcache = worker._true_heading_debug_last.setdefault(a, {})
            filter_heading = float(pre_predict_heading[i, 0])
            total_err = ((filter_heading - true_heading_now) + _math.pi) % (2 * _math.pi) - _math.pi
            per_tick_err = None
            if l in tcache:
                # true_heading_now and tcache[l] are both atan2 outputs,
                # each independently wrapped to [-pi, pi] -- their naive
                # difference can be off by any multiple of 2*pi from the
                # true rotation that happened between the two reads.
                # Simply wrapping that difference to [-pi, pi] would only
                # be correct for a single-tick-sized rotation; dtheta_this
                # itself can legitimately be many full turns (a robot can
                # go a long time between decisions while continuously
                # turning), so use it as a prior to pick the multiple of
                # 2*pi closest to what was actually commanded, rather than
                # assuming the shortest path is always the right one
                raw_diff = true_heading_now - tcache[l]
                k = round((float(dtheta[i]) - raw_diff) / (2 * _math.pi))
                true_dtheta_since_last = raw_diff + k * 2 * _math.pi
                per_tick_err_rad = ((float(dtheta[i]) - true_dtheta_since_last) + _math.pi) % (2 * _math.pi) - _math.pi
                per_tick_err = _math.degrees(per_tick_err_rad)
            tcache[l] = true_heading_now
            print("TRUE_HEADING_DEBUG tick=%s arena=%d robot=%d filter_heading=%.4f true_heading=%.4f "
                  "total_err_deg=%.2f dtheta_this=%.5f per_tick_err_deg=%s" % (
                      int(worker.step_count.get(a, 0)), a, l, filter_heading, true_heading_now,
                      _math.degrees(total_err), float(dtheta[i]),
                      ("%.4f" % per_tick_err) if per_tick_err is not None else "None"))
    peer_pos = None
    peer_conf = None
    peer_strength = None
    evidence_on = getattr(cfg, "evidence_comms", False)
    if evidence_on and rows is not None:
        # The evidence channel consumes the CLAIM STORE, not this tick's
        # ephemeral rows: claims heard at any earlier tick, propagated
        # through the receiver's own odometry, are what make cross-encounter
        # consensus possible. update_claims/update_referrals first (insert
        # this tick's receptions), then materialize the store as the peer
        # rows belief.add_peer_fix consumes (the consensus path -- a claim
        # is never fused alone; see evidence.py).
        evidence.update_claims(worker, arena_ids, locals_, rows, valid, cfg, device)
        evidence.update_referrals(worker, arena_ids, locals_, rows, valid, cfg, device)
        peer_pos, peer_conf, peer_strength = evidence.materialize_claims(
            worker, arena_ids, locals_, cfg, device)
        # The second-order veto: a claim survives only when a DISTINCT
        # sender's claim agrees with it on the receiver's own cloud (the
        # measured T1a harm was correlated wrong-latch pairs passing the
        # separation cap; see evidence.consensus_filter).
        peer_pos, peer_conf, peer_strength = evidence.consensus_filter(
            peer_pos, peer_conf, peer_strength, particles, cfg)
    elif rows is not None and getattr(cfg, "belief_comms", False) and getattr(cfg, "peer_fusion", "ring") == "legacy":
        # LEGACY peer path (pre-phase-176): every row in range this tick, the
        # most confident one fused with the 12u-floored sigma. It reads the
        # whole neighbour database, not the tick's single drawn reception.
        rows_d = rows.to(device)
        peer_pos = rows_d[:, :, 0:2]
        peer_conf = rows_d[:, :, 2].clamp(0.0, 1.0) * valid.to(device)
        peer_strength = rows_d[:, :, STRENGTH_COL] * valid.to(device)
    ac_pos = ac_conf = ac_valid = ac_strength = None
    if arrived_claim is not None:
        ac_pos, ac_conf, ac_valid, ac_strength = arrived_claim
    # cfg.peer_fix: the caller-side cooldown bookkeeping for the peer fix
    # (belief.add_peer_fix / inject_peer_fix). A robot gets a fresh hypothesis
    # at most once per cooldown window -- the measured defect that had
    # oracle_arrived_claim_injection churn a cold robot's cloud on nearly
    # every decision (71% of belief_update calls in one run, real arrivals
    # 4/24 -> 1/24) until its cooldown existed. peer_injected comes back
    # mutated: exactly the robots actually injected this tick get stamped.
    peer_fix = bool(getattr(cfg, "peer_fix", False)) or evidence_on
    peer_inject_ok = None
    peer_injected = None
    if peer_fix and peer_pos is not None:
        if not hasattr(worker, "_peer_inject_tick"):
            worker._peer_inject_tick = {}
        cooldown = int(getattr(cfg, "peer_inject_cooldown_ticks", 400))
        peer_inject_ok = torch.ones(n, dtype = torch.bool, device = device)
        for i in range(n):
            last = worker._peer_inject_tick.get(int(arena_ids[i]), {}).get(int(locals_[i]))
            if last is not None and (int(worker.step_count.get(int(arena_ids[i]), 0)) - last) < cooldown:
                peer_inject_ok[i] = False
        peer_injected = torch.zeros(n, dtype = torch.bool, device = device)
    peer_trust = None
    if getattr(cfg, "recv_gate", False) and peer_pos is not None:
        # The learned receiver's trust gate (config.recv_gate): the robot's
        # own LAST decision's message slot 3 (post-squash [-1,1]) maps to
        # g = 0.5*(v+1) in [0,1] and scales this tick's fused-ring sigma by
        # 1/g. One decision of staleness, same cadence as every other
        # worker-carried per-robot value; robots with no entry yet default
        # to 1.0 = the historical ungated receiver.
        peer_trust = torch.ones(n, device = device)
        if hasattr(worker, "recv_gate"):
            for i in range(n):
                g = worker.recv_gate.get(int(arena_ids[i]), {}).get(int(locals_[i]))
                if g is not None:
                    peer_trust[i] = float(g)
    hop_k = None
    if rows is not None and getattr(cfg, "hop_comms", False):
        hop_k = hop_flood_update(worker, arena_ids, locals_, rows, valid, STRENGTH_COL, seeds_b)
    particles = belief_update(particles, seeds_b.to(device), rng,
                              peer_pos = peer_pos, peer_conf = peer_conf, peer_strength = peer_strength,
                              wall_obs = walls_b.to(device),
                              fit_ema = fit_batch if getattr(cfg, "filter_mcl_rescue", True) else None,
                              anchor = anchor_batch if getattr(cfg, "oracle_heading_triangulation", False) else None,
                              wall_seed_xy = wall_seed_xy.to(device) if wall_seed_xy is not None else None,
                              arrived_claim_pos = ac_pos, arrived_claim_conf = ac_conf,
                              arrived_claim_valid = ac_valid, arrived_claim_strength = ac_strength,
                              heading_noise_scale = h_noise,
                              peer_innovation_min = float(getattr(cfg, "peer_innovation_min", 0.0) or 0.0),
                              peer_fix = peer_fix, peer_fix_topk = int(getattr(cfg, "peer_fix_topk", 6)),
                              peer_fix_resid_max = float(getattr(cfg, "peer_fix_resid_max", 1.5)),
                              peer_inject_min_spread = float(getattr(cfg, "peer_inject_min_spread", 0.2)),
                              peer_inject_ok = peer_inject_ok, peer_injected = peer_injected,
                              peer_trust = peer_trust,
                              hop_k = hop_k)
    rec_on = bool(getattr(cfg, "peer_recency_gate", False))
    rec_col = None
    if peer_event is not None and getattr(cfg, "peer_fusion", "ring") == "ring" and not evidence_on:
        # The shared peer fusion (belief.peer_ring_fuse; phase 176, the same
        # rule every oracle uses): the tick's ONE drawn reception, if it was a
        # peer claim at or above the receiver's conf bar (PEER_CONF_MIN) -- or
        # a landmark beacon when landmarks are on. Wall-seed rows carry conf 0
        # and never pass; the comm-ceiling diagnostic's flagged rows are
        # oracle-only.
        import belief as _belief_mod
        ev = peer_event.to(device)
        msg = ev[:, :MESSAGE_SIZE]
        strength = ev[:, MESSAGE_SIZE]
        flag = msg[:, MESSAGE_SIZE - 1]
        is_lm = (flag == 1.0) & (msg[:, 2] == 1.0)
        is_ceil = flag == -1.0
        use = (strength > 0) & (
            (is_lm & bool(getattr(cfg, "landmarks", False))) |
            ((~is_lm) & (~is_ceil) & (msg[:, 2] >= _belief_mod.PEER_CONF_MIN)))
        once = int(getattr(cfg, "peer_once_ticks", 0))
        if rec_on:
            rec_col = peer_recency_read_and_touch(worker, arena_ids, locals_, ev, is_lm, is_ceil, cfg, device)
        if once != 0:
            use = use & ~peer_once_ignored(worker, arena_ids, locals_, ev[:, MESSAGE_SIZE + 1], cfg).to(use.device)
        if getattr(cfg, "peer_listen_uncalibrated_only", False):
            cal = torch.tensor([bias_kf_has_update(worker, int(arena_ids[i]), int(locals_[i]))
                                for i in range(n)], dtype = torch.bool, device = use.device)
            use = use & ~cal
        min_fp = float(getattr(cfg, "peer_listen_min_fix_path_u", 0.0) or 0.0)
        if min_fp > 0.0:
            trackers = getattr(worker, "peak_fix", {})
            ok_fp = []
            for i in range(n):
                tr = trackers.get(int(arena_ids[i]), {}).get(int(locals_[i]))
                fp = (tr.path - tr.last_fix_path) if tr is not None else 0.0
                ok_fp.append(fp >= min_fp)
            use = use & torch.tensor(ok_fp, dtype = torch.bool, device = use.device)
        if getattr(cfg, "recv_gate", False):
            # Defer ring fusion until actor_io.act runs the policy on THIS
            # tick's tc/prop/recency, so slot 3's gate applies to the EXACT
            # message it just looked up (zero decision staleness).
            worker._pending_peer_fuse = {
                "ev": ev, "use": use, "is_lm": is_lm, "is_ceil": is_ceil,
                "msg": msg, "strength": strength, "rec_on": rec_on,
            }
        else:
            particles = _apply_peer_ring_fuse(
                worker, arena_ids, locals_, particles, ev, use, is_lm, is_ceil,
                msg, strength, rec_on, None, cfg, rng, device)
    if hfix_on:
        mean_xy = particles[:, :, :2].mean(dim = 1) * ARENA_HALF
        corr, applied, hfix = heading_fix_apply(
            hfix, mean_xy, belief_conf(particles), float(cfg.heading_fix_conf),
            float(cfg.heading_fix_min_leg), math.radians(float(cfg.heading_fix_max_deg)),
            float(cfg.heading_fix_ratio_tol), float(cfg.heading_fix_gain))
        if bool(applied.any()):
            if getattr(cfg, "filter_err_log", False) and hasattr(worker, "snapshot"):
                _log_heading_fix(worker, arena_ids, locals_, particles, corr, applied)
            particles = particles.clone()
            particles[:, :, 2] = particles[:, :, 2] + corr.unsqueeze(1)
        for i in range(n):
            worker.heading_fix_state.setdefault(int(arena_ids[i]), {})[int(locals_[i])] = hfix[i].detach().clone()
    fs = worker.__dict__.get("_fuse_stats")
    if fs is not None and len(arena_ids):
        now = int(worker.step_count.get(int(arena_ids[0]), 0))
        if now % 1000 == 0 and worker.__dict__.get("_fuse_last") != now:
            worker._fuse_last = now
            pend = sum(len(v) for v in getattr(worker, "pending_info", {}).values())
            print(f"PEER_FUSE tick={now} heard_peer={fs['heard']} conf_ge_min={fs['conf_ok']} "
                  f"fused={fs['moved']} mean_claimed_conf={fs['conf_sum'] / max(fs['heard'], 1):.3f} "
                  f"pending_credit_senders={pend}", flush = True)
    if getattr(cfg, "peak_fix", False):
        # the shared wall-seed peak heading fix (peak_fix.py): per robot, the
        # tick's narrowed wall event, its path and turn, and the filter's heading
        if not hasattr(worker, "peak_fix"):
            worker.peak_fix = {}
        pf_params = peak_fix.params_from_cfg(cfg)
        head = torch.atan2(torch.sin(particles[:, :, 2]).mean(dim = 1),
                           torch.cos(particles[:, :, 2]).mean(dim = 1)).detach().cpu().numpy()
        moves = torch.sqrt(x_local * x_local + y_local * y_local).detach().cpu().numpy()
        dth_np = dtheta.detach().cpu().numpy()
        w_np = walls_b.detach().cpu().numpy()
        # plain Python lists (exact float32 -> float conversions, as float()
        # of each element) and one tensor build at the end: the per-robot
        # numpy/torch scalar indexing was most of this loop's cost
        a_l, l_l = arena_ids.tolist(), locals_.tolist()
        w_l, mv_l, dth_l, head_l = w_np.tolist(), moves.tolist(), dth_np.tolist(), head.tolist()
        corr_l = [0.0] * n
        for i in range(n):
            a = a_l[i]; l = l_l[i]
            trs = worker.peak_fix.setdefault(a, {})
            tr = trs.get(l)
            if tr is None:
                tr = trs[l] = peak_fix.PeakHeadingTracker()
            d_sides = [(1.0 / w - 1.0) if w > 0 else None for w in w_l[i][:WALL_SIZE]]
            c = tr.step(int(worker.step_count.get(a, 0)), d_sides, mv_l[i], dth_l[i], head_l[i], pf_params)
            if c is not None:
                corr_l[i] = c
                if bias_kf_on and c != 0.0:
                    st = worker.bias_kf.setdefault(a, {}).get(l)
                    if st is not None:
                        if bias_kf_apply(st, c, float(getattr(cfg, "filter_bias_fix_sigma", 0.015))):
                            upd = worker.__dict__.setdefault("bias_kf_updates", {}).setdefault(a, {})
                            upd[l] = upd.get(l, 0) + 1
        corr = torch.tensor(corr_l, dtype = torch.float32, device = device)
        applied = corr != 0
        if bool(applied.any()):
            if getattr(cfg, "filter_err_log", False) and hasattr(worker, "snapshot"):
                _log_heading_fix(worker, arena_ids, locals_, particles, corr, applied)
            particles = particles.clone()
            particles[:, :, 2] = particles[:, :, 2] + corr.unsqueeze(1)
    if getattr(cfg, "filter_err_log", False) and hasattr(worker, "snapshot"):
        _log_filter_error(worker, arena_ids, locals_, particles)
    if evidence_on:
        # The disclosure writer's source of truth: each robot's last DIRECT
        # sighting, recorded from the same seed/wall channels the filter just
        # consumed. A record existing IS the anchored condition for
        # disclosure purposes -- the sighting is the evidence.
        evidence.record_sightings(worker, arena_ids, locals_, seeds_b.to(device),
                                  walls_b.to(device), cfg)
    if peer_injected is not None and bool(peer_injected.any()):
        for i in torch.nonzero(peer_injected).flatten().tolist():
            worker._peer_inject_tick.setdefault(int(arena_ids[i]), {})[int(locals_[i])] = \
                int(worker.step_count.get(int(arena_ids[i]), 0))
    if debug_on:
        post_update_mean = particles[:, :, :2].mean(dim=1).clone()
        post_update_heading = particles[:, :, 2].clone()
        if not hasattr(worker, "_predict_update_debug_seen"):
            worker._predict_update_debug_seen = {}
        for i in range(n):
            a = int(arena_ids[i]); l = int(locals_[i])
            if not (hasattr(worker, "oracle_ever_localized") and worker.oracle_ever_localized.get(a, {}).get(l, False)):
                continue
            pukey = (a, l)
            pulast = worker._predict_update_debug_seen.get(pukey)
            cur_tick = int(worker.step_count[a])
            if pulast is not None and (cur_tick - pulast) < 25:
                continue
            worker._predict_update_debug_seen[pukey] = cur_tick
            predict_delta = float((post_predict_mean[i] - pre_predict_mean[i]).norm()) * ARENA_HALF
            update_delta = float((post_update_mean[i] - post_predict_mean[i]).norm()) * ARENA_HALF
            # Heading analogue of update_delta above, added in response to
            # TRUE_HEADING_DEBUG
            # showing per-tick dtheta accuracy is mostly fine (small,
            # confirmed via positive control) while total_err_deg still
            # jumps in large, discrete, non-accumulating steps -- pointing
            # at belief_update's own injection/rescue mechanisms rather
            # than the kinematic dtheta computation. This isolates exactly
            # that: how much did THIS tick's belief_update call change
            # heading, independent of belief_predict's own dtheta
            # contribution (already accounted for by comparing against
            # post_predict_heading, not pre_predict_heading)
            heading_update_delta_rad = float(((post_update_heading[i, 0] - post_predict_heading[i, 0]) + _math.pi) % (2 * _math.pi) - _math.pi)
            has_seed = bool((seeds_b[i] > 0).any())
            has_wall = bool((walls_b[i] > 0).any())
            has_peer = bool(peer_pos is not None and (peer_strength[i] > 0).any() and (peer_conf[i] > 0.85).any())
            peer_note = ""
            if has_peer:
                usable_i = (peer_strength[i] > 0) & (peer_conf[i] > 0.85)
                best_i = int(torch.where(usable_i, peer_conf[i], torch.full_like(peer_conf[i], -1.0)).argmax())
                bx = float(peer_pos[i, best_i, 0]) * ARENA_HALF
                by = float(peer_pos[i, best_i, 1]) * ARENA_HALF
                bstr = float(peer_strength[i, best_i])
                d_meas = (1.0 / max(bstr, 1e-6) - 1.0)
                peer_note = " peer_broadcast_pos=[%.2f, %.2f] peer_strength=%.4f peer_d_meas=%.2f" % (bx, by, bstr, d_meas)
            print("PREDICT_UPDATE_DEBUG tick=%s arena=%d robot=%d predict_delta=%.3f update_delta=%.3f "
                  "heading_update_delta_deg=%.2f has_seed=%s has_wall=%s has_peer=%s%s" % (
                      cur_tick, a, l, predict_delta, update_delta, _math.degrees(heading_update_delta_rad),
                      has_seed, has_wall, has_peer, peer_note))
    for i in range(n):
        a = int(arena_ids[i]); l = int(locals_[i])
        # Diagnostic ablation (oracle_perfect_heading): overwrites ONLY
        # heading with the true value, leaving position untouched, so the robot
        # still spawns uniformly uncertain and still needs genuine landmark
        # contact to narrow. That isolates heading-tracking accuracy from
        # position localization. Overwriting position too would make belief_conf
        # -- which depends only on position spread -- read 1.0 from the first
        # tick, skipping exploration-until-localized entirely.
        #
        # Applied after both belief_predict and belief_update, so it is
        # unconditionally the true value regardless of what either did to
        # heading. Falls back to whatever they computed when true state is not
        # yet available, rather than writing garbage.
        if getattr(cfg, "oracle_perfect_heading", False):
            import math as _po_math
            try:
                snap = worker.snapshot(a)
                if snap is not None and snap.get("node") is not None and l < snap["node"].shape[0]:
                    node_arr = snap["node"]
                    node_arr = node_arr.cpu().numpy() if hasattr(node_arr, "cpu") else np.asarray(node_arr)
                    true_heading = float(_po_math.atan2(node_arr[l, 3], node_arr[l, 2]))
                    particles[i, :, 2] = true_heading
            except Exception:
                pass
        worker.track_neighbor[a][l] = track_neighbor[i].detach().clone()
        worker.track_seed[a][l] = track_seed[i].detach().clone()
        worker.belief[a][l] = particles[i].detach().clone()
        worker.belief_fit.setdefault(a, {})[l] = fit_batch[i].detach().clone()
        worker.belief_anchor.setdefault(a, {})[l] = anchor_batch[i].detach().clone()
    scale = cfg.split_prop_scale
    time_scale = cfg.split_prop_time_scale
    prop_neighbor = split_track_read(track_neighbor, scale, time_scale)
    prop_seed = split_track_read(track_seed, scale, time_scale)
    # Each robot's relative bearing/distance to its assigned target point,
    # resolved once via the shared ensure_target and recomputed each tick into
    # an egocentric, per-particle-averaged form by belief_read's target= path.
    #
    # KNOWN GAP: formation_pool (cfg._oracle_formation_pool) is only set by the
    # BC entry points. When it or an arena's image_id is unavailable this
    # degrades to zeros for those robots rather than feeding a misleading
    # placeholder position into the bearing/distance math. Wiring it into every
    # gru_split_observation entry point is outstanding work.
    formation_pool = getattr(cfg, "_oracle_formation_pool", None)
    target_batch = torch.zeros(n, 2, device = device)
    has_target = torch.zeros(n, dtype = torch.bool, device = device)
    if formation_pool:
        for i in range(n):
            a = int(arena_ids[i]); l = int(locals_[i])
            image_id = worker.image_id.get(a) if hasattr(worker, "image_id") else None
            if image_id is None:
                continue
            tgt = ensure_target(worker, a, l, image_id, formation_pool)
            target_batch[i, 0] = float(tgt[0]) / ARENA_HALF
            target_batch[i, 1] = float(tgt[1]) / ARENA_HALF
            has_target[i] = True
    belief_out = belief_read(particles, target = target_batch)
    belief_out[:, -3:] = torch.where(has_target.unsqueeze(1), belief_out[:, -3:],
                                     torch.zeros_like(belief_out[:, -3:]))
    prop_b = torch.cat([prop_neighbor, prop_seed, belief_out], dim = 1)
    # ---- Gate-1 encounter probe (config.encounter_probe; eval tooling only).
    # Counters only -- reads what is already in scope (the tick's own
    # reception rows and this robot's fresh belief confidence), fuses
    # nothing, writes nothing. "Usable" means a peer row whose beacon
    # content carries conf >= bar, i.e. the sender is broadcasting under the
    # active writer gate (arrived-only, or anchored+bar): an EVIDENCE HOLDER
    # was in IR range this tick. The lost/localized split is the
    # window-matching question: receptions only help a robot that is still
    # lost when they arrive.
    if getattr(cfg, "encounter_probe", False) and rows is not None:
        rec = getattr(worker, "_encounter_probe", None)
        if rec is None:
            rec = {}
            worker._encounter_probe = rec
        rows_p = rows.to(device)
        valid_p = valid.to(device) if valid is not None else torch.ones_like(rows_p[:, :, 0], dtype = torch.bool)
        conf_own = prop_b[:, PROP_CONF_POS]
        sender_col = rows_p[:, :, MESSAGE_SIZE]
        content_col = rows_p[:, :, 2]
        for i in range(n):
            key = (int(arena_ids[i]), int(locals_[i]))
            st = rec.get(key)
            if st is None:
                st = {"ticks": 0, "lost_ticks": 0,
                      "peer_ticks": 0, "content_ticks": 0,
                      "usable_ticks_lost": {0.6: 0, 0.7: 0, 0.8: 0},
                      "usable_ticks_any": {0.6: 0, 0.7: 0, 0.8: 0},
                      "first_usable_tick_lost": {0.6: -1, 0.7: -1, 0.8: -1},
                      "first_localized_tick": -1}
                rec[key] = st
            tick = int(worker.step_count.get(int(arena_ids[i]), 0))
            st["ticks"] += 1
            lost = bool(float(conf_own[i]) < 0.4)
            if lost:
                st["lost_ticks"] += 1
            elif st["first_localized_tick"] < 0:
                st["first_localized_tick"] = tick
            peer = valid_p[i] & (sender_col[i] >= 1.0)
            if bool(peer.any()):
                st["peer_ticks"] += 1
                if bool((content_col[i] * peer > 0.0).any()):
                    st["content_ticks"] += 1
                for bar in (0.6, 0.7, 0.8):
                    usable = peer & (content_col[i] >= bar)
                    if bool(usable.any()):
                        st["usable_ticks_any"][bar] += 1
                        if lost:
                            st["usable_ticks_lost"][bar] += 1
                            if st["first_usable_tick_lost"][bar] < 0:
                                st["first_usable_tick_lost"][bar] = tick
    if getattr(cfg, "use_turn_anchor", False):
        # config.py's own use_turn_anchor has the full rationale. sin_now,
        # cos_now here are belief_out's own columns 2 and 3 exactly --
        # the same (sin_m/r, cos_m/r) absolute-heading pair already read
        # above, not a second, separate belief_read call.
        if not hasattr(worker, "turn_anchor"):
            worker.turn_anchor = {}
            worker.turn_anchor_set_tick = {}
        sin_now = belief_out[:, 2]
        cos_now = belief_out[:, 3]
        sin_anchor = torch.zeros(n, device = device)
        cos_anchor = torch.ones(n, device = device)
        for i in range(n):
            a = int(arena_ids[i]); l = int(locals_[i])
            wall_nonzero_now = bool(walls_b[i].sum() > 0)
            current_tick = float(worker.step_count.get(a, 0))
            last_set_tick = worker.turn_anchor_set_tick.get(a, {}).get(l)
            past_refractory = last_set_tick is None or (current_tick - last_set_tick) >= TURN_ANCHOR_REFRACTORY_TICKS
            # walls_b is the same reception-lottery-subject signal the oracle
            # uses for its go_north -> turning check, but the oracle examines
            # that condition once, on the way OUT of go_north, and never
            # re-checks it inside turning. A raw rising edge on every decision
            # re-anchors on any tick where a neighbour message merely won the
            # lottery instead of the wall reading. See
            # TURN_ANCHOR_REFRACTORY_TICKS and config.py's turn_anchor_latch.
            armed = past_refractory
            if armed and getattr(cfg, "turn_anchor_latch", True):
                prev_anc = worker.turn_anchor.get(a, {}).get(l)
                if prev_anc is not None:
                    ps, pc = prev_anc
                    rel_s = float(sin_now[i]) * pc - float(cos_now[i]) * ps
                    rel_c = float(cos_now[i]) * pc + float(sin_now[i]) * ps
                    rotated = abs(math.atan2(rel_s, rel_c))
                    elapsed = current_tick - (last_set_tick if last_set_tick is not None else current_tick)
                    armed = (rotated >= TURN_ANCHOR_LATCH_RAD
                             or elapsed >= TURN_ANCHOR_MAX_LATCH_TICKS)
            if wall_nonzero_now and armed:
                # rising edge -- (re-)anchor to this tick's own real
                # heading. Stored as the (sin, cos) pair directly, not a
                # raw angle via atan2 -- the angle-difference identity
                # below needs only this pair, so there is no wraparound
                # to handle.
                worker.turn_anchor.setdefault(a, {})[l] = (float(sin_now[i]), float(cos_now[i]))
                worker.turn_anchor_set_tick.setdefault(a, {})[l] = current_tick
            anc = worker.turn_anchor.get(a, {}).get(l)
            if anc is not None:
                sin_anchor[i], cos_anchor[i] = anc
            # else: no rising edge has ever fired for this robot yet --
            # sin_anchor/cos_anchor stay at their (0, 1) default, which
            # the identity below turns into a relative angle of exactly
            # zero, matching config.py's own documented default exactly.
        sin_rel = sin_now * cos_anchor - cos_now * sin_anchor   # sin(now - anchor)
        cos_rel = cos_now * cos_anchor + sin_now * sin_anchor   # cos(now - anchor)
        prop_b = torch.cat([prop_b, torch.stack([sin_rel, cos_rel], dim = 1)], dim = 1)
    if getattr(cfg, "homing_proprio", False):
        # T2's +3 homing proprioception (config.homing_proprio): distance,
        # sin, cos to the fitted referral beacon, in the robot's current
        # heading frame -- the nearest-seed trio's exact convention. Zeros
        # when nothing is fitted, which is how BC tapes record these columns
        # dark (the warm start stays behaviorally identical; RL activates
        # the inputs).
        trio = torch.zeros(n, 3, device = device)
        for i in range(n):
            a, l = int(arena_ids[i]), int(locals_[i])
            trio[i, 0], trio[i, 1], trio[i, 2] = evidence.homing_readout(worker, a, l, cfg)
        prop_b = torch.cat([prop_b, trio], dim = 1)
    if getattr(cfg, "fix_path_proprio", False):
        # config.py's fix_path_proprio (owner-approved 2026-10-23): path since the
        # shared peak fix's last heading correction (spawn = 0), /FIX_PATH_UNIT,
        # clamped. It is the observable renewal_oracle's own wall exit tests
        # (`anchored`), from the same non-privileged receptions as peak_fix.
        col = torch.zeros(n, 1, device = device)
        trackers = getattr(worker, "peak_fix", {})
        for i in range(n):
            tr = trackers.get(int(arena_ids[i]), {}).get(int(locals_[i]))
            if tr is not None:
                col[i, 0] = min((tr.path - tr.last_fix_path) / FIX_PATH_UNIT, FIX_PATH_CLAMP)
        prop_b = torch.cat([prop_b, col], dim = 1)
    if getattr(cfg, "peak_obs_proprio", False) or getattr(cfg, "peak_servo", False):
        # config.py's peak_obs_proprio (owner-approved 2026-10-25): the shared
        # peak tracker's latest seed peak on the side heard now -- its offset
        # from the seed line, /PEAK_OFFSET_UNIT (0 = no valid peak), and the
        # path's angle off the wall now (rad, > 0 = away; that peak's segment
        # angle corrected by the odometric turn since), clamped. Same
        # non-privileged receptions as peak_fix. peak_servo alone computes the
        # columns for the clone's wall formula; the actor then strips them
        # before its first layer (kilobot_gnn._split_trunk).
        col = torch.zeros(n, PEAK_OBS_COLS, device = device)
        trackers = getattr(worker, "peak_fix", {})
        for i in range(n):
            tr = trackers.get(int(arena_ids[i]), {}).get(int(locals_[i]))
            ro = tr.peak_readout() if tr is not None else None
            if ro is not None:
                col[i, 0] = max(ro[0], 1e-3) / PEAK_OFFSET_UNIT
                col[i, 1] = max(-PEAK_ALPHA_CLAMP, min(PEAK_ALPHA_CLAMP, ro[1]))
        prop_b = torch.cat([prop_b, col], dim = 1)
    if rec_on:
        if rec_col is None:
            rec_col = torch.zeros(n, PEER_RECENCY_SIZE, device = device)
        prop_b = torch.cat([prop_b, rec_col.to(device)], dim = 1)
    if getattr(cfg, "talk_recency_gate", False):
        prop_b = torch.cat([prop_b, talk_recency_read(worker, arena_ids, locals_, cfg, device)], dim = 1)
    return h_prev, prop_b


def _resolve_wall_seed_xy(worker, arena_ids, locals_, cfg, device, wall_seed_xy_unity = None):
    # wall_seed_xy_unity comes from the message channel already masked: with
    # oracle_wall_seed_position off, SwarmManager only transmits positions for
    # its near-corner seeds. Used as-is rather than re-masked here, so the two
    # sides cannot disagree about which points qualify.
    if not getattr(cfg, "oracle_wall_seed_position", False):
        return wall_seed_xy_unity
    if hasattr(worker, "_wall_seed_xy"):
        return torch.stack([
            torch.as_tensor(worker._wall_seed_xy[int(a)][int(l)], dtype = torch.float32, device = device)
            for a, l in zip(arena_ids.tolist(), locals_.tolist())
        ])
    return wall_seed_xy_unity


def _true_heading(worker, a, l):
    snap = worker.snapshot(a)
    node = None if snap is None else snap.get("node")
    if node is None or l >= node.shape[0]:
        return None
    return math.atan2(float(node[l, 3]), float(node[l, 2]))


def _log_heading_fix(worker, arena_ids, locals_, particles, corr, applied):
    """DIAGNOSTIC (cfg.filter_err_log; reads true heading): each applied
    displacement heading fix's true heading error before and after, summed
    into the next FILTER_ERR line."""
    acc = worker.__dict__.setdefault("_hfix", {"n": 0, "before": [], "after": []})
    h = torch.atan2(torch.sin(particles[:, :, 2]).mean(dim = 1), torch.cos(particles[:, :, 2]).mean(dim = 1))
    for i in torch.nonzero(applied).flatten().tolist():
        th = _true_heading(worker, int(arena_ids[i]), int(locals_[i]))
        if th is None:
            continue
        wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
        acc["n"] += 1
        acc["before"].append(abs(wrap(float(h[i]) - th)))
        acc["after"].append(abs(wrap(float(h[i] + corr[i]) - th)))


def bias_kf_apply(state, corr, fix_sigma, min_h = 5.0, max_corr = 0.35):
    """1D Kalman update for differential wheel bias db = bR - bL from a peak_fix
    heading correction. state = [db_mean, db_var, s_diff], mutated in place."""
    H = state[2]
    state[2] = 0.0
    if H > min_h and abs(corr) <= max_corr:
        S = H * H * state[1] + fix_sigma * fix_sigma
        gain = state[1] * H / S
        state[0] += gain * corr
        state[1] *= (1.0 - gain * H)
        return True
    return False


def bias_kf_has_update(worker, a, l):
    """True when robot (a, l) has had at least one accepted bias_kf update."""
    return int(getattr(worker, "bias_kf_updates", {}).get(int(a), {}).get(int(l), 0)) > 0


def bias_kf_features(worker, a, l):
    """Per-robot bias_kf state for gate conditioning: (db_mean, db_var, s_diff, n_updates, calibrated)."""
    st = getattr(worker, "bias_kf", {}).get(int(a), {}).get(int(l))
    n_upd = int(getattr(worker, "bias_kf_updates", {}).get(int(a), {}).get(int(l), 0))
    if st is None:
        return (0.0, 0.0, 0.0, n_upd, n_upd > 0)
    return (float(st[0]), float(st[1]), float(st[2]), n_upd, n_upd > 0)


def wall_twist_heading_noise(base_h, walls_b, seeds_b, last_motor, wall_twist_noise):
    """Per-robot heading noise scale with the non-privileged wall/corner twist
    guard. Returns scalar base_h unchanged when wall_twist_noise <= 0 (default off)."""
    if wall_twist_noise <= 0.0:
        return base_h
    dev = last_motor.device
    wb = walls_b.to(dev)
    sb = seeds_b.to(dev)
    moving = 0.5 * (last_motor[:, 0] + last_motor[:, 1]) > 0.1
    ws = wb.max(dim = 1).values
    ss = sb.max(dim = 1).values
    dw = torch.where(ws > 0, 1.0 / ws.clamp(min = 1e-6) - 1.0, torch.full_like(ws, 99.0))
    ds = torch.where(ss > 0, 1.0 / ss.clamp(min = 1e-6) - 1.0, torch.full_like(ss, 99.0))
    near_wall = (dw >= 2.5) & (dw < 5.0)
    near_corner = (ds >= 3.0) & (ds < 4.5)
    trig = moving & (near_wall | near_corner)
    base_val = 0.0 if base_h is None else float(base_h)
    hi_val = max(base_val, float(wall_twist_noise))
    return torch.where(trig, torch.full_like(ws, hi_val), torch.full_like(ws, base_val))


def _actor_heading_noise(cfg):
    # The shared filter's per-tick heading noise. Default: the pinned
    # HEADING_NOISE_SCALE (0: the exact-motion kinematics). Under wheel slip
    # cfg.filter_heading_noise >= 0 lets the actor's filter model heading
    # drift the way the renewal oracle's own filter does (phase 176).
    if not getattr(cfg, "oracle_known_start_heading", False):
        return None
    h = float(getattr(cfg, "filter_heading_noise", -1.0))
    return HEADING_NOISE_SCALE if h < 0.0 else h


def sample_split_event(seeds, walls, rows, valid, cfg, rng, wall_seed_xy = None, return_peer = False):
    # One event per robot, drawn from a pool of every seed slot, every wall
    # side and every valid neighbour message, weighted by strength, with no
    # priority between kinds unless split_seed_weight_boost != 1.0. Real
    # hardware has one IR receiver, so a robot hears at most one transmitter per
    # tick whatever its kind. Returns the narrowed seed_part and wall_part
    # alongside Tc, so gather_split_state's belief_update fuses the same single
    # winner Tc reports rather than an independently resampled one.
    #
    # wall_seed_xy (n, WALL_SIZE, 2), optional: the nearest wall seed's known
    # position per band. Kept outside the ml-agents-negotiated
    # seeds/walls/rows tensors -- widening those needs a matched Unity rebuild
    # -- and masked by this same draw, so it is only ever known on a tick where
    # the wall channel genuinely won. None for callers without the data.
    n = seeds.shape[0]
    boost = getattr(cfg, "split_seed_weight_boost", 1.0)
    seed_weight = seeds * boost
    wall_weight = walls * boost
    neighbor_weight = rows[:, :, STRENGTH_COL] * valid
    pool_weight = torch.cat([seed_weight, wall_weight, neighbor_weight], dim = 1)
    ssum = pool_weight.sum(dim = 1, keepdim = True)
    weights = torch.where(ssum > 0, pool_weight, torch.ones_like(pool_weight))
    chosen = torch.multinomial(weights, 1, generator = _matched_generator(rng, weights.device)).squeeze(1)

    is_seed = chosen < SEED_SIZE
    is_wall = (chosen >= SEED_SIZE) & (chosen < SEED_SIZE + WALL_SIZE)
    is_neighbor = ~is_seed & ~is_wall

    seed_idx = chosen.clamp(max = SEED_SIZE - 1)
    seed_mask = torch.arange(SEED_SIZE, device = seeds.device).unsqueeze(0) == seed_idx.unsqueeze(1)
    seed_part = torch.where(is_seed.unsqueeze(1) & seed_mask, seeds, torch.zeros_like(seeds))

    wall_idx = (chosen - SEED_SIZE).clamp(min = 0, max = WALL_SIZE - 1)
    wall_mask = torch.arange(WALL_SIZE, device = walls.device).unsqueeze(0) == wall_idx.unsqueeze(1)
    wall_part = torch.where(is_wall.unsqueeze(1) & wall_mask, walls, torch.zeros_like(walls))

    wall_seed_xy_part = None
    if wall_seed_xy is not None:
        gathered_xy = wall_seed_xy[torch.arange(n, device = wall_seed_xy.device), wall_idx]
        wall_seed_xy_part = torch.where(is_wall.unsqueeze(1), gathered_xy, torch.zeros_like(gathered_xy))

    neighbor_idx = (chosen - SEED_SIZE - WALL_SIZE).clamp(min = 0)
    chosen_rows = rows[torch.arange(n, device = rows.device), neighbor_idx]
    # message content plus the received signal strength: the strength is the
    # robot's only ranging measurement of the sender and must reach the network,
    # not just weight the sampling draw
    neighbor_content = torch.cat([chosen_rows[:, :MESSAGE_SIZE],
                                  chosen_rows[:, STRENGTH_COL:STRENGTH_COL + 1]], dim = 1)
    actor_part = torch.where(is_neighbor.unsqueeze(1), neighbor_content, torch.zeros_like(neighbor_content))
    # cfg.tc_peer_zero: a peer row's message content (slots 0-8) is zeroed in
    # the actor's Tc, keeping only the strength column -- the BC tapes' peer
    # rows carried zeros there (oracle-driven tapes broadcast no beacon), so
    # any live beacon content is an input-distribution shift the motor trunk
    # was never trained on (docs/research/tuning.md phase 168, driver D). The beacon
    # still reaches the receiver's belief filter, which is the fusion point;
    # the senderId column (MESSAGE_SIZE) tells peer rows (>= 1) from wall-seed
    # rows (negative), whose real landmark positions must stay visible.
    if getattr(cfg, "tc_peer_zero", False):
        is_peer_row = chosen_rows[:, MESSAGE_SIZE] > 0
        zeroed = torch.zeros_like(neighbor_content)
        zeroed[:, MESSAGE_SIZE:] = neighbor_content[:, MESSAGE_SIZE:]
        actor_part = torch.where(is_neighbor.unsqueeze(1) & is_peer_row.unsqueeze(1),
                                 zeroed, actor_part)

    tc = torch.cat([actor_part, seed_part, wall_part], dim = 1)
    if return_peer:
        # The tick's drawn neighbour row for the shared peer fusion
        # (belief.peer_ring_fuse): content + strength, zero unless the draw
        # was a neighbour, and NOT zeroed by tc_peer_zero -- that hides the
        # content from the network, never from the filter.
        # The last column is the drawn row's senderId (robots: local index + 1;
        # wall seeds negative; landmarks >= 100000), for the trainer's
        # reception-attributed info credit (docs/research/credit_assignment_design.md 3a).
        peer_full = torch.cat([neighbor_content, chosen_rows[:, MESSAGE_SIZE:MESSAGE_SIZE + 1]], dim = 1)
        peer_event = torch.where(is_neighbor.unsqueeze(1), peer_full, torch.zeros_like(peer_full))
        return tc, seed_part, wall_part, wall_seed_xy_part, peer_event
    return tc, seed_part, wall_part, wall_seed_xy_part


def _apply_peer_ring_fuse(worker, arena_ids, locals_, particles, ev, use, is_lm, is_ceil,
                          msg, strength, rec_on, ring_trust, cfg, rng, device):
    """Execute one tick's shared peer_ring_fuse step (plus peer_once, recency
    fused-timestamp, credit_probe, and info_reward bookkeeping)."""
    import belief as _belief_mod
    n = len(arena_ids)
    once = int(getattr(cfg, "peer_once_ticks", 0))
    fuse_log = float(getattr(cfg, "info_reward", 0.0)) > 0.0 or getattr(cfg, "filter_err_log", False)
    if fuse_log:
        fs = worker.__dict__.setdefault("_fuse_stats", {"heard": 0, "conf_ok": 0, "moved": 0, "conf_sum": 0.0})
        heard_peer = (strength > 0) & (~is_lm) & (~is_ceil)
        fs["heard"] += int(heard_peer.sum())
        fs["conf_ok"] += int((heard_peer & (msg[:, 2] >= _belief_mod.PEER_CONF_MIN)).sum())
        fs["conf_sum"] += float(msg[:, 2][heard_peer].sum())
    p_probe = particles
    if bool(use.any()):
        d_meas = _belief_mod._range_from_strength(strength.clamp(min = 1e-6))
        p_without = particles
        safety = _belief_mod.peer_safety_args(cfg)
        if safety is not None and safety["mode"] == "two_agree":
            hold_keys = [(int(arena_ids[i]), int(locals_[i])) for i in range(n)]
            hold_store = worker.__dict__.setdefault("_peer_hold", {})
            hold = _belief_mod.peer_hold_gather(hold_store, hold_keys, device)
            now_t = torch.tensor([float(worker.step_count.get(int(a), 0)) for a in arena_ids], device = device)
            safety = _belief_mod.peer_safety_args(cfg, hold, now_t, ev[:, MESSAGE_SIZE + 1])
        particles = _belief_mod.peer_ring_fuse(particles, msg[:, 0:2], msg[:, 2].clamp(0.0, 1.0),
                                               d_meas, use, rng, safety = safety, peer_trust = ring_trust)
        if safety is not None and safety["mode"] == "two_agree":
            _belief_mod.peer_hold_scatter(hold_store, hold_keys, hold)
        if once != 0 or rec_on:
            moved = (particles != p_without).flatten(1).any(dim = 1) & use
            if once != 0:
                store = worker.__dict__.setdefault("_peer_once", {})
                for i in torch.nonzero(moved).flatten().tolist():
                    a = int(arena_ids[i])
                    store[(a, int(locals_[i]), int(ev[i, MESSAGE_SIZE + 1]))] = int(worker.step_count.get(a, 0))
            if rec_on:
                peer_recency_mark_fused(worker, arena_ids, locals_, ev[:, MESSAGE_SIZE + 1], moved, cfg)
        if fuse_log:
            fs["moved"] += int(((particles - p_without).abs().sum(dim = (1, 2)) > 0).sum())
        if float(getattr(cfg, "info_reward", 0.0)) > 0.0 and ev.shape[1] > MESSAGE_SIZE + 1:
            _credit_info(worker, arena_ids, locals_, p_without, particles,
                         use & ~is_lm, ev[:, MESSAGE_SIZE + 1], cfg)
    if getattr(cfg, "credit_probe", False) and hasattr(worker, "snapshot"):
        import credit_probe
        sid = ev[:, MESSAGE_SIZE + 1] if ev.shape[1] > MESSAGE_SIZE + 1 else None
        heard_rb = (strength > 0) & (~is_lm) & (~is_ceil)
        if sid is not None:
            heard_rb = heard_rb & (sid > 0) & (sid < 100000)
        credit_probe.record(worker, arena_ids, locals_, p_probe, particles, heard_rb, msg[:, 0:2],
                            msg[:, 2].clamp(0.0, 1.0),
                            _belief_mod._range_from_strength(strength.clamp(min = 1e-6)), sid, cfg)
    return particles


def apply_pending_peer_fuse(worker, arena_ids, locals_, ring_trust, cfg, rng):
    """Apply the peer_ring_fuse deferred by gather_split_state using this
    tick's just-computed recv_gate trust vector (zero decision staleness)."""
    pend = worker.__dict__.pop("_pending_peer_fuse", None)
    if pend is None:
        return False
    a_l, l_l = arena_ids.tolist(), locals_.tolist()
    dev = pend["ev"].device
    keep = [i for i in range(len(a_l))
            if int(a_l[i]) in worker.belief and int(l_l[i]) in worker.belief[int(a_l[i])]]
    if not keep:
        return False
    particles = torch.stack([worker.belief[int(a_l[i])][int(l_l[i])] for i in keep]).to(dev)
    if len(keep) == len(a_l):
        a_use, l_use = arena_ids, locals_
        ev, use, is_lm, is_ceil = pend["ev"], pend["use"], pend["is_lm"], pend["is_ceil"]
        msg, strength = pend["msg"], pend["strength"]
        trust = ring_trust.detach().to(dev)
    else:
        ix = torch.as_tensor(keep, device = dev)
        a_use = arena_ids[ix]
        l_use = locals_[ix]
        ev = pend["ev"][ix]
        use = pend["use"][ix]
        is_lm = pend["is_lm"][ix]
        is_ceil = pend["is_ceil"][ix]
        msg = pend["msg"][ix]
        strength = pend["strength"][ix]
        trust = ring_trust.detach().to(dev)[ix]
    usable = use
    if getattr(cfg, "recv_gate_hard", True):
        # accept/reject: a rejected claim leaves the cloud and every "fused" record alone
        use = use & (trust >= 0.5)
        trust = None
    st = gate_stats(worker)
    st["claims"] += int(usable.sum())
    st["claims_rejected"] += int((usable & ~use).sum())
    particles = _apply_peer_ring_fuse(
        worker, a_use, l_use, particles, ev, use, is_lm, is_ceil,
        msg, strength, pend["rec_on"], trust, cfg, rng, dev)
    for i, orig in enumerate(keep):
        worker.belief[int(a_l[orig])][int(l_l[orig])] = particles[i].detach().clone()
    return True


def gate_stats(worker):
    """Counters behind the GATE_STATS line and eval_closed_loop's gate_stats: how
    often each learned gate actually acted, and how often the sender memory forgot."""
    return worker.__dict__.setdefault("_gate_stats", {
        "claims": 0, "claims_rejected": 0, "beacons": 0, "beacons_vetoed": 0,
        "first_heard": 0, "evicted": 0, "reheard_after_evict": 0})


def talk_recency_read(worker, arena_ids, locals_, cfg, device):
    """(n, TALK_RECENCY_SIZE): [spoke_before, ticks since this robot last broadcast
    a usable claim / peer_recency_scale_ticks, clamped at 1]; (0, 1) before the first."""
    scale = max(float(getattr(cfg, "peer_recency_scale_ticks", 1000.0)), 1e-6)
    out = torch.zeros(len(arena_ids), TALK_RECENCY_SIZE, device = device)
    store = getattr(worker, "talk_recency", {})
    for i, (a, l) in enumerate(zip(arena_ids.tolist(), locals_.tolist())):
        last = store.get(int(a), {}).get(int(l))
        out[i, 0] = 0.0 if last is None else 1.0
        out[i, 1] = 1.0 if last is None else min(max(worker.step_count.get(int(a), 0) - last, 0) / scale, 1.0)
    return out


def peer_once_ignored(worker, arena_ids, locals_, sender_id, cfg):
    """(n,) bool: this tick's drawn sender is a robot whose claim the receiver has already fused, and
    cfg.peer_once_ticks says to ignore it (listen-once, phase 181). Landmarks and wall seeds never count."""
    once = int(getattr(cfg, "peer_once_ticks", 0))
    out = torch.zeros(len(arena_ids), dtype = torch.bool)
    if once == 0:
        return out
    store = worker.__dict__.setdefault("_peer_once", {})
    for i, s in enumerate(sender_id.detach().cpu().tolist()):
        if not 0 < s < 100000:
            continue
        a = int(arena_ids[i])
        last = store.get((a, int(locals_[i]), int(s)))
        out[i] = last is not None and (once < 0 or int(worker.step_count.get(a, 0)) - last < once)
    return out


def _recency_table(worker, a, l):
    root = worker.__dict__.setdefault("peer_recency", {})
    per_arena = root.setdefault(int(a), {})
    tbl = per_arena.get(int(l))
    if tbl is None:
        tbl = per_arena[int(l)] = OrderedDict()
    return tbl


def _recency_put(tbl, sid, last_heard, last_fused, capacity):
    tbl[sid] = (int(last_heard), None if last_fused is None else int(last_fused))
    tbl.move_to_end(sid)
    while len(tbl) > capacity:
        tbl.popitem(last = False)


def peer_recency_lookup(worker, a, l, sender_id, now, scale_ticks):
    """Read [heard_before, dt_last_heard, fused_before, dt_last_fused] for one
    robot sender without mutating the LRU table."""
    tbl = getattr(worker, "peer_recency", {}).get(int(a), {}).get(int(l))
    if not tbl or int(sender_id) not in tbl:
        return (0.0, 1.0, 0.0, 1.0)
    lh, lf = tbl[int(sender_id)]
    scale = max(float(scale_ticks), 1e-6)
    dt_h = min(max(float(now - lh), 0.0) / scale, 1.0)
    if lf is None:
        return (1.0, dt_h, 0.0, 1.0)
    dt_f = min(max(float(now - lf), 0.0) / scale, 1.0)
    return (1.0, dt_h, 1.0, dt_f)


def peer_recency_read_and_touch(worker, arena_ids, locals_, ev, is_lm, is_ceil, cfg, device):
    """(n, PEER_RECENCY_SIZE) local per-sender recency features for this tick's
    peer event, read BEFORE updating last_heard_tick in each robot's bounded
    LRU table (strictly local, never transmitted). Non-robot events (heartbeat,
    wall, seed, landmark) produce all zeros and never touch the table."""
    n = len(arena_ids)
    out = torch.zeros(n, PEER_RECENCY_SIZE, device = device)
    if ev.shape[1] <= MESSAGE_SIZE + 1:
        return out
    cap = max(1, int(getattr(cfg, "peer_recency_capacity", 16)))
    scale = max(float(getattr(cfg, "peer_recency_scale_ticks", 1000.0)), 1e-6)
    strength = ev[:, MESSAGE_SIZE].detach().cpu().tolist()
    sids = ev[:, MESSAGE_SIZE + 1].detach().cpu().tolist()
    lm_l = is_lm.detach().cpu().tolist()
    ceil_l = is_ceil.detach().cpu().tolist()
    a_l = arena_ids.tolist()
    l_l = locals_.tolist()
    for i in range(n):
        if strength[i] <= 0.0 or lm_l[i] or ceil_l[i]:
            continue
        sid = int(round(sids[i]))
        if not 0 < sid < 100000:
            continue
        a, l = int(a_l[i]), int(l_l[i])
        now = int(worker.step_count.get(a, 0))
        tbl = _recency_table(worker, a, l)
        prev = tbl.get(sid)
        if prev is None:
            out[i, 0] = 0.0
            out[i, 1] = 1.0
            out[i, 2] = 0.0
            out[i, 3] = 1.0
            st = gate_stats(worker)
            gone = worker.__dict__.setdefault("_recency_evicted", {}).setdefault(a, set())   # diagnostic only
            st["first_heard"] += 1
            if (l, sid) in gone:
                st["reheard_after_evict"] += 1
            if len(tbl) >= cap:
                st["evicted"] += 1
                gone.add((l, next(iter(tbl))))
            _recency_put(tbl, sid, now, None, cap)
        else:
            lh, lf = prev
            out[i, 0] = 1.0
            out[i, 1] = min(max(float(now - lh), 0.0) / scale, 1.0)
            if lf is None:
                out[i, 2] = 0.0
                out[i, 3] = 1.0
            else:
                out[i, 2] = 1.0
                out[i, 3] = min(max(float(now - lf), 0.0) / scale, 1.0)
            _recency_put(tbl, sid, now, lf, cap)
    return out


def peer_recency_mark_fused(worker, arena_ids, locals_, sender_id, moved_mask, cfg):
    """Record last_fused_tick = now for robot senders whose claim moved the cloud."""
    idxs = torch.nonzero(moved_mask).flatten().tolist()
    if not idxs:
        return
    cap = max(1, int(getattr(cfg, "peer_recency_capacity", 16)))
    sids = sender_id.detach().cpu().tolist()
    a_l = arena_ids.tolist()
    l_l = locals_.tolist()
    for i in idxs:
        sid = int(round(sids[i]))
        if not 0 < sid < 100000:
            continue
        a, l = int(a_l[i]), int(l_l[i])
        now = int(worker.step_count.get(a, 0))
        tbl = _recency_table(worker, a, l)
        prev = tbl.get(sid)
        lh = now if prev is None else prev[0]
        _recency_put(tbl, sid, lh, now, cap)
