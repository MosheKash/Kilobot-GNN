"""clone_trace.py -- closed-loop per-robot trace of a renewal clone, with the
renewal oracle running as a SHADOW on the clone's own trajectory.

A diagnostic for AGENT1's clone work (phase 176+). It runs
tools/eval_closed_loop.py unchanged (same flags, same harness, same score)
and wraps actor_io.act so that, every tick, after the actor has decided:

  * renewal_oracle_motors runs on the same tick's shared event, from the same
    executed odometry, under its own belief_attr ("renewal_belief", the one
    bc_capture uses) and its own torch generator -- so the actor's filter and
    RNG stream are untouched. Its motor is never executed; it is the label
    DAgger would use ("what would the oracle do here").
  * one row per robot is appended to a trace: truth, the actor's filter read
    (prop), the clone's state/wall/arrived heads and executed motor, and the
    shadow oracle's state, motor and private exit flags.

usage: same arguments as eval_closed_loop.py plus
  --trace OUT.npz   where to write the trace (required)
  --trace-every K   keep every K-th tick (default 5; the shadow runs every tick)
  --oracle-drives   with --mode renewal (and --weights for the clone's heads):
                    the oracle drives through the bc_capture path, so the
                    actor's own filter runs alongside it -- the reference trace.
                    The a_* columns are then what the clone WOULD command.
"""

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

STATE_NAMES = ("seek_wall", "turn", "edge_follow", "navigate", "arrived")
COLS = ("tick", "worker", "arena", "robot", "true_x", "true_y", "true_hdeg",
        "bel_x", "bel_y", "bel_sin_h", "bel_cos_h", "bel_conf", "sin_t", "cos_t", "dist_t",
        "tgt_x", "tgt_y",
        "a_s0", "a_s1", "a_s2", "a_s3", "a_s4", "a_w0", "a_w1", "a_w2", "a_w3", "a_arr",
        "a_ml", "a_mr", "a_stopped",
        "o_state", "o_ml", "o_mr", "o_sig_conf", "o_anchored", "o_conf", "o_bel_x", "o_bel_y",
        "o_hdeg", "o_wall", "o_ready", "a_fixpath", "a_pk_off", "a_pk_alpha", "o_goal_rel")


def install(cfg_ref, trace_every, rows_out):
    import actor_io
    import renewal_oracle as RO
    from belief import ARENA_HALF, belief_conf, belief_read
    from kilobot_gnn import SEED_SIZE, WALL_SIZE, PROP_SIN_T
    from simple_oracle import WALL_NAMES, _true_pose

    orig_act = actor_io.act
    gens = {}

    def act_and_trace(buffer, policy, worker, decision_steps, cfg, rng, *a, **kw):
        n = len(decision_steps)
        oracle_drives = cfg.motor_override == "renewal_oracle" and kw.get("bc_capture", False)
        if n == 0 or (cfg.motor_override != "none" and not oracle_drives):
            return orig_act(buffer, policy, worker, decision_steps, cfg, rng, *a, **kw)
        vector, rows = actor_io.split_obs(decision_steps.obs, cfg.device)
        rows, wall_seed_xy_unity = actor_io._extract_wall_seed_rows(rows, cfg.device)
        arena_ids = vector[:, 0].long()
        locals_ = vector[:, 1].long()
        ids = [(int(x), int(y)) for x, y in zip(arena_ids.tolist(), locals_.tolist())]
        pre = {k: (worker.last_motor.get(k[0], {}).get(k[1]), worker.last_dec_step.get(k[0], {}).get(k[1]))
               for k in ids}
        n0 = len(buffer.decisions)
        result = orig_act(buffer, policy, worker, decision_steps, cfg, rng, *a, **kw)
        actor = policy.actor
        st_p = torch.softmax(actor._state_logits, -1).cpu().numpy() if actor._state_logits is not None else None
        wl_p = torch.softmax(actor._wall_logits, -1).cpu().numpy() if actor._wall_logits is not None else None
        ar_p = torch.sigmoid(actor._arrived_logit).cpu().numpy().reshape(-1) \
            if actor._arrived_logit is not None else None
        post = {k: (worker.last_motor.get(k[0], {}).get(k[1]), worker.last_dec_step.get(k[0], {}).get(k[1]))
                for k in ids}

        def apply(store):
            for k in ids:
                lm, lds = store[k]
                if lm is None:
                    worker.last_motor.get(k[0], {}).pop(k[1], None)
                else:
                    worker.last_motor.setdefault(k[0], {})[k[1]] = lm
                if lds is None:
                    worker.last_dec_step.get(k[0], {}).pop(k[1], None)
                else:
                    worker.last_dec_step.setdefault(k[0], {})[k[1]] = lds

        from policy import squash_action
        from kilobot_gnn import MESSAGE_SIZE
        a_motor = squash_action(policy._last_mean)[:, MESSAGE_SIZE:].cpu().numpy()
        event = getattr(worker, "_last_shared_event", None)
        o_motor = None
        if oracle_drives:
            o_motor = torch.stack([torch.as_tensor(worker.last_motor[k[0]][k[1]]).float().cpu() for k in ids])
        elif event is not None:
            walls = vector[:, 2 + SEED_SIZE:2 + SEED_SIZE + WALL_SIZE]
            wall_seed_xy = actor_io._resolve_wall_seed_xy(worker, arena_ids, locals_, cfg, cfg.device,
                                                          wall_seed_xy_unity)
            g = gens.get(id(worker))
            if g is None:
                g = torch.Generator(device = cfg.device)
                g.manual_seed(1234 + len(gens))
                gens[id(worker)] = g
            apply(pre)
            o_motor = RO.renewal_oracle_motors(worker, arena_ids, locals_, walls, wall_seed_xy, cfg, g,
                                               getattr(cfg, "_oracle_formation_pool", None),
                                               belief_attr = "renewal_belief", shared_event = event)
            apply(post)
        # the trace rows
        prop_by = {}
        for d in buffer.decisions[n0:]:
            s = buffer.steps[d["step_index"]]
            prop_by[(int(s["arena_id"]), int(d["local"]))] = d["prop"]
        any_k = ids[0][0]
        tick = int(worker.step_count.get(any_k, 0))
        if tick % trace_every != 0:
            return result
        wi = cfg_ref.get("worker_index", {}).get(id(worker), -1)
        anchor_dist = float(getattr(cfg, "renewal_anchor_dist", 12.0))
        anchor_hmax = float(getattr(cfg, "renewal_anchor_heading_max", 0.1))
        fix_sigma = float(getattr(cfg, "renewal_heading_fix_sigma", 0.03))
        drift = float(getattr(cfg, "renewal_heading_drift", 0.0))
        exit_conf = float(getattr(cfg, "renewal_wall_exit_conf", 0.4))
        rb = getattr(worker, "renewal_belief", {})
        npk = 2 if (getattr(cfg, "peak_obs_proprio", False) or getattr(cfg, "peak_servo", False)) else 0
        for i, (ak, l) in enumerate(ids):
            prop = prop_by.get((ak, l))
            if prop is None:
                continue
            p = prop.detach().cpu().numpy()
            tp, tdeg = _true_pose(worker, ak, l)
            tg = getattr(worker, "simple_target", {}).get(ak, {}).get(l)
            lm = a_motor[i]
            stopped = bool(getattr(worker, "arrived_switched_off", {}).get(ak, {}).get(l, False))
            ost = getattr(worker, "simple_state", {}).get(ak, {}).get(l)
            aux = getattr(worker, "renewal_aux", {}).get(ak, {}).get(l, {})
            budget = fix_sigma + drift * aux.get("path_since_fix", 0.0)
            anchored = (aux.get("fix_valid", False) and aux.get("path_since_fix", 0.0) <= anchor_dist) or \
                (budget <= anchor_hmax and aux.get("heading_trusted", True))
            pc = rb.get(ak, {}).get(l)
            if pc is not None:
                o_conf = float(belief_conf(pc.unsqueeze(0))[0])
                ob = belief_read(pc.unsqueeze(0))[0]
                o_bx, o_by = float(ob[0]) * ARENA_HALF, float(ob[1]) * ARENA_HALF
            else:
                o_conf, o_bx, o_by = -1.0, 0.0, 0.0
            wn = getattr(worker, "simple_wall_name", {}).get(ak, {}).get(l)
            sig_conf = bool(aux.get("sigma_confirmed", False))
            row = [tick, wi, ak, l,
                   tp[0] if tp is not None else np.nan, tp[1] if tp is not None else np.nan,
                   tdeg if tdeg is not None else np.nan,
                   p[8] * ARENA_HALF, p[9] * ARENA_HALF, p[10], p[11], p[12],
                   p[PROP_SIN_T], p[PROP_SIN_T + 1], p[PROP_SIN_T + 2] * ARENA_HALF,
                   tg[0] if tg is not None else np.nan, tg[1] if tg is not None else np.nan]
            row += list(st_p[i]) if st_p is not None else [np.nan] * 5
            row += list(wl_p[i]) if wl_p is not None else [np.nan] * 4
            row += [ar_p[i] if ar_p is not None else np.nan, lm[0], lm[1], float(stopped)]
            om = o_motor[i].cpu().numpy() if o_motor is not None else np.full(2, np.nan)
            row += [STATE_NAMES.index(ost) if ost in STATE_NAMES else -1, om[0], om[1],
                    float(sig_conf), float(anchored), o_conf, o_bx, o_by,
                    math.degrees(worker.simple_heading.get(ak, {}).get(l, float("nan")))
                    if hasattr(worker, "simple_heading") else np.nan,
                    WALL_NAMES.index(wn) if wn in WALL_NAMES else -1,
                    float(o_conf >= exit_conf and sig_conf and anchored),
                    # fix_path_proprio (last prop column before the peak pair), raw units;
                    # NaN when the input is off
                    float(p[-1 - npk]) * 100.0 if getattr(cfg, "fix_path_proprio", False) else np.nan,
                    # peak_obs columns: offset (raw u, 0 = none), alpha_now (rad); NaN when off
                    float(p[-2]) * 10.0 if npk else np.nan, float(p[-1]) if npk else np.nan,
                    # the oracle's own tangent-mode goal heading minus its heading (rad), NaN
                    # when it holds none -- what the clone's peak_servo should reproduce
                    math.remainder(aux["goal_heading"] - worker.simple_heading[ak][l], 2 * math.pi)
                    if aux.get("goal_heading") is not None and hasattr(worker, "simple_heading")
                    and l in worker.simple_heading.get(ak, {}) else np.nan]
            rows_out.append(row)
        return result

    actor_io.act = act_and_trace
    return orig_act


def main():
    argv = sys.argv[1:]
    trace, every = None, 5
    if "--trace" in argv:
        k = argv.index("--trace"); trace = argv[k + 1]; del argv[k:k + 2]
    if "--trace-every" in argv:
        k = argv.index("--trace-every"); every = int(argv[k + 1]); del argv[k:k + 2]
    oracle_drives = "--oracle-drives" in argv
    if oracle_drives:
        argv.remove("--oracle-drives")
    if trace is None:
        raise SystemExit("--trace OUT.npz is required")
    import trainer as T
    cfg_ref = {"worker_index": {}}
    orig_from = T.Trainer.from_workers.__func__

    def from_workers(cls, workers, *a, **kw):
        for wi, w in enumerate(workers):
            cfg_ref["worker_index"][id(w)] = wi
        return orig_from(cls, workers, *a, **kw)

    T.Trainer.from_workers = classmethod(from_workers)
    if oracle_drives:
        orig_setup = T.Trainer.setup

        def setup(self, *a, **kw):
            self._bc_capture = True
            return orig_setup(self, *a, **kw)

        T.Trainer.setup = setup
    rows = []
    install(cfg_ref, every, rows)
    import eval_closed_loop
    try:
        eval_closed_loop.main(argv)
    finally:
        arr = np.asarray(rows, dtype = np.float32)
        np.savez_compressed(trace, data = arr, cols = np.array(COLS))
        print("trace: %d rows -> %s" % (len(rows), trace), flush = True)


if __name__ == "__main__":
    main()
