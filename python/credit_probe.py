"""credit_probe.py -- DIAGNOSTIC, eval-side (cfg.credit_probe; reads true pose).

The V1/V2 recorder (RL_PLAN.md, phase 178). Every peer reception a receiver's
filter heard at its single drawn event is logged with the receiver's state
before and after the shared fusion rule (belief.peer_ring_fuse), and every
robot's own filter state is logged on a slow cadence. Candidate message
credits (log-lik, delta P(err < 5u), near-target-only, delayed, ...) are then
scored OFFLINE from these logs (data/experiments/ev_06_credit_gate/), so one
cell serves every candidate and the gate never re-runs Unity.

Nothing here draws randomness or writes robot state: a probed cell is
bit-identical to an unprobed one (tests/test_credit_probe.py checks the
recorder's purity; the ev_06 README records the cell-level identity check).

Two hooks, one per filter that fuses peer claims:
  record(...)      -- observation.gather_split_state (the shared actor filter)
                      and renewal_oracle (the oracle's own filter), right after
                      the fusion call, with the cloud before and after it.
The harness dumps worker._credit_probe with dump().
"""

import math

import numpy as np
import torch

from belief import ARENA_HALF, belief_conf

# radii (raw u) at which the cloud's mass around the TRUE position is logged:
# P(err < r | cloud) = the fraction of particles within r of the truth
PROBE_RADII = (2.5, 5.0, 10.0)

EVENT_FIELDS = ("tick", "arena", "recv", "sender", "fused", "claim_conf", "d_meas_u",
                "err0", "err1", "conf0", "conf1", "ll0", "ll1",
                "p25_0", "p25_1", "p5_0", "p5_1", "p10_0", "p10_1",
                "tdist", "bdist0", "bdist1", "stopped", "sender_err", "claim_err")
TRAJ_FIELDS = ("tick", "arena", "robot", "err", "conf", "p5", "tdist", "bdist", "stopped", "ex", "ey", "px", "py")


def _truth(worker, a):
    snap = worker.snapshot(a) if hasattr(worker, "snapshot") else None
    node = None if snap is None else snap.get("node")
    if node is None:
        return None
    return node.detach().cpu().numpy() if hasattr(node, "cpu") else np.asarray(node)


def _stopped(worker, a, l):
    st = getattr(worker, "simple_state", {}).get(a, {}).get(l)
    if st is not None:
        return st == "arrived"
    return bool(getattr(worker, "arrived_switched_off", {}).get(a, {}).get(l, False))


def _loglik(xy_u, tp, bw):
    d2 = ((xy_u - tp[None, :]) ** 2).sum(axis = 1)
    z = -0.5 * d2 / (bw ** 2)
    m = z.max()
    return float(m + np.log(np.exp(z - m).mean()) - np.log(2 * np.pi * bw ** 2))


def _state(cloud_u, tp, target):
    """(err, ll, p2.5, p5, p10, believed dist to target) of one cloud [k, 2] in raw u."""
    from belief import LL_BW_U
    mean = cloud_u.mean(axis = 0)
    d = np.sqrt(((cloud_u - tp[None, :]) ** 2).sum(axis = 1))
    bd = float("nan") if target is None else float(np.linalg.norm(mean - target))
    return (float(np.linalg.norm(mean - tp)), _loglik(cloud_u, tp, LL_BW_U),
            *[float((d < r).mean()) for r in PROBE_RADII], bd)


def record(worker, arena_ids, locals_, p_before, p_after, heard, msg_xy, claim_conf, d_meas,
           sender_id, cfg):
    """Log this call's peer receptions (heard: (n,) bool) and, on the slow
    cadence, every robot's filter state. p_before/p_after: (n, k, >=2)
    normalized clouds around the fusion call; msg_xy (n, 2) normalized claim;
    claim_conf, d_meas (n,) (d_meas normalized); sender_id (n,) float, robot
    senders local + 1, or None when the caller does not know the sender."""
    rec = worker.__dict__.setdefault("_credit_probe", {"events": [], "traj": [], "last": {}})
    n = len(arena_ids)
    if n == 0:
        return
    heard_np = heard.detach().cpu().numpy().reshape(-1).astype(bool)
    every = int(getattr(cfg, "credit_probe_every", 20))
    want, due_l = [], []
    for i in range(n):
        a, l = int(arena_ids[i]), int(locals_[i])
        now = int(worker.step_count.get(a, 0))
        last = rec["last"].get((a, l))
        due = last is None or now - last >= every
        if heard_np[i] or due:
            want.append(i)
            due_l.append(due)
    if not want:
        return
    ix = torch.as_tensor(want, device = p_before.device)
    with torch.no_grad():
        pb, pa = p_before[ix], p_after[ix]
        conf0 = belief_conf(pb).detach().cpu().numpy().reshape(-1)
        conf1 = belief_conf(pa).detach().cpu().numpy().reshape(-1)
        xy0 = pb[:, :, :2].detach().cpu().double().numpy() * ARENA_HALF
        xy1 = pa[:, :, :2].detach().cpu().double().numpy() * ARENA_HALF
    mxy = msg_xy.detach().cpu().double().numpy() * ARENA_HALF
    cc = claim_conf.detach().cpu().numpy().reshape(-1)
    dm = d_meas.detach().cpu().numpy().reshape(-1) * ARENA_HALF
    sid = None if sender_id is None else sender_id.detach().cpu().numpy().reshape(-1)
    nodes, targets = {}, getattr(worker, "simple_target", {})
    for j, i in enumerate(want):
        a, l = int(arena_ids[i]), int(locals_[i])
        now = int(worker.step_count.get(a, 0))
        if a not in nodes:
            nodes[a] = _truth(worker, a)
        node = nodes[a]
        if node is None or l >= node.shape[0]:
            continue
        tp = node[l, 0:2].astype(np.float64) * ARENA_HALF
        tg = targets.get(a, {}).get(l)
        tg = None if tg is None else np.asarray([float(tg[0]), float(tg[1])])
        tdist = float("nan") if tg is None else float(np.linalg.norm(tp - tg))
        stopped = _stopped(worker, a, l)
        s0 = _state(xy0[j], tp, tg)
        if due_l[j]:
            rec["last"][(a, l)] = now
            rec["traj"].append((now, a, l, s0[0], float(conf0[j]), s0[3], tdist, s0[5], float(stopped),
                                *(xy0[j].mean(axis = 0) - tp), *tp))
        if not heard_np[i]:
            continue
        s1 = _state(xy1[j], tp, tg)
        fused = not np.array_equal(xy0[j], xy1[j])
        s = -1 if sid is None else int(round(float(sid[i]))) - 1
        sender_err = claim_err = float("nan")
        if 0 <= s < node.shape[0] and s != l:
            # claim_err: the claimed point vs the sender's true position (what
            # the receiver was told vs the truth); sender_err is the same
            # number for an honest beacon, kept separate for a learned one
            sp = node[s, 0:2].astype(np.float64) * ARENA_HALF
            claim_err = float(np.linalg.norm(mxy[i] - sp))
            sender_err = claim_err
        rec["events"].append((now, a, l, s, float(fused), float(cc[i]), float(dm[i]),
                              s0[0], s1[0], float(conf0[j]), float(conf1[j]), s0[1], s1[1],
                              s0[2], s1[2], s0[3], s1[3], s0[4], s1[4],
                              tdist, s0[5], s1[5], float(stopped), sender_err, claim_err))


def record_states(worker, arena_ids, locals_, particles, cfg):
    """The slow-cadence trajectory only (a call with no reception to log)."""
    n = len(arena_ids)
    if n == 0:
        return
    z = torch.zeros(n, dtype = torch.bool, device = particles.device)
    zz = torch.zeros(n, 2, device = particles.device)
    record(worker, arena_ids, locals_, particles, particles, z, zz, zz[:, 0], zz[:, 0], None, cfg)


def dump(workers, path):
    """One .npz: events and traj tables (column names in *_fields), plus a
    worker column. Returns (n_events, n_traj)."""
    ev, tr = [], []
    for wi, w in enumerate(workers):
        rec = getattr(w, "_credit_probe", None)
        if not rec:
            continue
        ev += [(wi,) + r for r in rec["events"]]
        tr += [(wi,) + r for r in rec["traj"]]
    ef = ("worker",) + EVENT_FIELDS
    tf = ("worker",) + TRAJ_FIELDS
    np.savez_compressed(path,
                        events = np.asarray(ev, dtype = np.float64).reshape(-1, len(ef)),
                        traj = np.asarray(tr, dtype = np.float32).reshape(-1, len(tf)),
                        event_fields = np.asarray(ef), traj_fields = np.asarray(tf))
    return len(ev), len(tr)
