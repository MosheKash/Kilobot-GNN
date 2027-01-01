"""Wrap eval_closed_loop, changing nothing: per robot tick, true and believed pose, readings, claim jumps, fixes, calibration.
usage (cwd python/): log_state.py LOG.npz OUT.json [eval flags]"""
import math, os, sys
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import actor_io, observation
from belief import ARENA_HALF, belief_conf
LOG, argv = sys.argv[1], sys.argv[2:]
COLS = ["tick", "arena", "robot", "tx", "ty", "th", "bx", "by", "bh", "conf", "stopped", "read", "jx", "jy", "jh",
        "n_cal", "db", "path", "fix_path_at", "gx", "gy"]
out, jump = [], {}
wrap = lambda v: (v + np.pi) % (2 * np.pi) - np.pi
def pose(p):
    h = torch.atan2(torch.sin(p[:, :, 2]).mean(1), torch.cos(p[:, :, 2]).mean(1))
    return torch.cat([p[:, :, :2].mean(1) * ARENA_HALF, h[:, None]], 1).cpu().numpy()
of, og = observation._apply_peer_ring_fuse, actor_io.gather_split_state
def fuse(worker, arena_ids, locals_, particles, *a, **k):
    r = of(worker, arena_ids, locals_, particles, *a, **k)
    if r is not particles:
        mv = torch.nonzero((r != particles).flatten(1).any(1)).flatten().tolist()
        if mv:
            d = pose(r[mv]) - pose(particles[mv]); d[:, 2] = wrap(d[:, 2])
            for q, i in enumerate(mv): jump[(int(arena_ids[i]), int(locals_[i]))] = d[q]
    return r
def gather(worker, arena_ids, locals_, seeds_b, walls_b, cfg, rng, *a, **k):
    ids = list(zip(arena_ids.tolist(), locals_.tolist())); jump.clear()
    res = og(worker, arena_ids, locals_, seeds_b, walls_b, cfg, rng, *a, **k)
    p = torch.stack([worker.belief[ar][l] for ar, l in ids]); b = pose(p); c = belief_conf(p).cpu().numpy()
    rd = ((seeds_b > 0).any(1).cpu() | (walls_b > 0).any(1).cpu()).numpy(); nodes = {}; M = np.full((len(ids), len(COLS)), np.nan, np.float32)
    for i, (ar, l) in enumerate(ids):
        if ar not in nodes:
            nd = worker.snapshot(ar)["node"]; nodes[ar] = nd.cpu().numpy() if hasattr(nd, "cpu") else np.asarray(nd)
        nd = nodes[ar][l]; tr = getattr(worker, "peak_fix", {}).get(ar, {}).get(l); g = getattr(worker, "simple_target", {}).get(ar, {}).get(l)
        M[i] = (worker.step_count[ar], ar, l, nd[0] * ARENA_HALF, nd[1] * ARENA_HALF, math.atan2(nd[3], nd[2]), *b[i], c[i],
                bool(getattr(worker, "arrived_switched_off", {}).get(ar, {}).get(l, False)), rd[i], *jump.get((ar, l), (0, 0, 0)),
                getattr(worker, "bias_kf_updates", {}).get(ar, {}).get(l, 0), worker.bias_kf[ar][l][0],
                tr.path if tr else 0, tr.last_fix_path if tr else 0, *((float(g[0]), float(g[1])) if g is not None else (np.nan, np.nan)))
    out.append(M); return res
observation._apply_peer_ring_fuse, actor_io.gather_split_state = fuse, gather
import eval_closed_loop
eval_closed_loop.main(argv)
np.savez_compressed(LOG, rows = np.concatenate(out), cols = np.array(COLS)); print("rows", sum(map(len, out)), flush = True)
