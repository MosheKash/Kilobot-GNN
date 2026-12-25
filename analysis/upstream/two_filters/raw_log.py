"""raw_log.py -- eval_closed_loop.py unchanged, plus a per-tick log of everything the shared actor filter is fed
(commanded motion, narrowed seed/wall event, wall-seed xy), what it believed, and the truth, so filters can be replayed
offline. Wraps actor_io.gather_split_state. Draws no randomness and writes no robot state.
usage: raw_log.py RAW.npz <eval_closed_loop args>   (run.sh has the full command)"""
import math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "python"))
sys.path.insert(0, os.path.join(sys.path[0], "tools"))
import actor_io
from belief import ARENA_HALF, belief_conf

raw = sys.argv[1]; argv = sys.argv[2:]
out = {k: [] for k in ("ids", "motor", "steps", "seeds", "walls", "wxy", "bel", "true", "tgt", "stopped", "spawn_h")}
orig = actor_io.gather_split_state

def logged(worker, arena_ids, locals_, seeds_b, walls_b, cfg, rng, *a, **kw):
    ids = list(zip(arena_ids.tolist(), locals_.tolist())); n = len(ids)
    motor = np.zeros((n, 2), np.float32); steps = np.zeros(n, np.float32); sp = np.full(n, np.nan, np.float32)
    for i, (ar, l) in enumerate(ids):
        lm = worker.last_motor[ar].get(l)
        if lm is not None: motor[i] = lm.detach().cpu().numpy()
        steps[i] = float(worker.step_count[ar] - worker.last_dec_step[ar].get(l, worker.step_count[ar]))
        if worker.belief[ar].get(l) is None and hasattr(worker, "spawn_heading"):
            h = worker.spawn_heading(ar, l)
            if h is not None: sp[i] = h
    res = orig(worker, arena_ids, locals_, seeds_b, walls_b, cfg, rng, *a, **kw)
    p = torch.stack([worker.belief[ar][l] for ar, l in ids]).cpu()
    h = torch.atan2(torch.sin(p[:, :, 2]).mean(1), torch.cos(p[:, :, 2]).mean(1))
    bel = torch.cat([p[:, :, :2].mean(1) * ARENA_HALF, h[:, None], belief_conf(p)[:, None]], 1).numpy()
    tr = np.full((n, 3), np.nan, np.float32); tg = np.full((n, 2), np.nan, np.float32); st = np.zeros(n, bool); node = {}
    for i, (ar, l) in enumerate(ids):
        if ar not in node:
            s = worker.snapshot(ar); nd = None if s is None else s.get("node")
            node[ar] = None if nd is None else (nd.cpu().numpy() if hasattr(nd, "cpu") else np.asarray(nd))
        nd = node[ar]
        if nd is not None and l < nd.shape[0]:
            tr[i] = (nd[l, 0] * ARENA_HALF, nd[l, 1] * ARENA_HALF, math.atan2(nd[l, 3], nd[l, 2]))
        t = getattr(worker, "simple_target", {}).get(ar, {}).get(l)
        if t is not None: tg[i] = (float(t[0]), float(t[1]))
        st[i] = bool(getattr(worker, "arrived_switched_off", {}).get(ar, {}).get(l, False))
    wxy = kw.get("wall_seed_xy")
    out["ids"].append(np.array([[worker.step_count[ar], ar, l] for ar, l in ids], np.int32))
    out["motor"].append(motor); out["steps"].append(steps); out["spawn_h"].append(sp)
    out["seeds"].append(seeds_b.detach().cpu().numpy().astype(np.float32))
    out["walls"].append(walls_b.detach().cpu().numpy().astype(np.float32))
    out["wxy"].append(np.full((n, 2), np.nan, np.float32) if wxy is None else wxy.detach().cpu().numpy().reshape(n, -1).astype(np.float32))
    out["bel"].append(bel.astype(np.float32)); out["true"].append(tr); out["tgt"].append(tg); out["stopped"].append(st)
    return res

actor_io.gather_split_state = logged
import eval_closed_loop
try:
    eval_closed_loop.main(argv)
finally:
    np.savez_compressed(raw, **{k: np.concatenate(v) for k, v in out.items() if v})
    print("raw log rows", sum(len(x) for x in out["ids"]), flush = True)
