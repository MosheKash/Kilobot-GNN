"""replay.py RAW.npz OUT.npz -- rerun the shared actor filter offline on the recorded inputs, with evidence held back.
Same code as observation.gather_split_state (belief_predict, belief_update, PeakHeadingTracker), silent.
Evidence is cut into BLOCKS: a block ends when another wall side is heard, or nothing is heard for 60 ticks.
Variants: full, full2 (same evidence, other randomness) | even, odd (alternate blocks: disjoint evidence) |
nofix (no seed-peak heading fix) | reset (position forgotten at every block start: only the latest block counts)."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "python"))
import belief as B, peak_fix
from config import Config
from kinematics import split_tick_motion
V = ("full", "full2", "even", "odd", "nofix", "reset")
torch.set_num_threads(4)
z = np.load(sys.argv[1]); d = {k: z[k] for k in z.files}
cfg = Config(); B.MOTION_NOISE = 0.01; par = peak_fix.params_from_cfg(cfg)
gen = torch.Generator().manual_seed(12345)
ids = d["ids"]; key = ids[:, 1] * 1000 + ids[:, 2]; uk, rid = np.unique(key, return_inverse = True); R = len(uk); nv = len(V)
cloud = torch.zeros(nv, R, B.BELIEF_PARTICLES, 3); seen = np.zeros(R, bool)
tr = [[peak_fix.PeakHeadingTracker() for _ in range(R)] for _ in V]
blk = np.full(R, -1); side = np.full(R, -1); last = np.full(R, -10**9)
N = len(ids); out = np.zeros((N, nv, 4), np.float32); blkrow = np.zeros(N, np.int32)
cut = np.flatnonzero(np.diff(ids[:, 0])) + 1; cuts = np.concatenate([[0], cut, [N]])
for a, b in zip(cuts[:-1], cuts[1:]):
    r = rid[a:b]; n = b - a; now = int(ids[a, 0])
    assert len(np.unique(r)) == n
    new = ~seen[r]
    if new.any():
        c = B.belief_init(nv * int(new.sum()), gen, known_start_heading = True).view(nv, -1, B.BELIEF_PARTICLES, 3).clone()
        sp = d["spawn_h"][a:b][new]; ok = np.isfinite(sp)
        c[:, torch.as_tensor(ok), :, 2] = torch.as_tensor(sp[ok]).view(1, -1, 1)
        cloud[:, torch.as_tensor(r[new])] = c; seen[r] = True
    seeds, walls, wxy = d["seeds"][a:b], d["walls"][a:b], d["wxy"][a:b]
    start = np.zeros(n, bool)
    for i in np.flatnonzero((seeds > 0).any(1) | (walls > 0).any(1)):
        q = r[i]; s = int(walls[i].argmax()) if walls[i].max() > 0 else side[q]
        if now - last[q] > 60 or s != side[q]: blk[q] += 1; start[i] = True
        side[q] = s; last[q] = now
    blkrow[a:b] = blk[r]
    x, y, dth, _ = split_tick_motion(torch.as_tensor(d["motor"][a:b]), torch.as_tensor(d["steps"][a:b]), cfg.prop_max_speed, cfg.prop_wheelbase, cfg.dt_fixed)
    rt = torch.as_tensor(r); p = cloud[:, rt].clone()
    if start.any():
        st = torch.as_tensor(start); f = B.belief_init(int(start.sum()), gen)
        p[5, st, :, :2] = f[:, :, :2]
    rep = lambda t: t.repeat((nv,) + (1,) * (t.dim() - 1))
    p = B.belief_predict(p.view(nv * n, -1, 3), rep(x), rep(y), rep(dth), gen, heading_noise_scale = B.HEADING_NOISE_SCALE)
    W = np.repeat(walls[None], nv, 0); S = np.repeat(seeds[None], nv, 0); X = np.repeat(wxy[None], nv, 0); ev = blk[r] % 2 == 0
    for v, drop in ((2, ~ev), (3, ev)): W[v, drop] = 0; S[v, drop] = 0; X[v, drop] = 0
    none = np.isnan(wxy).any()
    p = B.belief_update(p, torch.as_tensor(S).view(nv * n, -1), gen, wall_obs = torch.as_tensor(W).view(nv * n, -1),
                        wall_seed_xy = None if none else torch.as_tensor(X).view(nv * n, -1), heading_noise_scale = B.HEADING_NOISE_SCALE)
    p = p.view(nv, n, -1, 3).clone()
    head = torch.atan2(torch.sin(p[..., 2]).mean(2), torch.cos(p[..., 2]).mean(2)).numpy()
    mv = torch.sqrt(x * x + y * y).tolist(); dl = dth.tolist(); hl = head.tolist()
    for v in range(nv):
        if V[v] == "nofix": continue
        for i in range(n):
            w = W[v, i]
            c = tr[v][r[i]].step(now, [(1.0 / float(q) - 1.0) if q > 0 else None for q in w], mv[i], dl[i], hl[v][i], par)
            if c: p[v, i, :, 2] += c; head[v, i] += c
    cloud[:, rt] = p
    out[a:b, :, :2] = (p[..., :2].mean(2) * B.ARENA_HALF).permute(1, 0, 2).numpy(); out[a:b, :, 2] = head.T
    out[a:b, :, 3] = B.belief_conf(p.view(nv * n, -1, 3)).view(nv, n).T.numpy()
    if now % 1000 == 0: print(now, flush = True)
np.savez_compressed(sys.argv[2], bel = out, blk = blkrow, variants = np.array(V)); print("done", flush = True)
