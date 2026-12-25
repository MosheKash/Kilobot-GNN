"""replay_hq.py RAW.npz OUT.npz -- rerun the shared actor filter offline with heading noise (a heading Q).
Same machinery as replay.py's `full` variant (belief_predict, belief_update, PeakHeadingTracker on the circular-mean heading,
correction shifts the whole cloud, as observation.gather_split_state), one variant per heading_noise_scale (per filter call,
also the resample heading jitter). Scale 0 = today's filter."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "python"))
import belief as B, peak_fix
from config import Config
from kinematics import split_tick_motion
H = (0.0, 0.0005, 0.001, 0.002, 0.004)
torch.set_num_threads(4)
z = np.load(sys.argv[1]); d = {k: z[k] for k in z.files}
cfg = Config(); B.MOTION_NOISE = 0.01; par = peak_fix.params_from_cfg(cfg)
gen = torch.Generator().manual_seed(12345)
ids = d["ids"]; key = ids[:, 1] * 1000 + ids[:, 2]; uk, rid = np.unique(key, return_inverse = True); R = len(uk); nv = len(H)
cloud = torch.zeros(nv, R, B.BELIEF_PARTICLES, 3); seen = np.zeros(R, bool)
tr = [[peak_fix.PeakHeadingTracker() for _ in range(R)] for _ in H]
N = len(ids); out = np.zeros((N, nv, 5), np.float32)
cut = np.flatnonzero(np.diff(ids[:, 0])) + 1; cuts = np.concatenate([[0], cut, [N]])
for a, b in zip(cuts[:-1], cuts[1:]):
    r = rid[a:b]; n = b - a; now = int(ids[a, 0]); rt = torch.as_tensor(r)
    new = ~seen[r]
    if new.any():
        c = B.belief_init(nv * int(new.sum()), gen, known_start_heading = True).view(nv, -1, B.BELIEF_PARTICLES, 3).clone()
        sp = d["spawn_h"][a:b][new]; ok = np.isfinite(sp)
        c[:, torch.as_tensor(ok), :, 2] = torch.as_tensor(sp[ok]).view(1, -1, 1)
        cloud[:, torch.as_tensor(r[new])] = c; seen[r] = True
    seeds, walls, wxy = d["seeds"][a:b], d["walls"][a:b], d["wxy"][a:b]
    x, y, dth, _ = split_tick_motion(torch.as_tensor(d["motor"][a:b]), torch.as_tensor(d["steps"][a:b]), cfg.prop_max_speed, cfg.prop_wheelbase, cfg.dt_fixed)
    none = np.isnan(wxy).any(); mv = torch.sqrt(x * x + y * y).tolist(); dl = dth.tolist()
    for v, h in enumerate(H):
        p = B.belief_predict(cloud[v, rt].clone(), x, y, dth, gen, heading_noise_scale = h)
        p = B.belief_update(p, torch.as_tensor(seeds), gen, wall_obs = torch.as_tensor(walls),
                            wall_seed_xy = None if none else torch.as_tensor(wxy), heading_noise_scale = h).clone()
        sm, cm = torch.sin(p[..., 2]).mean(1), torch.cos(p[..., 2]).mean(1)
        head = torch.atan2(sm, cm).numpy().copy(); hl = head.tolist()
        for i in range(n):
            w = walls[i]
            c = tr[v][r[i]].step(now, [(1.0 / float(q) - 1.0) if q > 0 else None for q in w], mv[i], dl[i], hl[i], par)
            if c: p[i, :, 2] += c; head[i] += c
        cloud[v, rt] = p
        out[a:b, v, :2] = (p[..., :2].mean(1) * B.ARENA_HALF).numpy(); out[a:b, v, 2] = head
        out[a:b, v, 3] = B.belief_conf(p).numpy(); out[a:b, v, 4] = torch.sqrt(sm * sm + cm * cm).numpy()
    if now % 1000 == 0: print(now, flush = True)
np.savez_compressed(sys.argv[2], bel = out, scales = np.array(H)); print("done", flush = True)
