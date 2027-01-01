"""Calibrate-first rule and corner escape on top of log_state.py: a robot following a wall may not leave it before K wheel-bias updates.
usage (cwd python/; run.sh does it): hold.py K LIMIT LOG.npz OUT.json [eval flags]     K = 0: rule off
A hold starts when D3's state head switches to navigating while the robot travels clockwise along a wall it has just read, with < K updates.
While held it is steered along the wall by D3's own peak-servo formula, turning onto the next wall when that wall reads <= CORNER
or the corner beacon ahead reads <= CORNER_SEED (beacon readings also count as hearing the wall).
It ends at K updates, after LIMIT held ticks in total, when no wall was heard for STALE ticks (200 after a corner turn), or if the robot stops.
Corner escape (env ESCAPE=1): a robot whose own filter puts it more than 3u outside the arena with confidence >= 0.97 (after at least one wall reading) is lost and probably pinned. Its cloud is moved back
to the wall and widened, it pivots off the wall, drives inward for OUT_T ticks and follows the wall clockwise until its next bias update (max ESC_MAX = 400 ticks).
Uses only the robot's own readings, filter heading and bias state."""
import math, os, runpy, sys
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import actor_io, kilobot_gnn as KG
from peak_fix import WALL_CW_HEADING as CW
K, LIMIT, STALE, CORNER, CORNER_SEED, NEAR = int(sys.argv[1]), int(sys.argv[2]), 60, 7.7, 9.3, 9.0
from belief import SEED_LAYOUTS, belief_conf
AHEAD = [min(range(4), key = lambda q: math.dist([float(v) for v in SEED_LAYOUTS['corners'][q]], e)) for e in ((1, 1), (1, -1), (-1, -1), (-1, 1))]   # corner at the clockwise end of N, E, S, W
ESC, OUT_T, ESC_MAX, ESC_N = os.environ.get("ESCAPE") == "1", 60, 400, 4
RNG = torch.Generator().manual_seed(int(sys.argv[sys.argv.index("--filter-seed") + 1]) + 9000)   # own stream: the filter's draws are untouched
cur, S, ev = {}, {}, []
wrap = lambda v: (v + math.pi) % (2 * math.pi) - math.pi
og, om = actor_io.gather_split_state, KG.oracle_form_motor
def gather(worker, arena_ids, locals_, seeds_b, walls_b, *a, **k):
    res = og(worker, arena_ids, locals_, seeds_b, walls_b, *a, **k)
    ids = list(zip(arena_ids.tolist(), locals_.tolist())); w = walls_b[:, :4].tolist(); sb = seeds_b[:, :4].tolist()
    for i, (ar, l) in enumerate(ids):
        t = worker.step_count[ar]; s = S.setdefault((ar, l), dict(heard = -10**9, side = 0, d = 99.0, held = 0, n = 0, t = t, on = False, wall = 0, miss = 0))
        j = max(range(4), key = lambda q: w[i][q])
        if w[i][j] > 0: s.update(heard = t, side = j, d = 1.0 / w[i][j] - 1.0)
        q = max(range(4), key = lambda c: sb[i][c]); s["cor"] = (q, 1.0 / sb[i][q] - 1.0) if sb[i][q] > 0 else None
        s["dt"] = min(max(t - s["t"], 0), 20); s["t"] = t; s["n"] = getattr(worker, "bias_kf_updates", {}).get(ar, {}).get(l, 0)
        s["off"] = bool(getattr(worker, "arrived_switched_off", {}).get(ar, {}).get(l, False)); s["tr"] = getattr(worker, "peak_fix", {}).get(ar, {}).get(l)
        if ESC and not s["off"]:
            P = worker.belief[ar][l]; m = (P[:, :2].mean(0) * 100).tolist()
            if max(abs(m[0]), abs(m[1])) > 103 and s["heard"] > 0 and float(belief_conf(P[None])[0]) >= 0.97:
                over = [max(abs(v) - 97.9, 0.0) for v in m]; side = (0 if m[1] > 0 else 2) if over[1] >= over[0] else (1 if m[0] > 0 else 3)
                q = [max(-97.9, min(97.9, v)) for v in m]; sd = 0.2 * max(over) + 5.0; P = P.clone(); n = P.shape[0]
                P[:, :2] = P[:, :2] - P[:, :2].mean(0) + torch.tensor(q) / 100 + torch.randn(n, 2, generator = RNG) * min(sd, 15.0) / 100
                P[:, :2] = P[:, :2].clamp(-0.985, 0.985); P[:, 2] = P[:, 2] + torch.randn(n, generator = RNG) * 0.1; worker.belief[ar][l] = P
                e = s.get("esc")
                if (e is None or e["phase"] == 2) and s.get("n_esc", 0) < ESC_N:
                    nx, pv = (side + 1) % 4, (side - 1) % 4; at = lambda k: (q[1], q[0], -q[1], -q[0])[k] > 85
                    corner = at(nx); s["wall"] = nx if corner else side; s["esc"] = dict(phase = 0, t0 = t, n0 = s["n"], turn = 1 if corner else -1, tp = t); s["n_esc"] = s.get("n_esc", 0) + 1; s["on"] = False
                    ev.append((t, ar, l, 2, 10 + side + 4 * corner, max(over), s["n"]))
    cur["ids"] = ids; return res
def escape(s, h):
    """(left, right) wheel command, or None once the escape is over"""
    e = s["esc"]; t = s["t"]
    if s["off"] or s["n"] > e["n0"] or t - e["t0"] > ESC_MAX: s["esc"] = None; return None
    goal = wrap(CW[s["wall"]] - 0.4 - h)
    if e["phase"] == 0:
        if abs(goal) < 0.3: e.update(phase = 1, tp = t)
        else:
            left = goal > 0 if abs(goal) < 2.0 else e["turn"] > 0
            return (0.0, 0.9) if left else (0.9, 0.0)
    if e["phase"] == 1 and t - e["tp"] > OUT_T: e["phase"] = 2
    c, d = (math.sin(goal), math.cos(goal)) if e["phase"] == 1 else steer(s, h)
    a, b = KG._oracle_steer(torch.tensor(c), torch.tensor(d)); return float(a), float(b)
def steer(s, h):
    if s["side"] == (s["wall"] + 1) % 4 and s["d"] <= CORNER and s["heard"] == s["t"]: s["wall"] = s["side"]; s["turned"] = s["t"]
    if s["cor"] is not None and s["cor"][0] == AHEAD[s["wall"]] and s["cor"][1] <= CORNER_SEED: s["wall"] = (s["wall"] + 1) % 4; s["turned"] = s["t"]
    pk = s["tr"].peak_readout() if s["tr"] is not None and s["tr"].peak_obs is not None and s["tr"].peak_obs[0] == s["wall"] else None
    if pk is not None:
        a = max(-KG.SERVO_ALPHA_CMD_MAX, min(KG.SERVO_ALPHA_CMD_MAX, math.atan2(KG.SERVO_OFFSET_SET - pk[0], KG.SERVO_CONV_LEN)))
        rel = max(-KG.SERVO_ROT_MAX, min(KG.SERVO_ROT_MAX, pk[1] - a))
    else:   # no peak on this wall yet: D3 aims slightly inward; aim in harder until the wall reads close
        far = s["side"] != s["wall"] or s["d"] > CORNER
        aim = KG.SERVO_ALPHA_CMD_MAX if far else KG.SERVO_INWARD
        if s.get("esc"):   # the filter heading may be off by 10-30 deg here: learn the inward aim from the readings
            e = s["esc"]; quiet = s["t"] - (s["heard"] if s["side"] == s["wall"] else e["tp"]) > 20
            e["aim"] = min(max(e.get("aim", KG.SERVO_ALPHA_CMD_MAX) + s["dt"] * (0.01 if quiet else -0.01 if s["d"] < 4.0 else 0.0), -0.6), 1.2); aim = e["aim"]
        rel = wrap(CW[s["wall"]] + aim - h)
    return math.sin(rel), math.cos(rel)
def motor(actor, g, prop_b):
    if K <= 0 and not ESC: return om(actor, g, prop_b)
    got = {}; hk = actor.head_state.register_forward_hook(lambda _m, _i, o: got.update(p = torch.softmax(o, -1)))
    try: out = om(actor, g, prop_b)
    finally: hk.remove()
    assert len(out) == len(cur["ids"]); leave = (got["p"][:, 3] + got["p"][:, 4]).tolist(); hs = torch.atan2(prop_b[:, KG.PROP_SIN_H], prop_b[:, KG.PROP_COS_H]).tolist(); rows, cs = [], []; er, ec = [], []
    for i, key in enumerate(cur["ids"]):
        s = S[key]
        if s.get("esc"):
            c = escape(s, hs[i])
            if c is not None: er.append(i); ec.append(c); continue
            ev.append((s["t"], *key, 3, s["n_esc"], s["held"], s["n"]))
        s["near"] = s["t"] if s["cor"] is not None else max(s.get("near", -10**9), s["heard"]); fresh = s["t"] - (s["near"] if s["on"] else s["heard"]) <= (200 if s["on"] and s["t"] - s.get("turned", -10**9) <= 260 else STALE)
        if s["on"]:
            s["held"] += s["dt"]; why = 1 if s["n"] >= K else 2 if s["held"] >= LIMIT else 3 if not fresh else 4 if s["off"] else 0
            if why: s["on"] = False; ev.append((s["t"], *key, 0, why, s["held"], s["n"]))
        elif leave[i] > 0.5 and s["n"] < K and s["held"] < LIMIT and not s["off"]:
            if fresh and s["d"] < NEAR and -2.0 < wrap(hs[i] - CW[s["side"]]) < 0.6: s["on"] = True; s["wall"] = s["side"]; ev.append((s["t"], *key, 1, 0, s["held"], s["n"]))
            elif s["heard"] > 0: s["miss"] += 1
        if s["on"]: rows.append(i); cs.append(steer(s, hs[i]))
    if rows:
        c = torch.tensor(cs, dtype = out.dtype, device = out.device); m = torch.stack(KG._oracle_steer(c[:, 0], c[:, 1]), -1).clamp(KG.ORACLE_MOTOR_EPS, 1 - KG.ORACLE_MOTOR_EPS)
        out = out.clone(); out[rows] = torch.atanh((2 * m - 1).clamp(-1 + 1e-6, 1 - 1e-6))
    if er:
        m = torch.tensor(ec, dtype = out.dtype, device = out.device).clamp(KG.ORACLE_MOTOR_EPS, 1 - KG.ORACLE_MOTOR_EPS); out = out.clone(); out[er] = torch.atanh((2 * m - 1).clamp(-1 + 1e-6, 1 - 1e-6))
    return out
actor_io.gather_split_state, KG.oracle_form_motor = gather, motor
out_ = sys.argv[3]; sys.argv = ["log_state.py"] + sys.argv[3:]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "log_state.py"), run_name = "__main__")
np.savez_compressed(out_.replace(".npz", ".hold.npz"), ev = np.array(ev, float).reshape(-1, 7), cols = np.array(["tick", "arena", "robot", "on", "why", "held", "n"]),
                    held = np.array([(*k, s["held"], s["n"], s["miss"]) for k, s in S.items()], float))
