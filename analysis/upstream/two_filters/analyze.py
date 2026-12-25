"""analyze.py EVALDIR -- writes EVALDIR/../trust.json. One row per robot, at its LAST stop (first tick of the final stopped stretch). wrong = true distance to target > 5u.
Scores: AUC that a signal is higher for wrong stops (0.5 = chance), 95% CI by robot bootstrap."""
import numpy as np, sys
from scipy.stats import rankdata
E = sys.argv[1]; rng = np.random.default_rng(0); S = []; M = []
def auc(x, y):
    n1 = y.sum(); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(x)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def ci(x, y, g = None):
    if g is None: b = [auc(x[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
    else:
        ix = [np.flatnonzero(g == q) for q in np.unique(g)]
        b = [auc(x[i], y[i]) for i in (np.concatenate([ix[j] for j in rng.integers(0, len(ix), len(ix))]) for _ in range(200))]
    return "%.2f [%.2f, %.2f]" % ((auc(x, y),) + tuple(np.nanpercentile(b, [2.5, 97.5])))
hd = lambda a, b: float(np.degrees(np.abs(np.angle(np.exp(1j * (a - b))))))
hyp = lambda a, b: np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1])
for r in (1, 2, 3):
    a = np.load(f"{E}/d3_silent_r{r}.raw.npz"); b = np.load(f"{E}/d3_silent_r{r}.replay.npz")
    a = {k: a[k] for k in a.files}; B = b["bel"]; blk = b["blk"]; Vn = list(b["variants"])
    key = a["ids"][:, 1] * 1000 + a["ids"][:, 2]; ev = (a["walls"] > 0).any(1) | (a["seeds"] > 0).any(1)
    err = hyp(a["bel"], a["true"]); dis = {v: hyp(a["bel"], B[:, i]) for i, v in enumerate(Vn)}; dis["even-odd"] = hyp(B[:, 2], B[:, 3])
    ve = {v: hyp(B[:, i], a["true"]) for i, v in enumerate(Vn)}
    nr = 0
    for k in np.unique(key):
        ix = np.flatnonzero(key == k); st = a["stopped"][ix]; nr += 1
        mv = ix[~st & (a["bel"][ix, 3] >= .85)][::50]
        for j in mv: M.append([r * 1e4 + k, err[j], a["bel"][j, 3]] + [dis[v][j] for v in dis])
        if not st[-1]: continue
        j0 = np.flatnonzero(~st); j = ix[j0[-1] + 1] if len(j0) else ix[0]
        pe = ix[(ix <= j) & ev[ix]]; le = pe[-1] if len(pe) else j
        S.append([r, k, hyp(a["true"][j], a["tgt"][j]), err[j], a["bel"][j, 3], blk[j] + 1, err[le], a["ids"][j, 0] - a["ids"][le, 0],
                  hyp(a["true"][ix[-1]], a["tgt"][ix[-1]])] + [dis[v][j] for v in dis] + [B[j, i, 3] for i in range(len(Vn))] + [ve[v][j] for v in Vn]
                 + [hd(a["bel"][le, 2], a["true"][le, 2]), hd(a["bel"][j, 2], a["true"][j, 2]),
                    float(np.hypot(*np.diff(a["true"][ix[(ix >= le) & (ix <= j)], :2], axis = 0).T).sum())])
    print("r%d robots %d; replay median err, conf rows: recorded %.1f" % (r, nr, np.median(err[a["bel"][:, 3] > .85])), {v: round(float(np.median(ve[v][B[:, i, 3] > .85])), 1) for i, v in enumerate(Vn)})
names = list(dis); S = np.array(S); M = np.array(M); nd = len(names); wrong = S[:, 2] > 5
print("\nstopped robots", len(S), "wrong %.3f" % wrong.mean(), "| by final tick %.3f" % (S[:, 8] > 5).mean(), "| belief err >5u %.3f" % (S[:, 3] > 5).mean())
print("belief error median: at last reading %.1f, at stop %.1f | wrong stops: %.1f -> %.1f ; already >5u off at last reading %.3f ; ticks since reading %.0f" % (
    np.median(S[:, 6]), np.median(S[:, 3]), np.median(S[wrong, 6]), np.median(S[wrong, 3]), (S[wrong, 6] > 5).mean(), np.median(S[:, 7])))
print("right stops: last reading %.1f -> stop %.1f" % (np.median(S[~wrong, 6]), np.median(S[~wrong, 3])))
print("evidence blocks median %.0f" % np.median(S[:, 5]))
print("\nAT STOP  high confidence:", ci(S[:, 4], wrong), " time since reading:", ci(S[:, 7], wrong))
for i, v in enumerate(names):
    x = S[:, 9 + i]; print("  disagreement with %-9s %s" % (v, ci(x, wrong)), end = "")
    o = np.argsort(x); line = []
    for f in (.25, .5, .75): q = o[:int(f * len(o))]; line.append("keep %d%%: wrong %.2f" % (f * 100, wrong[q].mean()))
    if v in Vn:
        c = S[:, 9 + nd + Vn.index(v)]; m = c >= .85; print(" | both conf n=%d %s" % (m.sum(), ci(x[m], wrong[m])), end = "")
    print(" |", "; ".join(line))
for lo, hi in ((0, .85), (.85, .9), (.9, .95), (.95, .99), (.99, 1.1)):
    m = (S[:, 4] >= lo) & (S[:, 4] < hi)
    if m.any(): print("  stop conf %.2f-%.2f n=%d wrong %.2f" % (lo, hi, m.sum(), wrong[m].mean()))
y = M[:, 1] > 5
print("\nMOVING, conf>=.85: rows", len(M), "robots", len(np.unique(M[:, 0])), "belief >5u %.3f" % y.mean(), " high confidence:", ci(M[:, 2], y, M[:, 0]))
for i, v in enumerate(names): print("  disagreement with %-9s %s" % (v, ci(M[:, 3 + i], y, M[:, 0])))
for lo, hi in ((.85, .95), (.95, .99), (.99, 1.1)):
    m = (M[:, 2] >= lo) & (M[:, 2] < hi); print("  conf %.2f-%.2f n=%d robots %d wrong %.2f" % (lo, hi, m.sum(), len(np.unique(M[m, 0])), y[m].mean()))
from scipy.stats import spearmanr
hl, hs, bp = S[:, -3], S[:, -2], S[:, -1]
for nm, m in (("wrong", wrong), ("right", ~wrong)):
    print("%s stops n=%d: heading err at last reading %.1f deg -> at stop %.1f deg | blind path %.0fu | pos err %.1f -> %.1f" % (
        nm, m.sum(), np.median(hl[m]), np.median(hs[m]), np.median(bp[m]), np.median(S[m, 6]), np.median(S[m, 3])))
print("blind path x sin(heading err at last reading), median: wrong %.1fu, right %.1fu" % (
    np.median(bp[wrong] * np.sin(np.radians(hl[wrong]))), np.median(bp[~wrong] * np.sin(np.radians(hl[~wrong])))))
print("spearman(blind path, stop error) %.2f; (heading err at last reading, stop error) %.2f" % (spearmanr(bp, S[:, 3])[0], spearmanr(hl, S[:, 3])[0]))
# summary for analysis/audit_numbers.py
import json
dv = {v: auc(S[:, 9 + i], wrong) for i, v in enumerate(names)}
mvh = lambda m: [float(np.median(np.degrees(np.abs(np.angle(np.exp(1j * x)))))) for x in m]
json.dump({"n_stops": int(len(S)), "wrong_frac": float(wrong.mean()), "auc_conf_at_stop": float(auc(S[:, 4], wrong)),
           "auc_time_since_reading": float(auc(S[:, 7], wrong)), "auc_second_filter_min": float(min(dv.values())),
           "auc_second_filter_max": float(max(dv.values())), "auc_second_filter": {k: float(x) for k, x in dv.items()},
           "median_evidence_blocks": float(np.median(S[:, 5])), "conf99_wrong": int(wrong[S[:, 4] >= .99].sum()), "conf99_n": int((S[:, 4] >= .99).sum()),
           "wrong_err_last_reading": float(np.median(S[wrong, 6])), "wrong_err_stop": float(np.median(S[wrong, 3])),
           "right_err_last_reading": float(np.median(S[~wrong, 6])), "right_err_stop": float(np.median(S[~wrong, 3])),
           "wrong_already_off_frac": float((S[wrong, 6] > 5).mean()),
           "wrong_head_last_reading": float(np.median(hl[wrong])), "wrong_head_stop": float(np.median(hs[wrong])),
           "right_head_last_reading": float(np.median(hl[~wrong])), "right_head_stop": float(np.median(hs[~wrong])),
           "wrong_blind_path": float(np.median(bp[wrong])), "right_blind_path": float(np.median(bp[~wrong]))}, open(f"{E}/../trust.json", "w"), indent = 1)
