"""analyze_hq.py EVALDIR -- writes EVALDIR/../trust_hq.json. per robot at its LAST stop (as analyze.py), per heading-noise scale of replay_hq.py:
AUC of (1 - conf) for wrong stops (wrong = true distance to target > 5u), share of right stops with conf < 0.85,
median position error of the replayed guess, median heading error, plus the same while moving (conf of live rows)."""
import numpy as np, sys
from scipy.stats import rankdata
E = sys.argv[1]; rng = np.random.default_rng(0)
def auc(x, y):
    n1 = y.sum(); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(x)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def ci(x, y):
    b = [auc(x[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
    return "%.2f [%.2f, %.2f]" % ((auc(x, y),) + tuple(np.nanpercentile(b, [2.5, 97.5])))
hyp = lambda a, b: np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1])
ang = lambda a, b: np.degrees(np.abs(np.angle(np.exp(1j * (a - b)))))
S = []; M = []
for r in (1, 2, 3):
    a = np.load(f"{E}/d3_silent_r{r}.raw.npz"); a = {k: a[k] for k in a.files}
    z = np.load(f"{E}/d3_silent_r{r}.hq.npz"); Bq = z["bel"]; H = z["scales"]
    key = a["ids"][:, 1] * 1000 + a["ids"][:, 2]
    for k in np.unique(key):
        ix = np.flatnonzero(key == k); st = a["stopped"][ix]
        for j in ix[~st][::50]: M.append([hyp(Bq[j, v], a["true"][j]) for v in range(len(H))] + list(Bq[j, :, 3]))
        if not st[-1]: continue
        j0 = np.flatnonzero(~st); j = ix[j0[-1] + 1] if len(j0) else ix[0]
        S.append([hyp(a["true"][j], a["tgt"][j]), a["bel"][j, 3], hyp(a["bel"][j], a["true"][j])]
                 + [hyp(Bq[j, v], a["true"][j]) for v in range(len(H))] + list(Bq[j, :, 3])
                 + [ang(Bq[j, v, 2], a["true"][j, 2]) for v in range(len(H))] + list(Bq[j, :, 4]))
S = np.array(S); M = np.array(M); nv = len(H); wrong = S[:, 0] > 5
print("stopped robots %d, wrong %.3f; recorded conf AUC %s, recorded belief err median %.1f" % (len(S), wrong.mean(), ci(-S[:, 1], wrong), np.median(S[:, 2])))
print("%-8s %-20s %-10s %-10s %-10s %-10s %-9s %-9s %-14s" % ("h", "AUC(1-conf) stop", "right<.85", "wrong<.85", "err med", "err wrong", "hd err", "R med", "moving err>5|conf>=.85"))
for v in range(nv):
    e, c, he, R = S[:, 3 + v], S[:, 3 + nv + v], S[:, 3 + 2 * nv + v], S[:, 3 + 3 * nv + v]
    me, mc = M[:, v], M[:, nv + v]; mm = mc >= .85
    print("%-8g %-20s %-10.3f %-10.3f %-10.1f %-10.1f %-9.1f %-9.4f %.3f (n=%d)" % (H[v], ci(-c, wrong), (c[~wrong] < .85).mean(), (c[wrong] < .85).mean(),
          np.median(e), np.median(e[wrong]), np.median(he), np.median(R), (me[mm] > 5).mean(), mm.sum()))
    for lo, hi in ((0, .5), (.5, .85), (.85, .95), (.95, .99), (.99, 1.1)):
        m = (c >= lo) & (c < hi)
        if m.any(): print("           stop conf %.2f-%.2f n=%d wrong %.2f" % (lo, hi, m.sum(), wrong[m].mean()))
# summary for analysis/audit_numbers.py
import json
res = {}
for v in range(nv):
    c = S[:, 3 + nv + v]; e = S[:, 3 + v]
    res["%g" % H[v]] = {"auc_low_conf": float(auc(-c, wrong)), "right_below_085": float((c[~wrong] < .85).mean()),
                        "wrong_below_085": float((c[wrong] < .85).mean()), "median_err": float(np.median(e))}
json.dump({"n_stops": int(len(S)), "scales": res}, open(f"{E}/../trust_hq.json", "w"), indent = 1)
