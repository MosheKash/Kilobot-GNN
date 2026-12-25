"""Fig 4: settled<5u (r1-10 mean, 95% t-CI of the mean) vs actor parameters, log x.
Structured (oracle closed forms + learned state head): T1-T4, D3, T6 (ev_09_teacher_ladder, ev_04_d3_seeds).
Plain (learned motor + stop): P5 (ev_09) and, if present, P7's plain students (pa_07_plain_students/evals/<name>_r{r}.json,
sizes in pa_07_plain_students/sizes.json). Silent oracle band: ev_01 r1-10."""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, save, BLUE, ORANGE, AQUA, INK, INK2, MUTED, COL_W  # noqa
from paperlib import p, series, RESULTS

R = range(1, 11)


def mci(d):
    v = np.array(list(d.values()))
    n = len(v)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return v.mean(), h, n


STRUCT = [("T1", 1525, "ev_09_teacher_ladder/evals/T1_r{r}.json"), ("T2", 4789, "ev_09_teacher_ladder/evals/T2_r{r}.json"),
          ("T3", 9189, "ev_09_teacher_ladder/evals/T3_r{r}.json"), ("T4", 15765, "ev_09_teacher_ladder/evals/T4_r{r}.json"),
          ("D3", 24101, "ev_04_d3_seeds/evals/d3silent_r{r}.json"), ("T6", 46053, "ev_09_teacher_ladder/evals/T6_r{r}.json")]
PLAIN = [("P5", 24101, "ev_09_teacher_ladder/evals/P5_r{r}.json")]
sz = p("pa_07_plain_students/sizes.json")
if os.path.exists(sz):
    for name, n in json.load(open(sz)).items():
        PLAIN.append((name, n, "pa_07_plain_students/evals/%s_r{r}.json" % name))

fig, ax = plt.subplots(figsize=(COL_W, 2.05))
om, oh, _ = mci(series("ev_01_oracle_seeds/evals/silent_r{r}.json", R))
ax.axhspan(om - oh, om + oh, color="#e4e3df", lw=0)
ax.axhline(om, color=INK2, ls="--", lw=0.9)
ax.text(1.4e5, om - oh - 0.006, "silent oracle (95% CI)", color=INK2, fontsize=6, va="top", ha="right")

rows = []
for grp, col, mk, lst in (("structured", BLUE, "o", STRUCT), ("plain", ORANGE, "s", PLAIN)):
    xs, ys, hs = [], [], []
    for name, n, pat in lst:
        d = series(pat, R)
        if len(d) < 2:
            continue
        m, h, k = mci(d)
        xs.append(n); ys.append(m); hs.append(h)
        rows.append((grp, name, n, m, h, k))
        label = {"D3": "clone"}.get(name)
        if label:
          ax.annotate(label, (n, m), xytext=(0, 6 if grp == "structured" else -9), textcoords="offset points",
                      ha="center", fontsize=5.5, color=INK)
    o = np.argsort(xs)
    ax.errorbar(np.array(xs)[o], np.array(ys)[o], yerr=np.array(hs)[o], fmt=mk + "-", color=col, mec="white", mew=0.6,
                ms=4.5, lw=1.0, elinewidth=0.8, capsize=0, label={"structured": "structured students", "plain": "plain student"}[grp])
ax.axvline(24.2e3, color=MUTED, lw=0.6, ls=":")
ax.text(24.2e3 * 1.06, 0.06, "24 KB int8", color=INK2, fontsize=5.5, rotation=90, va="bottom")
ax.set_xscale("log")
ax.set_xlim(1e3, 1.5e5)
ax.set_ylim(-0.01, 0.40)
ax.set_xlabel("actor parameters")
ax.set_ylabel("settled<5u (r1–10)")
ax.legend(loc="center right", fontsize=6, handlelength=2)
save(fig, "fig4_capacity.pdf")
json.dump([dict(zip(("group", "name", "params", "mean", "ci95_half", "n"), r)) for r in rows],
          open(os.path.join(RESULTS, "fig4_points.json"), "w"), indent=1)
