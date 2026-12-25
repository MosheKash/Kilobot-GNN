"""Fig 1 (teaser). Left: settled<5u, r1-30 means with 95% t-CI of the mean, all CPU cells (pa_08 comparators, pa_05, pa_02):
silent oracle, D3 silent, D3 + honest beacons, oracle + calibrated beacons (privileged), oracle + true positions (privileged).
Right: per-robot log-lik credit (as trained) vs paired task delta for the six V1 policies (ev_06, CUDA cells; Fig 2a's data)."""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, save, BLUE, ORANGE, AQUA, INK, INK2, MUTED, COL_W  # noqa
from paperlib import series
import fig2_credit

R = range(1, 31)
BARS = [("oracle", "pa_08_cpu_comparators/evals/o_silent_r{r}.json", INK2, ""),
        ("clone", "pa_08_cpu_comparators/evals/d3_silent_r{r}.json", INK2, ""),
        ("clone+\nhonest", "pa_08_cpu_comparators/evals/d3_honest_r{r}.json", ORANGE, ""),
        ("calib.\n(priv.)", "pa_05_headline_r30/evals/calib_r{r}.json", BLUE, "////"),
        ("truth\n(priv.)", "pa_02_truth_ceiling/evals/ceilpos_r{r}.json", BLUE, "xxxx")]

fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W * 2 if "--wide" in sys.argv else COL_W, 1.75),
                           gridspec_kw={"width_ratios": [1.15, 1]})
for i, (lab, pat, col, hatch) in enumerate(BARS):
    d = series(pat, R)
    if len(d) < 2:
        a.text(i, 0.02, "pending", rotation=90, ha="center", fontsize=5.5, color=MUTED)
        continue
    v = np.array(list(d.values())); m = v.mean(); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    a.bar(i, m, width=0.68, color=col, hatch=hatch, edgecolor="white", lw=0.0)
    a.errorbar(i, m, yerr=h, color=INK, elinewidth=0.8, capsize=0)
    a.text(i, m + h + 0.015, "%.2f" % m, ha="center", fontsize=5.5, color=INK)
a.set_xticks(range(len(BARS))); a.set_xticklabels([x[0].replace("\n", " ") for x in BARS], fontsize=5, rotation=35, ha="right", rotation_mode="anchor")
a.set_ylabel("settled<5u (r1–30)")
a.set_ylim(0, 1.0)
a.grid(axis="x", visible=False)
a.set_title("(a) headroom", loc="left", fontsize=6.5)
fig2_credit.panel(b, "loglik_all", "(b) credit vs task", show_labels=True, ylab=False)
b.set_title("(b) credit vs task", loc="left", fontsize=6.5)
b.set_xlabel("log-lik credit / robot (symlog)")
b.set_ylabel(r"task $\Delta$", labelpad=1)
fig.tight_layout(w_pad=0.8)
save(fig, "fig1_teaser.pdf")
