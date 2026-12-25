"""Fig 3: wrong-stop rate vs fusions received before the stop (D3 + honest, r1-10), silent D3 reference; inset: honest-claim
error distribution over fused claims. Data: ev_07_harm_path/harm.json (dose buckets); the inset is recomputed from ev_06's
probe dumps (claim_err of every fusion into a moving receiver, as harm.py)."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, save, BLUE, ORANGE, AQUA, INK, INK2, MUTED, COL_W  # noqa
from paperlib import p


def wilson(k, n, z=1.96):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


H = json.load(open(p("ev_07_harm_path/harm.json")))
dose = H["talking"]["dose_wrong_rate"]
order = ["0", "1-30", "31-300", "301+"]
sil_rate, sil_n = H["silent"]["wrong_stop_rate_all"]

ce = []
for f in sorted(glob.glob(p("ev_06_credit_gate/evals/d3_honest_r*.probe.npz"))):
    z = np.load(f)
    ev = {k: z["events"][:, i] for i, k in enumerate(z["event_fields"])}
    m = (ev["fused"] > 0.5) & (ev["stopped"] < 0.5)
    ce.append(ev["claim_err"][m])
ce = np.concatenate(ce); ce = ce[np.isfinite(ce)]

fig, ax = plt.subplots(figsize=(COL_W, 2.1))
x = np.arange(len(order))
r = np.array([dose[b][0] for b in order]); n = np.array([dose[b][1] for b in order])
lo, hi = wilson(r * n, n)
slo, shi = wilson(sil_rate * sil_n, sil_n)
ax.axhspan(slo, shi, color="#e4e3df", lw=0)
ax.axhline(sil_rate, color=INK2, ls="--", lw=1.0)
ax.text(len(order) - 0.55, sil_rate - 0.012, "silent clone (r1, n=%d)" % sil_n, color=INK2, fontsize=6, ha="right", va="top")
ax.errorbar(x, r, yerr=[r - lo, hi - r], fmt="o-", color=ORANGE, mec="white", mew=0.6, ms=5, elinewidth=0.8, capsize=0)
for xi, ri, ni, h_ in zip(x, r, n, hi):
    ax.text(xi + 0.08, h_ + 0.005, "%.0f%%, n=%d" % (100 * ri, ni), fontsize=5.5, color=INK, va="bottom")
ax.set_xticks(x); ax.set_xticklabels(["0", "1–30", "31–300", "301+"])
ax.set_xlim(-0.3, len(order) - 0.2)
ax.set_ylim(0.45, 1.0)
ax.set_xlabel("fusions received before the stop")
ax.set_ylabel("wrong-stop rate (>5u)")

ins = ax.inset_axes([0.04, 0.70, 0.30, 0.27])
ins.hist(ce[ce < 25], bins=50, color=BLUE, lw=0)
med = float(np.median(ce))
ins.axvline(med, color=INK, lw=0.8)
ins.text(med + 0.8, ins.get_ylim()[1] * 0.75, "median %.1fu; %.0f%% > 25u not shown" % (med, 100 * (ce >= 25).mean()), fontsize=5, color=INK)
ins.set_yticks([]); ins.tick_params(labelsize=5); ins.grid(False)
ins.set_xlabel("claim error (u)", fontsize=5, labelpad=1)
ins.set_facecolor("white")
save(fig, "fig3_dose.pdf")
