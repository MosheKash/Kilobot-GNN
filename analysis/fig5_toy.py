"""Fig 5: the toy model (reads results/toy_model.json, written by toy_model.py)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, save, BLUE, ORANGE, AQUA, INK, INK2, MUTED, COL_W  # noqa
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from paperlib import RESULTS  # noqa
D = json.load(open(os.path.join(RESULTS, "toy_model.json")))
B = D["B_dose"]
k = np.array(B["k"])
nf = D["inputs"]["fix_every"]
sl = slice(nf - 1, None)   # from the first full own-fix period (trailing means are partial before it)
fig = plt.figure(figsize=(COL_W, 3.9))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.55, wspace=0.42)

ax = fig.add_subplot(gs[0, 0])
ax.plot(k, B["cum_credit"], color=BLUE)
ax.axhline(0, color=INK2, lw=0.6)
km = D["B_at_kmed"]["k"]
ax.axvline(km, color=MUTED, lw=0.6, ls="--")
ax.text(km * 1.05, ax.get_ylim()[1] * 0.55, "median\nfusions", color=INK2, fontsize=5.5, va="bottom")
ax.set_xlabel("fusions received $k$")
ax.set_ylabel("cumulative log-lik credit")
ax.set_title("(a) the credit says: gain", loc="left")

ax = fig.add_subplot(gs[0, 1])
ax.plot(k[sl], np.array(B["P_silent"])[sl], color=INK2, ls="--", label="silent")
ax.plot(k[sl], np.array(B["P_talk"])[sl], color=ORANGE, label="fusing")
ax.axvline(km, color=MUTED, lw=0.6, ls="--")
ax.text(k[-1], B["P_silent"][-1] + 0.01, "silent", color=INK2, ha="right", va="bottom", fontsize=6)
ax.text(k[-1], B["P_talk"][-1] + 0.008, "fusing", color=INK, ha="right", va="bottom", fontsize=6)
ax.set_xlabel("fusions received $k$")
ax.set_ylabel(r"$P(|e| < 5\,$u$)$")
ax.set_title("(b) the task says: loss", loc="left")

ax = fig.add_subplot(gs[1, :])
M = D["B_map"]
r = np.array(M["beta_over_sc"]); kk = np.array(M["k"])
C = np.array(M["cum_credit"]); T = np.array(M["task_delta"])
cls = np.where(C > 0, np.where(T < 0, 2, 1), np.where(T < 0, 0, 3))   # 0 both neg, 1 both pos, 2 credit+ task-, 3 credit- task+
cmap = ListedColormap(["#d9d8d3", "#ffffff", "#f6c4ad", "#bcd6f3"])
ax.pcolormesh(kk, r, cls, cmap=cmap, vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
hz = np.ma.masked_where(cls != 2, cls)
ax.pcolor(kk, r, hz, hatch="////", alpha=0.0, shading="nearest")
ax.contour(kk, r, T, levels=[0], colors=[INK], linewidths=0.8)
ax.contour(kk, r, C, levels=[0], colors=[BLUE], linewidths=0.8, linestyles="--")
mx = M["measured"]
ax.plot(mx["k"], mx["beta_over_sc"], marker="*", ms=9, color=INK, mec="white", mew=0.6, ls="none")
ax.annotate("measured\n(clone + honest)", (mx["k"], mx["beta_over_sc"]), xytext=(mx["k"] * 0.18, mx["beta_over_sc"] + 0.55),
            fontsize=6, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.set_xscale("log")
ax.set_xlabel("fusions received $k$")
ax.set_ylabel(r"claim error / stated sd, $\beta/\sigma_c$")
ax.set_title("(c) where a positive credit certifies harm", loc="left")
ax.grid(False)
ax.legend(handles=[Patch(facecolor="#f6c4ad", hatch="////", edgecolor=INK2, lw=0.4, label="credit $+$, task $-$"),
                   Patch(facecolor="#ffffff", edgecolor=INK2, lw=0.4, label="credit $+$, task $+$"),
                   Patch(facecolor="#bcd6f3", edgecolor=INK2, lw=0.4, label="credit $-$, task $+$"),
                   Patch(facecolor="#d9d8d3", edgecolor=INK2, lw=0.4, label="both $-$"),
                   plt.Line2D([], [], color=INK, lw=0.8, label="task $\\Delta=0$"),
                   plt.Line2D([], [], color=BLUE, lw=0.8, ls="--", label="credit $=0$")],
          loc="upper center", fontsize=5.5, ncol=3, handlelength=1.6, columnspacing=0.8, bbox_to_anchor=(0.5, -0.32))
save(fig, "fig5_toy.pdf")
