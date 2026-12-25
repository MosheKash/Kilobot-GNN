"""Fig 2: per-robot credit vs paired task delta, one panel per credit (log-lik as trained + the top 3 by Spearman rho).
Data: ev_06_credit_gate/analysis.json (summary: per-policy totals; d_settled_5 with its paired 95% CI)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, save, BLUE, ORANGE, AQUA, INK, INK2, MUTED, COL_W  # noqa
from paperlib import p

G = json.load(open(p("ev_06_credit_gate/analysis.json")))
POL = [("o_calib", "calibrated", "o"), ("d3_honestarr", "clone arrived", "s"), ("o_arrived", "arrived", "^"),
       ("o_fresh", "fresh", "v"), ("d3_honest", "clone honest", "D"), ("r2a", "trained msg head", "X")]
CREDITS = [("loglik_all", r"$\Delta\log p$ (as trained)"), ("outcome", "outcome DiD"), ("dp5", r"$\Delta P(\mathrm{err}<5\,$u$)$"),
           ("near_dp5", r"near-target $\Delta P$")]


def panel(ax, key, title, show_labels=True, ylab=True):
    S = G["summary"]
    xs = np.array([S[k]["total_" + key] for k, _, _ in POL])
    lim = max(abs(xs).max() * 1.4, 1e-3)
    ax.axhspan(-1, 0, xmin=0.5, xmax=1, color="#f6c4ad", alpha=0.45, lw=0)   # credit +, task -
    ax.axhspan(0, 1, xmin=0, xmax=0.5, color="#f6c4ad", alpha=0.45, lw=0)    # credit -, task +
    ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
    for (k, lab, mk), x in zip(POL, xs):
        s = S[k]; y = s["d_settled_5"]; lo, hi = s["d_settled_5_ci"]
        col = ORANGE if k == "d3_honest" else (BLUE if k.startswith("o_") else INK2)
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=mk, color=col, ms=4, mec="white", mew=0.5, elinewidth=0.7, capsize=0)
        if show_labels:
            dx, dy, ha = {"o_arrived": (-3, 2, "right")}.get(k, (3, 2, "left"))
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.2, color=INK, ha=ha)
    lt = 10 ** np.floor(np.log10(np.median(np.abs(xs[xs != 0]))))
    ax.set_xscale("symlog", linthresh=lt, linscale=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.26, 0.11)
    ax.set_title("%s  ($\\rho$ = %.2f)" % (title, G["gate"][key]["spearman"]), loc="left", fontsize=6.5)
    ax.tick_params(axis="x", labelsize=5.5)
    from matplotlib.ticker import SymmetricalLogLocator, FuncFormatter
    dec = 10 ** np.ceil(np.log10(lim / 1.4))
    ax.set_xticks([-dec / 10, 0, dec / 10] if dec / 10 >= lt else [-lt, 0, lt])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else "%g" % v))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    if ylab:
        ax.set_ylabel(r"task $\Delta$ settled<5u")


if __name__ == "__main__":
    fig, axs = plt.subplots(2, 2, figsize=(COL_W, 3.0), sharey=True)
    for i, (ax, (key, t)) in enumerate(zip(axs.flat, CREDITS)):
        panel(ax, key, t, show_labels=(i == 0), ylab=(i % 2 == 0))
        if i >= 2:
            ax.set_xlabel("credit per robot (symlog)")
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "fig2_credit.pdf")
