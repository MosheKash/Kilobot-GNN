"""The picture at the top of the README: one swarm at the end of an episode, silent, with honest sharing and with true positions.
Same replicate, arena, shape and spawns in every panel. Of the 120 arenas in replicates 1-30, it shows the one whose three
scores are closest to the averages over all of them, so the picture is typical rather than picked. Writes docs/figures/results.png."""
import json
import os

import numpy as np

from figstyle import BLUE, ORANGE, INK, INK2, plt
from paperlib import ROOT, p, series

ARMS = [("Robots stay silent", "pa_08_cpu_comparators/evals/d3_silent_r{r}.json"),
        ("Robots share their own estimates", "pa_08_cpu_comparators/evals/d3_honest_r{r}.json"),
        ("Robots share true positions", "pa_02_truth_ceiling/evals/ceilpos_r{r}.json")]
REPS = range(1, 31)


def settled(arena):
    err = np.linalg.norm(np.asarray(arena["pos"]) - np.asarray(arena["target"]), axis=1)
    return (err < 5) & np.asarray(arena["stopped_flags"], bool)


cells = {(i, r): json.load(open(p(f.replace("{r}", str(r)))))["final"] for i, (_, f) in enumerate(ARMS) for r in REPS}
avg = [float(np.mean(list(series(f, REPS).values()))) for _, f in ARMS]
off = {(r, a): sum(abs(settled(cells[i, r][a]).mean() - avg[i]) for i in range(3)) for r in REPS for a in range(4)}
r, a = min(off, key=off.get)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.9), layout="constrained")
for i, (ax, (name, _)) in enumerate(zip(axes, ARMS)):
    c = cells[i, r][a]
    pos, ok = np.asarray(c["pos"]), settled(c)
    side = 200 / 27                              # one image pixel in arena units (28 pixels across)
    for x, y in c["shape"]:
        ax.add_patch(plt.Rectangle((x - side / 2, y - side / 2), side, side, color="#dedcd6", lw=0))
    ax.scatter(*pos[~ok].T, s=34, facecolor="white", edgecolor=ORANGE, lw=1.6, label="missed", zorder=3)
    ax.scatter(*pos[ok].T, s=40, facecolor=BLUE, edgecolor="white", lw=0.8, label="stopped within 5 cm of its own point", zorder=4)
    ax.set(xlim=(-104, 104), ylim=(-104, 104), aspect="equal", xticks=[], yticks=[])
    ax.grid(False)
    for s in ax.spines.values():
        s.set(visible=True, color="#b5b3ac", lw=1)
    ax.set_title("%s\n" % name, fontsize=11, color=INK, fontweight="bold")
    ax.text(0.5, 1.03, "%.0f%% succeed on average" % (100 * avg[i]), transform=ax.transAxes, ha="center", color=INK2, fontsize=10)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="outside lower center", ncols=2, fontsize=10)
out = os.path.join(ROOT, "docs", "figures", "results.png")
fig.savefig(out, dpi=170, facecolor="white")
print("replicate %d arena %d, scores %s, averages %s, wrote %s" % (
    r, a, [round(float(settled(cells[i, r][a]).mean()), 3) for i in range(3)], [round(v, 3) for v in avg], out))
