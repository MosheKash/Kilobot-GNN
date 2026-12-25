"""Fig 6 (optional): R2a / R2b training curves. (a) log-lik credit per credited message, per iteration; (b) training settled
fraction for R2a, R2b and the silent T3m run (a control: its messages are off and its weights moved 0.55%).
Data: results/r2_curves.json, written by extract_r2_curves.py from the runs' TensorBoard logs (rl_02_r2/runs/*/tb, rl_04_t3/runs/t3m_s1/tb).
Episodes are 8 iterations (2048 decisions); the dotted lines mark episode boundaries."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, save, BLUE, ORANGE, AQUA, INK, INK2, MUTED, COL_W  # noqa

from paperlib import RESULTS  # noqa
D = json.load(open(os.path.join(RESULTS, "r2_curves.json")))
fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W, 2.7), sharex=True)
it = np.arange(1, 31)
for ax in (a, b):
    for e in (8.5, 16.5, 24.5):
        ax.axvline(e, color=MUTED, lw=0.5, ls=":")
a.axhline(0, color=INK2, lw=0.6)
a.plot(it, D["r2a_s1"]["credit"], "o-", color=ORANGE, ms=2.5, lw=1.0, label="honest start")
a.plot(it, D["r2b_s1"]["credit"], "s-", color=BLUE, ms=2.5, lw=1.0, label="mute start")
a.set_ylabel("credit / message")
a.legend(loc="upper left", fontsize=5.5, ncol=1)
a.set_ylim(-0.16, 0.55)
b.plot(it, D["r2a_s1"]["settled"], "o-", color=ORANGE, ms=2.5, lw=1.0, label="honest start")
b.plot(it, D["r2b_s1"]["settled"], "s-", color=BLUE, ms=2.5, lw=1.0, label="mute start")
b.plot(it, D["t3m_s1"]["settled"][:30], "^--", color=INK2, ms=2.5, lw=1.0, label="silent motor fine-tune (control)")
b.set_ylabel("training settled")
b.set_xlabel("training iteration")
b.legend(loc="upper right", fontsize=5.5, ncol=1)
b.set_ylim(0, 0.42)
fig.tight_layout(h_pad=0.4)
save(fig, "fig6_r2_curves.pdf")
