"""Training curves of the two message-training runs (honest and mute start) and the silent motor fine-tune control,
read from their TensorBoard logs. Writes results/r2_curves.json, used by fig6_r2_curves.py and audit_numbers.py.

  credit   reward/info_reward_per_credit   the log-likelihood credit per credited message, per iteration
  settled  objective/settled_fraction      the training settled<5u fraction, per iteration
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from paperlib import p, RESULTS  # noqa

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa

RUNS = {"r2a_s1": ("rl_02_r2/runs/r2a_s1/tb", ("credit", "settled")),
        "r2b_s1": ("rl_02_r2/runs/r2b_s1/tb", ("credit", "settled")),
        "t3m_s1": ("rl_04_t3/runs/t3m_s1/tb", ("settled",))}
TAGS = {"credit": "reward/info_reward_per_credit", "settled": "objective/settled_fraction"}

out = {}
for name, (tb, keys) in RUNS.items():
    path = sorted(glob.glob(os.path.join(p(tb), "run_*")))[0]
    ea = EventAccumulator(path, size_guidance={"scalars": 0})
    ea.Reload()
    out[name] = {k: [e.value for e in ea.Scalars(TAGS[k])] for k in keys}
os.makedirs(RESULTS, exist_ok=True)
json.dump(out, open(os.path.join(RESULTS, "r2_curves.json"), "w"))
print("wrote", os.path.join(RESULTS, "r2_curves.json"))
