"""The paired-replicate verdict for an arm (RL_PLAN.md, "How to judge an arm").

Replicate r = --seed r --swarm-rng 500+r --filter-seed r: every arm sees the same shapes, spawns and
filter seed on replicate r, so per-replicate differences cancel shape difficulty. Each arm is a
LABEL=PATTERN pair, where PATTERN contains {r} in place of the replicate number, e.g.
  oracle=data/experiments/ev_01_oracle_seeds/evals/silent_r{r}.json
The first arm is the one judged; every other arm is a comparator, paired on the replicates both have.
The metric per cell is the harness's per-arena mean at the last sample.

usage: pair_replicates.py [--reps 1-10] [--json OUT.json] ARM=PATTERN COMP=PATTERN [COMP=PATTERN ...]
"""

import argparse
import json
import math
import os

from scipy import stats

METRICS = ["settled_5", "settled_10", "settled_20"]


def parse_reps(s):
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def load(pattern, reps):
    out = {}
    for r in reps:
        p = pattern.replace("{r}", str(r))
        if os.path.exists(p):
            out[r] = json.load(open(p))["samples"][-1]
    return out


def mean_sd(v):
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan"))


def pair(arm, comp, key):
    reps = sorted(set(arm) & set(comp))
    n = len(reps)
    x = [arm[r][key] for r in reps]
    y = [comp[r][key] for r in reps]
    d = [a - b for a, b in zip(x, y)]
    res = {"n": n, "reps": reps, "arm": mean_sd(x), "comp": mean_sd(y), "per_rep": d}
    if n < 2:
        return res
    md, sdd = mean_sd(d)
    se = sdd / math.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    res.update(diff=md, sd=sdd, ci95=[md - tc * se, md + tc * se],
               t=md / se if se > 0 else float("nan"),
               t_p=stats.ttest_rel(x, y).pvalue,
               wilcoxon_p=stats.wilcoxon(x, y).pvalue if any(d) else 1.0,
               wins=sum(v > 0 for v in d), ties=sum(v == 0 for v in d))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="1-10")
    ap.add_argument("--json")
    ap.add_argument("arms", nargs="+")
    args = ap.parse_args()
    reps = parse_reps(args.reps)
    arms = [a.split("=", 1) for a in args.arms]
    cells = {label: load(pat, reps) for label, pat in arms}
    label0 = arms[0][0]
    out = {"reps": reps, "arms": {k: sorted(v) for k, v in cells.items()}, "pairs": {}}
    for label, c in cells.items():
        for key in METRICS:
            if c:
                m, s = mean_sd([v[key] for v in c.values()])
                print("%-12s %-10s n %2d  mean %.4f  sd %.4f" % (label, key, len(c), m, s))
    for label, _ in arms[1:]:
        out["pairs"][label] = {}
        for key in METRICS:
            res = pair(cells[label0], cells[label], key)
            out["pairs"][label][key] = res
            if res["n"] < 2:
                print("%s - %s %s: %d paired replicates, too few" % (label0, label, key, res["n"]))
                continue
            print("%s - %s %-10s n %2d  diff %+.4f  CI [%+.4f, %+.4f]  t %+.2f p %.3g  Wilcoxon p %.3g  wins %d/%d"
                  % (label0, label, key, res["n"], res["diff"], res["ci95"][0], res["ci95"][1], res["t"],
                     res["t_p"], res["wilcoxon_p"], res["wins"], res["n"]))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
