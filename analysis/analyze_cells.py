"""Pair every CPU arm with its CPU comparator (CPU and CUDA cells are different draws, so they are never mixed).
Writes results/pa_results.json and prints a table. Re-runnable at any time; pairs use the replicates both arms have.
Per pair: settled<5u/10u/20u paired diff with 95% t-CI and wins; per arm: mean, the stop breakdown (report_arm.summarize:
stopped share, confident stops truly < 5u) and, for probed cells, fusions into moving receivers per robot."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python", "tools"))
from paperlib import X, RESULTS, series, paired, mean_sd  # noqa
import report_arm  # noqa

C = "pa_08_cpu_comparators/evals/"
ARMS = {
    "o_silent": C + "o_silent_r{r}.json",
    "o_arrived": C + "o_arrived_r{r}.json",
    "d3_silent": C + "d3_silent_r{r}.json",
    "d3_honest": C + "d3_honest_r{r}.json",
    "ceilpos": "pa_02_truth_ceiling/evals/ceilpos_r{r}.json",
    "ceilph": "pa_02_truth_ceiling/evals/ceilph_r{r}.json",
    "calib": "pa_05_headline_r30/evals/calib_r{r}.json",
    "r2a_start": "pa_06_r2a_vs_start/evals/r2a_start_r{r}.json",
    "r2a_it30": "pa_06_r2a_vs_start/evals/r2a_it30_r{r}.json",
}
for v in ("skip_confident", "cap_shift", "two_agree"):
    ARMS["d3_honest_" + v] = "pa_03_receiver_safety/evals/d3_honest_%s_r{r}.json" % v
    ARMS["o_arrived_" + v] = "pa_03_receiver_safety/evals/o_arrived_%s_r{r}.json" % v
for v in ("bias_floor", "ci"):
    ARMS["d3_honest_" + v] = "pa_04_fusion_variants/evals/d3_honest_%s_r{r}.json" % v
    ARMS["o_arrived_" + v] = "pa_04_fusion_variants/evals/o_arrived_%s_r{r}.json" % v

PAIRS = [("ceilpos", "o_silent"), ("ceilph", "o_silent"), ("calib", "o_silent"), ("o_arrived", "o_silent"),
         ("d3_silent", "o_silent"), ("d3_honest", "d3_silent"), ("r2a_it30", "r2a_start"), ("r2a_start", "d3_silent"),
         ("r2a_it30", "d3_silent")]
for v in ("skip_confident", "cap_shift", "two_agree", "bias_floor", "ci"):
    PAIRS += [("d3_honest_" + v, "d3_honest"), ("d3_honest_" + v, "d3_silent"),
              ("o_arrived_" + v, "o_arrived"), ("o_arrived_" + v, "o_silent")]
KEYS = ("settled_5", "settled_10", "settled_20")


def fusions_per_robot(pattern, reps):
    out = []
    for r in reps:
        f = os.path.join(X, pattern.replace("{r}", str(r)).replace(".json", ".probe.npz"))
        j = os.path.join(X, pattern.replace("{r}", str(r)))
        if not (os.path.exists(f) and os.path.exists(j)):
            continue
        z = np.load(f)
        ev = {k: z["events"][:, i] for i, k in enumerate(z["event_fields"])}
        m = (ev["fused"] > 0.5) & (ev["stopped"] < 0.5)
        nrob = sum(len(a["pos"]) for a in json.load(open(j))["final"])
        out.append(m.sum() / nrob)
    return float(np.mean(out)) if out else None


def main(rep_sets=("1-10", "1-30")):
    res = {"arms": {}, "pairs": {}}
    for name, pat in ARMS.items():
        d = series(pat, range(1, 31))
        if not d:
            continue
        files = [os.path.join(X, pat.replace("{r}", str(r))) for r in sorted(d)]
        s = report_arm.summarize(files)
        res["arms"][name] = {"reps": sorted(d), "n": len(d),
                             "settled_5": mean_sd([d[r] for r in sorted(d) if r <= 10]) if any(r <= 10 for r in d) else None,
                             "settled_5_r30": mean_sd(d.values()),
                             "stopped": s.get("stopped"),
                             "conf_stops_truly_5": s.get("believed_within_2p5_truly_within_5"),
                             "fusions_per_robot": fusions_per_robot(pat, sorted(d))}
    for a, b in PAIRS:
        if a not in res["arms"] or b not in res["arms"]:
            continue
        for rs in rep_sets:
            lo, hi = map(int, rs.split("-"))
            out = {}
            for key in KEYS:
                da = series(ARMS[a], range(lo, hi + 1), key); db = series(ARMS[b], range(lo, hi + 1), key)
                if len(set(da) & set(db)) >= 2:
                    pr = paired(da, db)
                    out[key] = {k: pr[k] for k in ("n", "diff", "lo", "hi", "wins")}
            if out:
                res["pairs"]["%s - %s (r%s)" % (a, b, rs)] = out
    json.dump(res, open(os.path.join(RESULTS, "pa_results.json"), "w"), indent=1)
    for k, v in res["arms"].items():
        m = v["settled_5"]
        print("%-26s n %2d  5u %s  stopped %.3f  conf->true5 %s  fus/robot %s" % (
            k, v["n"], "%.3f±%.3f" % m if m else "--", v["stopped"] or 0,
            "%.3f" % v["conf_stops_truly_5"] if v["conf_stops_truly_5"] is not None else "--",
            "%.0f" % v["fusions_per_robot"] if v["fusions_per_robot"] else "--"))
    for k, v in res["pairs"].items():
        print("%-48s " % k + "  ".join("%s %+.3f [%+.3f,%+.3f] %d/%d" % (kk[8:], x["diff"], x["lo"], x["hi"], x["wins"], x["n"])
                                         for kk, x in v.items()))


if __name__ == "__main__":
    main()
