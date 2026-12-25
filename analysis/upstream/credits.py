"""The credit-vs-task test (writes ev_06_credit_gate/analysis.json): score candidate message credits on probed cells (credit_probe.py) and compare their
ranking of the message policies with the task's (settled<5u, paired against the silent comparator).

usage: python credits.py [--evals DIR] [--out analysis.json] [--reps 1-10]

Per fused reception (receiver i, tick t), with the receiver's cloud just before (0) and after (1) the fusion:
  loglik_all  clip(ll1 - ll0, +-5) over ALL fusions      the phase-176 credit as trained (observation._credit_info)
  (every other candidate counts only fusions into receivers that have not stopped)
  loglik      clip(ll1 - ll0, +-5)
  dp5         P(err<5u | cloud)_1 - _0                  mass of the cloud within 5u of the truth
  near_ll     loglik, only when the receiver is truly within 10u of its target (else 0)
  near_dp5    dp5, likewise
  conf_pen    dp5 - 1[conf rises to >= 0.4 while the mean is > 5u off]   (REPORT fix 3, last bullet)
  delay_K     p5(t+K) - p5_0, minus the same quantity for matched UNFUSED peer receptions of the same cell
              (matched on conf0 x p5_0 x stopped bins): a difference-in-differences counterfactual; K = 200, 1000
  outcome     1[receiver finally stopped within 5u] minus the matched unfused rate (the eventual stop)
The task effect of a policy is its settled<5u minus the silent comparator's on the same replicate.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.stats import t as student_t

# the harness cells: $KILOBOT_CELLS if set, else the bundle get_cells.sh unpacks, else the local experiment archive
_HERE = os.path.dirname(os.path.abspath(__file__))
_BUNDLE = os.path.join(_HERE, "..", "cells", "data", "kilobot-gnn-cells")
X = os.path.abspath(os.environ.get("KILOBOT_CELLS") or
                    (_BUNDLE if os.path.isdir(_BUNDLE) else os.path.join(_HERE, "..", "..", "data", "experiments")))
SILENT = {"o": X + "/ev_01_oracle_seeds/evals/silent_r{r}.json",
          "d": X + "/ev_04_d3_seeds/evals/d3silent_r{r}.json",
          "r": X + "/ev_04_d3_seeds/evals/d3silent_r{r}.json"}
# arms whose settled<5u is ALSO already on file (identity checks of the probed rerun)
ON_FILE = {"o_arrived": X + "/ev_01_oracle_seeds/evals/arrived_r{r}.json",
           "o_silent": X + "/ev_01_oracle_seeds/evals/silent_r{r}.json",
           "o_calib": X + "/ev_02_calib_ceiling/evals/calib_r{r}.json",
           "d3_silent": X + "/ev_04_d3_seeds/evals/d3silent_r{r}.json",
           "r2a": X + "/ev_05_r2_ckpts/evals/r2a_it30_r{r}.json"}
CANDS = ("loglik_all", "loglik", "dp5", "near_ll", "near_dp5", "conf_pen", "delay_200", "delay_1000", "outcome")
CONF_BINS = np.array([0.2, 0.4, 0.6, 0.8])
P5_BINS = np.array([0.05, 0.2, 0.5, 0.8])


def settled(path, key = "settled_5"):
    with open(path) as f:
        return float(json.load(f)["samples"][-1][key])


def load_probe(path):
    z = np.load(path)
    ev = {k: z["events"][:, i] for i, k in enumerate(z["event_fields"])}
    tr = {k: z["traj"][:, i] for i, k in enumerate(z["traj_fields"])}
    return ev, tr


def _robot_index(tr):
    """(worker, arena, robot) -> (ticks sorted, p5, final settled<5u flag)."""
    out = {}
    key = tr["worker"].astype(np.int64) * 10 ** 8 + tr["arena"].astype(np.int64) * 10 ** 4 + tr["robot"].astype(np.int64)
    order = np.lexsort((tr["tick"], key))
    k_s = key[order]
    cuts = np.flatnonzero(np.diff(k_s)) + 1
    for seg in np.split(order, cuts):
        kk = int(key[seg[0]])
        ticks = tr["tick"][seg]
        fin = seg[-1]
        good = bool(tr["stopped"][fin] > 0.5 and tr["tdist"][fin] < 5.0)
        out[kk] = (ticks, tr["p5"][seg], good)
    return out


def per_event(ev, tr):
    """dict of candidate -> per-event credit (fused events), plus helper arrays."""
    idx = _robot_index(tr)
    key = ev["worker"].astype(np.int64) * 10 ** 8 + ev["arena"].astype(np.int64) * 10 ** 4 + ev["recv"].astype(np.int64)
    n = len(key)
    fut = {K: np.full(n, np.nan) for K in (200, 1000)}
    good = np.full(n, np.nan)
    for j in range(n):
        r = idx.get(int(key[j]))
        if r is None:
            continue
        ticks, p5, g = r
        good[j] = float(g)
        for K in (200, 1000):
            m = np.searchsorted(ticks, ev["tick"][j] + K)
            if m < len(ticks):
                fut[K][j] = p5[m]
    fused = ev["fused"] > 0.5
    bins = (np.digitize(ev["conf0"], CONF_BINS) * 10 + np.digitize(ev["p5_0"], P5_BINS)) * 2 + (ev["stopped"] > 0.5)
    ll = np.clip(ev["ll1"] - ev["ll0"], -5.0, 5.0)
    dp5 = ev["p5_1"] - ev["p5_0"]
    near = ev["tdist"] < 10.0
    conf_wrong = (ev["conf1"] >= 0.4) & (ev["conf1"] > ev["conf0"]) & (ev["err1"] > 5.0)
    c = {"loglik": ll, "dp5": dp5, "near_ll": np.where(near, ll, 0.0), "near_dp5": np.where(near, dp5, 0.0),
         "conf_pen": dp5 - conf_wrong.astype(float)}
    for K in (200, 1000):
        raw = fut[K] - ev["p5_0"]
        c["delay_%d" % K] = raw - _matched_baseline(raw, bins, fused)
    c["outcome"] = good - _matched_baseline(good, bins, fused)
    return c, fused, conf_wrong


def _matched_baseline(val, bins, fused):
    """per event: mean of val over UNFUSED events in the same bin (pooled unfused mean if the bin is empty)."""
    base = np.full(len(val), np.nan)
    ok = ~fused & np.isfinite(val)
    pooled = float(np.mean(val[ok])) if ok.any() else 0.0
    for b in np.unique(bins):
        m = bins == b
        mm = m & ok
        base[m] = float(np.mean(val[mm])) if mm.sum() >= 20 else pooled
    return base


def cell_row(arm, r, evals):
    path = os.path.join(evals, "%s_r%s.json" % (arm, r))
    probe = os.path.join(evals, "%s_r%s.probe.npz" % (arm, r))
    if not (os.path.exists(path) and os.path.exists(probe)):
        return None
    with open(path) as f:
        blob = json.load(f)
    last = blob["samples"][-1]
    robots = sum(a["robots"] for a in last["per_arena"])
    ev, tr = load_probe(probe)
    c, fused_any, conf_wrong = per_event(ev, tr)
    # only fusions into MOVING receivers can change the task (a stopped robot's latch is terminal; the oracle never
    # fuses once arrived) -- every candidate counts those; loglik_all is the phase-176 credit as trained (all fusions)
    fused = fused_any & (ev["stopped"] < 0.5)
    sil = SILENT[arm[0]].format(r = r)
    row = {"arm": arm, "rep": r, "robots": robots, "settled_5": float(last["settled_5"]),
           "settled_10": float(last["settled_10"]), "heard": int(len(fused)), "fused": int(fused.sum()),
           "fused_per_robot": float(fused.sum()) / robots,
           "frac_conf_wrong": float(conf_wrong[fused].mean()) if fused.any() else 0.0,
           "silent_5": settled(sil) if os.path.exists(sil) else None}
    row["d_settled_5"] = None if row["silent_5"] is None else row["settled_5"] - row["silent_5"]
    if arm in ON_FILE and os.path.exists(ON_FILE[arm].format(r = r)):
        row["on_file_5"] = settled(ON_FILE[arm].format(r = r))
    c["loglik_all"] = c["loglik"]
    for k in CANDS:
        v = c[k][fused_any if k == "loglik_all" else fused]
        v = v[np.isfinite(v)]
        row["mean_" + k] = float(v.mean()) if len(v) else 0.0
        row["total_" + k] = float(v.sum()) / robots
    return row


def main(argv = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default = os.path.join(X, "ev_06_credit_gate", "evals"))
    ap.add_argument("--out", default = "analysis.json")
    args = ap.parse_args(argv)
    rows = []
    for p in sorted(glob.glob(os.path.join(args.evals, "*_r*.probe.npz"))):
        m = re.match(r"(.+)_r(\w+)\.probe\.npz$", os.path.basename(p))
        if not m or not m.group(2).isdigit():
            continue
        # the silent baseline for harm.py, added to this folder after the test was scored; not a message policy
        if m.group(1) == "d3_silent_msgsilent":
            continue
        row = cell_row(m.group(1), m.group(2), args.evals)
        if row:
            rows.append(row)
    arms = sorted({r["arm"] for r in rows})
    summary = {}
    for a in arms:
        rr = [r for r in rows if r["arm"] == a]
        d = [r["d_settled_5"] for r in rr if r["d_settled_5"] is not None]
        tq = float(student_t.ppf(0.975, len(d) - 1)) if len(d) > 2 else None
        s = {"n": len(rr), "reps": [r["rep"] for r in rr],
             "settled_5": float(np.mean([r["settled_5"] for r in rr])),
             "d_settled_5": float(np.mean(d)) if d else None,
             "d_settled_5_ci": (float(np.mean(d) - tq * np.std(d, ddof = 1) / np.sqrt(len(d))) if len(d) > 2 else None,
                                float(np.mean(d) + tq * np.std(d, ddof = 1) / np.sqrt(len(d))) if len(d) > 2 else None),
             "fused_per_robot": float(np.mean([r["fused_per_robot"] for r in rr])),
             "frac_conf_wrong": float(np.mean([r["frac_conf_wrong"] for r in rr]))}
        for k in CANDS:
            s["mean_" + k] = float(np.mean([r["mean_" + k] for r in rr]))
            s["total_" + k] = float(np.mean([r["total_" + k] for r in rr]))
        summary[a] = s
    # the gate: across policies (silent = the origin), does each candidate's total credit per robot rank the policies
    # like their task effect does? Spearman rho, and sign agreement on every policy whose effect CI excludes 0
    from scipy.stats import spearmanr
    gate = {}
    pol = [a for a in arms if summary[a]["d_settled_5"] is not None and a not in ("o_silent", "d3_silent", "d3_talk", "d3_silent_msgsilent")]
    task = [summary[a]["d_settled_5"] for a in pol] + [0.0]
    for k in CANDS:
        cr = [summary[a]["total_" + k] for a in pol] + [0.0]
        rho = float(spearmanr(task, cr).correlation) if len(pol) >= 2 else None
        sig = []
        for a in pol:
            lo, hi = summary[a]["d_settled_5_ci"]
            if lo is not None and (lo > 0 or hi < 0):
                sig.append((a, bool(np.sign(summary[a]["total_" + k]) == np.sign(summary[a]["d_settled_5"]))))
        gate[k] = {"spearman": rho, "sign_agree_significant": sig,
                   "pass": bool(rho is not None and rho >= 0.8 and all(ok for _a, ok in sig))}
    with open(args.out, "w") as f:
        json.dump({"rows": rows, "summary": summary, "gate": gate}, f, indent = 1)
    hdr = "%-13s %3s %7s %8s %6s " % ("arm", "n", "set5", "dset5", "fus/r") + " ".join("%10s" % k[:10] for k in CANDS)
    print(hdr)
    for a in arms:
        s = summary[a]
        print("%-13s %3d %7.3f %8s %6.1f " % (a, s["n"], s["settled_5"],
                                             "%+.3f" % s["d_settled_5"] if s["d_settled_5"] is not None else "-",
                                             s["fused_per_robot"])
              + " ".join("%+10.3f" % s["total_" + k] for k in CANDS))
    print("gate:", json.dumps({k: (v["spearman"], v["pass"]) for k, v in gate.items()}))


if __name__ == "__main__":
    sys.exit(main())
