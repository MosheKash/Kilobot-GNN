"""How fusions lead to wrong stops (writes ev_07_harm_path/harm.json). On probed cells (credit_probe.py) of a talking arm (and a silent
baseline), trace each fused reception to the receiver's later stop.

usage: python harm.py ARM_GLOB [--silent GLOB] [--window 200] [--out harm.json]
   as run: python harm.py "$KILOBOT_CELLS/ev_06_credit_gate/evals/d3_honest_r*.probe.npz" \
             --silent "$KILOBOT_CELLS/ev_06_credit_gate/evals/d3_silent_msgsilent_r*.probe.npz" --out harm.json

Hypothesis B, as testable claims:
  B1 fusions into spread clouds earn positive log-lik credit while leaving the cloud's mean several units off;
  B2 fusion raises the receiver's conf, so it passes its arrival check and stops in the wrong place
     -> stops preceded by a fusion (within --window ticks) are wrong (> 5u) more often than stops that are not,
        and more often than the silent arm's stops;
  B3 the damage comes after the reception tick: the receiver's mean error at the stop is worse than right after
     the fusion, while the credit (computed at the fusion tick) was positive.
"""

import argparse
import glob
import json
import sys

import numpy as np


def load(path):
    z = np.load(path)
    ev = {k: z["events"][:, i] for i, k in enumerate(z["event_fields"])}
    tr = {k: z["traj"][:, i] for i, k in enumerate(z["traj_fields"])}
    return ev, tr


def robots(tr):
    """key -> dict(ticks, err, conf, tdist, stopped, stop_tick, stop_err (true dist to target at the stop),
    stop_ferr (filter mean error at the stop))."""
    key = tr["worker"].astype(np.int64) * 10 ** 8 + tr["arena"].astype(np.int64) * 10 ** 4 + tr["robot"].astype(np.int64)
    order = np.lexsort((tr["tick"], key))
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    out = {}
    for seg in np.split(order, cuts):
        st = tr["stopped"][seg] > 0.5
        r = {"ticks": tr["tick"][seg], "err": tr["err"][seg], "conf": tr["conf"][seg], "tdist": tr["tdist"][seg]}
        if st.any():
            j = int(np.argmax(st))
            r["stop_tick"], r["stop_err"], r["stop_ferr"] = float(r["ticks"][j]), float(r["tdist"][j]), float(r["err"][j])
            r["stop_conf"] = float(r["conf"][max(j - 1, 0)])
        out[int(key[seg[0]])] = r
    return out


def analyse(paths, window):
    stops = []          # per stopped robot: stop_err, preceded by a fusion?, last fusion's ll credit, conf jump
    fus = []            # per fused event into a moving receiver
    for p in paths:
        ev, tr = load(p)
        R = robots(tr)
        key = ev["worker"].astype(np.int64) * 10 ** 8 + ev["arena"].astype(np.int64) * 10 ** 4 + ev["recv"].astype(np.int64)
        fused = (ev["fused"] > 0.5) & (ev["stopped"] < 0.5)
        ll = np.clip(ev["ll1"] - ev["ll0"], -5, 5)
        by_robot = {}
        for j in np.flatnonzero(fused):
            by_robot.setdefault(int(key[j]), []).append(j)
            r = R.get(int(key[j]), {})
            st = r.get("stop_tick")
            later = st is not None and st >= ev["tick"][j]
            fus.append({"ll": float(ll[j]), "err0": float(ev["err0"][j]), "err1": float(ev["err1"][j]),
                        "conf0": float(ev["conf0"][j]), "conf1": float(ev["conf1"][j]),
                        "claim_err": float(ev["claim_err"][j]),
                        "stop_within": bool(later and st - ev["tick"][j] <= window),
                        "stop_err": r.get("stop_err") if later else None,
                        "stop_ferr": r.get("stop_ferr") if later else None})
        for k, r in R.items():
            if "stop_tick" not in r:
                continue
            js = [j for j in by_robot.get(k, []) if r["stop_tick"] - window <= ev["tick"][j] <= r["stop_tick"]]
            last = js[-1] if js else None
            n_all = sum(1 for j in by_robot.get(k, []) if ev["tick"][j] <= r["stop_tick"])
            stops.append({"stop_err": r["stop_err"], "stop_ferr": r["stop_ferr"], "preceded": bool(js),
                          "n_fusions_ever": n_all, "stop_conf": r.get("stop_conf"),
                          "n_fusions_before": len(js),
                          "last_ll": float(ll[last]) if last is not None else None,
                          "last_err1": float(ev["err1"][last]) if last is not None else None,
                          "last_dconf": float(ev["conf1"][last] - ev["conf0"][last]) if last is not None else None,
                          "last_claim_err": float(ev["claim_err"][last]) if last is not None else None})
    return stops, fus


def _rate(xs):
    return (float(np.mean(xs)), int(len(xs))) if len(xs) else (None, 0)


def summarize(stops, fus):
    s = {}
    wrong = lambda L: [x["stop_err"] > 5.0 for x in L]
    pre = [x for x in stops if x["preceded"]]
    nopre = [x for x in stops if not x["preceded"]]
    s["stops"] = len(stops)
    s["wrong_stop_rate_all"] = _rate(wrong(stops))
    s["wrong_stop_rate_preceded"] = _rate(wrong(pre))
    s["wrong_stop_rate_not_preceded"] = _rate(wrong(nopre))
    s["wrong_stop_rate_preceded_pos_ll"] = _rate(wrong([x for x in pre if x["last_ll"] > 0]))
    s["wrong_stop_rate_preceded_neg_ll"] = _rate(wrong([x for x in pre if x["last_ll"] <= 0]))
    s["median_stop_err_preceded"] = float(np.median([x["stop_err"] for x in pre])) if pre else None
    s["median_stop_err_not_preceded"] = float(np.median([x["stop_err"] for x in nopre])) if nopre else None
    s["frac_stops_preceded"] = float(len(pre)) / max(len(stops), 1)
    # dose-response: wrong-stop rate by how many fusions the robot took (while moving) before its stop
    s["dose_wrong_rate"] = {lab: _rate(wrong([x for x in stops if lo <= x["n_fusions_ever"] <= hi]))
                            for lab, lo, hi in (("0", 0, 0), ("1-30", 1, 30), ("31-300", 31, 300),
                                                ("301+", 301, 10 ** 9))}
    s["median_stop_ferr"] = float(np.median([x["stop_ferr"] for x in stops])) if stops else None
    if fus:
        ll = np.array([f["ll"] for f in fus])
        e0, e1 = np.array([f["err0"] for f in fus]), np.array([f["err1"] for f in fus])
        c0, c1 = np.array([f["conf0"] for f in fus]), np.array([f["conf1"] for f in fus])
        ce = np.array([f["claim_err"] for f in fus])
        pos = ll > 0
        s["fusions"] = len(fus)
        s["frac_pos_ll"] = float(pos.mean())
        s["B1_pos_ll_err1_median"] = float(np.median(e1[pos])) if pos.any() else None
        s["B1_pos_ll_frac_err1_gt5"] = float((e1[pos] > 5).mean()) if pos.any() else None
        s["B1_pos_ll_frac_err_increased"] = float((e1[pos] > e0[pos]).mean()) if pos.any() else None
        s["B1_pos_ll_from_spread_frac"] = float((c0[pos] < 0.4).mean()) if pos.any() else None
        s["B2_pos_ll_conf_up_wrong"] = float(((c1 > c0) & (c1 >= 0.4) & (e1 > 5))[pos].mean()) if pos.any() else None
        s["claim_err_median"] = float(np.nanmedian(ce))
        s["claim_err_frac_gt5"] = float(np.nanmean(ce > 5))
        sw = [f for f in fus if f["stop_within"]]
        s["B2_fusions_followed_by_stop_within_window"] = len(sw)
        s["B2_followed_wrong_rate_pos_ll"] = _rate([f["stop_err"] > 5 for f in sw if f["ll"] > 0])
        s["B2_followed_wrong_rate_neg_ll"] = _rate([f["stop_err"] > 5 for f in sw if f["ll"] <= 0])
        pos_sw = [f for f in sw if f["ll"] > 0]
        if pos_sw:
            s["B3_pos_ll_followed_err1_median"] = float(np.median([f["err1"] for f in pos_sw]))
            s["B3_pos_ll_followed_stop_ferr_median"] = float(np.median([f["stop_ferr"] for f in pos_sw]))
            s["B3_pos_ll_followed_stop_err_median"] = float(np.median([f["stop_err"] for f in pos_sw]))
    return s


def main(argv = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--silent", default = None)
    ap.add_argument("--window", type = int, default = 200)
    ap.add_argument("--out", default = None)
    args = ap.parse_args(argv)
    paths = sorted(glob.glob(args.arm))
    stops, fus = analyse(paths, args.window)
    out = {"arm": paths, "window": args.window, "talking": summarize(stops, fus)}
    if args.silent:
        sp = sorted(glob.glob(args.silent))
        s2, f2 = analyse(sp, args.window)
        out["silent_paths"] = sp
        out["silent"] = summarize(s2, f2)
    print(json.dumps({k: v for k, v in out.items() if k in ("talking", "silent")}, indent = 1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent = 1)


if __name__ == "__main__":
    sys.exit(main())
