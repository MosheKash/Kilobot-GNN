"""E4: the D3-report breakdown for any arm, from its eval JSONs (eval_closed_loop output).

An arm is a label plus one or more eval JSONs (cells); robots are pooled over the cells' final
states. Reports, per arm:
  - the share of robots STOPPED within r of their target, r = 1..30u (the settled CDF);
  - outcome buckets: stopped within 2.5 / 5 / 10 / 20u / beyond, and still moving;
  - per-arena settled<5u (arena slot i across the arm's cells);
  - believed vs true error of stopped robots (medians), and how often a confident stop is
    really within 5u.
Receptions fused per robot are not in the eval JSON (PEER_FUSE goes to the log only).

usage: report_arm.py OUT.json LABEL=cell.json[,cell.json...] [LABEL=...]
"""

import json
import sys

import numpy as np

RADII = list(range(1, 31))
BUCKETS = [(0, 2.5), (2.5, 5), (5, 10), (10, 20), (20, 1e9)]


def robots(paths):
    """Per robot: (cell index, arena slot, stopped, true error u, believed dist u, believed conf)."""
    out = []
    for c, p in enumerate(paths):
        for k, a in enumerate(json.load(open(p))["final"]):
            pos = np.asarray(a["pos"], float)
            for i, t in enumerate(a["target"]):
                if t is None:
                    continue
                err = float(np.linalg.norm(pos[i] - np.asarray(t, float)))
                out.append((c, k, bool(a["stopped_flags"][i]), err,
                            float(a["believed_dist"][i]), float(a["believed_conf"][i])))
    return out


def summarize(paths):
    rs = robots(paths)
    n = len(rs)
    stopped = [r for r in rs if r[2]]
    te = np.array([r[3] for r in stopped])
    bd = np.array([r[4] for r in stopped])
    cdf = [float(np.sum(te <= r)) / n for r in RADII]
    buckets = {"%g-%g" % (lo, hi) if hi < 1e8 else ">%g" % lo: float(np.sum((te > lo) & (te <= hi))) / n
               for lo, hi in BUCKETS}
    buckets["moving"] = (n - len(stopped)) / n
    arenas = sorted({r[1] for r in rs})
    per_arena = {}
    for k in arenas:
        ak = [r for r in rs if r[1] == k]
        per_arena[k] = {"robots_per_cell": len(ak) / len(paths),
                        "settled_5": sum(r[2] and r[3] <= 5 for r in ak) / len(ak)}
    conf_stops = [r for r in stopped if r[4] <= 2.5]
    return {"cells": len(paths), "robots": n, "stopped": len(stopped) / n,
            "settled_5": float(np.sum(te <= 5)) / n, "cdf_radii": RADII, "cdf": cdf, "buckets": buckets,
            "per_arena": per_arena,
            "stopped_true_err_median": float(np.median(te)) if len(te) else None,
            "stopped_true_err_p25_p75": [float(np.percentile(te, 25)), float(np.percentile(te, 75))] if len(te) else None,
            "stopped_believed_dist_median": float(np.median(bd)) if len(bd) else None,
            "believed_within_2p5": len(conf_stops) / max(1, len(stopped)),
            "believed_within_2p5_truly_within_5": (sum(r[3] <= 5 for r in conf_stops) / len(conf_stops))
            if conf_stops else None}


def main():
    out = {}
    for spec in sys.argv[2:]:
        label, paths = spec.split("=", 1)
        out[label] = summarize(paths.split(","))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    labels = list(out)
    print("%-26s" % "" + "".join("%12s" % l[:11] for l in labels))
    for key in ["cells", "robots", "stopped", "settled_5", "stopped_true_err_median",
                "stopped_believed_dist_median", "believed_within_2p5_truly_within_5"]:
        print("%-26s" % key + "".join("%12.3f" % out[l][key] if out[l][key] is not None else "%12s" % "-"
                                      for l in labels))
    print("share stopped within r:")
    for r in (2, 3, 5, 8, 10, 15, 20, 30):
        print("  r=%-3d %18s" % (r, "") + "".join("%12.3f" % out[l]["cdf"][r - 1] for l in labels))
    print("outcome buckets:")
    for b in out[labels[0]]["buckets"]:
        print("  %-24s" % b + "".join("%12.3f" % out[l]["buckets"][b] for l in labels))
    print("per-arena settled<5u:")
    for k in out[labels[0]]["per_arena"]:
        print("  arena %-18s" % k + "".join("%12.3f" % out[l]["per_arena"].get(k, {}).get("settled_5", float("nan"))
                                            for l in labels))


if __name__ == "__main__":
    main()
