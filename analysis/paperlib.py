"""Shared helpers for the analysis scripts: where things live, loading harness cells, paired-replicate CIs
(the same statistics as python/tools/pair_replicates.py)."""
import json
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# the harness cells: $KILOBOT_CELLS if set, else the bundle get_cells.sh unpacks, else the local experiment archive
_BUNDLE = os.path.join(HERE, "cells", "data", "kilobot-gnn-cells")
X = os.path.abspath(os.environ.get("KILOBOT_CELLS") or
                    (_BUNDLE if os.path.isdir(_BUNDLE) else os.path.join(ROOT, "data", "experiments")))
RESULTS = os.path.join(HERE, "results")      # intermediate and final numbers (JSON, audit.md)
FIGURES = os.path.join(HERE, "figures")
NUMBERS = os.path.join(HERE, "numbers.tex")  # every number the paper quotes


def p(rel):
    return os.path.join(X, rel)


def last(path, key="settled_5"):
    return json.load(open(path))["samples"][-1][key]


def series(pattern, reps, key="settled_5"):
    """{r: value} for every replicate whose file exists. pattern has {r}."""
    out = {}
    for r in reps:
        f = p(pattern.replace("{r}", str(r)))
        if os.path.exists(f):
            out[r] = last(f, key)
    return out


def mean_sd(v):
    v = list(v)
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan"))


def paired(a, b):
    reps = sorted(set(a) & set(b))
    d = [a[r] - b[r] for r in reps]
    n = len(d)
    md, sd = mean_sd(d)
    tc = stats.t.ppf(0.975, n - 1)
    se = sd / math.sqrt(n)
    return dict(n=n, reps=reps, diff=md, lo=md - tc * se, hi=md + tc * se, wins=sum(x > 0 for x in d),
                arm=mean_sd([a[r] for r in reps]), comp=mean_sd([b[r] for r in reps]), per_rep=d)


def fmt_ci(r, nd=3):
    f = lambda x: ("%+." + str(nd) + "f") % x
    s = "%s\\ [%s, %s]" % (f(r["diff"]), f(r["lo"]), f(r["hi"]))
    return s.replace("+0." + "0" * nd, "+0." + "0" * nd)


def fmt_ms(m, s, nd=3):
    return ("%." + str(nd) + "f \\pm %." + str(nd) + "f") % (m, s)


def final_robots(path):
    """Per robot over every arena: true error (raw units), stopped, believed dist, believed conf."""
    d = json.load(open(path))
    rows = []
    for a in d["final"]:
        pos = np.asarray(a["pos"]); tgt = np.asarray(a["target"])
        err = np.linalg.norm(pos - tgt, axis=1)
        for i in range(len(err)):
            rows.append((err[i], bool(a["stopped_flags"][i]), a["believed_dist"][i], a["believed_conf"][i]))
    return rows
