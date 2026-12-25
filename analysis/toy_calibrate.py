"""Calibration of the toy model: the toy model's operating point from ev_06/ev_07's probed D3 + honest cells (r1-10).
Fused events into moving receivers only (as ev_06 scripts/harm.py). Units: raw u (1 normalized = 100u).
  sigma_c (stated claim sd, per axis) = 100 * (sqrt(-0.02 ln c) + 0.01)   (belief.peer_ring_fuse)
  s0 (receiver cloud sd, per axis)    = 100 * sqrt(-0.01 ln conf0)        (belief_conf: conf = exp(-var2d/0.02))
  claim_err, err0: 2-D magnitudes (u). For an isotropic 2-D Gaussian error, per-axis rms = rms(|e|)/sqrt(2).
Bias persistence: correlation of the same sender's claim errors at lag dt (claims to any receiver).
Writes results/toy_calibration.json."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from paperlib import p, RESULTS

files = sorted(glob.glob(p("ev_06_credit_gate/evals/d3_honest_r*.probe.npz")))
files = [f for f in files if "_r" in os.path.basename(f) and os.path.basename(f).split("_r")[-1].split(".")[0].isdigit()]
acc = {k: [] for k in ("sig_c", "claim_err", "s0", "err0", "ll", "conf0")}
lagc = {50: [], 200: [], 1000: []}
nfus_per_recv, nsend_per_recv = [], []
for f in files:
    z = np.load(f)
    ev = {k: z["events"][:, i] for i, k in enumerate(z["event_fields"])}
    m = (ev["fused"] > 0.5) & (ev["stopped"] < 0.5)
    c = np.clip(ev["claim_conf"][m], 1e-3, 0.999)
    acc["sig_c"].append(100 * (np.sqrt(-0.02 * np.log(c)) + 0.01))
    acc["claim_err"].append(ev["claim_err"][m])
    c0 = np.clip(ev["conf0"][m], 1e-6, 0.999999)
    acc["conf0"].append(c0)
    acc["s0"].append(100 * np.sqrt(-0.01 * np.log(c0)))
    acc["err0"].append(ev["err0"][m])
    acc["ll"].append(np.clip(ev["ll1"][m] - ev["ll0"][m], -5, 5))
    rk = (ev["worker"][m] * 1e8 + ev["arena"][m] * 1e4 + ev["recv"][m]).astype(np.int64)
    sk = (ev["worker"][m] * 1e8 + ev["arena"][m] * 1e4 + ev["sender"][m]).astype(np.int64)
    u, cnt = np.unique(rk, return_counts=True)
    nfus_per_recv += list(cnt)
    nsend_per_recv += [len(np.unique(sk[rk == x])) for x in u]
    # sender bias persistence: all claims heard (fused or not) carry claim_err of that sender at that tick
    allk = (ev["worker"] * 1e8 + ev["arena"] * 1e4 + ev["sender"]).astype(np.int64)
    ce, tk = ev["claim_err"], ev["tick"]
    ok = np.isfinite(ce)
    o = np.lexsort((tk[ok], allk[ok]))
    K, T, C = allk[ok][o], tk[ok][o], ce[ok][o]
    for lag in lagc:
        j = np.searchsorted(T + K * 1e6, T + lag + K * 1e6)
        v = (j < len(T))
        j = np.minimum(j, len(T) - 1)
        same = v & (K[j] == K) & (np.abs(T[j] - T - lag) < lag * 0.25 + 5)
        if same.sum() > 100:
            lagc[lag].append(np.corrcoef(C[same], C[j[same]])[0, 1])
cat = {k: np.concatenate(v) for k, v in acc.items()}
q = lambda x: [float(np.nanpercentile(x, v)) for v in (25, 50, 75)]
out = {
    "cells": [os.path.basename(f) for f in files],
    "fusions": int(len(cat["ll"])),
    "sigma_c_u_q25_50_75": q(cat["sig_c"]),
    "claim_err_u_q25_50_75": q(cat["claim_err"]),
    "claim_err_rms_per_axis_u": float(np.sqrt(np.nanmean(cat["claim_err"] ** 2) / 2)),
    "s0_u_q25_50_75": q(cat["s0"]),
    "err0_u_q25_50_75": q(cat["err0"]),
    "err0_rms_per_axis_u": float(np.sqrt(np.nanmean(cat["err0"] ** 2) / 2)),
    "ll_credit_mean": float(np.mean(cat["ll"])),
    "ll_credit_frac_pos": float(np.mean(cat["ll"] > 0)),
    "fusions_per_receiver_q25_50_75": q(np.array(nfus_per_recv)),
    "senders_per_receiver_q25_50_75": q(np.array(nsend_per_recv)),
    "claim_err_autocorr_same_sender": {str(k): float(np.mean(v)) if v else None for k, v in lagc.items()},
}
json.dump(out, open(os.path.join(RESULTS, "toy_calibration.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
