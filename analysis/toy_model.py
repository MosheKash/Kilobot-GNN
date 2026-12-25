"""The toy model of the paper's analytic section (CPU, numpy/scipy only; exact Gaussian moment recursions, no Monte Carlo).

One receiver, true position 0, per axis (2-D isotropic: both axes iid, so P(|e| < eps) is a Rayleigh/ncx2 CDF).
The receiver's belief is N(mu, s^2) (s = STATED spread). Over the population of robots the belief mean's true error
mu is Gaussian with mean m and variance V. A heard claim is y = b + n with sender bias b and per-claim noise n ~ N(0, tau^2);
it is fused as a measurement with STATED sd sigma_c (Kalman gain K = s^2 / (s^2 + sigma_c^2)).

Credit (the phase-176 log-lik credit, KDE bandwidth h): Delta = E log N(0; mu', s'^2 + h^2) - E log N(0; mu, s^2 + h^2), with
E log N(0; mu, S) = -1/2 log(2 pi S) - (m^2 + V) / (2 S).   Task: P(|e| < eps) at the stop (2-D).

Part A (closed forms, fixed bias b, no process noise, no own fixes):
  one step:  m1 = K b (m0 = 0), V1 = (1-K)^2 V0 + K^2 tau^2, s1^2 = (1-K) s0^2.
  k steps:   s_k^2 = 1/(1/s0^2 + k/sigma_c^2) -> 0;  w = s_k^2/s0^2 -> 0;  m_k = (1-w) b -> b;
             V_k = w^2 V0 + (1-w)^2 tau^2 / k -> 0.  So mu -> b exactly and P(|e|<eps) -> 1[|b| < eps].
Part B (random persistent bias, the measured regime): b ~ N(0, beta^2) per axis, AR(1) across fusions with coefficient rho;
  a joint 2x2 covariance of (mu, b) is propagated exactly. Process noise between fusions (true q, modelled q_m) and an
  unbiased own fix every n_f fusions (true and stated sd sigma_o) give the silent receiver a stationary state, calibrated
  to D3 silent (P(err<5u | confident, moving) = 0.433, stated spread 2.1u). Outputs:
  - per-fusion credit and task value vs fusions received, from the silent stationary state (the dose-response);
  - the sign map over (beta / sigma_c, k): sign of the cumulative credit vs the sign of the task change at fusion k.
Task values are reported as means over one own-fix period (per_period), so the fix phase does not alias the map.
Writes results/toy_model.json.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import optimize

sys.path.insert(0, os.path.dirname(__file__))
from paperlib import RESULTS  # noqa

CAL = json.load(open(os.path.join(RESULTS, "toy_calibration.json")))
H = 2.0     # KDE bandwidth of the credit (u)
EPS = 5.0   # settled radius (u)


def elogn(m2v, S):
    """E log N(0; mu, S) per axis, given E[mu^2] = m^2 + V."""
    return -0.5 * math.log(2 * math.pi * S) - m2v / (2 * S)


def p_within(m, V, eps=EPS):
    """P(|e| < eps), 2-D, e = (N(m, V), N(0, V)) (bias along one axis)."""
    from scipy.stats import ncx2
    return float(ncx2.cdf(eps ** 2 / V, 2, m ** 2 / V)) if m != 0 else 1 - math.exp(-eps ** 2 / (2 * V))


def p_within_zero_mean(V, eps=EPS):
    return 1 - math.exp(-eps ** 2 / (2 * V))


# ---------------- Part A: closed forms -----------------------------------------------------------------------------
def one_step(b, tau, sc, s0, V0, h=H):
    """Expected one-step credit (both axes; bias on x only) and the positivity threshold b* (closed form)."""
    K = s0 ** 2 / (s0 ** 2 + sc ** 2)
    S0, S1 = s0 ** 2 + h * h, (1 - K) * s0 ** 2 + h * h
    V1 = (1 - K) ** 2 * V0 + K ** 2 * tau ** 2
    dx = elogn(K ** 2 * b ** 2 + V1, S1) - elogn(V0, S0)
    dy = elogn(V1, S1) - elogn(V0, S0)
    # Delta_x > 0  <=>  K^2 b^2 < 2 S1 [ log(S0/S1)/2 + V0/(2 S0) ] - V1
    bstar2 = (S1 * (math.log(S0 / S1) + V0 / S0) - V1) / K ** 2
    return dx + dy, math.sqrt(bstar2) if bstar2 > 0 else 0.0


def k_steps(b, tau, sc, s0, V0, k):
    sk2 = 1 / (1 / s0 ** 2 + k / sc ** 2)
    w = sk2 / s0 ** 2
    m = (1 - w) * b
    V = w * w * V0 + (1 - w) ** 2 * tau ** 2 / k if k > 0 else V0
    return m, V, sk2


# ---------------- Part B: persistent random bias, process noise and own fixes ------------------------------------
class Toy:
    """Exact recursion of (C = cov[(mu, b)], s^2) per axis; zero-mean (random bias direction)."""

    def __init__(self, q, qm, so, nf, beta, rho, tau, sc, h=H):
        self.q, self.qm, self.so, self.nf, self.beta, self.rho, self.tau, self.sc, self.h = q, qm, so, nf, beta, rho, tau, sc, h

    def start(self, V0, s20):
        self.C = np.array([[V0, 0.0], [0.0, self.beta ** 2]])
        self.s2 = s20
        self.t = 0

    def _between(self):
        # process noise (true q, modelled qm); bias AR(1); own fix every nf fusions
        self.C[0, 0] += self.q
        self.s2 += self.qm
        r = self.rho
        A = np.array([[1, 0], [0, r]])
        self.C = A @ self.C @ A.T + np.diag([0, (1 - r * r) * self.beta ** 2])
        self.t += 1
        if self.t % self.nf == 0:
            K = self.s2 / (self.s2 + self.so ** 2)
            A = np.array([[1 - K, 0], [0, 1]])
            self.C = A @ self.C @ A.T + np.diag([K * K * self.so ** 2, 0])
            self.s2 *= (1 - K)

    def fuse(self):
        """One claim fusion; returns the expected per-axis credit."""
        S0 = self.s2 + self.h ** 2
        before = elogn(self.C[0, 0], S0)
        K = self.s2 / (self.s2 + self.sc ** 2)
        A = np.array([[1 - K, K], [0, 1]])
        self.C = A @ self.C @ A.T + np.diag([K * K * self.tau ** 2, 0])
        self.s2 *= (1 - K)
        return elogn(self.C[0, 0], self.s2 + self.h ** 2) - before

    def silent_stationary(self, n=4000):
        self.start(self.beta ** 2, 4.0)
        Vs, ss = [], []
        for i in range(n):
            self._between()
            if i >= n - self.nf * 10:
                Vs.append(self.C[0, 0]); ss.append(self.s2)
        return float(np.mean(Vs)), float(np.mean(ss)), self.C[0, 0], self.s2

    def run(self, k, talk=True):
        """From the silent stationary state, k cycles with (talk) or without a fusion per cycle."""
        _, _, V0, s20 = self.silent_stationary()
        self.start(V0, s20)
        cred, P, V = [], [], []
        for _ in range(k):
            self._between()
            cred.append(2 * self.fuse() if talk else 0.0)   # both axes
            V.append(self.C[0, 0]); P.append(p_within_zero_mean(self.C[0, 0]))
        return np.array(cred), np.array(P), np.array(V)


def per_period(x, nf):
    """Trailing mean over one own-fix period (removes the fix-phase sawtooth; the first values average what exists)."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - nf)
    return (c[i] - c[lo]) / (i - lo)


def calibrate(target_V, target_s2, so, nf):
    """q, qm such that the silent stationary (period-mean) V and stated s^2 match D3 silent."""
    def f(x):
        q, qm = np.exp(x)
        t = Toy(q, qm, so, nf, 1.0, 1.0, 0.0, 1.0)
        V, s2, _, _ = t.silent_stationary(1500)
        return [math.log(V / target_V), math.log(s2 / target_s2)]
    sol = optimize.root(f, [0.0, -2.0])
    return tuple(np.exp(sol.x))


def main():
    sc = CAL["sigma_c_u_q25_50_75"][1]            # stated claim sd, 3.15u
    beta = CAL["claim_err_rms_per_axis_u"]         # actual claim error rms per axis, 5.24u
    s0 = CAL["s0_u_q25_50_75"][1]                  # receivers' stated spread at fusions, 1.53u
    tau = beta * math.sqrt(max(0.0, 1 - CAL["claim_err_autocorr_same_sender"]["50"]))   # fast component
    rho = CAL["claim_err_autocorr_same_sender"]["50"] ** 0.5     # ~2 fusions per 50 ticks (8000 / 327 ~ 25 ticks)
    kmed = CAL["fusions_per_receiver_q25_50_75"][1]
    # silent operating point: D3 silent, moving and confident (conf > 0.4), r1 probe: P(err < 5u) = 0.433, stated 2.07u
    P_sil = 0.433
    V_sil = EPS ** 2 / (-2 * math.log(1 - P_sil))
    s_sil = 2.07
    so, nf = 3.0, 16
    q, qm = calibrate(V_sil, s_sil ** 2, so, nf)
    out = {"inputs": dict(sigma_c=sc, beta=beta, s0=s0, tau=tau, rho_per_fusion=rho, k_median=kmed, h=H, eps=EPS,
                          P_silent=P_sil, V_silent=V_sil, s_silent=s_sil, sigma_fix=so, fix_every=nf, q=q, q_model=qm)}

    # Part A
    V0 = V_sil
    bs = np.linspace(0, 3, 61) * sc
    A1 = [one_step(b, tau, sc, s0, V0) for b in bs]
    out["A_one_step"] = {"b_over_sc": list(bs / sc), "credit": [a[0] for a in A1], "bstar_u": A1[0][1],
                         "bstar_over_sc": A1[0][1] / sc,
                         "credit_at_measured_b": one_step(CAL["claim_err_u_q25_50_75"][1], tau, sc, s0, V0)[0]}
    ks = np.unique(np.round(np.logspace(0, 3, 40)).astype(int))
    out["A_k_steps"] = {}
    for bb in (2.0, 4.5, 7.0):
        rows = [k_steps(bb, tau, sc, s0, V0, k) for k in ks]
        out["A_k_steps"]["b=%.1f" % bb] = {"k": ks.tolist(), "m": [r[0] for r in rows], "V": [r[1] for r in rows],
                                           "s2": [r[2] for r in rows], "P": [p_within(r[0], max(r[1], 1e-9)) for r in rows]}

    # Part B: dose response at the measured point
    K = int(2 * CAL["fusions_per_receiver_q25_50_75"][2])
    t = Toy(q, qm, so, nf, beta, rho, tau, sc)
    cred, P, V = t.run(K, True)
    _, P0, _ = Toy(q, qm, so, nf, beta, rho, tau, sc).run(K, False)
    P, P0 = per_period(P, nf), per_period(P0, nf)   # task values are fix-period means from here on
    out["B_dose"] = {"k": list(range(1, K + 1)), "credit": cred.tolist(), "cum_credit": np.cumsum(cred).tolist(),
                     "P_talk": P.tolist(), "P_silent": P0.tolist()}
    km = int(round(kmed))
    out["B_at_kmed"] = {"k": km, "cum_credit_nats": float(np.cumsum(cred)[km - 1]),
                        "mean_credit_per_fusion": float(cred[:km].mean()),
                        "frac_steps_positive": float((cred[:km] > 0).mean()),
                        "P_talk": float(P[km - 1]), "P_silent": float(P0[km - 1]), "task_delta": float(P[km - 1] - P0[km - 1])}
    # stationary per-fusion credit (last 10 periods)
    out["B_stationary"] = {"credit_per_fusion": float(cred[-10 * nf:].mean()), "task_delta": float(P[-1] - P0[-1])}

    # Part B: sign map over (beta / sigma_c, k)
    ratios = np.linspace(0.25, 3.0, 45)
    kk = np.unique(np.round(np.logspace(0, math.log10(1200), 45)).astype(int))
    cum = np.zeros((len(ratios), len(kk))); task = np.zeros_like(cum); last = np.zeros_like(cum)
    for i, r in enumerate(ratios):
        c, Pt, _ = Toy(q, qm, so, nf, r * sc, rho, tau * r * sc / beta, sc).run(kk[-1], True)
        _, Ps, _ = Toy(q, qm, so, nf, r * sc, rho, tau * r * sc / beta, sc).run(kk[-1], False)
        cc = np.cumsum(c)
        Pt, Ps = per_period(Pt, nf), per_period(Ps, nf)
        for j, k in enumerate(kk):
            cum[i, j] = cc[k - 1]
            last[i, j] = c[max(0, k - nf):k].mean()
            task[i, j] = Pt[k - 1] - Ps[k - 1]
    out["B_map"] = {"beta_over_sc": ratios.tolist(), "k": kk.tolist(), "cum_credit": cum.tolist(),
                    "recent_credit": last.tolist(), "task_delta": task.tolist(),
                    "measured": {"beta_over_sc": beta / sc, "k": kmed}}
    # controls at k = median: calibrated stated sd (sigma_c = beta) and uncorrelated bias (rho = 0)
    out["B_controls"] = {}
    for name, scc, rr in (("measured", sc, rho), ("calibrated", beta, rho), ("iid", sc, 0.0), ("calibrated_iid", beta, 0.0)):
        c, Pt, _ = Toy(q, qm, so, nf, beta, rr, tau, scc).run(km, True)
        _, Ps, _ = Toy(q, qm, so, nf, beta, rr, tau, scc).run(km, False)
        Pt, Ps = per_period(Pt, nf), per_period(Ps, nf)
        out["B_controls"][name] = {"sigma_c": scc, "rho": rr, "cum_credit": float(c.sum()), "task_delta": float(Pt[-1] - Ps[-1]),
                                   "P_talk": float(Pt[-1]), "P_silent": float(Ps[-1])}
    json.dump(out, open(os.path.join(RESULTS, "toy_model.json"), "w"), indent=1)
    s = {k: v for k, v in out.items() if k in ("inputs", "B_at_kmed", "B_stationary", "B_controls")}
    s["A"] = {k: out["A_one_step"][k] for k in ("bstar_u", "bstar_over_sc", "credit_at_measured_b")}
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
