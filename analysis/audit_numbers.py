"""Recompute every number the paper quotes (the macros in numbers.tex) from the harness cells; write results/audit.md.

Each entry: macro -> (recomputed tex string, source). The value in numbers.tex is parsed from the file and
compared as text after normalising spacing. Entries that are pure protocol facts are checked against a cell's args.
usage: python audit_numbers.py   (CPU, seconds)
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from paperlib import X, RESULTS, NUMBERS, p, last, series, mean_sd, paired, fmt_ci, fmt_ms, final_robots  # noqa

R10 = range(1, 11)
R30 = range(1, 31)
E = {}  # macro -> (recomputed, source, note)


def put(name, val, src, note=""):
    E[name] = (val, src, note)


# --- protocol
c = json.load(open(p("ev_01_oracle_seeds/evals/silent_r1.json")))
v2c = json.load(open(p("ev_01_oracle_seeds/evals/anchor_r0.json")))
put("nRobots", str(sum(len(a["pos"]) for a in v2c["final"])), "ev_01 anchor_r0.json (v2 seeds) final: robots over 4 arenas")
nr = [sum(len(a["pos"]) for a in json.load(open(p("ev_01_oracle_seeds/evals/silent_r%d.json" % r)))["final"]) for r in R30]
put("nRobotsReps", "%d--%d" % (min(nr), max(nr)), "ev_01 silent_r1-30 final: robots per replicate (mean %.0f)" % np.mean(nr))
put("nArenas", str(c["args"]["arenas"]), "ev_01 silent_r1.json args")
put("nTicks", str(c["args"]["ticks"]), "ev_01 silent_r1.json args")
allpos = np.concatenate([np.asarray(a["pos"]) for a in c["final"]])
put("arenaSide", "200", "positions clamp at +-%.2f (walls at +-100 less robot radius)" % np.abs(allpos).max())

# --- comparators
sil = series("ev_01_oracle_seeds/evals/silent_r{r}.json", R30)
put("oracleRten", "\\m{%s}" % fmt_ms(*mean_sd([sil[r] for r in R10])), "ev_01 silent_r1-10")
put("oracleRthirty", "\\m{%s}" % fmt_ms(*mean_sd(sil.values())), "ev_01 silent_r1-30 (n=%d)" % len(sil))
o7 = last(p("ev_01_oracle_seeds/evals/anchor_r0.json")); o1 = last(p("ev_03_comparators/evals/oracle_silent_f1.json"))
put("oracleVtwo", "\\m{%.3f / %.3f}" % (o7, o1), "ev_01 anchor_r0 (fs7), ev_03 oracle_silent_f1")
f7 = last(p("phase176_comm_ceiling/runs/oracle_f7.json")); f1 = last(p("phase176_comm_ceiling/runs/oracle_f1.json"))
put("frozenVtwo", "\\m{%.3f / %.3f}" % (f7, f1), "phase176_comm_ceiling runs/oracle_f7,f1 (--mode oracle)")
d3 = series("ev_04_d3_seeds/evals/d3silent_r{r}.json", R10)
put("cloneRten", "\\m{%s}" % fmt_ms(*mean_sd(d3.values())), "ev_04 d3silent_r1-10")
put("cloneMinusOracle", "\\m{%s}" % fmt_ci(paired(d3, sil)), "ev_04 d3silent - ev_01 silent, r1-10")

# --- claim 1
t7 = last(p("phase176_comm_ceiling/runs/ceilpos_f7.json")); t1 = last(p("phase176_comm_ceiling/runs/ceilpos_f1.json"))
put("truthVtwo", "\\m{%.3f / %.3f}" % (t7, t1), "phase176_comm_ceiling runs/ceilpos_f7,f1")
cal = series("ev_02_calib_ceiling/evals/calib_r{r}.json", R10)
cala = series("ev_02_calib_ceiling/evals/calibarr_r{r}.json", R10)
pc = paired(cal, sil)
put("calibGain", "\\m{%s}" % fmt_ci(pc), "ev_02 calib - ev_01 silent r1-10 (wins %d/%d)" % (pc["wins"], pc["n"]))
put("calibArrivedGain", "\\m{%+.3f}" % paired(cala, sil)["diff"], "ev_02 calibarr - ev_01 silent r1-10")

# --- claim 2
hon = series("ev_06_credit_gate/evals/d3_honest_r{r}.json", R10)
ph = paired(hon, d3)
put("honestHarm", "\\m{%s}" % fmt_ci(ph), "ev_06 d3_honest - ev_04 d3silent r1-10 (neg %d/%d)" % (ph["n"] - ph["wins"], ph["n"]))
ra = json.load(open(p("ev_03_comparators/report_arm.json")))
key = "believed_within_2p5_truly_within_5"
put("cloneConfTrue", "%d\\%%" % round(100 * ra["d3_silent"][key]), "ev_03 report_arm.json d3_silent (v2 fs7+fs1)")
put("cloneConfTrueBeacons", "%d\\%%" % round(100 * ra["d3_honest"][key]), "ev_03 report_arm.json d3_honest")
put("oracleConfTrue", "%d\\%%" % round(100 * ra["oracle_sil"][key]), "ev_03 report_arm.json oracle_sil")
_pa = json.load(open(os.path.join(RESULTS, "pa_results.json")))["arms"]
put("cloneConfTrueCPU", "%d\\%%" % round(100 * _pa["d3_silent"]["conf_stops_truly_5"]), "pa_results d3_silent conf_stops_truly_5 (CPU r1-30 pooled)")
put("oracleConfTrueCPU", "%d\\%%" % round(100 * _pa["o_silent"]["conf_stops_truly_5"]), "pa_results o_silent conf_stops_truly_5 (CPU r1-30 pooled)")
put("cloneConfTrueBeaconsCPU", "%d\\%%" % round(100 * _pa["d3_honest"]["conf_stops_truly_5"]), "pa_results d3_honest conf_stops_truly_5 (CPU r1-30 pooled)")
arr = series("ev_01_oracle_seeds/evals/arrived_r{r}.json", R30)
put("arrivedVsSilent", "\\m{%s}" % fmt_ci(paired(arr, sil)), "ev_01 arrived - silent r1-30")

# Table I (r1-10 means, paired vs the silent comparator of the same family)
R = lambda d: "\\m{%.3f}" % mean_sd([d[r] for r in sorted(d) if r <= 10])[0]
put("tabSilentOracle", R(sil), "ev_01 silent r1-10 mean")
put("tabSilentClone", R(d3), "ev_04 d3silent r1-10 mean")
put("tabHonest", R(hon), "ev_06 d3_honest r1-10 mean")
put("tabHonestWins", "%d/%d" % (ph["wins"], ph["n"]), "ev_06 d3_honest - ev_04 d3silent: replicates with a positive difference")
arr10 = {r: arr[r] for r in R10}
pa10 = paired(arr10, sil)
put("tabArrived", R(arr), "ev_01 arrived r1-10 mean")
put("arrivedVsSilentRten", "\\m{%s}" % fmt_ci(pa10), "ev_01 arrived - silent r1-10")
put("tabArrivedWins", "%d/%d" % (pa10["wins"], pa10["n"]), "ev_01 arrived - silent r1-10 wins")
pa30 = paired(arr, sil)
put("arrivedWinsRthirty", "%d/%d" % (pa30["wins"], pa30["n"]), "ev_01 arrived - silent r1-30 wins")
put("tabCalib", R(cal), "ev_02 calib r1-10 mean")
put("tabCalibWins", "%d/%d" % (pc["wins"], pc["n"]), "ev_02 calib - ev_01 silent wins")
r2a_ = series("ev_05_r2_ckpts/evals/r2a_it30_r{r}.json", R10)
pr2a = paired(r2a_, d3)
put("tabRtwoa", "\\m{%.3f}" % pr2a["arm"][0], "ev_05 r2a_it30 r1,3,5 mean (n=%d)" % pr2a["n"])
put("tabRtwoaWins", "%d/%d" % (pr2a["wins"], pr2a["n"]), "ev_05 r2a - ev_04 d3silent wins")
t3m = series("rl_04_t3/evals/t3m_it30_silent_r{r}.json", R10)
put("TthreeM", "\\m{%s}" % fmt_ci(paired(t3m, d3)), "rl_04_t3 t3m_it30_silent r1-10 - ev_04 d3silent")

# --- claim 3
g = json.load(open(p("ev_06_credit_gate/analysis.json")))
put("nCredits", {9: "nine"}.get(len(g["gate"]), str(len(g["gate"]))), "ev_06 analysis.json gate (%d candidates)" % len(g["gate"]))
pol = [k for k in g["summary"] if k != "d3_talk"]  # d3_talk excluded from the gate (ev_06 README)
put("nPolicies", {6: "six"}.get(len(pol), str(len(pol))), "ev_06 analysis.json summary minus d3_talk: %s" % ", ".join(pol))
rho = {k: v["spearman"] for k, v in g["gate"].items()}
put("bestRho", "%.2f" % max(rho.values()), "ev_06 gate, max spearman (%s)" % max(rho, key=rho.get))
put("dpRho", "%.2f" % rho["dp5"], "ev_06 gate dp5")
put("loglikRho", "%.2f" % rho["loglik_all"], "ev_06 gate loglik_all")
put("loglikHonest", "\\m{%+.1f}" % g["summary"]["d3_honest"]["total_loglik_all"], "ev_06 summary d3_honest total_loglik_all")
put("loglikHonestMoving", "\\m{%+.1f}" % g["summary"]["d3_honest"]["total_loglik"], "ev_06 summary d3_honest total_loglik (moving receivers)")
put("fusHonest", "%d" % round(g["summary"]["d3_honest"]["fused_per_robot"]), "ev_06 summary d3_honest fused_per_robot (GPU)")
put("fusTrained", "%d" % round(g["summary"]["r2a"]["fused_per_robot"]), "ev_06 summary r2a fused_per_robot (GPU)")
put("trainedPerFusion", "\\m{%+.2f}" % g["summary"]["r2a"]["mean_loglik_all"], "ev_06 summary r2a mean_loglik_all (all fusions)")
r2a = series("ev_05_r2_ckpts/evals/r2a_it30_r{r}.json", R10)
put("RtwoaHarm", "\\m{%s}" % fmt_ci(paired(r2a, d3)), "ev_05 r2a_it30_r1,3,5 - ev_04 d3silent")
r2b = series("ev_05_r2_ckpts/evals/r2b_it30_r{r}.json", R10)
put("RtwobNull", "\\m{%s}" % fmt_ci(paired(r2b, d3)), "ev_05 r2b_it30 r1-10 - ev_04 d3silent")

rc = json.load(open(os.path.join(RESULTS, "r2_curves.json")))["r2a_s1"]["credit"]
put("RtwoaCreditEp", "\\m{%s}" % ", ".join("%+.3f" % np.mean(rc[i:i + 8]) for i in range(0, len(rc), 8)),
    "rl_02_r2 r2a_s1 tb reward/info_reward_per_credit, means of 8-iteration episodes (paper/data/r2_curves.json)")

# --- claim 4
h = json.load(open(p("ev_07_harm_path/harm.json")))
t = h["talking"]
put("nStops", str(t["stops"]), "ev_07 harm.json talking.stops")
put("wrongAfterFusion", "%d\\%%" % round(100 * t["wrong_stop_rate_preceded"][0]), "ev_07 harm.json wrong_stop_rate_preceded")
put("wrongOther", "%d\\%%" % round(100 * t["wrong_stop_rate_not_preceded"][0]), "ev_07 harm.json wrong_stop_rate_not_preceded")
put("wrongSilent", "%d\\%%" % round(100 * h["silent"]["wrong_stop_rate_all"][0]), "ev_07 harm.json silent")
dw = t.get("dose_wrong_rate", {})
put("nFusions", "%dk" % round(t["fusions"] / 1000), "ev_07 harm.json talking.fusions (%d)" % t["fusions"])
put("spreadShare", "%.2f\\%%" % (100 * t["B1_pos_ll_from_spread_frac"]), "ev_07 harm.json talking.B1_pos_ll_from_spread_frac")
put("claimBias", "%.1f" % t["claim_err_median"], "ev_07 harm.json talking.claim_err_median")
put("wrongNoFusions", "%d\\%%" % round(100 * dw["0"][0]), "ev_07 harm.json dose_wrong_rate['0'] (n=%d)" % dw["0"][1])
w31 = (dw["31-300"][0] * dw["31-300"][1] + dw["301+"][0] * dw["301+"][1]) / (dw["31-300"][1] + dw["301+"][1])
put("wrongManyFusions", "%d\\%%" % round(100 * w31), "ev_07 harm.json dose 31-300 and 301+ pooled (%.3f)" % w31)

# --- claim 5
p5 = series("ev_09_teacher_ladder/evals/P5_r{r}.json", R10)
put("Pfive", "\\m{%s}" % fmt_ms(*mean_sd(p5.values())), "ev_09 P5_r1-10")
put("PfiveMinusClone", "\\m{%s}" % fmt_ci(paired(p5, d3)), "ev_09 P5 - ev_04 d3silent r1-10")
for T, mac in (("T1", "Tone"), ("T2", "Ttwo"), ("T3", "Tthree"), ("T4", "Tfour"), ("T6", "Tsix")):
    s = series("ev_09_teacher_ladder/evals/%s_r{r}.json" % T, R10)
    put(mac, "\\m{%s}" % fmt_ci(paired(s, d3)), "ev_09 %s_r1-10 - ev_04 d3silent" % T)
import torch
vb = torch.load(p("tensorboard_runs/run_20261019_123410/actor_final.pt"),
                map_location="cpu", weights_only=False)["actor"]["head_msg.bias"][6].item()
put("vetoMove", "%.3f" % (vb - 0.5), "phase174 t2ax: tensorboard_runs/run_20261019_123410/actor_final.pt head_msg.bias[6] = %.4f, init 0.50" % vb)
for T, n in (("T4", "TfourParams"),):
    a = torch.load(p("pp_03_teacher_ladder/runs/%s/actor.pt" % T), map_location="cpu", weights_only=False)["actor"]
    put(n, "{:,}".format(sum(v.numel() for v in a.values())), "pp_03 runs/%s/actor.pt (sum of tensor sizes)" % T)
_wa = [last(p("phase174_t2/T2_final_600_fs%d.json" % f)) - last(p("phase174_t2/T2_t2afinal_600_fs%d.json" % f)) for f in (7, 1)]
put("wholeActorDrop", "\\m{%+.2f}" % np.mean(_wa), "phase174_t2 T2 v1 (whole actor) - T2a (= T1-fixed, bit-identical), fs7/fs1 mean of %s" % [round(x, 3) for x in _wa])
put("kOneBCStart", "%.3f" % last(p("rl_05_kick/evals/bc_w96_step15000_mode_a1_f7.json")), "rl_05_kick bc_w96 step15000 mode a1f7 (BC start of k1r2/k1r3)")
put("kOneClone", "%.3f" % last(p("rl_04_t3/evals/t3_start_silent_a1f7.json")), "rl_04_t3 t3_start_silent_a1f7 (D3 silenced, same 1-arena cell)")
put("kOneBest", "%.3f" % last(p("rl_05_kick/evals/k1r3_w96_seed1_it30_mode_a1_f7.json")), "rl_05_kick k1r3 it30 mode a1f7")
meds = []
for it in (5, 10, 15, 20):
    f = p("rl_03_t2/evals/t2_it%d_mode_a1_f7.json" % it)
    meds.append(np.median([r[0] for r in final_robots(f)]))
for it in (10, 20):
    meds.append(np.median([r[0] for r in final_robots(p("rl_02_r2/evals/r3_it%d_a1_f7.json" % it))]))
put("scratchErr", "%d--%d" % (round(min(meds)), round(max(meds))), "rl_03_t2 t2_it5-20_mode_a1_f7 + rl_02_r2 r3_it10,20_a1_f7, median true error (u): %s" % [round(m, 1) for m in meds])


# --- CPU cells (pa_*; every pair CPU vs CPU)
C8 = "pa_08_cpu_comparators/evals/"
osC = series(C8 + "o_silent_r{r}.json", R10)
d3sC = series(C8 + "d3_silent_r{r}.json", R10)
d3hC = series(C8 + "d3_honest_r{r}.json", R10)
osC30 = series(C8 + "o_silent_r{r}.json", R30)
d3sC30 = series(C8 + "d3_silent_r{r}.json", R30)
d3hC30 = series(C8 + "d3_honest_r{r}.json", R30)
cp = series("pa_02_truth_ceiling/evals/ceilpos_r{r}.json", R30)
put("truthRthirty", "\\m{%s}" % fmt_ms(*mean_sd(cp.values())), "pa_02 ceilpos_r1-30 (CPU, n=%d)" % len(cp))
pc = paired(cp, osC30)
put("truthGainRthirty", "\\m{%s}" % fmt_ci(pc), "pa_02 ceilpos - pa_08 o_silent r1-30")
put("truthWinsRthirty", "%d/%d" % (pc["wins"], pc["n"]), "pa_02 ceilpos - pa_08 o_silent r1-30 wins")
put("truthGainRten", "\\m{%s}" % fmt_ci(paired(series("pa_02_truth_ceiling/evals/ceilpos_r{r}.json", R10), osC)), "pa_02 ceilpos - pa_08 o_silent r1-10")
put("truthHeadGainRten", "\\m{%s}" % fmt_ci(paired(series("pa_02_truth_ceiling/evals/ceilph_r{r}.json", R10), osC)), "pa_02 ceilph (position claims + receiver heading re-anchoring from consecutive fixes) - pa_08 o_silent r1-10")
put("oracleCPURthirty", "\\m{%s}" % fmt_ms(*mean_sd(osC30.values())), "pa_08 o_silent_r1-30 (CPU)")
put("oracleCPUMinusCUDA", "\\m{%s}" % fmt_ci(paired(osC30, series("ev_01_oracle_seeds/evals/silent_r{r}.json", R30))), "pa_08 o_silent - ev_01 silent r1-30 (CPU - CUDA)")
put("honestHarmCPUthirty", "\\m{%s}" % fmt_ci(paired(d3hC30, d3sC30)), "pa_08 d3_honest - d3_silent r1-30 (CPU)")
_ph = paired(d3hC30, d3sC30)
put("honestHarmCPUthirtyWins", "%d/%d" % (_ph["wins"], _ph["n"]), "pa_08 d3_honest - d3_silent r1-30 wins")
put("cloneMinusOracleCPUthirty", "\\m{%s}" % fmt_ci(paired(d3sC30, osC30)), "pa_08 d3_silent - o_silent r1-30 (CPU)")
_pcal = paired(series("pa_05_headline_r30/evals/calib_r{r}.json", R30), osC30)
put("calibGainCPUthirty", "\\m{%s}" % fmt_ci(_pcal), "pa_05 calib - pa_08 o_silent r1-30 (CPU)")
put("calibWinsCPUthirty", "%d/%d" % (_pcal["wins"], _pcal["n"]), "pa_05 calib - pa_08 o_silent r1-30 wins")
put("honestHarmCPU", "\\m{%s}" % fmt_ci(paired(d3hC, d3sC)), "pa_08 d3_honest - d3_silent r1-10 (CPU)")
put("cloneMinusOracleCPU", "\\m{%s}" % fmt_ci(paired(d3sC, osC)), "pa_08 d3_silent - o_silent r1-10 (CPU)")
put("honestTwentyUCPU", "\\m{%s}" % fmt_ci(paired(series(C8 + "d3_honest_r{r}.json", R10, "settled_20"),
                                                 series(C8 + "d3_silent_r{r}.json", R10, "settled_20"))), "pa_08 honest - silent, settled_20, CPU")
_p20 = paired(series(C8 + "d3_honest_r{r}.json", R30, "settled_20"), series(C8 + "d3_silent_r{r}.json", R30, "settled_20"))
put("honestTwentyUCPUthirty", "\\m{%s}" % fmt_ci(_p20), "pa_08 d3_honest - d3_silent, settled_20, CPU r1-30")
put("honestTwentyUCPUthirtyWins", "%d/%d" % (_p20["wins"], _p20["n"]), "pa_08 d3_honest - d3_silent, settled_20, CPU r1-30 wins")
_h10 = series("ev_06_credit_gate/evals/d3_honest_r{r}.json", R10, "settled_10")
_h20 = series("ev_06_credit_gate/evals/d3_honest_r{r}.json", R10, "settled_20")
_s10 = series("ev_04_d3_seeds/evals/d3silent_r{r}.json", R10, "settled_10")
_s20 = series("ev_04_d3_seeds/evals/d3silent_r{r}.json", R10, "settled_20")
if _h10 and _s10:
    put("honestTenU", "\\m{%s}" % fmt_ci(paired(_h10, _s10)), "ev_06 d3_honest - ev_04 d3silent, settled_10 (CUDA)")
    put("honestTwentyU", "\\m{%s}" % fmt_ci(paired(_h20, _s20)), "ev_06 d3_honest - ev_04 d3silent, settled_20 (CUDA)")
C3 = "pa_03_receiver_safety/evals/"
two = series(C3 + "d3_honest_two_agree_r{r}.json", R10)
pt = paired(two, d3hC)
put("safeTwoVsSilent", "\\m{%s}" % fmt_ci(paired(two, d3sC)), "pa_03 d3_honest_two_agree - pa_08 d3_silent r1-10")
put("safeTwoVsHonest", "\\m{%s}" % fmt_ci(pt), "pa_03 d3_honest_two_agree - pa_08 d3_honest r1-10")
put("safeTwoWins", "%d/%d" % (pt["wins"], pt["n"]), "two_agree - honest wins")
put("safeSkipVsSilent", "\\m{%s}" % fmt_ci(paired(series(C3 + "d3_honest_skip_confident_r{r}.json", R10), d3sC)), "pa_03 skip_confident - d3_silent")
put("safeCapVsSilent", "\\m{%s}" % fmt_ci(paired(series(C3 + "d3_honest_cap_shift_r{r}.json", R10), d3sC)), "pa_03 cap_shift - d3_silent")
put("safeArrTwoVsSilent", "\\m{%s}" % fmt_ci(paired(series(C3 + "o_arrived_two_agree_r{r}.json", R10), osC)), "pa_03 o_arrived_two_agree - pa_08 o_silent")
C4 = "pa_04_fusion_variants/evals/"
put("safeBiasVsSilent", "\\m{%s}" % fmt_ci(paired(series(C4 + "d3_honest_bias_floor_r{r}.json", R10), d3sC)), "pa_04 bias_floor - d3_silent")
put("safeCIVsSilent", "\\m{%s}" % fmt_ci(paired(series(C4 + "d3_honest_ci_r{r}.json", R10), d3sC)), "pa_04 ci - d3_silent")
put("safeBiasTwentyU", "\\m{%s}" % fmt_ci(paired(series(C4 + "d3_honest_bias_floor_r{r}.json", R10, "settled_20"), series(C8 + "d3_silent_r{r}.json", R10, "settled_20"))), "pa_04 bias_floor - d3_silent, 20u")
put("safeArrBiasVsSilent", "\\m{%s}" % fmt_ci(paired(series(C4 + "o_arrived_bias_floor_r{r}.json", R10), osC)), "pa_04 o_arrived_bias_floor - o_silent")
_it = series("pa_06_r2a_vs_start/evals/r2a_it30_r{r}.json", R10); _st = series("pa_06_r2a_vs_start/evals/r2a_start_r{r}.json", R10)
put("RtwoaVsStart", "\\m{%s}" % fmt_ci(paired(_it, _st)), "pa_06 r2a_it30 - r2a_start r1-10 (CPU)")
put("RtwoaStartVsSilent", "\\m{%s}" % fmt_ci(paired(_st, d3sC)), "pa_06 r2a_start - pa_08 d3_silent r1-10 (CPU)")
put("calibGainCPU", "\\m{%s}" % fmt_ci(paired(series("pa_05_headline_r30/evals/calib_r{r}.json", R10), osC)), "pa_05 calib - pa_08 o_silent r1-10 (CPU)")
# --- pb_01: listen once (one fused claim per sender)
C1 = "pb_01_listen_once/evals/"
_o = {k: series(C1 + "once_r{r}.json", R10, "settled_%d" % k) for k in (5, 10, 20)}
_sl = {k: series(C8 + "d3_silent_r{r}.json", R10, "settled_%d" % k) for k in (10, 20)}
_dd = {k: series(C1 + "once_deaf_r{r}.json", R10, "settled_%d" % k) for k in (5, 10)}
_po = paired(_o[5], d3hC)
put("onceVsSilent", "\\m{%s}" % fmt_ci(paired(_o[5], d3sC)), "pb_01 once - pa_08 d3_silent r1-10")
put("onceVsHonest", "\\m{%s}" % fmt_ci(_po), "pb_01 once - pa_08 d3_honest r1-10")
put("onceWins", "%d/%d" % (_po["wins"], _po["n"]), "pb_01 once - honest wins")
put("onceTenU", "\\m{%s}" % fmt_ci(paired(_o[10], _sl[10])), "pb_01 once - d3_silent, 10u")
put("onceTwentyU", "\\m{%s}" % fmt_ci(paired(_o[20], _sl[20])), "pb_01 once - d3_silent, 20u")
put("onceDeafVsSilent", "\\m{%s}" % fmt_ci(paired(_dd[5], d3sC)), "pb_01 once_deaf - d3_silent")
put("onceDeafMinusOnce", "\\m{%s}" % fmt_ci(paired(_dd[5], _o[5])), "pb_01 once_deaf - once")
put("onceAgainVsSilent", "\\m{%s}" % fmt_ci(paired(series(C1 + "every400_r{r}.json", R10), d3sC)), "pb_01 every400 - d3_silent")
# --- pb_02: 200 robots per arena; pb_03: aligned errors of neighbours
C2 = "pb_02_density200/evals/"
_n = {(n, a): series(C2 + "%s_%s_r{r}.json" % (n, a), R10) for n in ("n200", "n50") for a in ("silent", "honest", "once", "two_agree")}
put("denseSilent", "%.3f" % mean_sd(_n["n200", "silent"].values())[0], "pb_02 n200 silent r1-10, settled<5u")
for _k, _a in (("Honest", "honest"), ("Once", "once"), ("Two", "two_agree")):
    put("dense%sVsSilent" % _k, "\\m{%s}" % fmt_ci(paired(_n["n200", _a], _n["n200", "silent"])), "pb_02 n200 %s - silent r1-10" % _a)
for _k, _a in (("Honest", "honest"), ("Once", "once")):
    put("sparse%sVsSilent" % _k, "\\m{%s}" % fmt_ci(paired(_n["n50", _a], _n["n50", "silent"])), "pb_02 n50 %s - silent r1-10 (same drawings)" % _a)
for _k, _a in (("Once", "once"), ("Two", "two_agree")):
    put("dense%sTenU" % _k, "\\m{%s}" % fmt_ci(paired(series(C2 + "n200_%s_r{r}.json" % _a, R10, "settled_10"), series(C2 + "n200_silent_r{r}.json", R10, "settled_10"))), "pb_02 n200 %s - silent, 10u" % _a)
_al = json.load(open(p("pb_03_copied_errors/alignment.json")))
def _ser(n, a, m):
    return {r: _al["%s_%s_r%d" % (n, a, r)][m] for r in R10 if "%s_%s_r%d" % (n, a, r) in _al}
for _k, _a in (("Silent", "silent"), ("Once", "once"), ("Honest", "honest")):
    put("align%s" % _k, "%.2f / %.2f" % (mean_sd(_ser("n200", _a, "near").values())[0], mean_sd(_ser("n50", _a, "near").values())[0]), "pb_03 near-pair mean cosine, %s, 200 (r1-5) / 50 (r1-10) robots" % _a)
for _k, _a in (("Once", "once"), ("Honest", "honest")):
    for _w, _z in (("Dense", "n200"), ("Sparse", "n50")):
        put("align%s%s" % (_k, _w), "\\m{%s}" % fmt_ci(paired(_ser(_z, _a, "near"), _ser(_z, "silent", "near")), 2), "pb_03 near-pair cosine, %s %s - silent" % (_z, _a))
put("alignFarMax", "%.2f" % max(abs(mean_sd(_ser(n, a, "far").values())[0]) for n in ("n200", "n50") for a in ("silent", "once", "honest")), "pb_03 pairs > 30u apart: largest arm mean |cosine|")
put("sourceCount", "%.1f" % mean_sd(_ser("n200", "once", "nsend").values())[0], "pb_03 n200 once: senders per receiver with >= 4 senders")
put("sourceRatio", "%.2f" % mean_sd(_ser("n200", "once", "ratio").values())[0], "pb_03 n200 once: |mean e|^2 / mean |e|^2 over a receiver's senders")
put("sourceIndep", "%.2f" % mean_sd(_ser("n200", "once", "indep").values())[0], "same, if the senders were independent (mean 1/n)")
_it = series("pa_06_r2a_vs_start/evals/r2a_it30_r{r}.json", R10); _st = series("pa_06_r2a_vs_start/evals/r2a_start_r{r}.json", R10)
put("RtwoaVsStart", "\\m{%s}" % fmt_ci(paired(_it, _st)), "pa_06 r2a_it30 - r2a_start r1-10 (CPU)")
put("RtwoaStartVsSilent", "\\m{%s}" % fmt_ci(paired(_st, d3sC)), "pa_06 r2a_start - pa_08 d3_silent r1-10 (CPU)")
put("calibGainCPU", "\\m{%s}" % fmt_ci(paired(series("pa_05_headline_r30/evals/calib_r{r}.json", R10), osC)), "pa_05 calib - pa_08 o_silent r1-10 (CPU)")
import analyze_cells as analyze_pa  # noqa
fH = analyze_pa.fusions_per_robot(C8 + "d3_honest_r{r}.json", sorted(d3hC))
fT = analyze_pa.fusions_per_robot(C3 + "d3_honest_two_agree_r{r}.json", sorted(two))
put("onceFus", "%.1f" % analyze_pa.fusions_per_robot(C1 + "once_r{r}.json", sorted(_o[5])), "pb_01 once probes: fusions per robot")
_ev = []
for _r in R10:
    _z = np.load(p(C1 + "once_r%d.probe.npz" % _r)); _f = list(_z["event_fields"]); _e = _z["events"]
    _ev.append(_e[(_e[:, _f.index("fused")] > 0.5) & (_e[:, _f.index("stopped")] < 0.5)][:, [_f.index("err0"), _f.index("err1")]])
_ev = np.concatenate(_ev)
put("onceErrBefore", "%.1f" % np.median(_ev[:, 0]), "pb_01 once probes: receiver error before the one fusion, median u (n=%d)" % len(_ev))
put("onceErrAfter", "%.1f" % np.median(_ev[:, 1]), "same, after")
put("onceImproved", "%.0f\\%%" % (100 * (_ev[:, 1] < _ev[:, 0]).mean()), "same, share that lowered the error")
put("safeHonestFus", "%.0f" % fH, "pa_08 d3_honest probes: fusions into moving receivers per robot")
put("safeTwoFus", "%.0f" % fT, "pa_03 two_agree probes: fusions per robot (ratio %.1fx)" % (fH / fT))
put("safetyResult", "\\texttt{two\\_agree} restores silent parity (\\safeTwoVsSilent{} vs D3 silent; \\safeTwoVsHonest{}, \\safeTwoWins{} vs honest) by fusing $%d\\times$ less; no variant, including bias-floored (\\safeBiasVsSilent) and covariance-intersection fusion (\\safeCIVsSilent), beats silent at 5u" % round(fH / fT),
    "composite of the safe* macros; 'no variant beats silent' checked: every variant's 5u CI upper bound vs silent is %s" % (["%.3f" % paired(series(C3 + "d3_honest_%s_r{r}.json" % v, R10), d3sC)["hi"] for v in ("skip_confident", "cap_shift", "two_agree")] + ["%.3f" % paired(series(C4 + "d3_honest_%s_r{r}.json" % v, R10), d3sC)["hi"] for v in ("bias_floor", "ci")]))

# --- Claim 4: toy model (pure numpy; paper/data/toy_model.json, toy_calibration.json)
_tm = json.load(open(os.path.join(RESULTS, "toy_model.json")))
_tc = json.load(open(os.path.join(RESULTS, "toy_calibration.json")))
put("toySigmaC", "%.2f" % _tc["sigma_c_u_q25_50_75"][1], "toy_calibration sigma_c median")
put("toyBetaSigma", "%.2f" % _tm["B_map"]["measured"]["beta_over_sc"], "toy_model B_map measured beta/sigma_c")
put("toyAutocorr", "%.2f" % _tc["claim_err_autocorr_same_sender"]["200"], "toy_calibration autocorr lag 200")
put("toyKmed", "%.0f" % np.floor(_tc["fusions_per_receiver_q25_50_75"][1] + 0.5), "toy_calibration fusions per receiver median")
put("toyBstar", "%.1f" % _tm["A_one_step"]["bstar_u"], "toy_model A_one_step bstar_u")
put("toyCredit", "\\m{%+.1f}" % _tm["B_at_kmed"]["cum_credit_nats"], "toy_model B_at_kmed cum_credit_nats")
put("toyTask", "\\m{%+.3f}" % _tm["B_at_kmed"]["task_delta"], "toy_model B_at_kmed task_delta")
put("toyHonestSdTask", "\\m{%+.3f}" % _tm["B_controls"]["calibrated"]["task_delta"], "toy_model B_controls calibrated (honest sd)")
put("toyIidTask", "\\m{%+.2f}" % _tm["B_controls"]["iid"]["task_delta"], "toy_model B_controls iid")
_k = np.array(_tm["B_map"]["k"]); _b = np.array(_tm["B_map"]["beta_over_sc"]); _j = int(np.argmin(abs(_k - 327)))
_bd = _b[(np.array(_tm["B_map"]["cum_credit"])[:, _j] > 0) & (np.array(_tm["B_map"]["task_delta"])[:, _j] < 0)]
put("toyBand", "%.2f--%.2f" % (_bd.min(), _bd.max()), "toy_model B_map: credit>0 & task<0 at k=%d (grid)" % _k[_j])
# --- Can a robot tell when its own estimate is wrong? (ev_11_two_filters, silent D3 CPU r1-3, offline replays)
_t = json.load(open(p("ev_11_two_filters/trust.json")))
_h = json.load(open(p("ev_11_two_filters/trust_hq.json")))["scales"]
put("trustNstops", "%d" % _t["n_stops"], "ev_11 trust.json n_stops (robots stopped at tick 8000, r1-3)")
put("trustWrongFrac", "%d\\%%" % round(100 * _t["wrong_frac"]), "ev_11 trust.json wrong_frac (>5u from target)")
put("trustConfAUC", "%.2f" % _t["auc_conf_at_stop"], "ev_11 trust.json auc_conf_at_stop (conf higher for wrong stops; 0.5 = chance)")
put("trustTimeAUC", "%.2f" % _t["auc_time_since_reading"], "ev_11 trust.json auc_time_since_reading")
put("trustSecondAUC", "%.2f--%.2f" % (_t["auc_second_filter_min"], _t["auc_second_filter_max"]), "ev_11 trust.json auc_second_filter min/max over 7 variants")
put("trustVisits", "%.0f" % _t["median_evidence_blocks"], "ev_11 trust.json median_evidence_blocks (wall/seed visits before the stop)")
put("trustConfHigh", "%d/%d" % (_t["conf99_wrong"], _t["conf99_n"]), "ev_11 trust.json conf99_wrong/conf99_n (conf >= 0.99 at the stop)")
put("trustWrongErrLast", "%.1f" % _t["wrong_err_last_reading"], "ev_11 trust.json wrong_err_last_reading (u, median)")
put("trustWrongErrStop", "%.1f" % _t["wrong_err_stop"], "ev_11 trust.json wrong_err_stop (u, median)")
put("trustRightErr", "%.1f" % _t["right_err_stop"], "ev_11 trust.json right_err_stop (u, median; last reading %.1f)" % _t["right_err_last_reading"])
put("trustAlreadyOff", "%d\\%%" % round(100 * _t["wrong_already_off_frac"]), "ev_11 trust.json wrong_already_off_frac (>5u at last reading)")
put("trustWrongHeadLast", "%.1f" % _t["wrong_head_last_reading"], "ev_11 trust.json wrong_head_last_reading (deg, median)")
put("trustWrongHeadStop", "%.1f" % _t["wrong_head_stop"], "ev_11 trust.json wrong_head_stop (deg, median)")
put("trustRightHeadStop", "%.1f" % _t["right_head_stop"], "ev_11 trust.json right_head_stop (deg, median; last reading %.1f)" % _t["right_head_last_reading"])
put("trustWrongBlind", "%.0f" % _t["wrong_blind_path"], "ev_11 trust.json wrong_blind_path (u driven since last reading, median)")
put("trustRightBlind", "%.0f" % _t["right_blind_path"], "ev_11 trust.json right_blind_path")
put("headQAUC", "%.2f" % max(v["auc_low_conf"] for v in _h.values()), "ev_11 trust_hq.json max auc_low_conf over h in %s" % sorted(_h))
put("headQRightCost", "%d\\%%" % round(100 * _h["0.002"]["right_below_085"]), "ev_11 trust_hq.json h=0.002 right_below_085")
put("headQWrongFlag", "%d\\%%" % round(100 * _h["0.002"]["wrong_below_085"]), "ev_11 trust_hq.json h=0.002 wrong_below_085")
put("headQErrZero", "%.1f" % _h["0"]["median_err"], "ev_11 trust_hq.json h=0 median_err (u)")
put("headQErr", "%.1f" % _h["0.002"]["median_err"], "ev_11 trust_hq.json h=0.002 median_err (u)")


def norm(x):
    return re.sub(r"\s+", "", x.replace("\\ ", "").replace("\\m{", "{"))


def tex_macros(path):
    out = {}
    for line in open(path):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*(%.*)?$", line.strip())
        if m:
            body, depth, i = m.group(2), 0, 0
            out[m.group(1)] = body
    return out


if __name__ == "__main__":
    tex = tex_macros(NUMBERS)
    rows, bad = [], 0
    for k, (v, src, note) in E.items():
        have = tex.get(k)
        if have is None:
            st = "NEW (not in numbers.tex)"
        elif "\\pending" in have:
            st = "PENDING"
        else:
            st = "OK" if norm(have) == norm(v) else "FIX"
        bad += st == "FIX"
        rows.append((k, have, v, src, st))
    for k in tex:
        if k not in E and k != "m":
            rows.append((k, tex[k], "--", "not recomputed", "UNCHECKED"))
    md = ["# audit.md: every macro in numbers.tex recomputed from its source JSON",
          "", "Written by `analysis/audit_numbers.py`. OK = matches; FIX = the value in numbers.tex differs from the recomputed one;",
          "PENDING = gap experiment; values compared as text after removing spacing.", "",
          "| macro | numbers.tex | recomputed | source | status |", "|---|---|---|---|---|"]
    for k, h_, v, src, st in rows:
        md.append("| `%s` | `%s` | `%s` | %s | %s |" % (k, h_, v, src.replace("|", "/"), st))
    open(os.path.join(RESULTS, "audit.md"), "w").write("\n".join(md) + "\n")
    for r in rows:
        if r[4] != "OK":
            print(r)
    print("FIX:", bad, " rows:", len(rows))
