# audit.md: every macro in numbers.tex recomputed from its source JSON

Written by `analysis/audit_numbers.py`. OK = matches; FIX = the value in numbers.tex differs from the recomputed one;
PENDING = gap experiment; values compared as text after removing spacing.

| macro | numbers.tex | recomputed | source | status |
|---|---|---|---|---|
| `nRobots` | `187` | `187` | ev_01 anchor_r0.json (v2 seeds) final: robots over 4 arenas | OK |
| `nRobotsReps` | `175--226` | `175--226` | ev_01 silent_r1-30 final: robots per replicate (mean 203) | OK |
| `nArenas` | `4` | `4` | ev_01 silent_r1.json args | OK |
| `nTicks` | `8000` | `8000` | ev_01 silent_r1.json args | OK |
| `arenaSide` | `200` | `200` | positions clamp at +-97.87 (walls at +-100 less robot radius) | OK |
| `oracleRten` | `\m{0.319 \pm 0.014}` | `\m{0.319 \pm 0.014}` | ev_01 silent_r1-10 | OK |
| `oracleRthirty` | `\m{0.320 \pm 0.031}` | `\m{0.320 \pm 0.031}` | ev_01 silent_r1-30 (n=30) | OK |
| `oracleVtwo` | `\m{0.407 / 0.404}` | `\m{0.407 / 0.404}` | ev_01 anchor_r0 (fs7), ev_03 oracle_silent_f1 | OK |
| `frozenVtwo` | `\m{0.158 / 0.190}` | `\m{0.158 / 0.190}` | phase176_comm_ceiling runs/oracle_f7,f1 (--mode oracle) | OK |
| `cloneRten` | `\m{0.322 \pm 0.024}` | `\m{0.322 \pm 0.024}` | ev_04 d3silent_r1-10 | OK |
| `cloneMinusOracle` | `\m{+0.002\ [-0.019, +0.023]}` | `\m{+0.002\ [-0.019, +0.023]}` | ev_04 d3silent - ev_01 silent, r1-10 | OK |
| `truthVtwo` | `\m{0.782 / 0.825}` | `\m{0.782 / 0.825}` | phase176_comm_ceiling runs/ceilpos_f7,f1 | OK |
| `calibGain` | `\m{+0.063\ [+0.039, +0.086]}` | `\m{+0.063\ [+0.039, +0.086]}` | ev_02 calib - ev_01 silent r1-10 (wins 10/10) | OK |
| `calibArrivedGain` | `\m{+0.056}` | `\m{+0.056}` | ev_02 calibarr - ev_01 silent r1-10 | OK |
| `honestHarm` | `\m{-0.057\ [-0.086, -0.028]}` | `\m{-0.057\ [-0.086, -0.028]}` | ev_06 d3_honest - ev_04 d3silent r1-10 (neg 9/10) | OK |
| `cloneConfTrue` | `40\%` | `40\%` | ev_03 report_arm.json d3_silent (v2 fs7+fs1) | OK |
| `cloneConfTrueBeacons` | `19\%` | `19\%` | ev_03 report_arm.json d3_honest | OK |
| `oracleConfTrue` | `45\%` | `45\%` | ev_03 report_arm.json oracle_sil | OK |
| `cloneConfTrueCPU` | `38\%` | `38\%` | pa_results d3_silent conf_stops_truly_5 (CPU r1-30 pooled) | OK |
| `oracleConfTrueCPU` | `37\%` | `37\%` | pa_results o_silent conf_stops_truly_5 (CPU r1-30 pooled) | OK |
| `cloneConfTrueBeaconsCPU` | `24\%` | `24\%` | pa_results d3_honest conf_stops_truly_5 (CPU r1-30 pooled) | OK |
| `arrivedVsSilent` | `\m{+0.004\ [-0.007, +0.015]}` | `\m{+0.004\ [-0.007, +0.015]}` | ev_01 arrived - silent r1-30 | OK |
| `tabSilentOracle` | `\m{0.319}` | `\m{0.319}` | ev_01 silent r1-10 mean | OK |
| `tabSilentClone` | `\m{0.322}` | `\m{0.322}` | ev_04 d3silent r1-10 mean | OK |
| `tabHonest` | `\m{0.265}` | `\m{0.265}` | ev_06 d3_honest r1-10 mean | OK |
| `tabHonestWins` | `1/10` | `1/10` | ev_06 d3_honest - ev_04 d3silent: replicates with a positive difference | OK |
| `tabArrived` | `\m{0.332}` | `\m{0.332}` | ev_01 arrived r1-10 mean | OK |
| `arrivedVsSilentRten` | `\m{+0.012\ [-0.002, +0.026]}` | `\m{+0.012\ [-0.002, +0.026]}` | ev_01 arrived - silent r1-10 | OK |
| `tabArrivedWins` | `8/10` | `8/10` | ev_01 arrived - silent r1-10 wins | OK |
| `arrivedWinsRthirty` | `20/30` | `20/30` | ev_01 arrived - silent r1-30 wins | OK |
| `tabCalib` | `\m{0.382}` | `\m{0.382}` | ev_02 calib r1-10 mean | OK |
| `tabCalibWins` | `10/10` | `10/10` | ev_02 calib - ev_01 silent wins | OK |
| `tabRtwoa` | `\m{0.155}` | `\m{0.155}` | ev_05 r2a_it30 r1,3,5 mean (n=3) | OK |
| `tabRtwoaWins` | `0/3` | `0/3` | ev_05 r2a - ev_04 d3silent wins | OK |
| `TthreeM` | `\m{-0.003\ [-0.018, +0.012]}` | `\m{-0.003\ [-0.018, +0.012]}` | rl_04_t3 t3m_it30_silent r1-10 - ev_04 d3silent | OK |
| `nCredits` | `nine` | `nine` | ev_06 analysis.json gate (9 candidates) | OK |
| `nPolicies` | `six` | `six` | ev_06 analysis.json summary minus d3_talk: d3_honest, d3_honestarr, o_arrived, o_calib, o_fresh, r2a | OK |
| `bestRho` | `0.75` | `0.75` | ev_06 gate, max spearman (outcome) | OK |
| `dpRho` | `0.68` | `0.68` | ev_06 gate dp5 | OK |
| `loglikRho` | `0.43` | `0.43` | ev_06 gate loglik_all | OK |
| `loglikHonest` | `\m{+3.7}` | `\m{+3.7}` | ev_06 summary d3_honest total_loglik_all | OK |
| `loglikHonestMoving` | `\m{+1.2}` | `\m{+1.2}` | ev_06 summary d3_honest total_loglik (moving receivers) | OK |
| `fusHonest` | `448` | `448` | ev_06 summary d3_honest fused_per_robot (GPU) | OK |
| `fusTrained` | `328` | `328` | ev_06 summary r2a fused_per_robot (GPU) | OK |
| `trainedPerFusion` | `\m{-0.04}` | `\m{-0.04}` | ev_06 summary r2a mean_loglik_all (all fusions) | OK |
| `RtwoaHarm` | `\m{-0.167\ [-0.247, -0.087]}` | `\m{-0.167\ [-0.247, -0.087]}` | ev_05 r2a_it30_r1,3,5 - ev_04 d3silent | OK |
| `RtwobNull` | `\m{+0.002\ [-0.011, +0.015]}` | `\m{+0.002\ [-0.011, +0.015]}` | ev_05 r2b_it30 r1-10 - ev_04 d3silent | OK |
| `RtwoaCreditEp` | `\m{+0.015, +0.067, +0.078, +0.028}` | `\m{+0.015, +0.067, +0.078, +0.028}` | rl_02_r2 r2a_s1 tb reward/info_reward_per_credit, means of 8-iteration episodes (paper/data/r2_curves.json) | OK |
| `nStops` | `1722` | `1722` | ev_07 harm.json talking.stops | OK |
| `wrongAfterFusion` | `61\%` | `61\%` | ev_07 harm.json wrong_stop_rate_preceded | OK |
| `wrongOther` | `73\%` | `73\%` | ev_07 harm.json wrong_stop_rate_not_preceded | OK |
| `wrongSilent` | `63\%` | `63\%` | ev_07 harm.json silent | OK |
| `nFusions` | `891k` | `891k` | ev_07 harm.json talking.fusions (891311) | OK |
| `spreadShare` | `0.11\%` | `0.11\%` | ev_07 harm.json talking.B1_pos_ll_from_spread_frac | OK |
| `claimBias` | `4.5` | `4.5` | ev_07 harm.json talking.claim_err_median | OK |
| `wrongNoFusions` | `61\%` | `61\%` | ev_07 harm.json dose_wrong_rate['0'] (n=279) | OK |
| `wrongManyFusions` | `72\%` | `72\%` | ev_07 harm.json dose 31-300 and 301+ pooled (0.719) | OK |
| `Pfive` | `\m{0.030 \pm 0.012}` | `\m{0.030 \pm 0.012}` | ev_09 P5_r1-10 | OK |
| `PfiveMinusClone` | `\m{-0.292\ [-0.314, -0.270]}` | `\m{-0.292\ [-0.314, -0.270]}` | ev_09 P5 - ev_04 d3silent r1-10 | OK |
| `Tone` | `\m{+0.004\ [-0.012, +0.020]}` | `\m{+0.004\ [-0.012, +0.020]}` | ev_09 T1_r1-10 - ev_04 d3silent | OK |
| `Ttwo` | `\m{-0.017\ [-0.042, +0.009]}` | `\m{-0.017\ [-0.042, +0.009]}` | ev_09 T2_r1-10 - ev_04 d3silent | OK |
| `Tthree` | `\m{-0.007\ [-0.025, +0.010]}` | `\m{-0.007\ [-0.025, +0.010]}` | ev_09 T3_r1-10 - ev_04 d3silent | OK |
| `Tfour` | `\m{+0.000\ [-0.018, +0.018]}` | `\m{+0.000\ [-0.018, +0.018]}` | ev_09 T4_r1-10 - ev_04 d3silent | OK |
| `Tsix` | `\m{-0.003\ [-0.025, +0.018]}` | `\m{-0.003\ [-0.025, +0.018]}` | ev_09 T6_r1-10 - ev_04 d3silent | OK |
| `vetoMove` | `0.004` | `0.004` | phase174 t2ax: tensorboard_runs/run_20261019_123410/actor_final.pt head_msg.bias[6] = 0.5041, init 0.50 | OK |
| `TfourParams` | `15,765` | `15,765` | pp_03 runs/T4/actor.pt (sum of tensor sizes) | OK |
| `wholeActorDrop` | `\m{-0.36}` | `\m{-0.36}` | phase174_t2 T2 v1 (whole actor) - T2a (= T1-fixed, bit-identical), fs7/fs1 mean of [-0.361, -0.357] | OK |
| `kOneBCStart` | `0.098` | `0.098` | rl_05_kick bc_w96 step15000 mode a1f7 (BC start of k1r2/k1r3) | OK |
| `kOneClone` | `0.463` | `0.463` | rl_04_t3 t3_start_silent_a1f7 (D3 silenced, same 1-arena cell) | OK |
| `kOneBest` | `0.122` | `0.122` | rl_05_kick k1r3 it30 mode a1f7 | OK |
| `scratchErr` | `45--70` | `45--70` | rl_03_t2 t2_it5-20_mode_a1_f7 + rl_02_r2 r3_it10,20_a1_f7, median true error (u): [53.7, 54.3, 60.1, 69.6, 45.2, 64.5] | OK |
| `truthRthirty` | `\m{0.777 \pm 0.026}` | `\m{0.777 \pm 0.026}` | pa_02 ceilpos_r1-30 (CPU, n=30) | OK |
| `truthGainRthirty` | `\m{+0.455\ [+0.442, +0.468]}` | `\m{+0.455\ [+0.442, +0.468]}` | pa_02 ceilpos - pa_08 o_silent r1-30 | OK |
| `truthWinsRthirty` | `30/30` | `30/30` | pa_02 ceilpos - pa_08 o_silent r1-30 wins | OK |
| `truthGainRten` | `\m{+0.442\ [+0.422, +0.463]}` | `\m{+0.442\ [+0.422, +0.463]}` | pa_02 ceilpos - pa_08 o_silent r1-10 | OK |
| `truthHeadGainRten` | `\m{+0.427\ [+0.406, +0.449]}` | `\m{+0.427\ [+0.406, +0.449]}` | pa_02 ceilph (position claims + receiver heading re-anchoring from consecutive fixes) - pa_08 o_silent r1-10 | OK |
| `oracleCPURthirty` | `\m{0.322 \pm 0.028}` | `\m{0.322 \pm 0.028}` | pa_08 o_silent_r1-30 (CPU) | OK |
| `oracleCPUMinusCUDA` | `\m{+0.002\ [-0.014, +0.017]}` | `\m{+0.002\ [-0.014, +0.017]}` | pa_08 o_silent - ev_01 silent r1-30 (CPU - CUDA) | OK |
| `honestHarmCPUthirty` | `\m{-0.065\ [-0.076, -0.053]}` | `\m{-0.065\ [-0.076, -0.053]}` | pa_08 d3_honest - d3_silent r1-30 (CPU) | OK |
| `honestHarmCPUthirtyWins` | `0/30` | `0/30` | pa_08 d3_honest - d3_silent r1-30 wins | OK |
| `cloneMinusOracleCPUthirty` | `\m{+0.000\ [-0.012, +0.012]}` | `\m{+0.000\ [-0.012, +0.012]}` | pa_08 d3_silent - o_silent r1-30 (CPU) | OK |
| `calibGainCPUthirty` | `\m{+0.084\ [+0.070, +0.098]}` | `\m{+0.084\ [+0.070, +0.098]}` | pa_05 calib - pa_08 o_silent r1-30 (CPU) | OK |
| `calibWinsCPUthirty` | `30/30` | `30/30` | pa_05 calib - pa_08 o_silent r1-30 wins | OK |
| `honestHarmCPU` | `\m{-0.070\ [-0.090, -0.049]}` | `\m{-0.070\ [-0.090, -0.049]}` | pa_08 d3_honest - d3_silent r1-10 (CPU) | OK |
| `cloneMinusOracleCPU` | `\m{-0.017\ [-0.037, +0.003]}` | `\m{-0.017\ [-0.037, +0.003]}` | pa_08 d3_silent - o_silent r1-10 (CPU) | OK |
| `honestTwentyUCPU` | `\m{+0.033\ [+0.014, +0.052]}` | `\m{+0.033\ [+0.014, +0.052]}` | pa_08 honest - silent, settled_20, CPU | OK |
| `honestTwentyUCPUthirty` | `\m{+0.025\ [+0.017, +0.034]}` | `\m{+0.025\ [+0.017, +0.034]}` | pa_08 d3_honest - d3_silent, settled_20, CPU r1-30 | OK |
| `honestTwentyUCPUthirtyWins` | `28/30` | `28/30` | pa_08 d3_honest - d3_silent, settled_20, CPU r1-30 wins | OK |
| `honestTenU` | `\m{-0.003\ [-0.028, +0.022]}` | `\m{-0.003\ [-0.028, +0.022]}` | ev_06 d3_honest - ev_04 d3silent, settled_10 (CUDA) | OK |
| `honestTwentyU` | `\m{+0.007\ [-0.003, +0.017]}` | `\m{+0.007\ [-0.003, +0.017]}` | ev_06 d3_honest - ev_04 d3silent, settled_20 (CUDA) | OK |
| `safeTwoVsSilent` | `\m{+0.006\ [-0.012, +0.024]}` | `\m{+0.006\ [-0.012, +0.024]}` | pa_03 d3_honest_two_agree - pa_08 d3_silent r1-10 | OK |
| `safeTwoVsHonest` | `\m{+0.076\ [+0.052, +0.100]}` | `\m{+0.076\ [+0.052, +0.100]}` | pa_03 d3_honest_two_agree - pa_08 d3_honest r1-10 | OK |
| `safeTwoWins` | `10/10` | `10/10` | two_agree - honest wins | OK |
| `safeSkipVsSilent` | `\m{-0.030\ [-0.044, -0.016]}` | `\m{-0.030\ [-0.044, -0.016]}` | pa_03 skip_confident - d3_silent | OK |
| `safeCapVsSilent` | `\m{-0.093\ [-0.119, -0.067]}` | `\m{-0.093\ [-0.119, -0.067]}` | pa_03 cap_shift - d3_silent | OK |
| `safeArrTwoVsSilent` | `\m{+0.010\ [-0.001, +0.020]}` | `\m{+0.010\ [-0.001, +0.020]}` | pa_03 o_arrived_two_agree - pa_08 o_silent | OK |
| `safeBiasVsSilent` | `\m{-0.056\ [-0.070, -0.042]}` | `\m{-0.056\ [-0.070, -0.042]}` | pa_04 bias_floor - d3_silent | OK |
| `safeCIVsSilent` | `\m{-0.039\ [-0.052, -0.026]}` | `\m{-0.039\ [-0.052, -0.026]}` | pa_04 ci - d3_silent | OK |
| `safeBiasTwentyU` | `\m{+0.039\ [+0.021, +0.058]}` | `\m{+0.039\ [+0.021, +0.058]}` | pa_04 bias_floor - d3_silent, 20u | OK |
| `safeArrBiasVsSilent` | `\m{+0.013\ [-0.008, +0.034]}` | `\m{+0.013\ [-0.008, +0.034]}` | pa_04 o_arrived_bias_floor - o_silent | OK |
| `RtwoaVsStart` | `\m{+0.009\ [-0.006, +0.025]}` | `\m{+0.009\ [-0.006, +0.025]}` | pa_06 r2a_it30 - r2a_start r1-10 (CPU) | OK |
| `RtwoaStartVsSilent` | `\m{-0.204\ [-0.215, -0.192]}` | `\m{-0.204\ [-0.215, -0.192]}` | pa_06 r2a_start - pa_08 d3_silent r1-10 (CPU) | OK |
| `calibGainCPU` | `\m{+0.077\ [+0.053, +0.101]}` | `\m{+0.077\ [+0.053, +0.101]}` | pa_05 calib - pa_08 o_silent r1-10 (CPU) | OK |
| `onceVsSilent` | `\m{-0.002\ [-0.015, +0.011]}` | `\m{-0.002\ [-0.015, +0.011]}` | pb_01 once - pa_08 d3_silent r1-10 | OK |
| `onceVsHonest` | `\m{+0.068\ [+0.048, +0.088]}` | `\m{+0.068\ [+0.048, +0.088]}` | pb_01 once - pa_08 d3_honest r1-10 | OK |
| `onceWins` | `10/10` | `10/10` | pb_01 once - honest wins | OK |
| `onceTenU` | `\m{+0.026\ [+0.013, +0.038]}` | `\m{+0.026\ [+0.013, +0.038]}` | pb_01 once - d3_silent, 10u | OK |
| `onceTwentyU` | `\m{+0.026\ [+0.014, +0.037]}` | `\m{+0.026\ [+0.014, +0.037]}` | pb_01 once - d3_silent, 20u | OK |
| `onceDeafVsSilent` | `\m{+0.005\ [-0.006, +0.016]}` | `\m{+0.005\ [-0.006, +0.016]}` | pb_01 once_deaf - d3_silent | OK |
| `onceDeafMinusOnce` | `\m{+0.006\ [-0.005, +0.018]}` | `\m{+0.006\ [-0.005, +0.018]}` | pb_01 once_deaf - once | OK |
| `onceAgainVsSilent` | `\m{-0.006\ [-0.024, +0.011]}` | `\m{-0.006\ [-0.024, +0.011]}` | pb_01 every400 - d3_silent | OK |
| `denseSilent` | `0.315` | `0.315` | pb_02 n200 silent r1-10, settled<5u | OK |
| `denseHonestVsSilent` | `\m{-0.092\ [-0.123, -0.061]}` | `\m{-0.092\ [-0.123, -0.061]}` | pb_02 n200 honest - silent r1-10 | OK |
| `denseOnceVsSilent` | `\m{-0.025\ [-0.041, -0.009]}` | `\m{-0.025\ [-0.041, -0.009]}` | pb_02 n200 once - silent r1-10 | OK |
| `denseTwoVsSilent` | `\m{+0.001\ [-0.019, +0.021]}` | `\m{+0.001\ [-0.019, +0.021]}` | pb_02 n200 two_agree - silent r1-10 | OK |
| `sparseHonestVsSilent` | `\m{-0.055\ [-0.087, -0.022]}` | `\m{-0.055\ [-0.087, -0.022]}` | pb_02 n50 honest - silent r1-10 (same drawings) | OK |
| `sparseOnceVsSilent` | `\m{+0.008\ [-0.016, +0.032]}` | `\m{+0.008\ [-0.016, +0.032]}` | pb_02 n50 once - silent r1-10 (same drawings) | OK |
| `denseOnceTenU` | `\m{+0.026\ [+0.004, +0.048]}` | `\m{+0.026\ [+0.004, +0.048]}` | pb_02 n200 once - silent, 10u | OK |
| `denseTwoTenU` | `\m{+0.042\ [+0.024, +0.060]}` | `\m{+0.042\ [+0.024, +0.060]}` | pb_02 n200 two_agree - silent, 10u | OK |
| `alignSilent` | `0.13 / 0.13` | `0.13 / 0.13` | pb_03 near-pair mean cosine, silent, 200 (r1-5) / 50 (r1-10) robots | OK |
| `alignOnce` | `0.24 / 0.26` | `0.24 / 0.26` | pb_03 near-pair mean cosine, once, 200 (r1-5) / 50 (r1-10) robots | OK |
| `alignHonest` | `0.43 / 0.45` | `0.43 / 0.45` | pb_03 near-pair mean cosine, honest, 200 (r1-5) / 50 (r1-10) robots | OK |
| `alignOnceDense` | `\m{+0.11\ [+0.09, +0.13]}` | `\m{+0.11\ [+0.09, +0.13]}` | pb_03 near-pair cosine, n200 once - silent | OK |
| `alignOnceSparse` | `\m{+0.13\ [+0.09, +0.17]}` | `\m{+0.13\ [+0.09, +0.17]}` | pb_03 near-pair cosine, n50 once - silent | OK |
| `alignHonestDense` | `\m{+0.31\ [+0.26, +0.35]}` | `\m{+0.31\ [+0.26, +0.35]}` | pb_03 near-pair cosine, n200 honest - silent | OK |
| `alignHonestSparse` | `\m{+0.32\ [+0.29, +0.34]}` | `\m{+0.32\ [+0.29, +0.34]}` | pb_03 near-pair cosine, n50 honest - silent | OK |
| `alignFarMax` | `0.02` | `0.02` | pb_03 pairs > 30u apart: largest arm mean /cosine/ | OK |
| `sourceCount` | `9.7` | `9.7` | pb_03 n200 once: senders per receiver with >= 4 senders | OK |
| `sourceRatio` | `0.28` | `0.28` | pb_03 n200 once: /mean e/^2 / mean /e/^2 over a receiver's senders | OK |
| `sourceIndep` | `0.13` | `0.13` | same, if the senders were independent (mean 1/n) | OK |
| `onceFus` | `2.2` | `2.2` | pb_01 once probes: fusions per robot | OK |
| `onceErrBefore` | `4.9` | `4.9` | pb_01 once probes: receiver error before the one fusion, median u (n=4301) | OK |
| `onceErrAfter` | `4.4` | `4.4` | same, after | OK |
| `onceImproved` | `68\%` | `68\%` | same, share that lowered the error | OK |
| `safeHonestFus` | `424` | `424` | pa_08 d3_honest probes: fusions into moving receivers per robot | OK |
| `safeTwoFus` | `29` | `29` | pa_03 two_agree probes: fusions per robot (ratio 14.7x) | OK |
| `safetyResult` | `\texttt{two\_agree} restores silent parity (\safeTwoVsSilent{} vs D3 silent; \safeTwoVsHonest{}, \safeTwoWins{} vs honest) by fusing $15\times$ less; no variant, including bias-floored (\safeBiasVsSilent) and covariance-intersection fusion (\safeCIVsSilent), beats silent at 5u` | `\texttt{two\_agree} restores silent parity (\safeTwoVsSilent{} vs D3 silent; \safeTwoVsHonest{}, \safeTwoWins{} vs honest) by fusing $15\times$ less; no variant, including bias-floored (\safeBiasVsSilent) and covariance-intersection fusion (\safeCIVsSilent), beats silent at 5u` | composite of the safe* macros; 'no variant beats silent' checked: every variant's 5u CI upper bound vs silent is ['-0.016', '-0.067', '0.024', '-0.042', '-0.026'] | OK |
| `toySigmaC` | `3.15` | `3.15` | toy_calibration sigma_c median | OK |
| `toyBetaSigma` | `1.66` | `1.66` | toy_model B_map measured beta/sigma_c | OK |
| `toyAutocorr` | `0.92` | `0.92` | toy_calibration autocorr lag 200 | OK |
| `toyKmed` | `327` | `327` | toy_calibration fusions per receiver median | OK |
| `toyBstar` | `13.3` | `13.3` | toy_model A_one_step bstar_u | OK |
| `toyCredit` | `\m{+11.7}` | `\m{+11.7}` | toy_model B_at_kmed cum_credit_nats | OK |
| `toyTask` | `\m{-0.072}` | `\m{-0.072}` | toy_model B_at_kmed task_delta | OK |
| `toyHonestSdTask` | `\m{-0.048}` | `\m{-0.048}` | toy_model B_controls calibrated (honest sd) | OK |
| `toyIidTask` | `\m{+0.44}` | `\m{+0.44}` | toy_model B_controls iid | OK |
| `toyBand` | `1.50--1.81` | `1.50--1.81` | toy_model B_map: credit>0 & task<0 at k=331 (grid) | OK |
| `trustNstops` | `507` | `507` | ev_11 trust.json n_stops (robots stopped at tick 8000, r1-3) | OK |
| `trustWrongFrac` | `62\%` | `62\%` | ev_11 trust.json wrong_frac (>5u from target) | OK |
| `trustConfAUC` | `0.57` | `0.57` | ev_11 trust.json auc_conf_at_stop (conf higher for wrong stops; 0.5 = chance) | OK |
| `trustTimeAUC` | `0.65` | `0.65` | ev_11 trust.json auc_time_since_reading | OK |
| `trustSecondAUC` | `0.45--0.68` | `0.45--0.68` | ev_11 trust.json auc_second_filter min/max over 7 variants | OK |
| `trustVisits` | `1` | `1` | ev_11 trust.json median_evidence_blocks (wall/seed visits before the stop) | OK |
| `trustConfHigh` | `46/47` | `46/47` | ev_11 trust.json conf99_wrong/conf99_n (conf >= 0.99 at the stop) | OK |
| `trustWrongErrLast` | `3.4` | `3.4` | ev_11 trust.json wrong_err_last_reading (u, median) | OK |
| `trustWrongErrStop` | `11.6` | `11.6` | ev_11 trust.json wrong_err_stop (u, median) | OK |
| `trustRightErr` | `2.9` | `2.9` | ev_11 trust.json right_err_stop (u, median; last reading 2.9) | OK |
| `trustAlreadyOff` | `20\%` | `20\%` | ev_11 trust.json wrong_already_off_frac (>5u at last reading) | OK |
| `trustWrongHeadLast` | `1.8` | `1.8` | ev_11 trust.json wrong_head_last_reading (deg, median) | OK |
| `trustWrongHeadStop` | `8.3` | `8.3` | ev_11 trust.json wrong_head_stop (deg, median) | OK |
| `trustRightHeadStop` | `1.8` | `1.8` | ev_11 trust.json right_head_stop (deg, median; last reading 0.6) | OK |
| `trustWrongBlind` | `141` | `141` | ev_11 trust.json wrong_blind_path (u driven since last reading, median) | OK |
| `trustRightBlind` | `99` | `99` | ev_11 trust.json right_blind_path | OK |
| `headQAUC` | `0.62` | `0.62` | ev_11 trust_hq.json max auc_low_conf over h in ['0', '0.0005', '0.001', '0.002', '0.004'] | OK |
| `headQRightCost` | `70\%` | `70\%` | ev_11 trust_hq.json h=0.002 right_below_085 | OK |
| `headQWrongFlag` | `80\%` | `80\%` | ev_11 trust_hq.json h=0.002 wrong_below_085 | OK |
| `headQErrZero` | `7.5` | `7.5` | ev_11 trust_hq.json h=0 median_err (u) | OK |
| `headQErr` | `6.0` | `6.0` | ev_11 trust_hq.json h=0.002 median_err (u) | OK |
