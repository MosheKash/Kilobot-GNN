# Tools

Scripts that are run by hand against a player, a checkpoint or saved results. Nothing in `python/` imports them,
and each one runs from any directory. Usage is described at the top of each file, and most also print it with
`--help`.

## Main tools

| script | what it does |
|---|---|
| `eval_closed_loop.py` | The evaluation harness. Every reported score comes from it. It runs one driver (`--mode renewal` for the oracle, `--mode actor --weights FILE` for a model) and saves the score over time and every robot's final state to a JSON file. `--headed` shows the run in a window. `scripts/visualize.sh` calls it with the right settings. |
| `pair_replicates.py` | Compares two or more drivers over paired replicates and prints each mean, the paired difference with a 95% confidence interval and how many replicates each one won. |
| `report_arm.py` | Breaks a driver's results down further, showing how far from their targets robots stopped, scores per arena, and believed against true error. |
| `render_eval.py` | Draws a harness JSON as images and, with `--gif`, an animation. Robots are coloured by how far they ended from their target. |
| `record_tape.py` | Records a run to a file (a tape) for behaviour cloning. |
| `verify_unity_pipeline.py` | Checks that Python and the Unity player are wired up correctly. Run it after rebuilding the player. |

## Checks and older reports

| script | what it does |
|---|---|
| `check_dead_reckoning.py` | checks dead reckoning against the player with no slip, where the error should be zero |
| `calibrate_kinematics.py` | measures the robot's top speed and wheelbase in the current build |
| `clone_trace.py` | runs a clone with the oracle alongside, logging what the oracle would have done at each step |
| `check_actor.py`, `check_differential.py`, `steer_report.py`, `tape_eval.py` | compare a clone with the oracle on recorded tapes |
| `sweep_threshold.py`, `diag_arrived_head.py` | tune a clone's stop decision on recorded tapes |
| `settle_report.py`, `settle_curve.py` | score distributions and score over time from harness results |
| `compare_runs.py` | compares the printed metrics of several training logs |
| `bc_report.py`, `bc_artifact.py`, `hybrid_report.py`, `improved_bc_report.py`, `steer_artifact.py` | figures and HTML reports from earlier cloning stages |
| `audit_event_draw.py`, `encounter_report.py`, `homing_probe.py` | one-off studies from earlier message experiments |
| `launch_sweep.py`, `launch_rl_o3.sh`, `retrain_dagger1.sh`, `retrain_dagger2.sh` | run scripts from an earlier, slip-free stage |

Output goes to `results/`. Data preparation, which never touches the player, is in `data-prep/`.
