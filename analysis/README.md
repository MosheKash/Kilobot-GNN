# Analysis

The scripts here compute every number and figure in the paper from the raw evaluation runs. Each run of the
evaluation harness (`python/tools/eval_closed_loop.py`) on one replicate is called a cell, and is saved as one JSON
file. The paper's numbers come from about 600 such cells.

## Quick start

From a fresh clone, these commands download the saved runs and recompute the paper.

```bash
git clone https://github.com/MosheKash/Kilobot-GNN.git
cd Kilobot-GNN/analysis
pip install -r requirements.txt
./get_cells.sh
./run_all.sh
```

`get_cells.sh` downloads `kilobot-gnn-cells.tar.gz` (about 150 MB) from the repository's v1.0 release, checks its
SHA-256 checksum and unpacks it to `cells/data/`. `run_all.sh` takes about ten minutes on a CPU. It writes the
intermediate numbers to `results/` and the figures to `figures/`. The last step, `audit_numbers.py`, recomputes
every number the paper quotes (the macros in `numbers.tex`) and writes `results/audit.md`, which lists each one
with its source. It prints `FIX: 0  rows: 168` when every number matches.

The outputs of a run are checked in, so `results/` and `figures/` can be read without running anything.

To keep the runs somewhere else, unpack the archive there and set `KILOBOT_CELLS` to the unpacked folder. Every
script here reads that variable first.

```bash
tar xzf kilobot-gnn-cells.tar.gz -C /data
export KILOBOT_CELLS=/data/kilobot-gnn-cells
```

The bundle keeps the folder layout of the project's experiment archive. It also holds the checkpoints the cells
were run with. To save space, per-tick robot positions and unused columns of the message logs are left out. The
scripts never read either.

## The scripts

| script | writes | what it computes |
|---|---|---|
| `extract_r2_curves.py` | `results/r2_curves.json` | training curves of the message-training runs, from their TensorBoard logs |
| `analyze_cells.py` | `results/pa_results.json` | every CPU comparison, paired over replicates 1–10 and 1–30 |
| `toy_calibrate.py` | `results/toy_calibration.json` | the toy model's operating point, measured from the honest-beacon message logs |
| `toy_model.py` | `results/toy_model.json` | the analytic toy model of credit and task value under persistent sender bias |
| `fig1_teaser.py` … `fig6_r2_curves.py` | `figures/*.pdf` | the paper's figures |
| `audit_numbers.py` | `results/audit.md` | every quoted number, recomputed and checked against `numbers.tex` |
| `fig_readme.py` | `docs/figures/results.png` | the picture at the top of the main README |
| `paperlib.py`, `figstyle.py` | | shared loading, statistics and plot style |

`upstream/credits.py` and `upstream/harm.py` produced two inputs the scripts above read, the credit-versus-task
table (`ev_06_credit_gate/analysis.json`) and the wrong-stop analysis (`ev_07_harm_path/harm.json`). Both outputs
are in the bundle. Rerunning the two scripts needs the complete message logs of the credit test, an optional second
download of about 690 MB. These runs were made on a GPU, so running them again gives similar logs but not the same ones.

```bash
./get_cells.sh --logs
CELLS=cells/data/kilobot-gnn-cells
python upstream/credits.py --out analysis.json
python upstream/harm.py "$CELLS/ev_06_credit_gate/evals/d3_honest_r*.probe.npz" \
    --silent "$CELLS/ev_06_credit_gate/evals/d3_silent_msgsilent_r*.probe.npz" --out harm.json
```

Two later studies work the same way. Their results are in the bundle and their logs are not.

- `upstream/alignment.py` measures whether neighbours end up wrong in the same direction
  (`pb_03_copied_errors/alignment.json`). Its logs come to about 6 GB, and `cells/rerun_cell.py` writes them again.
- `upstream/two_filters/run.sh` tests whether a robot can tell that its own estimate is wrong
  (`ev_11_two_filters/trust.json` and `trust_hq.json`). It runs the cells and the whole analysis from scratch.

## Running a cell again

Every cell records the exact arguments it was run with. `cells/rerun_cell.py` turns them back into a harness
command for the current code.

```bash
python cells/rerun_cell.py cells/data/kilobot-gnn-cells/pa_08_cpu_comparators/evals/o_silent_r1.json         # print the command
python cells/rerun_cell.py cells/data/kilobot-gnn-cells/pa_08_cpu_comparators/evals/o_silent_r1.json --run   # run it
```

Cells run on a CPU (`"device": "cpu"` in their arguments) reproduce bit for bit. CUDA cells reproduce the same
distribution but not the same draws. An oracle cell takes about 15 minutes and an actor cell 30 to 45. The cells in
`phase174_t2` come from the earlier slip-free task and used a shape set that is not in the repository.

## What the cell folders hold

The folder names come from the project's experiment log (`docs/research/tuning.md`), where each has an entry.

| folder | contents |
|---|---|
| `pa_08_cpu_comparators` | the baselines on CPU, replicates 1–30. Silent oracle, silent D3, D3 with honest beacons, oracle with arrival beacons. |
| `pa_02_truth_ceiling` | the oracle broadcasting true positions, the ceiling for communication |
| `pa_05_headline_r30` | the oracle with calibrated position claims |
| `pa_03_receiver_safety`, `pa_04_fusion_variants` | five receiver-side fusion rules, with honest beacons and with arrival beacons |
| `pa_06_r2a_vs_start` | the honest-start message-training run against the checkpoint it started from |
| `ev_01_oracle_seeds` | the oracle, silent and with arrival beacons, CUDA replicates 1–30 |
| `ev_02_calib_ceiling`, `ev_03_comparators`, `ev_04_d3_seeds`, `ev_05_r2_ckpts` | the CUDA comparators, D3 and the message-training checkpoints |
| `ev_06_credit_gate` | six message policies with message logs, scored by nine credits (`analysis.json`) |
| `ev_07_harm_path` | wrong stops against the number of fusions a robot received (`harm.json`) |
| `ev_09_teacher_ladder` | clones of different sizes, used for the capacity figure |
| `rl_02_r2` … `rl_05_kick` | checks of the RL runs, from scratch, with a sampled stop, the silent fine-tune and the students |
| `pb_01_listen_once` | D3 with honest beacons, where a receiver uses each neighbour once |
| `pb_02_density200` | silence and sharing with 200 robots per arena, and with 50 on the same shapes |
| `pb_03_copied_errors` | the 200-robot cells again with position errors logged (`alignment.json`) |
| `ev_11_two_filters` | whether a robot can tell that its estimate is wrong (`trust.json`, `trust_hq.json`) |
| `phase173-174_density_ladder` | the target shapes used in the 200-robot cells |
| `phase174_t2`, `phase176_comm_ceiling` | earlier results quoted in the paper |
| `tensorboard_runs`, `pp_03_teacher_ladder` | two checkpoints the audit reads directly |

## Making a release

For the project's authors. `cells/make_bundle.py` packs the files listed in `cells/manifest.txt` from the local
experiment archive. The archive it writes is byte-for-byte reproducible, so its checksum only changes when the
contents do.

```bash
python cells/make_bundle.py ../results/release/kilobot-gnn-cells --tar
python cells/make_bundle.py ../results/release/kilobot-gnn-credit-logs --logs --tar
sha256sum ../results/release/*.tar.gz     # must match the two checksums in get_cells.sh
gh release create v1.0 ../results/release/kilobot-gnn-cells.tar.gz ../results/release/kilobot-gnn-credit-logs.tar.gz \
    --title "v1.0" --notes "Code and saved evaluation runs for the paper. See analysis/README.md."
```

If the contents change, publish a new release tag and update `RELEASE` and the checksums in `get_cells.sh`.
- `upstream/calibrate_first/run.sh` runs clone D3 with two movement rules added after the paper: stay on the wall until the wheel bias
  is calibrated, and escape from corners. It is not part of the paper's numbers.
