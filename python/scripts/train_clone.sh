#!/bin/bash
# Behaviour-clone the renewal oracle into the deployable actor: the recipe that
# produced clone D3 (checkpoints/d3.pt, 24,101 params, 23.5 KB int8).
#
#   1. record a training tape: the oracle drives 4 players x 4 arenas for 8000
#      ticks on the ½-medium slip task (held-out formations excluded);
#   2. record a validation tape on the held-out pool;
#   3. fit the actor offline to the tapes (bc_offline.py, truncated BPTT);
#   4. score the clone on one arena with the harness.
#
# usage: ./scripts/train_clone.sh OUT_DIR
#   ./scripts/train_clone.sh ../results/clone
#
# Needs data/formations (README, "Setup"). Each stage is skipped if its output
# exists, so a rerun resumes. Cost on one GPU: the tapes take ~1.5 h and ~8 GB
# RAM, the fit ~1 h. Outputs: OUT_DIR/tape_{train,val}.pt, OUT_DIR/run/actor_best.pt.
# Set DEVICE=cpu to run without a GPU (much slower).

set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(cd .. && pwd)"
PY="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
[ $# -ge 1 ] || { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 1; }
OUT="$(realpath -m "$1")"; mkdir -p "$OUT"
VAL="$ROOT/data/val_formations"
SLIP=(--slip-bias 0.001 --slip-tick 0.01 --slip-seed 0 --motion-noise 0.01 --heading-noise 0.001
      --cfg renewal_heading_drift=0.0011)
INPUTS=(--use-arrived-head --use-turn-anchor --fix-path-proprio --peak-obs-proprio)

[ -f "$OUT/tape_train.pt" ] || "$PY" -u tools/record_tape.py "$OUT/tape_train.pt" \
    --ticks 8000 --instances 4 --arenas 4 --limit 4000 --formations "$ROOT/data/formations" \
    --exclude "$VAL/_names.json" "${INPUTS[@]}" --device "$DEVICE" --base-port 10700 \
    --swarm-rng 0 --seed 1 --oracle renewal "${SLIP[@]}" 2>&1 | tee "$OUT/tape_train.log"

[ -f "$OUT/tape_val.pt" ] || "$PY" -u tools/record_tape.py "$OUT/tape_val.pt" \
    --ticks 8000 --instances 2 --arenas 4 --formations "$VAL" --limit 2000 "${INPUTS[@]}" \
    --device "$DEVICE" --base-port 10800 --swarm-rng 100 --seed 2 --oracle renewal "${SLIP[@]}" \
    2>&1 | tee "$OUT/tape_val.log"

# D3's architecture: oracle-form motor (closed-form oracle mixtures picked by a
# learned state head), path and seed-peak inputs, the clone-only wall servo, GRU 58.
[ -f "$OUT/run/actor_best.pt" ] || "$PY" -u bc_offline.py "$OUT/run" \
    --train-tape "$OUT/tape_train.pt" --val-tape "$OUT/tape_val.pt" \
    --epochs 120 --activation elu --device "$DEVICE" --seed 0 --obs-noise 0.03 \
    --state-head-weight 1.0 --wall-head-weight 1.0 --wall-label renewal \
    --oracle-head --oracle-head-form renewal --oracle-residual 0.05 --oracle-residual-turn 0.0 \
    --state-skip-arrived --fix-path-proprio --peak-obs-proprio --peak-servo --gru-hidden 58 \
    --msg-weight 0.1 --select balanced 2>&1 | tee "$OUT/fit.log"

echo "clone at $OUT/run/actor_best.pt -- watch it with: ./scripts/visualize.sh $OUT/run/actor_best.pt"
