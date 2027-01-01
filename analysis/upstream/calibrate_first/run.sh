#!/bin/bash
# Clone D3 with listen-once, the wheel-bias filter and the twist guard, plus two movement rules (tuning.md phases 188-192):
# calibrate-first (stay on the wall until K wheel-bias updates) and the corner escape. One CPU replicate, with per-tick logs.
# usage: ./run.sh ARM REP OUT_DIR [TICKS]     ARM = off | hold2 | hold4 | escape | hold2_escape     (needs the built player)
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,4s/^# //p' "$0"; exit 1; }
case "$1" in
    off) K=0 L=0;; hold2) K=2 L=1000;; hold4) K=4 L=2000;;
    escape) K=0 L=0; export ESCAPE=1;; hold2_escape) K=2 L=1000; export ESCAPE=1;;
    *) echo "unknown arm $1"; exit 1;;
esac
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
mkdir -p "$3"; OUT="$(realpath "$3")/$1_r$2"; R=$2; PY="${PYTHON:-python}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$ROOT/python"
"$PY" -u "$HERE/hold.py" $K $L "$OUT.npz" "$OUT.json" \
    --mode actor --weights "$ROOT/checkpoints/d3.pt" --bake-rotation-steps 0 --arrived-release-threshold 0.5 \
    --closed-form-arrived --closed-form-dist 0.015 --cfg closed_form_mean_dist=1 --belief-comms \
    --formations "$ROOT/data/val_formations" --ticks "${4:-8000}" --sample-every 200 --instances 1 --arenas 4 \
    --swarm-rng $((500 + R)) --seed $R --filter-seed $R --device cpu --base-port "${PORT:-6400}" \
    --slip-bias 0.001 --slip-tick 0.01 --slip-seed 0 --motion-noise 0.01 --heading-noise 0.001 \
    --cfg renewal_heading_drift=0.0011 --cfg filter_bias_kf=1 --cfg filter_wall_twist_noise=0.008 --cfg peer_once_ticks=-1
