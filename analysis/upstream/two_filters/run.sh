#!/bin/bash
# Can a robot tell when its own position estimate is wrong? Recomputes trust.json and trust_hq.json from scratch: runs silent
# D3 on CPU replicates 1-3 with every filter input logged, replays the filter offline, then scores the stops.
# usage: ./run.sh OUT_DIR     (needs the built player; replicates run one after another, a few hours in all)
set -euo pipefail
[ $# -eq 1 ] || { sed -n '2,4s/^# //p' "$0"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-python}"; E="$(realpath -m "$1")/evals"; mkdir -p "$E"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$ROOT/python"
for r in 1 2 3; do
    "$PY" -u "$HERE/raw_log.py" "$E/d3_silent_r$r.raw.npz" "$E/d3_silent_r$r.json" \
        --mode actor --weights "$ROOT/checkpoints/d3.pt" --bake-rotation-steps 0 --arrived-release-threshold 0.5 \
        --closed-form-arrived --closed-form-dist 0.015 --cfg closed_form_mean_dist=1 --msg-silent \
        --formations "$ROOT/data/val_formations" --ticks 8000 --sample-every 200 --instances 1 --arenas 4 \
        --swarm-rng $((500 + r)) --seed $r --filter-seed $r --device cpu --base-port "${PORT:-6400}" \
        --slip-bias 0.001 --slip-tick 0.01 --slip-seed 0 --motion-noise 0.01 --heading-noise 0.001 \
        --cfg renewal_heading_drift=0.0011
    "$PY" "$HERE/replay.py" "$E/d3_silent_r$r.raw.npz" "$E/d3_silent_r$r.replay.npz"
    "$PY" "$HERE/replay_hq.py" "$E/d3_silent_r$r.raw.npz" "$E/d3_silent_r$r.hq.npz"
done
"$PY" "$HERE/analyze.py" "$E" | tee "$E/../analysis.txt"
"$PY" "$HERE/analyze_hq.py" "$E" | tee "$E/../analysis_hq.txt"
