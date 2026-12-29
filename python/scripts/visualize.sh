#!/bin/bash
# Watch a driver solve the ½-medium wheel-slip task in a live Unity window, or
# record it headless and render a GIF. The driver is the renewal oracle, clone
# D3, or any actor checkpoint you point it at.
#
# It runs the evaluation harness (tools/eval_closed_loop.py) with the task
# settings behind every number in the paper, and prints settled<5u as it goes.
#
# usage: ./scripts/visualize.sh DRIVER [options] [-- extra eval_closed_loop flags]
#
#   DRIVER   oracle         the silent renewal oracle (renewal_oracle.py), the bar
#            d3             clone D3 (checkpoints/d3.pt)
#            PATH.pt        any actor checkpoint: actor_best.pt from bc_offline.py,
#                           or a trainer ckpt.pt. Architecture is read from the file.
#
#   --silent         zero every broadcast (actors only; the oracle is always silent)
#   --honest         robots broadcast their own position estimate ("honest beacons")
#   --rep R          paired replicate R (seed R, swarm-rng 500+R, filter seed R);
#                    default is the v2 screening draw (seed 7, swarm-rng 500, filter 7)
#   --arenas N       arenas side by side, 1-4 (default 1; ~41 robots per arena)
#   --ticks N        episode length (default 8000, the harness length)
#   --speed X        Unity time scale (default 3; 1 is real time)
#   --radius         draw each robot's IR communication radius (default on)
#   --no-radius      hide IR communication radii
#   --record         no window: run headless, then write a GIF and final frames
#   --out DIR        output folder (default ../results/vis/<driver>)
#   --device D       cpu (default) or cuda
#   --port P         base port (default 6400)
#
# Robot colours in the window. Renewal oracle states: ivory = seek wall,
# amber = wall follow, gold = turn/unstuck, deep red = navigate, green = arrived.
# Actors: green = stopped. Each robot has a top chevron showing its facing
# direction. The target shape is drawn on the arena floor.
#
# examples:
#   ./scripts/visualize.sh oracle
#   ./scripts/visualize.sh d3 --silent --arenas 2
#   ./scripts/visualize.sh ../checkpoints/r2a_it30.pt --rep 3
#   ./scripts/visualize.sh ../results/my_run/actor_best.pt --record

set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(cd .. && pwd)"
PY="${PYTHON:-python}"
# CPU cells are bit-reproducible at a fixed thread count (the paper's CPU cells use 4)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[ $# -ge 1 ] || usage 1
case "$1" in -h|--help) usage 0;; esac

DRIVER="$1"; shift
SILENT=0; HONEST=0; REP=""; ARENAS=1; TICKS=8000; SPEED=3; RADIUS=1; RECORD=0
OUT=""; DEVICE=cpu; PORT=6400; EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --silent) SILENT=1;;
        --honest) HONEST=1;;
        --rep) REP="$2"; shift;;
        --arenas) ARENAS="$2"; shift;;
        --ticks) TICKS="$2"; shift;;
        --speed) SPEED="$2"; shift;;
        --radius) RADIUS=1;;
        --no-radius) RADIUS=0;;
        --record) RECORD=1;;
        --out) OUT="$2"; shift;;
        --device) DEVICE="$2"; shift;;
        --port) PORT="$2"; shift;;
        --) shift; EXTRA=("$@"); break;;
        -h|--help) usage 0;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 1;;
    esac
    shift
done

# The held-out formation pool every harness number uses. The tracked copy is
# data/val_formations; results/bc_v2/val_formations is the same 2000 images
# as symlinks, in older working trees.
FORMATIONS="$ROOT/data/val_formations"
[ -d "$FORMATIONS" ] || FORMATIONS="$ROOT/results/bc_v2/val_formations"
[ -d "$FORMATIONS" ] || { echo "no formation pool: expected $ROOT/data/val_formations" >&2; exit 1; }

DRIVE=()
case "$DRIVER" in
    oracle)
        NAME=oracle
        DRIVE=(--mode renewal)
        [ $SILENT = 1 ] && echo "note: the renewal oracle is always silent; --silent ignored"
        [ $HONEST = 1 ] && DRIVE+=(--belief-comms);;
    *)
        if [ "$DRIVER" = d3 ]; then WEIGHTS="$ROOT/checkpoints/d3.pt"; else WEIGHTS="$DRIVER"; fi
        [ -f "$WEIGHTS" ] || { echo "no checkpoint at $WEIGHTS" >&2; exit 1; }
        NAME="$(basename "$(dirname "$WEIGHTS")")_$(basename "$WEIGHTS" .pt)"
        [ "$DRIVER" = d3 ] && NAME=d3
        DRIVE=(--mode actor --weights "$WEIGHTS" --bake-rotation-steps 0)
        # Clone-family checkpoints (D3 and the RL runs started from it) carry the
        # oracle-form motor, and deploy with the clone's closed-form arrival and
        # release. Plain-motor actors (from scratch, students) take no extra flags.
        KIND=$("$PY" -c "import sys, torch
b = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
print('clone' if (b.get('meta') or {}).get('use_oracle_head') else 'plain')" "$WEIGHTS")
        if [ "$KIND" = clone ]; then
            DRIVE+=(--arrived-release-threshold 0.5 --closed-form-arrived --closed-form-dist 0.015
                    --cfg closed_form_mean_dist=1)
        fi
        echo "checkpoint: $WEIGHTS ($KIND motor)"
        [ $SILENT = 1 ] && DRIVE+=(--msg-silent)
        [ $HONEST = 1 ] && DRIVE+=(--belief-comms);;
esac

if [ -n "$REP" ]; then
    SEEDS=(--seed "$REP" --swarm-rng $((500 + REP)) --filter-seed "$REP")
else
    SEEDS=(--seed 7 --swarm-rng 500 --filter-seed 7)
fi

OUT="${OUT:-$ROOT/results/vis/$NAME}"
mkdir -p "$OUT"
VIEW=(--headed --time-scale "$SPEED")
[ $RADIUS = 1 ] && VIEW+=(--show-radius)
[ $RECORD = 1 ] && VIEW=()

"$PY" -u tools/eval_closed_loop.py "$OUT/eval.json" "${DRIVE[@]}" "${VIEW[@]}" \
    --formations "$FORMATIONS" \
    --ticks "$TICKS" --sample-every 200 --instances 1 --arenas "$ARENAS" "${SEEDS[@]}" \
    --device "$DEVICE" --base-port "$PORT" \
    --slip-bias 0.001 --slip-tick 0.01 --slip-seed 0 \
    --motion-noise 0.01 --heading-noise 0.001 --cfg renewal_heading_drift=0.0011 \
    "${EXTRA[@]}"

if [ $RECORD = 1 ]; then
    "$PY" tools/render_eval.py "$OUT/eval.json" --out-dir "$OUT" --arena 0 --gif
    echo "frames and demo_animation.gif in $OUT"
fi
