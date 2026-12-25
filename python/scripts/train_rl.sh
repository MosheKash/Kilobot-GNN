#!/bin/bash
# MAPPO on the ½-medium wheel-slip task: the four RL recipes of the paper
# (appendix "RL recipes"), with the settings of its runs.
#
# usage: ./scripts/train_rl.sh RECIPE OUT_DIR [extra KILOBOT_*=value ...]
#
#   message-honest   train only D3's message head (everything else frozen) on the
#                    log-likelihood credit, starting from honest beacons (R2a, 30 its)
#   message-mute     the same from a mute start, confidence bias -1.0 (R2b, 30 its)
#   scratch          a plain-motor actor from random init (R3, 20 its)
#   student          a silent plain-motor student, PPO plus an annealed imitation
#                    loss toward the frozen teacher D3 (K1, 30 its)
#
# examples:
#   ./scripts/train_rl.sh message-mute ../results/rl_mute
#   ./scripts/train_rl.sh scratch ../results/rl_scratch KILOBOT_ITERATIONS=5
#   WORKERS=4 ./scripts/train_rl.sh student ../results/rl_student KILOBOT_SPLIT_GRU_HIDDEN=128
#
# Environment: WORKERS (Unity players, default 2), ARENAS (per player, default 9),
# DEVICE (learner, default cuda), PORT (default 10100), SEED (default 1).
# Memory: ~12 GB at 2 workers, ~18 GB at 4; ~3.5 min per iteration.
#
# Output: OUT_DIR/tb/run_*/ (TensorBoard, ckpt.pt, actor_final.pt), OUT_DIR/train.log,
# OUT_DIR/live_summary.json. ckpt.pt is overwritten every KILOBOT_CKPT_EVERY
# iterations (5 here); each one is also copied to OUT_DIR/kept/ckpt_it<N>.pt.
# Watch any of them with ./scripts/visualize.sh OUT_DIR/kept/ckpt_it<N>.pt

set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(cd .. && pwd)"
PY="${PYTHON:-python}"
[ $# -ge 2 ] || { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 1; }
RECIPE="$1"; OUT="$(realpath -m "$2")"; shift 2
mkdir -p "$OUT/kept"

# --- shared by every recipe: the task, the harness geometry, the reward ---
COMMON=(
    KILOBOT_MODE=rl KILOBOT_SMOKE=0 KILOBOT_CKPT_EVERY=5
    KILOBOT_NUM_WORKERS="${WORKERS:-2}" KILOBOT_NUM_ARENAS="${ARENAS:-9}" KILOBOT_DEVICE="${DEVICE:-cuda}"
    KILOBOT_BASE_PORT="${PORT:-10100}" KILOBOT_SEED="${SEED:-1}" KILOBOT_SWARM_RNG=500
    KILOBOT_ACTOR_TYPE=gru_split_observation KILOBOT_SPLIT_ACTIVATION=elu KILOBOT_SPLIT_GRU_HIDDEN=58
    KILOBOT_USE_ARRIVED_HEAD=1 KILOBOT_USE_TURN_ANCHOR=1
    KILOBOT_FIX_PATH_PROPRIO=1 KILOBOT_PEAK_OBS_PROPRIO=1 KILOBOT_MSG_HEAD_PROP_INPUT=1
    KILOBOT_SPLIT_PROP_TIME_SCALE=0.058
    KILOBOT_HEARTBEAT_TICKS=48 KILOBOT_MIN_BOTS=40 KILOBOT_MAX_BOTS=60
    KILOBOT_ROLLOUT_STEPS=1024 KILOBOT_MAX_EPISODE_STEPS=8000
    KILOBOT_SLIP_SIGMA_BIAS=0.001 KILOBOT_SLIP_SIGMA_TICK=0.01 KILOBOT_SLIP_SEED=0 KILOBOT_MOTION_NOISE=0.01
    KILOBOT_RENEWAL_HEADING_NOISE=0.001 KILOBOT_RENEWAL_HEADING_DRIFT=0.0011
    KILOBOT_ORACLE_KNOWN_START_HEADING=1
    KILOBOT_REWARD_MODE=target KILOBOT_TARGET_ACC_WEIGHT=1.0 KILOBOT_TARGET_ACC_SIGMA=0.05
    KILOBOT_TARGET_TIME_COST=0.1 KILOBOT_TARGET_SHAPING=5.0 KILOBOT_STOP_BONUS=1.0 KILOBOT_STOP_RADIUS=0.05
    KILOBOT_GLOBAL_SHAPING=0.0 KILOBOT_BELIEF_SHAPING=0.0
    KILOBOT_SUCCESS_METRIC=settled KILOBOT_SUCCESS_THRESHOLD=0.75 KILOBOT_GAMMA=0.9995
    KILOBOT_FORMATIONS="$ROOT/data/formations"
    KILOBOT_LOGDIR="$OUT/tb" KILOBOT_UNITY_LOG_DIR="$OUT/unity-logs" KILOBOT_SUMMARY="$OUT/live_summary.json"
)

# --- D3 rebuilt inside the trainer (its checkpoint meta and deploy flags) ---
CLONE=(
    KILOBOT_INIT_ACTOR="$ROOT/checkpoints/d3.pt"
    KILOBOT_USE_STATE_HEAD=1 KILOBOT_USE_WALL_HEAD=1
    KILOBOT_USE_ORACLE_HEAD=1 KILOBOT_ORACLE_HEAD_FORM=renewal KILOBOT_PEAK_SERVO=1
    KILOBOT_USE_CLOSED_FORM_ARRIVED=1 KILOBOT_CLOSED_FORM_ARRIVAL_DIST=0.015 KILOBOT_CLOSED_FORM_MEAN_DIST=1
    KILOBOT_ARRIVED_RELEASE_THRESHOLD=0.5 KILOBOT_ARRIVED_FREEZE_HIDDEN=0
)
# --- message training: only head_msg learns, on the per-message log-lik credit ---
MESSAGE=(
    KILOBOT_ITERATIONS=30 KILOBOT_INFO_REWARD=1.0 KILOBOT_SPLIT_ADVANTAGE=1
    KILOBOT_QUIET_MSG_HEAD=1 KILOBOT_FREEZE_REST=1
    KILOBOT_MSG_LOG_STD=-2 KILOBOT_MOTOR_LOG_STD=-2.5 KILOBOT_LOG_STD_MIN=-4.0
    KILOBOT_ACTOR_LR=1e-4 KILOBOT_PPO_EPOCHS=2 KILOBOT_ENTROPY_COEF=0.001 KILOBOT_MSG_GRAD_SHARDS=8
)
# --- plain motor: no oracle head, no servo, no closed-form arrival ---
PLAIN=(KILOBOT_USE_STATE_HEAD=0 KILOBOT_USE_WALL_HEAD=0 KILOBOT_USE_ORACLE_HEAD=0 KILOBOT_REWARD_SHAPING=5.0)

case "$RECIPE" in
    message-honest) RUN=("${CLONE[@]}" "${MESSAGE[@]}" KILOBOT_MSG_CONF_BIAS=0);;
    message-mute)   RUN=("${CLONE[@]}" "${MESSAGE[@]}" KILOBOT_MSG_CONF_BIAS=-1.0);;
    scratch)        RUN=("${PLAIN[@]}" KILOBOT_ITERATIONS=20 KILOBOT_INFO_REWARD=1.0 KILOBOT_SPLIT_ADVANTAGE=1
                         KILOBOT_ENTROPY_COEF=0.001 KILOBOT_MSG_GRAD_SHARDS=8);;
    student)        RUN=("${PLAIN[@]}" KILOBOT_ITERATIONS=30 KILOBOT_INFO_REWARD=0 KILOBOT_SPLIT_ADVANTAGE=0
                         KILOBOT_ENTROPY_COEF=0 KILOBOT_LOG_STD_MAX=-1.0
                         KILOBOT_STOP_SAMPLED=1 KILOBOT_ARRIVED_BIAS_INIT=-2.0 KILOBOT_MSG_SILENT=1
                         KILOBOT_TEACHER_CKPT="${TEACHER:-$ROOT/checkpoints/d3_wt.pt}");;
    *) echo "unknown recipe: $RECIPE (message-honest | message-mute | scratch | student)" >&2; exit 1;;
esac

# keep every ckpt.pt the trainer writes (it overwrites one file in place)
keep() {
    for c in "$OUT"/tb/run_*/ckpt.pt; do
        [ -f "$c" ] || continue
        it=$("$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['iteration'])" "$c" 2>/dev/null) || continue
        [ -f "$OUT/kept/ckpt_it$it.pt" ] || cp "$c" "$OUT/kept/ckpt_it$it.pt"
    done
}
( while true; do keep; sleep 60; done ) &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true' EXIT

echo "recipe $RECIPE -> $OUT (log: $OUT/train.log)"
rc=0
env "${COMMON[@]}" "${RUN[@]}" "$@" "$PY" -u launch.py > "$OUT/train.log" 2>&1 < /dev/null || rc=$?
keep
echo "exit $rc; checkpoints in $OUT/kept/"
exit $rc
