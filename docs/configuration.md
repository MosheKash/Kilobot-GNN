# Configuration

Training is configured with `KILOBOT_*` environment variables read by `python/launch.py`. Each one sets a field of
`Config` in `python/config.py`, which also documents the fields this page leaves out. The evaluation harness takes
the same fields as `--cfg field=value`.

The defaults in the code describe the original, slip-free version of the task. The scripts in `python/scripts/` set
everything below to the values used for the reported results, shown in the right-hand column. Start from those
scripts rather than from the defaults.

## Run

| variable | default | used | meaning |
|---|---|---|---|
| `KILOBOT_MODE` | `rl` | `rl` | `rl` trains; `bc` and the probe modes are older paths |
| `KILOBOT_SMOKE` | `1` | `0` | a short check run instead of real training |
| `KILOBOT_ITERATIONS` | 100 | 20–30 | training iterations |
| `KILOBOT_DEVICE` | `cpu` | `cuda` | device for the learner |
| `KILOBOT_NUM_WORKERS` | 1 | 2 or 4 | Unity players, each in its own process |
| `KILOBOT_NUM_ARENAS` | 9 | 9 | arenas per player |
| `KILOBOT_MIN_BOTS`, `KILOBOT_MAX_BOTS` | 40, 60 | 40, 60 | swarm size range per arena |
| `KILOBOT_ROLLOUT_STEPS` | 4096 | 1024 | ticks collected per worker per iteration |
| `KILOBOT_MAX_EPISODE_STEPS` | 2048 | 8000 | episode length in ticks |
| `KILOBOT_SEED`, `KILOBOT_SWARM_RNG` | 0, unset | 1, 500 | Python seed and the player's spawn seed |
| `KILOBOT_BASE_PORT` | 5005 | any | first port for the players; give parallel runs ports at least 20 apart |
| `KILOBOT_BUILD_PATH` | `Builds/Kilobot.x86_64` | | which Unity player to launch |
| `KILOBOT_NO_GRAPHICS` | `1` | `1` | `0` opens a window, which needs the headed build |
| `KILOBOT_TIME_SCALE` | 20 | 20 | Unity simulation speed |
| `KILOBOT_FORMATIONS` | `data/formations` | | folder of target images |
| `KILOBOT_LOGDIR` | `results/tb` | | where TensorBoard logs and checkpoints go |
| `KILOBOT_CKPT_EVERY` | 10 | 5 | iterations between checkpoints |
| `KILOBOT_RESUME` | unset | | resume from a trainer `ckpt.pt` |
| `KILOBOT_INIT_ACTOR` | unset | D3 | start the actor from these weights |

## Task

| variable | default | used | meaning |
|---|---|---|---|
| `KILOBOT_SLIP_SIGMA_BIAS` | 0 | 0.001 | per-wheel slip bias scale |
| `KILOBOT_SLIP_SIGMA_TICK` | 0 | 0.01 | per-substep slip noise scale |
| `KILOBOT_SLIP_SEED` | 0 | 0 | seed for the slip draws |
| `KILOBOT_MOTION_NOISE` | 0 | 0.01 | motion noise the filter assumes |
| `KILOBOT_RENEWAL_HEADING_NOISE` | 0 | 0.001 | extra heading noise in the oracle's own filter |
| `KILOBOT_RENEWAL_HEADING_DRIFT` | 0 | 0.0011 | heading drift rate the oracle uses to decide when to return to a wall |
| `KILOBOT_HEARTBEAT_TICKS` | 0 | 48 | force a decision after this many ticks without one |
| `KILOBOT_ORACLE_KNOWN_START_HEADING` | `0` | `1` | each robot knows its starting direction |
| `KILOBOT_MOTOR_OVERRIDE` | `none` | | drive with a scripted controller, for example `renewal_oracle` |

## Actor

| variable | default | used | meaning |
|---|---|---|---|
| `KILOBOT_ACTOR_TYPE` | `deepset` | `gru_split_observation` | network family; only the split-observation actor is current |
| `KILOBOT_SPLIT_GRU_HIDDEN` | 59 | 58 | GRU width |
| `KILOBOT_SPLIT_ACTIVATION` | `relu` | `elu` | hidden activation |
| `KILOBOT_SPLIT_PROP_TIME_SCALE` | 0.02 | 0.058 | scale of time inputs; must match the value a checkpoint was trained with |
| `KILOBOT_USE_ARRIVED_HEAD` | `0` | `1` | add the stop output |
| `KILOBOT_USE_TURN_ANCHOR` | `0` | `1` | input for turn since the last heading fix |
| `KILOBOT_FIX_PATH_PROPRIO` | `0` | `1` | input for distance travelled since the last heading fix |
| `KILOBOT_PEAK_OBS_PROPRIO` | `0` | `1` | inputs for the latest wall-seed peak |
| `KILOBOT_USE_ORACLE_HEAD` | `0` | clone only | motor built from the oracle's formulas, as in D3 |

Clone-family actors also need `KILOBOT_USE_STATE_HEAD`, `KILOBOT_USE_WALL_HEAD`, `KILOBOT_ORACLE_HEAD_FORM`,
`KILOBOT_PEAK_SERVO` and the closed-form arrival settings. `train_rl.sh` sets them all together.

## Reward and PPO

| variable | default | used | meaning |
|---|---|---|---|
| `KILOBOT_REWARD_MODE` | `normal` | `target` | `target` pays each robot for being near its own point |
| `KILOBOT_TARGET_ACC_WEIGHT`, `KILOBOT_TARGET_ACC_SIGMA` | 1.0, 0.05 | 1.0, 0.05 | size and width of the per-tick accuracy reward |
| `KILOBOT_TARGET_TIME_COST` | 0 | 0.1 | cost per tick |
| `KILOBOT_TARGET_SHAPING` | 0 | 5.0 | shaping toward the robot's own point |
| `KILOBOT_STOP_BONUS`, `KILOBOT_STOP_RADIUS` | 0, 0.05 | 1.0, 0.05 | bonus for stopping, scaled by how close |
| `KILOBOT_SUCCESS_METRIC` | `coverage` | `settled` | what ends an episode early as a success |
| `KILOBOT_GAMMA` | 0.99 | 0.9995 | discount |
| `KILOBOT_ACTOR_LR`, `KILOBOT_CRITIC_LR` | 3e-4, 1e-3 | 1e-4 to 1e-5, 1e-3 | learning rates |
| `KILOBOT_PPO_EPOCHS` | 4 | 2–4 | passes over each rollout |
| `KILOBOT_ENTROPY_COEF` | 0.01 | 0 or 0.001 | entropy bonus |
| `KILOBOT_LOG_STD_MIN`, `KILOBOT_LOG_STD_MAX` | −2, 0 | | bounds on the action noise |

## Messages

| variable | default | used | meaning |
|---|---|---|---|
| `KILOBOT_MSG_SILENT` | `0` | | zero every broadcast |
| `KILOBOT_BELIEF_COMMS` | `0` | | broadcast honest beacons in place of the learned message |
| `KILOBOT_PEER_SAFETY` | `off` | | alternative rules for fusing a neighbour's claim, listed in `config.py` |
| `KILOBOT_PEER_ONCE_TICKS` | 0 | | ignore a neighbour already used, for this many ticks or for good with −1 |
| `KILOBOT_INFO_REWARD` | 0 | 1.0 for message training | weight of the per-message credit paid to senders |
| `KILOBOT_SPLIT_ADVANTAGE` | `0` | `1` with the credit | give the message head its own advantage |
| `KILOBOT_FREEZE_REST` | `0` | `1` for message training | train only the message head |
| `KILOBOT_MSG_CONF_BIAS` | 0 | 0 or −1 | starting bias on the stated confidence |

## Teacher-guided training

| variable | default | meaning |
|---|---|---|
| `KILOBOT_TEACHER_CKPT` | unset | frozen teacher to imitate |
| `KILOBOT_STOP_SAMPLED` | `0` | treat stopping as a sampled action trained by PPO |
| `KILOBOT_ARRIVED_BIAS_INIT` | 0 | starting bias of the stop output |

## Unity player

The player reads a few variables itself at start-up. `launch.py` and the harness set them for you.

| variable | meaning |
|---|---|
| `KILOBOT_NUM_ARENAS` | number of arenas in the scene |
| `KILOBOT_FORMATIONS` | image folder, as an absolute path |
| `KILOBOT_SWARM_RNG` | spawn seed |
| `KILOBOT_SLIP_SIGMA_BIAS`, `KILOBOT_SLIP_SIGMA_TICK`, `KILOBOT_SLIP_SEED` | wheel slip |
| `KILOBOT_SHOW_TARGET_FLOOR`, `KILOBOT_SHOW_RADIUS` | draw the target image and each robot's IR range |
| `KILOBOT_UNITY_LOG_DIR` | where player logs go (default `results/unity-logs`) |
