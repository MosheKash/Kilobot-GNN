# Code guide

The Unity project simulates the arena and the robots. Python does everything else and talks to the player
through the ML-Agents low-level API plus one custom side channel. Python launches the built player as a
separate process and never talks to the Unity editor.

## One tick

1. Unity advances physics by one tick, four substeps with wheel slip applied (`KilobotMovement.cs`,
   `MotionNoise.cs`).
2. `SwarmManager.cs` draws at most one reception per robot and `KilobotAgent.cs` packs it into the robot's
   observation. Robots with something to decide request a decision.
3. `CriticChannel.cs` sends each arena's true state as a graph to Python.
4. `env_worker.py` collects the decision batch. `observation.py` updates each deciding robot's filter, fuses any
   peer claim and builds the actor's inputs.
5. `actor_io.py` runs the actor, or a scripted controller such as the oracle, and sends motors and messages
   back to Unity.
6. During training, `reward.py` scores the tick from the true state and `buffer.py` stores everything for the
   update.

## Python modules

### Running things

| module | role |
|---|---|
| `launch.py` | entry point for training; reads `KILOBOT_*` variables, starts players, runs the chosen mode |
| `config.py` | the `Config` dataclass holding every setting |
| `unity_env.py` | starts a Unity player and wraps it as an `EnvWorker` |
| `env_worker.py` | one player plus the per-robot state Python keeps (hidden states, filters, tracks) |
| `channels.py` | the custom side channel (arena graphs in, resets, images and robot colours out) |
| `parallel.py` | runs several workers in separate processes and merges their rollouts |

### Sensing and control

| module | role |
|---|---|
| `observation.py` | turns a raw observation into actor inputs, runs the filter and fusion, computes the message credit |
| `belief.py` | the particle filter and the peer-fusion rule |
| `peak_fix.py` | heading correction from wall-seed signal peaks |
| `kinematics.py` | dead reckoning from motor commands |
| `actor_io.py` | one decision batch in, one action batch out; stopping and arrival logic |
| `renewal_oracle.py` | the renewal oracle, the baseline controller |
| `simple_oracle.py` | an earlier oracle written for slip-free motion, kept for comparison |
| `spatial_hash.py` | how a robot picks its own target point from its ID |
| `formations.py`, `images.py`, `encoder.py` | target shapes, image loading and the image encoder |

### Learning

| module | role |
|---|---|
| `kilobot_gnn.py` | the networks, including the actor (`SplitObservationActor`), the graph critic and shared sizes |
| `policy.py` | wraps an actor with learned action noise |
| `trainer.py` | the collect-then-update loop |
| `buffer.py`, `gae.py`, `ppo.py` | rollout storage, advantage estimation, the PPO update |
| `reward.py` | the task reward |
| `teacher.py` | the imitation loss toward a frozen teacher for teacher-guided RL |
| `checkpoint.py` | saving, loading and exporting actors |
| `bc_offline.py` | behaviour cloning from recorded tapes (the method used for D3) |
| `bc.py`, `bc_replay.py`, `run_bc_monitored.py`, `run_bc_simple_oracle.py` | the older online cloning path |
| `metrics.py` | TensorBoard and JSON logging |

### Diagnostics

| module | role |
|---|---|
| `diagnostics.py` | probe modes of `launch.py` that run the pipeline without training |
| `credit_probe.py` | logs every peer fusion with ground truth, used to test credits against the task |
| `evidence.py` | an experimental message protocol from an earlier phase, off by default |
| `val_tape.py`, `val_probe.py` | scoring a clone on recorded data without simulation |
| `sweep.py` | hyperparameter search |

### Scripts and tools

`scripts/` holds the shell entry points (`visualize.sh`, `train_clone.sh`, `train_rl.sh`) and is described in
[`python/scripts/README.md`](../python/scripts/README.md). `tools/` holds the evaluation harness, the tape
recorder and the analysis scripts, listed in [`python/tools/README.md`](../python/tools/README.md).

## Unity scripts

All in `Assets/Scripts/`.

| script | role |
|---|---|
| `SceneBootstrap.cs` | spawns the requested number of arenas at scene start |
| `SwarmManager.cs` | one arena, which covers spawning robots and seeds, the target image and drawing each robot's reception |
| `KilobotAgent.cs` | the ML-Agents agent for one robot (observations, actions, colour) |
| `KilobotMovement.cs` | the differential-drive motion model |
| `MotionNoise.cs` | wheel slip |
| `SeedRobot.cs`, `WallSeedRobot.cs` | corner seeds and wall seeds |
| `CriticChannel.cs` | sends each arena's true state to Python |
| `ImageLibrary.cs` | loads target images and draws them on the arena floor |
| `StepDriver.cs`, `HeartbeatAgent.cs` | keep Unity stepping in step with Python |
| `CommRadiusIndicator.cs` | optional disc showing each robot's IR range |
| `FlyCam.cs` | free camera for the editor |

`Assets/Editor/BuildPlayer.cs` builds the two players from the command line (see
[`development.md`](development.md)).

## Conventions

Positions inside Python are normalised by the arena half-width (100u), so the arena spans −1 to 1. Raw units
appear in the metric and the logs. Each arena has its own local coordinates.

Every setting is a field of `Config`. `launch.py` reads it from a `KILOBOT_*` environment variable, and the
harness takes `--cfg FIELD=VALUE`. A test checks that every variable `launch.py` reads has a matching field.

Checkpoints store the actor's architecture in a `meta` dictionary, and loaders build the network from it, so a
checkpoint loads without extra flags.
