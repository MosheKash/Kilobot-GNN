# Development

## Requirements

- Linux
- Python 3.10
- Unity 6000.4.8f1, only to build the simulator
- An NVIDIA or AMD GPU for training, optional. Everything also runs on CPU, just slower.

## Python environment

Install PyTorch for your platform first, then the rest from `python/`.

```bash
cd python
pip install -r requirements.txt
```

`requirements.txt` pins `mlagents-envs` to ML-Agents release 23, which must match the Unity package. If Python and
the player fail their handshake at start-up, a version mismatch here is the usual cause. TensorBoard is optional
and listed in the same file.

## Building the players

Python launches the simulator as a standalone Linux player. There are two builds, made from the repository root.

```bash
UNITY=/path/to/Unity/Hub/Editor/6000.4.8f1/Editor/Unity
$UNITY -batchmode -quit -nographics -projectPath . -executeMethod BuildPlayer.BuildLinux -logFile -
$UNITY -batchmode -quit -nographics -projectPath . -executeMethod BuildPlayer.BuildLinuxHeaded -logFile -
```

The first writes `Builds/Kilobot.x86_64`, a server build with no renderer. Training, tests and scoring use it. The
second writes `Builds/headed/Kilobot.x86_64`, a normal build with a window, used by `scripts/visualize.sh` and the
harness's `--headed` flag. Set `KILOBOT_BUILD_PATH` to use a player somewhere else.

Rebuild both after any change under `Assets/`. The number of arenas and the other runtime settings are read from
environment variables when the scene starts, so changing them needs no rebuild.

The players need an X display even when nothing is drawn. If the display changes while a player runs, for example
when the screen sleeps or a monitor is switched, the player dies.

To work on the simulator itself, open the project folder in Unity 6000.4.8f1. The scene is
`Assets/Scenes/KilobotShapeTraining.unity`.

## Target images

The 2000 held-out shapes used for evaluation are in `data/val_formations/`, and the image encoder is
`data/image_encoder.pt`. Training draws from a larger set generated from QuickDraw.

```bash
python data-prep/quickdraw_to_png.py --categories cat dog bicycle airplane tree \
    --max-total 50000 --output-dir data/formations
```

`data-prep/autoencoder_latent_search.ipynb` is the notebook that trained the encoder.

## Checking that everything works

From `python/`, this runs a set of end-to-end checks against the player.

```bash
python tools/verify_unity_pipeline.py
```

The test suite takes about a minute and launches real players, since there is no simulator stub. With the players
built, all 480 tests pass. One GPU floating-point assertion occasionally fails. Without a build, the player tests
skip.

```bash
python -m pytest tests -q
```

A short smoke run checks that training starts and completes iterations.

```bash
env KILOBOT_SMOKE=1 KILOBOT_ACTOR_TYPE=gru_split_observation KILOBOT_HEARTBEAT_TICKS=48 \
    KILOBOT_NUM_ARENAS=2 python launch.py
```

For a quick look at a policy, `./scripts/visualize.sh ... --arenas 1 --ticks 4000` runs a single arena of about 41
robots. Its score is too noisy to compare policies, but it shows whether something is broken.

## Making changes

For a Python change, run the tests and a smoke run. For a simulator change, rebuild both players, then run
`tools/verify_unity_pipeline.py` and a smoke run.

New settings go in two places, a field in `Config` and the matching `KILOBOT_*` read in `launch.py`. A test fails
if one is missing.

Do not change the shared filter, the fusion rule or the oracle's defaults without re-measuring every reference
number, since all of them depend on that code.

## Where output goes

Training writes to `results/tb/run_<timestamp>/` unless `KILOBOT_LOGDIR` says otherwise. The folder holds the
TensorBoard logs, `ckpt.pt` (overwritten every `KILOBOT_CKPT_EVERY` iterations) and `actor_final.pt`. Player logs
go to `results/unity-logs/Player-<n>.log`. Set `KILOBOT_UNITY_LOG_DIR=""` to send them to the console when a
player won't start. `results/` is not tracked by git.

```bash
tensorboard --logdir results/tb
```

Long runs are safest outside a terminal session, for example as a systemd user unit, so that closing the terminal
doesn't kill them. Give runs that share a machine base ports at least 20 apart.

## Docker

The Dockerfile builds an image with the Python code, the server player and the data, so a run needs no Unity
install. Build the players and generate the images first, because the image copies `Builds/` and `data/`.

```bash
docker build -t kilobot-gnn .
docker run --rm --gpus all -v "$(pwd)/results:/app/results" kilobot-gnn
```

`entrypoint.sh` checks the player and data are present, starts a virtual display with Xvfb and then runs
`launch.py`. Configure the run with `-e KILOBOT_...` flags. The image predates the wheel-slip task, so pass the
settings from `python/scripts/train_rl.sh` explicitly. If the player fails to start in the container, a missing
shared library is the usual cause. Run `ldd` on the player inside the image to find it.
