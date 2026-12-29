# Watching, evaluating and training

Set up the project first, as described in the [README](../README.md#setup). Every command here runs from `python/`.

## Watching

`visualize.sh` plays one episode in a Unity window. The driver can be `oracle`, `d3` or the path to any trained
model. The models from the project are in [`checkpoints/`](../checkpoints/README.md).

```bash
./scripts/visualize.sh oracle
./scripts/visualize.sh d3 --honest
./scripts/visualize.sh ../checkpoints/r2a_it30.pt
```

| option | does |
|---|---|
| `--arenas N` | show 1 to 4 arenas at once, about 41 robots each |
| `--speed X` | simulation speed, default 3 (1 is real time) |
| `--rep R` | use replicate R, which changes the shape, the spawn and the filter noise |
| `--ticks N` | episode length, default 8000 |
| `--silent`, `--honest` | turn an actor's messages off, or replace them with honest beacons |
| `--radius`, `--no-radius` | draw or hide each robot's infrared range (on by default) |
| `--record` | run without a window and save images and a GIF to `results/vis/` |

The target shape is drawn on the arena floor. Oracle robots change colour with what they are doing. They are
ivory while looking for a wall, amber along a wall, gold while turning, deep red while heading to their target
and green once they stop. Actor robots turn green when they stop. Each robot has a top chevron showing which
way it is facing.

Without a display, `--record` saves the same episode as pictures, with each robot coloured by how far it ended up
from its target.

```bash
./scripts/visualize.sh d3 --record --arenas 4
```

## Evaluating

All reported numbers come from `tools/eval_closed_loop.py` with 4 arenas and 8000 ticks. Runs are
reproducible bit for bit. Running `visualize.sh` with `--record --arenas 4` is one such run, and it leaves an
`eval.json` with the full curves and each robot's final state.

A single run is noisy by about ±0.03, so compare drivers over several paired replicates.

```bash
for r in 1 2 3 4 5 6 7 8 9 10; do
  ./scripts/visualize.sh oracle --record --arenas 4 --rep $r --out ../results/cells/oracle_r$r
  ./scripts/visualize.sh d3 --silent --record --arenas 4 --rep $r --out ../results/cells/d3s_r$r
done
python tools/pair_replicates.py --reps 1-10 \
    d3s=../results/cells/d3s_r{r}/eval.json oracle=../results/cells/oracle_r{r}/eval.json
```

An oracle run takes about 15 minutes and an actor run 30 to 45. CPU and CUDA runs of the same replicate are
different random draws, so only pair runs made on the same device.

## Training

`train_clone.sh` reproduces D3. It records the oracle driving the swarm, then fits the actor to those
recordings offline. Expect about two and a half hours on one GPU.

```bash
./scripts/train_clone.sh ../results/clone
```

`train_rl.sh` runs the four RL setups.

```bash
./scripts/train_rl.sh message-honest ../results/rl_honest   # train D3's messages, starting from honest beacons
./scripts/train_rl.sh message-mute   ../results/rl_mute     # the same, starting nearly silent
./scripts/train_rl.sh scratch        ../results/rl_scratch  # a fresh actor from random weights
./scripts/train_rl.sh student        ../results/rl_student  # a fresh actor guided by D3 as teacher
```

Every checkpoint is saved to `kept/` in the output folder, and you can watch any of them with `visualize.sh`.
TensorBoard logs go to `tb/`. An iteration takes about 3.5 minutes. The default of two Unity workers needs
about 12 GB of RAM, and `WORKERS=4` needs about 18 GB.

Settings are `KILOBOT_*` environment variables, and anything added after the output folder overrides the
recipe, for example `KILOBOT_ITERATIONS=5` for a short run. The main ones are in
[`configuration.md`](configuration.md).
