# Kilobot-GNN

Can a swarm of simple robots learn to talk its way out of being lost?

This project simulates [Kilobots](https://en.wikipedia.org/wiki/Kilobot), coin-sized robots that hear only neighbours a
few centimetres away. Each one has to stop at its own point in a target shape, but it can only work out where it is when it
passes the fixed robots along the walls. After that its wheels slip and its guess slowly drifts. Sharing guesses with neighbours sounds like it should help.

![The same swarm after three episodes. Sharing true positions helps a lot, sharing estimates hurts](docs/figures/results.png)

<sub>One example swarm, chosen to show the effect. The percentages are averages over 30 runs.</sub>

It makes things worse. Sharing true positions would more than double the success rate, so communication is worth a lot.
But robots don't know when their own estimate is wrong, and neighbours who keep listening to a wrong estimate end up
wrong in the same direction. Reinforcement learning did not find a way around this.

A paper is in preparation.

## Results

| what robots share | success rate | change from silence |
|---|---|---|
| nothing | 32% | |
| their own estimates | 26% | −6.5 points |
| their own estimates, each neighbour used once | 32% | no clear change |
| true positions (not possible on a real robot) | 78% | +45.5 points |

Success means stopping within 5 cm of the assigned point. Rates are averages over 30 paired runs of about 190 robots,
except the third row, which uses 10. The true-position row is driven by a hand-written controller and the others by a
small neural network cloned from it. The two score the same when silent.

[`docs/how-it-works.md`](docs/how-it-works.md) explains the task, the robots and the learning.

## Setup

You need Linux, Python 3.10 and Unity 6000.4.8f1. A GPU is optional.

1. Install [PyTorch](https://pytorch.org), then the other packages.

   ```bash
   pip install -r python/requirements.txt
   ```

2. Build the simulator from the repository root. The first build runs without a window, the second shows one.

   ```bash
   UNITY=/path/to/Unity/Hub/Editor/6000.4.8f1/Editor/Unity
   $UNITY -batchmode -quit -nographics -projectPath . -executeMethod BuildPlayer.BuildLinux -logFile -
   $UNITY -batchmode -quit -nographics -projectPath . -executeMethod BuildPlayer.BuildLinuxHeaded -logFile -
   ```

## Watch the swarm

```bash
cd python
./scripts/visualize.sh oracle        # the hand-written controller
./scripts/visualize.sh d3 --silent   # the neural network, not talking
./scripts/visualize.sh d3 --honest   # the neural network, sharing its estimates
```

Each command opens a window and plays one episode, about four minutes long. Robots turn green when they stop.
[`docs/running.md`](docs/running.md) covers the other options, scoring and training.

## Reproduce the numbers

This needs no Unity and no GPU. It downloads the saved runs (about 150 MB) and recomputes every number and figure.

```bash
cd analysis
pip install -r requirements.txt
./get_cells.sh
./run_all.sh
```

It ends with `FIX: 0` when everything matches. See [`analysis/README.md`](analysis/README.md) for details.

## Find your way around

| | |
|---|---|
| [`python/`](docs/code.md) | robot policy, training and evaluation |
| [`Assets/Scripts/`](docs/code.md) | the Unity simulator |
| [`analysis/`](analysis/README.md) | everything behind the numbers and figures |
| [`checkpoints/`](checkpoints/README.md) | trained models |
| [`docs/`](docs/) | how it works, running, settings and development |
| [`docs/research/`](docs/research/README.md) | the full lab notebook, failed ideas included |

MIT licensed. Questions are welcome at kashlinskymoshe@gmail.com.
