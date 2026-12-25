# How it works

This page walks through the system from the arena up. It describes the setup used for every result in the
README. Distances are in arena units (u), and one unit is a centimetre.

## The arena

![An arena at spawn](figures/arena.png)

Each arena is a 200u square holding 40 to 60 swarm robots (white) and a ring of fixed seed robots (blue). There
are three kinds of seed. The four corner seeds each have an identity, so hearing one pins an exact point. Wall
seeds sit every 8u along each wall and only say which wall they belong to. The wall seeds nearest each corner
also broadcast their position.

A target image, a QuickDraw sketch, is drawn on the floor. Each robot hashes its own ID into a fixed ordering
of the image's pixels, which gives it one point to reach. No robot is told where any other robot is going.

Robots spawn at random positions, each facing one of the four compass directions. A robot is told its starting
direction but not its position.

A robot succeeds if, at the end of an 8000-tick episode, it has stopped within 5u of its own point. The score
for a run is the fraction of robots that succeed, averaged over its arenas. We call it settled<5u.

## What a robot senses

A Kilobot has one infrared receiver and two motors. In the simulator a robot hears at most one transmission per
tick. If several robots in range are transmitting, one is picked with probability proportional to signal
strength, which is 1/(1+d) for a sender at distance d. The range is 7u. Strength is the only distance
measurement a robot ever gets.

A transmission carries nine numbers. Seeds send fixed content. Swarm robots send whatever their policy puts
there.

## Wheel slip

Each wheel turns at the commanded speed times (1 + δ + η). δ is a small bias fixed per robot and per wheel
(scale 0.001). η is noise (scale 0.01) redrawn at every physics substep, of which there are four per tick.

A robot tracks its own movement by dead reckoning, adding up the motion its motor commands should produce.
Without slip, one corner fix would keep that estimate accurate for the rest of the episode. With slip,
position and heading drift between fixes. A robot in the middle of the arena hears no seed at all, so unless a
neighbour helps, its estimate only gets worse until it returns to a wall. This is what makes communication
potentially worth something.

Slip lives in `Assets/Scripts/MotionNoise.cs`.

## The belief filter

Every robot keeps a particle filter over its own position and heading. The filter holds 256 guesses (particles)
of where the robot might be, and the spread of the guesses says how unsure it is. It starts with the
heading known and the position spread over the whole arena. Each tick it moves the particles by the commanded
motors plus motion noise, and reweights them whenever the robot hears a seed. As a robot drives along a wall,
the closest approach to each wall seed shows up as a peak in signal strength, and the filter uses consecutive
peaks to correct its heading.

The filter is in `belief.py`, the heading correction in `peak_fix.py`, and the code that builds a robot's inputs
around them in `observation.py`. The oracle, the clone and every learned policy use the same filter code.

### Fusing a neighbour's claim

A swarm robot may broadcast a claim about where it is, as an x, a y and a confidence between 0 and 1. A
receiver turns the claim and the signal strength into a ring. If the claim is right, the receiver lies somewhere
on a circle around the claimed point, at the distance the strength implies. The ring's width grows as the stated confidence falls.

The receiver fuses the claim only if the stated confidence is at least 0.85 and at least a tenth of its own
particles already lie near the ring. If both hold, it resamples its particles by how well they fit the ring. All
policies share this rule (`belief.peer_ring_fuse`).

The trouble, and the subject of this project, is that a confident claim can still be wrong. A sender's estimate
carries a bias it doesn't know about, and receivers that trust it inherit that bias.

## The oracle

The renewal oracle (`renewal_oracle.py`) is a hand-written controller and the baseline everything is measured
against. It never transmits and uses no information a real robot wouldn't have.

A robot first drives to the nearest wall and turns to follow it. While following the wall it uses the seed
peaks to keep its heading accurate. Once its filter is confident and its heading has been checked, it leaves the
wall and drives to its point by dead reckoning, then stops when it believes it has arrived. If its confidence
drops too far on the way, or its heading has had too long to drift for the distance left, it goes back to a wall
and starts again. It does that at most twice.

On the evaluation replicates the oracle settles about 32% of robots within 5u.

## The actor

The deployed policy is a small recurrent network that every robot runs. It has to fit in 24 KB once quantized
to int8, so that it would fit in a real Kilobot's 32 KB of flash. The paper's actors have 24,101 parameters
(23.5 KB).

A robot decides when it hears something and otherwise every 48 ticks. At each decision the actor reads two
groups of inputs.

- The reception, if there was one. It is one of three kinds, a neighbour's nine message values plus strength, a
  corner seed's identity times strength, or a wall seed's wall times strength.
- The robot's own state. Two dead-reckoned tracks give the distance, bearing and time back to where it last
  heard a neighbour and a seed. A summary of its particle filter gives its mean position and heading, how
  concentrated the cloud is, and the bearing and distance to the nearest corner. Then come the bearing and
  distance to its target as the filter sees it, how far it has turned and travelled since its last heading fix,
  and the latest seed-peak reading.

Both go through two small layers into a GRU with 58 units, a recurrent layer that gives the robot memory between
decisions. Output heads read the GRU state and produce the two
motor commands, the nine message values and a stop signal. The network is `SplitObservationActor` in
`kilobot_gnn.py`, and its inputs are assembled by `observation.gather_split_state`.

### The clone, D3

D3 is the oracle copied into this network by behaviour cloning. Its motor head is built to make that easy. The
oracle's behaviours (follow the wall, turn, navigate and so on) are written as fixed formulas, and a learned
state head picks among them, with a small learned correction on top. A wall servo and a fixed arrival rule
complete it. D3 matches the oracle (0.322 against 0.322 on 30 replicates).

Actors trained from scratch use a plain motor head with none of these built-in formulas.

## The critic

Training follows the usual centralised-training, decentralised-execution split. The critic is a graph network
that sees the true state of a whole arena, which the actor never does. Each robot is a node with 19 features
(position, heading, distance and direction to the target shape, nearest-neighbour distance, motors and
message). Robots within IR range are joined by edges weighted 1/(1+d). Two GATv2 layers process the graph, and
each robot's value is read from its own embedding, pooled arena embeddings and a 64-number encoding of the
target image.

## Training

Behaviour cloning (`bc_offline.py`) records the oracle driving the swarm to disk, then fits the actor to those
recordings as sequences. The recordings come from `tools/record_tape.py`.

Reinforcement learning is MAPPO, the multi-agent form of PPO (`trainer.py`, `ppo.py`). Each worker runs one Unity player with 9 arenas, and
one iteration collects 1024 ticks per worker. The task reward pays each robot for being close to its own
point, charges a small cost per tick, adds potential-based shaping toward the target and pays a bonus when a
robot stops, scaled by how close it stopped.

For learning what to say, the trainer can also pay each sender for the messages it sends. When a receiver fuses
a claim, the sender earns the change in the log-likelihood of the receiver's true position under its particle
cloud, with the claim fused versus without it. This credit uses ground truth and exists only during training.
`observation._credit_info` computes it.

This credit turned out not to track the task. It pays for honest beacons even though they lower the score. Each
single fusion looks like an improvement when it happens, but claims from the same few biased senders get fused
dozens to hundreds of times, and the error builds up over those later fusions where a per-message credit can't
see it.

A teacher-guided variant (`teacher.py`) adds an imitation loss toward a frozen teacher, D3, on the student's
own decisions.

## Evaluation

All scores come from `tools/eval_closed_loop.py`. It runs 4 arenas for 8000 ticks with deterministic actions.
A replicate r fixes three seeds (the episode, the swarm spawn and the filter), so two policies run on the same
replicate face the same shapes and the same spawns. One run is noisy by about ±0.03, so policies are compared
by the mean paired difference over 10 or 30 replicates with a 95% confidence interval
(`tools/pair_replicates.py`).

Runs on CPU are reproducible bit for bit. CPU and CUDA runs of the same replicate are different random draws
with the same average, so only runs from the same device are paired.
