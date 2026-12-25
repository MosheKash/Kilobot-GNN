# Checkpoints

The trained models from the paper. Each one is small enough for a real Kilobot (24,101 parameters, 23.5 KB as
int8). Watch any of them from `python/`.

```bash
./scripts/visualize.sh ../checkpoints/d3.pt
```

The visualizer and the evaluation harness read the network's shape from the file, so no other flags are needed.

| file | what it is | settled<5u |
|---|---|---|
| `d3.pt` | Clone D3, the renewal oracle copied into the actor by behaviour cloning. Made by `scripts/train_clone.sh`. | 0.322 silent, the same as the oracle |
| `d3_wt.pt` | D3 with an extra steering output that starts at zero, so it behaves exactly like D3 until trained. It is the teacher in `train_rl.sh student`. | same as D3 |
| `r2a_it30.pt` | D3 after 30 iterations of training its messages with the per-message credit, starting from honest beacons (`train_rl.sh message-honest`). | 0.156 |
| `r2b_it30.pt` | The same, starting nearly silent (`train_rl.sh message-mute`). It stays silent and ends up equal to D3. | 0.324 |
| `r3_it20.pt` | A fresh actor trained from random weights for 20 iterations (`train_rl.sh scratch`). It never stops. It mostly spins in place, about 37 full turns per robot in an 8000-tick episode. | 0 |

Scores are averages over 10 paired replicates on CUDA (3 replicates for `r2a_it30.pt`, single-arena checks for
`r3_it20.pt`). The silent renewal oracle scores 0.319 on the same replicates.

The first four share D3's built-in oracle behaviours and are deployed with its arrival rule. `r3_it20.pt` uses a
plain motor output. `visualize.sh` tells them apart automatically.
