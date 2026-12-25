# Scripts

Shell entry points. Each one runs from any directory and prints its usage when run with no arguments or with
`--help`.

| script | what it does |
|---|---|
| `visualize.sh` | Shows the renewal oracle, clone D3 or any checkpoint in a Unity window. With `--record` it runs without a window and saves images and a GIF. With `--record --arenas 4 --rep R` it is one full evaluation run. |
| `train_clone.sh` | Records the oracle driving the swarm and fits the actor to it, which is how D3 was made. |
| `train_rl.sh` | Runs one of the four RL setups, `message-honest`, `message-mute`, `scratch` or `student`. |

The other scripts here come from earlier stages of the project, before wheel slip was added. They use the older
`simple_oracle.py` and are kept so the experiment log in `docs/research/tuning.md` can be followed.

| script | what it did |
|---|---|
| `watch_oracle.sh`, `watch_actor.sh` | watched a run through `launch.py` (needs `KILOBOT_BUILD_PATH` set to the headed player) |
| `bc_offline_pipeline.sh`, `train_bc.sh` | cloned `simple_oracle.py` |
| `eval_paired.sh` | an earlier version of the evaluation setup |
| `train_rl_transmission.sh`, `train_rl_recv.sh`, `train_rl_s3_pair.sh`, `train_rl_s3_seq.sh` | RL on message sending and receiving without slip |
