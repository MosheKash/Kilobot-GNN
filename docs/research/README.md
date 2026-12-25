# Research notes

These are the working notes kept while the project was being done. They are complete but written for the people
doing the work, so they use internal names (phases, run labels, agent tracks) and change their mind as the
measurements came in. Start with the documents one level up.

| file | what it is |
|---|---|
| `tuning.md` | The experiment log, in order, phase by phase, with what was tried, the numbers and why it worked or didn't. The latest phases are at the end. |
| `code-history.md` | The reasons behind particular constants, flags and design choices, indexed by the code symbol. |
| `credit_assignment_design.md` | The design of the per-message information credit, written before it was tested. Later phases of `tuning.md` show it does not track the task. |
| `t2b_design.md` | A design for learned message content on an earlier message protocol. Built and tested, then stopped before training. |
| `sweep.md` | How to use the hyperparameter search in `python/sweep.py`. It targets an earlier, slip-free version of the task. |
| `figures/renewal_oracle_v2_flow.pdf` | A detailed flow chart of the renewal oracle's decisions along a wall. |
