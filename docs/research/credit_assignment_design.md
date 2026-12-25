# Credit assignment for learned communication (phase 176 design pass)

> **Phase 177 (2026-10-26) caveat:** in the R2 runs the log-lik credit of 3a stayed *positive* while settled<5u
> fell, so it disagrees with the task (`tuning.md` phase 177, "Why it failed" A–B; phase 178 V1–V2). Any credit
> must pass the credit-vs-task gate V1 (`RL_PLAN.md`) before a training run uses it. The owner is open to new
> credit designs.

Status: **approved by the owner 2026-10-21** (sections 3a-3c with the hybrid
split of 3b, gamma 0.9995, and the shared fusion rule of section 5 "so long as
it's used across everything"). The shared fusion rule is implemented
(`belief.peer_ring_fuse`, `cfg.peer_fusion = "ring"`); 3a-3c are next. Written 2026-10-21 as step
3 of the approved phase-175 next steps ("a design pass on credit assignment
before any training"). Numbers marked (176) are from this phase's runs in
`data/experiments/phase176_comm_ceiling/`; everything else is cited to
`docs/research/tuning.md`.

## 1. What failed, restated as mechanisms

Phase 174's verdict: no learned surface found gradient above the reward's noise.
Three mechanisms, each checked against the code:

1. **The discount kills the settle signal, not the window length.**
   `buffer.compute_returns` runs GAE per robot over *ticks* (one buffer step
   per env tick), with `gamma = 0.99`, `gae_lambda = 0.95`. Effective horizons:
   value ~1/(1-0.99) = 100 ticks; GAE ~1/(1-0.9405) = 17 ticks. A settle that
   happens ~1500 ticks after the decision that caused it is discounted by
   0.99^1500 ≈ 3e-7. Bootstrapping across the 256-tick window cut cannot
   rescue a signal the discount has already removed: longer windows alone
   would not have helped.
2. **Sender credit is diluted and indirect.** The only sender credit was
   `global_shaping`: an arena-mean potential added *equally* to every robot
   (~50 per arena; batch-normalized against ~1200 robots' advantages). A
   helpful message moves the arena mean by ~1/50 of its effect on the one
   receiver, and is then mixed with every other robot's motion.
3. **One advantage for 11 action dimensions.** `ppo.py` scores the joint
   log-probability of the 9 message floats and 2 motors with a single
   advantage. The motor return's variance (the whole approach to the target)
   is far larger than any message's effect, so the message dimensions are
   trained on noise.

None of this is changed by slip.

## 2. What the communication ceiling says (176)

Step 1 gave the renewal oracle *perfect but local* claims: every robot
broadcasts its true position through the unchanged single-receiver draw, and
the receiver fuses each heard claim as an ungated range ring
(`renewal_comm_ceiling=pos`). Full harness, 1/2 medium:

| arm | fs7 | fs1 |
|---|---|---|
| frozen simple_oracle | 0.158 | 0.190 |
| renewal oracle | 0.407 | 0.404 |
| + true-position claims (ring fusion) | **0.782** | **0.825** |
| + claims, heading from consecutive fixes | 0.760 | 0.742 |
| renewal + true heading & position (non-local cheat, phase 175) | 0.88 | -- |

Local messages can recover ~37 of the 48 points between the renewal oracle
and the non-local cheat.

Two design consequences:

- **The value of a message is realized at the receiver, on the tick it is
  heard**: the receiver's position error drops when the claim is fused. That
  quantity is observable to a privileged trainer immediately, without waiting
  for a settle.
- **Position, not heading, is the carrier.** Heading recovered from consecutive
  fixes did not add to position fusion; the controller already converts a
  good position stream into arrivals.

## 3. Proposal

### 3a. Reception-attributed counterfactual information credit (the message reward)

The reception model makes attribution exact: each robot hears **one**
transmitter per tick (`observation.sample_split_event`), and the drawn row
carries its `senderId`. For every receiver r whose event this tick is a peer
message from sender s:

    e_with    = || belief_read(update(p_r, event))       - true_pos_r ||
    e_without = || belief_read(update(p_r, no event))    - true_pos_r ||
    r_info[s] += k_info * clip(e_without - e_with, -c, c)

i.e. a **difference reward**: the receiver's true localization error with the
claim fused minus without it, credited to the sender on the same tick. Its
properties:

- **Immediate**: zero delay, so no discount issue for the message head.
- **Undiluted**: one sender per reception; nobody else's motion enters it.
- **Signed**: a confidently wrong claim that drags the receiver off scores
  negative. That is exactly the poison phases 168–172 found PPO injecting, now
  penalized at its source.
- **Zero for silence and for useless claims**: a claim the receiver's fusion
  gate rejects leaves both branches equal.
- **Training-only privilege**: it reads true positions, like the critic. The
  deployed actor is unchanged.

Cost: one extra filter update per peer reception, only for the robots that
heard a peer that tick, batched. The filter update is already batched.

**Measured (176, `renewal_info_log`, arena 0, first 2000 ticks):** the
diagnostic computes exactly this quantity inside the renewal oracle's ring
fusion.

| sender | fused receptions | mean gain / msg | frac. negative | total gain |
|---|---|---|---|---|
| true position, everyone (ceiling) | 23,385 | +0.079u | 0.48 | +1840u |
| fresh beacon (heard a wall ≤200 ticks ago) | 745 | +0.032u | 0.48 | +24u |

Two lessons. First, **the per-message signal is weak and noisy even for
perfect claims**: nearly half of single receptions of a *true* position make
the receiver's mean worse. One range ring on a cloud already near the truth
moves its mean almost at random, and an importance-weighted mean without
resampling noise only brings the negative fraction to 0.43. So r_info is
usable as an *average* over the ~10^4 receptions in a training iteration, not
as a per-sample verdict. Gate 3 below is the test of that. Second, the
ceiling's advantage is mostly **volume**: 31× the fused receptions at 2.5×
the value each. A sender policy's first lever is how often there is something
worth sending; accuracy comes second.

The receiver's fusion rule is fixed for this step (allowed surface:
filter/fusion machinery). The shared filter's peer path has a 12u sigma floor
that protects the actor from bad claims and would also cap any good claim's
value. The proposal is the renewal oracle's range-ring fusion behind an
innovation gate, scaled by the claim's stated confidence. That is the rule the
ceiling measured, so the ceiling bounds what the learned sender can earn.

### 3b. A separate advantage stream for the message head -- HYBRID (owner)

Owner's concern: a pure split would stop messages learning anything
movement-relevant, and the motors would never be paid for positioning a robot
where its broadcasts help. Approved form: the message head's advantage is the
immediate r_info (below), **and** r_info is also added to the sender's total
reward, so the motor GAE carries it as part of the long-horizon return.

Factor the policy gradient by head:

    L = - A_motor * log pi(motor | o)  -  A_msg * log pi(msg | o)

- `A_msg`: the message is a contextual bandit with an immediate reward, so
  `A_msg = r_info - b_msg(o)` with a small per-robot baseline (a scalar head on
  the critic, or a running mean). No GAE and no gamma.
- `A_motor`: the existing GAE on the motor terms (target shaping, stop bonus,
  accuracy income) **plus r_info** (the hybrid).

This is the change that keeps motor-return variance out of the message
gradient. `evaluate_batch_split` already returns the factorized Gaussian, so
the per-head log-probs are a sum over disjoint dimensions.

### 3c. Motor credit: make the horizon match the task

- **gamma 0.99 → 0.9995 per tick** (horizon ~2000 ticks, owner's figure;
  settles take ~1500), lambda 0.95 unchanged at first. With lambda 0.95 the
  advantage uses ~20 ticks of real reward before trusting the critic, so the
  long horizon rides on the critic: watch its explained variance, and raise
  lambda toward 0.99 if it is poor.
  With the privileged critic, bootstrapping now carries settle value across
  window cuts.
- Keep **per-robot** potential shaping on the true distance to the assigned
  target (`target_shaping`, PBRS: policy-invariant, immediate) and the graded
  **stop bonus** at the latch tick (immediate credit to the stop decision).
- Drop `global_shaping`. Its job (sender credit) moves to 3a, without the
  dilution.

### 3d. What the RL policy is being asked to learn

Not "how to drive". The motor side starts from a clone of the renewal oracle
(step 2), and the motor surface can be frozen for the first stage, as T2a
showed it must be. The learnable question is **what to send and when**: which
of its own states make a robot's position worth broadcasting (just past a wall
seed? recently heading-fixed? parked and verified?) and what confidence to
attach. The ceiling says the payoff exists; 3a makes each robot's contribution
to it measurable.

## 3e. The shared fusion rule as implemented (176)

`belief.peer_ring_fuse` is the renewal oracle's phase-175 ring, moved into
belief.py; `renewal_oracle.peer_ring_update` now delegates to it, and the
actor's filter (`observation.gather_split_state`) calls it on the tick's ONE
drawn reception when `cfg.peer_fusion == "ring"` (the new default):

- ring sigma = sqrt(-0.02 ln conf) + 0.01 (no 12u floor; no spread inflation);
- fused only if conf >= PEER_CONF_MIN (0.85) and >= 10% of the receiver's
  particles already lie within 2 sigma of the ring;
- landmark beacons fuse through the same rule when landmarks are on.

Found while wiring it: the legacy `belief_comms` path handed the actor's filter
**every row in range** that tick (the whole neighbour database) and fused the
most confident -- only seeds and walls went through the single-receiver draw.
That broke the frozen reception model, and no oracle ever had it. The ring path
fuses only the drawn reception. The legacy path is still reachable with
`peer_fusion = "legacy"` for reproducing pre-176 runs. Also removed with it:
`floor_peer_only_spread` (peers alone could never raise conf past the arrival
bar). The phase-176 ceiling ran without that floor; the gate plus 3a's negative
reward for misleading claims are what now stand in its place.

## 4. Validation gates before any long training run

1. **Parity**: `k_info = 0` with the split advantage reproduces the unsplit
   PPO update bit-for-bit on a fixed buffer (unit test).
2. **The reward ranks known senders correctly** (offline, no training): mean
   r_info per broadcast for (a) true-position claims (the ceiling sender),
   (b) the honest believed-position beacon, (c) arrived-only beacons
   (`renewal_peer_comms`), (d) random claims. Required order: a > b ≈ c > d, with
   d < 0. If honest beacons score negative, the gate or the fusion rule is
   wrong, not the policy.
3. **Gradient signal-to-noise**: with the motor surface frozen, the sign of
   the message head's bias gradient must agree across two filter seeds over
   ~10 iterations. Phase 174's veto moved 0.004 in 65 iterations; this is the
   check that it moves now.
4. Only then: the paired harness, two filter seeds, against both the renewal
   oracle and its clone.

## 5. The even playing field

Whatever fusion rule the actor's receiver gets (3a), the oracle gets too, with
a simple sending rule of the owner-approved kind. The natural one is a **fresh
beacon**: broadcast believed position only shortly after a wall-seed fix,
instead of only when arrived (the measured-neutral `renewal_peer_comms`). That
oracle variant should be measured before RL. If it already captures most of
the ceiling, the room left for RL is small and the task needs rethinking
before days of training.

## 6. Owner decisions (2026-10-21)

- 3a: approved; confirmed training-only (deployment is untouched: same single
  reception, same inputs, same network).
- 3b: approved in the hybrid form above.
- 3c: approved with gamma 0.9995 (~2000 ticks).
- Shared fusion rule: approved "so long as it's used across everything" --
  implemented as one function used by the actor's filter and every oracle.
- Fresh-beacon oracle: being measured (`renewal_peer_send=fresh`); it uses the
  same shared rule, so the oracle/RL comparison differs only in what is sent.
