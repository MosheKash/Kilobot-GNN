"""Entry point: environment variables in, a configured run out.

Three jobs, in order:

  1. resolve every KILOBOT_* variable into module constants and a Config
  2. connect to the Unity player(s) -- make_env, and the parallel variant
  3. dispatch on KILOBOT_MODE: rl, bc, eval, or one of the probes

The training loop itself is trainer.py, behaviour cloning is bc.py, the probes
are diagnostics.py. run_eval stays here because it is a dispatch mode and reads
this module's resolved configuration directly; its log formatting does not, and
lives in diagnostics.print_eval_log_summary.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import math
import time
import numpy as np
import torch
from PIL import Image

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

from config import Config
import unity_env
from channels import CriticChannel
from trainer import Trainer, make_critic
from env_worker import EnvWorker
from images import build_image_pool, formation_paths
from kilobot_gnn import Actor, RecurrentActor, SplitObservationActor, priv_cols, Critic, Z, MESSAGE_SIZE, HOMING_PROP_SIZE, build_actor
from policy import GaussianPolicy, ACTION_SIZE
from encoder import load_encoder
from metrics import Logger
from diagnostics import (control_probe, audit_run, reward_probe, probe_run, watch_oracle,
                         print_eval_log_summary)
from bc import bc_train



def _env(name, default):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v


def _env_int(name, default):
    v = _env(name, None)
    return default if v is None else int(v)


def _env_float(name, default):
    v = _env(name, None)
    return default if v is None else float(v)


def _env_bool(name, default):
    v = _env(name, None)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _env_opt_int(name, default):
    v = _env(name, None)
    if v is None:
        return default
    if v.strip().lower() in ("none", "all"):
        return None
    return int(v)


# Every path and knob can be overridden by an environment variable, so the same
# code runs locally and in a container with no edits. Defaults reproduce the
# current local behavior. KILOBOT_FORMATIONS is shared with the Unity build, so
# one variable can point both sides at the same folder.
HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_PATH = _env("KILOBOT_BUILD_PATH", os.path.join(HERE, "..", "Builds", "Kilobot.x86_64"))
ENCODER_PATH = _env("KILOBOT_ENCODER_PATH", os.path.join(HERE, "..", "data", "image_encoder.pt"))
FORMATIONS_DIR = _env("KILOBOT_FORMATIONS", os.path.join(HERE, "..", "data", "formations"))
LOGDIR = _env("KILOBOT_LOGDIR", os.path.join(HERE, "..", "results", "tb"))

BEHAVIOR_NAME = _env("KILOBOT_BEHAVIOR", None)
NUM_ARENAS = _env_opt_int("KILOBOT_NUM_ARENAS", None)
DEVICE = _env("KILOBOT_DEVICE", "cpu")
NO_GRAPHICS = _env_bool("KILOBOT_NO_GRAPHICS", True)
BASE_PORT = _env_int("KILOBOT_BASE_PORT", 5005)
NUM_ENVS = _env_int("KILOBOT_NUM_ENVS", 1)
NUM_WORKERS = _env_int("KILOBOT_NUM_WORKERS", 1)
# Seeds the Unity player's spawn RNG, making the run's sequence of arenas
# replayable; episodes still differ from one another. Unset (the default) leaves
# spawns unseeded, exactly as every run before this behaved. See make_env for
# why it is per-worker, and why it is not KILOBOT_SEED.
SWARM_RNG = _env_opt_int("KILOBOT_SWARM_RNG", None)
# Swarm size, player-side: SwarmManager reads these from the environment it
# inherits at startup and falls back to the build's own Inspector values when
# they are unset (unity_env.py). Before this block they were only ever set by
# tools/eval_closed_loop.py via unity_env.set_player_env -- a density RL run
# through launch.py would silently train at whatever the build's default is
# (56 in the current build), no matter what the operator believed was
# configured. Both are optional: unset leaves the historical default-INSPECTOR
# behavior so nothing about an existing 60-robot fine-tune changes, and
# make_env warns once on worker 0 so the shorthand cannot be missed. The two
# must agree when both are set because the trainer's target-assignment and
# the split actor's per-arena robot table are built from the emitted
# decision_set itself -- an N that shrinks or grows between player and python
# surfaces as silent coverage corruption, not an error.
MIN_BOTS = _env_opt_int("KILOBOT_MIN_BOTS", None)
MAX_BOTS = _env_opt_int("KILOBOT_MAX_BOTS", None)
TORCH_THREADS = _env_int("KILOBOT_TORCH_THREADS", 1)
TIMEOUT = _env_int("KILOBOT_TIMEOUT", 600)
TIME_SCALE = _env_float("KILOBOT_TIME_SCALE", 20.0)
ITERATIONS = _env_int("KILOBOT_ITERATIONS", 100)
CKPT_EVERY = _env_int("KILOBOT_CKPT_EVERY", 10)
RESUME = _env("KILOBOT_RESUME", None)
MODE = _env("KILOBOT_MODE", "rl")               # "rl" or "bc"
INIT_ACTOR = _env("KILOBOT_INIT_ACTOR", None)   # warm-start: load actor weights only
# Quiet message start (docs/research/tuning.md phase 164): zero the split actor's
# message head after the warm start loads, and (optionally) overwrite the
# message dimensions' log-std, so broadcasts start at exactly zero -- the
# distribution the BC tapes' receivers were trained on -- and exploration of
# message content grows from there via the entropy bonus rather than starting
# as random noise that corrupts the warm-started navigation from iteration 0.
QUIET_MSG_HEAD = _env_bool("KILOBOT_QUIET_MSG_HEAD", False)
MSG_LOG_STD = _env_float("KILOBOT_MSG_LOG_STD", 0.0)
# The player's KILOBOT_BAKE_ROTATION_STEPS. Default 0 here, NOT the player's
# own default of 1: at 1, Unity's baked distance field (node[:, 4], and
# therefore coverage, on_bonus, off_penalty and the legacy reward_shaping) is
# formations.py's geometry rotated 90 degrees (docs/research/tuning.md phase 156).
# eval_closed_loop.py has always passed 0 for this reason; the RL path must
# too or it optimizes a different drawing.
BAKE_ROTATION_STEPS = _env_int("KILOBOT_BAKE_ROTATION_STEPS", 0)
BC_OUT = _env("KILOBOT_BC_OUT", None)           # where bc mode saves the cloned actor
BC_EPOCHS = _env_int("KILOBOT_BC_EPOCHS", 4)
# saves to BC_OUT every N iterations during the run, not just once at the
# end -- added after an interrupted, unattended
# run lost several hours of progress with no way to recover it, since a
# single end-of-loop save means an interruption before that point saves
# nothing at all, no matter how far the run had gotten
BC_CHECKPOINT_EVERY = _env_int("KILOBOT_BC_CHECKPOINT_EVERY", 1)
# bc_train's own signature defaults this to "oracle", a different teacher that
# steers from the belief filter's heading and never calls simple_oracle_motors.
# run_bc_monitored.py has always passed "simple_oracle" explicitly; launch.py
# never did, so KILOBOT_MODE=bc against real Unity was cloning a different
# expert from every replica measurement. Default left unchanged to avoid
# silently altering existing runs; the guard below refuses the combination that
# actually breaks.
BC_TEACHER = _env("KILOBOT_BC_TEACHER", "oracle")
EVAL = _env_bool("KILOBOT_EVAL", False)
EVAL_WEIGHTS = _env("KILOBOT_EVAL_WEIGHTS", None)
EVAL_ITERS = _env_int("KILOBOT_EVAL_ITERS", 5)
# Print what the actor actually computes and sends, per decision, in a live
# Unity scene -- exercising EnvWorker's own observation-gathering and
# set_actions call, not just act()/policy. Off by default.
EVAL_LOG = _env_bool("KILOBOT_EVAL_LOG", False)
MIN_START_COV = _env_float("KILOBOT_MIN_START_COV", 0.0)
ROLLOUT_STEPS = _env_opt_int("KILOBOT_ROLLOUT_STEPS", None)
MAX_EPISODE_STEPS = _env_opt_int("KILOBOT_MAX_EPISODE_STEPS", None)

# When set, write a small JSON summary of the run (per-iteration coverage,
# entropy, explained variance) to this path. The hyperparameter sweep reads it.
SUMMARY_PATH = _env("KILOBOT_SUMMARY", None)

# Cap how many formations Python loads/encodes. With 175k on disk, encoding all
# of them is pointless for a smoke run; None = use every image (slow).
MAX_FORMATIONS = _env_opt_int("KILOBOT_MAX_FORMATIONS", 256)

# Print which formation file each arena is showing whenever it's set (initial
# setup and every episode reset). Off by default -- a normal, many-arena
# training run resets constantly and this would flood the log; opt in
# specifically (watch_actor.sh/watch_oracle.sh do) rather than have it fire
# for every run unconditionally.
LOG_FORMATIONS = _env_bool("KILOBOT_LOG_FORMATIONS", False)

# Matches the autoencoder training pipeline: 1x28x28 grayscale, scaled to [0,1].
IMAGE_SIZE = _env_int("KILOBOT_IMAGE_SIZE", 28)
IMAGE_MODE = _env("KILOBOT_IMAGE_MODE", "L")

# Small first run to validate the Unity <-> Python connection end to end.
SMOKE = _env_bool("KILOBOT_SMOKE", True)


def preprocess(path):
    img = Image.open(path).convert(IMAGE_MODE).resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    else:
        tensor = tensor.permute(2, 0, 1)
    return tensor.unsqueeze(0)


def warm_start_load(policy, path, device):
    """KILOBOT_INIT_ACTOR load, tolerant of exactly two architecture changes.

    With cfg.msg_head_prop_input the actor's head_msg input is wider than a
    pre-flag checkpoint's (cat([g, prop]) vs g). head_msg is the ONE module
    where that is safe to skip: it is never trained by BC and is re-initialized
    at warm start (the beacon readout), so the checkpoint's head_msg weights
    are noise by construction. Every other module must still load exactly --
    a silently skipped up1 or GRU would be a different function, which is the
    exact failure architecture_meta exists to prevent. load_state_dict raises
    on size mismatches even with strict=False, so the head_msg keys are
    filtered out of the state dict BEFORE the load rather than skipped by it.

    The second change is T2's homing_proprio (config.py:426-429, phase 171's
    "loader tolerance TODO"): up1's input gains HOMING_PROP_SIZE columns. That
    one is handled by EXTENDING the checkpoint's weights with zero rows --
    behavior-identical at the warm start, not merely tolerated, because the
    +3 inputs are identically zero until a referral is ever fitted
    (observation.py:692-703), and 0 * w = 0 for whatever the appended rows
    hold. The CRITIC-repeat of the rule: only a delta of exactly
    HOMING_PROP_SIZE on up1's input width is extendable; any other width
    mismatch between checkpoint and actor is still a hard refusal, as is a
    checkpoint WIDER than the actor (an eval built without
    KILOBOT_HOMING_PROPRIO loading a T2 checkpoint must fail, not silently
    truncate). The appended rows are logged once so the run's own log shows
    how much of the input layer is untrained-from-zero.
    """
    blob = torch.load(path, map_location=device, weights_only=False)
    if "policy" in blob:
        policy.load_state_dict(blob["policy"])
        return int(blob.get("iteration", 0))
    state = dict(blob["actor"])
    state.pop("head_msg.weight", None)
    state.pop("head_msg.bias", None)
    actor = policy.actor
    # The residual scales are not tensors, so load_state_dict cannot catch a
    # mismatch: a pp_01 checkpoint (differential row zeroed, turn scale 0.3)
    # built at the default turn scale 0.0 loads cleanly as plain D3 with no
    # steering authority. Refuse instead.
    meta = blob.get("meta", {}) or {}
    if getattr(actor, "use_oracle_head", False):
        for key in ("oracle_residual", "oracle_residual_turn"):
            if key in meta and abs(float(meta[key]) - float(getattr(actor, key))) > 1e-9:
                raise RuntimeError("warm start %s: checkpoint %s = %g but the actor was built with %g "
                                   "-- set KILOBOT_%s to match" % (path, key, float(meta[key]),
                                                                   float(getattr(actor, key)), key.upper()))
    if "up1.weight" in state:
        ckpt_in = int(state["up1.weight"].shape[1])
        ckpt_out = int(state["up1.weight"].shape[0])
        expected_in = int(actor.up1.in_features)
        expected_out = int(actor.up1.out_features)
        d_in, d_out = expected_in - ckpt_in, expected_out - ckpt_out
        if d_in == HOMING_PROP_SIZE and d_out == 0:
            w = state["up1.weight"]
            extended = torch.zeros(ckpt_out, expected_in, device = device,
                                   dtype = w.dtype)
            extended[:, :ckpt_in] = w.to(device)
            state["up1.weight"] = extended
            print("warm start: up1 extended %d -> %d inputs with %d zero rows "
                  "(homing_proprio columns; behavior-identical at load, RL "
                  "activates them)" % (ckpt_in, expected_in, d_in))
        elif d_in == -HOMING_PROP_SIZE and d_out == 0:
            raise RuntimeError(
                "warm start %s: checkpoint up1 is WIDER than the actor's "
                "(checkpoint %d cols vs actor %d cols) -- build the eval/"
                "trainer actor with KILOBOT_HOMING_PROPRIO to match the T2 "
                "checkpoint, or accept a truncated first layer's function"
                % (path, ckpt_in, expected_in))
        elif d_in != 0 or d_out != 0:
            raise RuntimeError(
                "warm start %s: up1 width mismatch beyond the homing columns "
                "(checkpoint (%d,%d) vs actor (%d,%d)) -- this loader only "
                "zero-extends HOMING_PROP_SIZE extra input rows, everything "
                "else is a refusal" % (path, ckpt_in, ckpt_out,
                                       expected_in, expected_out))
    info = actor.load_state_dict(state, strict=False)
    missing = set(info.missing_keys)
    if missing - {"head_msg.weight", "head_msg.bias"} or info.unexpected_keys:
        raise RuntimeError("warm start %s is not loadable into this actor beyond "
                           "head_msg and the homing zero-extension: missing %s, "
                           "unexpected %s -- refusing"
                           % (path, sorted(missing), sorted(info.unexpected_keys)))
    if "log_std" in blob:
        with torch.no_grad():
            policy.log_std.copy_(blob["log_std"].to(policy.log_std.device))
    return int(blob.get("iteration", 0))


def apply_warm_start_message_policy(policy, cfg):
    """Quiet message start, after KILOBOT_INIT_ACTOR loads (both RL paths).

    The message head is never supervised by BC, so a warm-started head_msg is
    random noise -- and receivers were trained (on the tapes) with neighbor
    messages that were almost all zeros. Left alone, iteration 0 broadcasts
    noise on all nine message floats, shifting the clone's own input
    distribution and corrupting the navigation we are trying to fine-tune.
    Zeroing the head (and optionally clamping the message log-std) starts
    broadcasts at exactly the distribution the clone was trained under; the
    entropy bonus then grows message exploration over the run.

    motor_log_std is the same fix for the MOTOR dimensions, and it is the one
    that decides whether the warm start survives at all: a bc_offline
    checkpoint's saved log_std is an untrained placeholder (std 0.61), BC
    only ever fit the mean, and the eval harness runs deterministic actions
    (squash of the mean) so it never sees the placeholder either. The first
    stochastic rollout would execute 0.5*(tanh(N(mean, 0.61))+1) per wheel --
    random wheel speeds -- collapsing the warm start before any PPO update
    runs (measured: settled 0.002 from iteration 0 with std_m/i 0.05/0.61 in
    results/rl_v1_console.log; the deterministic eval of the same weights
    scores settled<5u 0.63). Setting it (e.g. -2.5 -> std 0.082) keeps
    executed motors within the clone's command precision.
    """
    if cfg.actor_type != "gru_split_observation":
        return
    with torch.no_grad():
        if getattr(cfg, "quiet_msg_head", False):
            policy.actor.head_msg.weight.zero_()
            policy.actor.head_msg.bias.zero_()
            if getattr(policy.actor, "msg_head_prop_input", False):
                # The beacon readout: the honest protocol as the head's
                # INITIALIZATION, not as a runtime override. slots 0-2 echo the
                # robot's own belief mean position (prop[8], prop[9]) and
                # position confidence (prop[12]; the heading concentration in
                # prop[13] is identically 1.0 under the zero heading-noise
                # filter, so the honest conf IS prop[12]). The tanh slopes are
                # least-squares inits, not exact inverses (1.3 minimizes
                # max|tanh(w x) - x| over x in [0, 0.9] at 0.078) --
                # msg_supervision refines them, and the conf slope 2.0 puts
                # the effective receiver-side activation gate
                # (tanh(2c) > PEER_CONF_MIN) at c ~ 0.87, matching
                # belief.py's own 0.85. Slots 3-8 stay zero: claims off.
                H = policy.actor.head1.out_features
                policy.actor.head_msg.weight[0, H + 8] = 1.3
                policy.actor.head_msg.weight[1, H + 9] = 1.3
                policy.actor.head_msg.weight[2, H + 12] = 2.0
                policy.actor.head_msg.bias[2] = float(getattr(cfg, "msg_conf_bias", 0.0))
                print("beacon readout init: slots 0-2 echo own belief position/conf "
                      "(broadcasts start as the honest protocol; slots 3-8 zero; "
                      "conf bias %+.2f)" % float(getattr(cfg, "msg_conf_bias", 0.0)))
            if getattr(cfg, "recv_gate", False):
                # The learned receiver's gate starts at the status-quo
                # receiver: pre-tanh +2.0 -> post-squash 0.964 -> g = 0.982,
                # sigma x1.018 -- within a rounding error of today's
                # ungated fusion. PPO learns from there whether to close
                # the gate (or, in principle, open it past 1).
                recv_gate_init = _env_float("KILOBOT_RECV_GATE_INIT", 2.0)
                policy.actor.head_msg.bias[3] = recv_gate_init
                print("receiver gate init: message slot 3 bias %+.2f (g ~ %.2f; "
                      "PPO learns from there)" % (recv_gate_init, 0.5 * (math.tanh(recv_gate_init) + 1.0)))
            if getattr(cfg, "learned_veto", False):
                # The learned broadcast veto (config.learned_veto, T2): the
                # zeroed head + the checkpoint's msg log_std (-0.5 -> std
                # 0.6) would sample slot 6 ~ N(0, 0.6^2) at iteration 0 --
                # silencing ~half of all rows at random, which is the one
                # start the veto must NOT have (it mutates the T1 writer
                # into a coin-flip mute before any gradient has moved).
                # Bias the pre-squash mean to +2.0: P(sample < 0) =
                # Phi(-2.0/0.6) ~ 4e-4, so the veto starts at "never
                # speak" (i.e. always TRANSMIT = the T1 writer, the exact
                # baseline RL is supposed to improve on) and the entropy
                # bonus explores silencing from there, direction confirmed
                # by the ladder: the channel's marginal value is positive
                # at every density, so the learned callee should have to
                # EARN silence, not be given it.
                veto_init = float(getattr(cfg, "veto_init", 2.0))
                policy.actor.head_msg.bias[6] = veto_init
                std = math.exp(float(policy.log_std[6]))
                p_veto = 0.5 * (1.0 + math.erf(-veto_init / std))
                print("veto init: message slot 6 bias %+.2f (transmits with "
                      "P(veto) ~ %.1e at iteration 0; the T1 writer's bias is "
                      "+2.0)" % (veto_init, p_veto))
            print("quiet message head: head_msg zeroed (broadcasts start at zero)")
        # The known-answer gate's off-optimum start (config.msg_bias_offset_*):
        # applied after every init above, so it shifts whatever start they set.
        for slot, name in ((0, "msg_bias_offset_x"), (2, "msg_bias_offset_conf")):
            off = float(getattr(cfg, name, 0.0))
            if off != 0.0:
                policy.actor.head_msg.bias[slot] += off
                print("known-answer start: head_msg.bias[%d] %+.3f (%s)" % (slot, off, name))
        msg_log_std = float(getattr(cfg, "msg_log_std", 0.0))
        if msg_log_std != 0.0:
            import policy as policy_mod
            policy.log_std[:MESSAGE_SIZE] = msg_log_std
            print("message log_std set to %.3f (motor dims keep the checkpoint's; "
                  "effective clamp floor is %.3f, so raise KILOBOT_LOG_STD_MIN if "
                  "the message std is being clamped)" % (msg_log_std, policy_mod.LOG_STD_MIN))
        motor_log_std = float(getattr(cfg, "motor_log_std", 0.0))
        if motor_log_std != 0.0:
            import policy as policy_mod
            policy.log_std[MESSAGE_SIZE:] = motor_log_std
            print("motor log_std set to %.3f (std %.3f -- the BC checkpoint's saved "
                  "log_std is an untrained placeholder of std %.3f that deterministic "
                  "eval never executes; see config.motor_log_std)"
                  % (motor_log_std, math.exp(motor_log_std),
                     math.exp(float(Config().log_std_init))))


def apply_stop_init(policy, cfg):
    """config.stop_sampled / arrived_bias_init (T2, phase 178): check the
    combination and set head_arrived's initial bias. Runs after any warm start."""
    if getattr(cfg, "stop_sampled", False):
        if cfg.actor_type != "gru_split_observation" or policy.actor.head_arrived is None:
            raise SystemExit("KILOBOT_STOP_SAMPLED needs the split actor with KILOBOT_USE_ARRIVED_HEAD=1")
        if getattr(cfg, "split_advantage", False):
            raise SystemExit("KILOBOT_STOP_SAMPLED is not wired for KILOBOT_SPLIT_ADVANTAGE")
    b = float(getattr(cfg, "arrived_bias_init", 0.0))
    if b != 0.0 and getattr(policy.actor, "head_arrived", None) is not None:
        with torch.no_grad():
            policy.actor.head_arrived.bias.fill_(b)
        print("arrived head bias init %+.2f (p ~ %.3f at a zero trunk)" % (b, 1.0 / (1.0 + math.exp(-b))))


def make_actor_opt(policy, cfg):
    """The actor optimizer, optionally with a separate learning rate for the
    message head.

    Rationale (first real run, docs/research/tuning.md phase 167): Adam's updates are
    scale-free -- with a consistent +/- gradient an untrained head's weights
    random-walk to O(lr * sqrt(steps)) within one iteration regardless of
    gradient magnitude. The quiet message start (head_msg zeroed) therefore
    un-quiets itself in a single iteration: the message mean drifts to ~0.1
    while the stored samples sit within the message std, and the low message
    std amplifies log-prob sensitivity by 1/std^2 -- iter-0 approx_kl
    measured 25.4. A separate, much lower lr for head_msg slows the walk and
    the learning together, which is the right shape for a head whose value
    signal arrives diluted ~1/m and delayed: it should learn over tens of
    iterations, not one. None (the default) = one group at cfg.actor_lr,
    unchanged.
    """
    msg_lr = _env_float("KILOBOT_MSG_LR", 0.0)
    freeze_rest = _env_bool("KILOBOT_FREEZE_REST", False)
    msg_params = [p for n, p in policy.named_parameters() if "head_msg" in n]
    if freeze_rest:
        # T2-iteration-2's curation scope (owner-approved fork (a)): freeze
        # everything but the message head. The first T2 run's failure is the
        # measured case for this: with the whole actor trainable at 600, the
        # reward's 256-tick windows never see a settled outcome and PPO
        # drifts the motor/arrival surface (T2-final settled 0.06 vs T1-fixed
        # 0.42, stopped 0.56 vs 0.97 -- docs/research/tuning.md phase 173 fs1
        # addendum's aftermath). A frozen navigation surface turns the
        # environment's response to any transmission policy into a fixed
        # function, which is the well-posed case for learning an allocation.
        # The message head's own gradient path is unaffected: PPO's loss
        # still touches it; Adam simply never updates the rest. The frozen
        # parameters STAY in the graph (forward runs as before); excluding
        # them from the optimizer (rather than zeroing grads) keeps
        # param_groups' bookkeeping honest and the checkpoint layouts
        # identical, so a T2a checkpoint loads anywhere a T2 one does.
        frozen = [p for n, p in policy.named_parameters()
                  if "head_msg" not in n and p.requires_grad]
        for p in frozen:
            p.requires_grad_(False)
        if msg_params:
            for p in msg_params:
                p.requires_grad_(True)
        # Per-row freeze when KILOBOT_PPO_ACTIVE_SLOTS selects message slot(s):
        # zero gradients on every inactive row of head_msg so payload/unused
        # weights stay bit-identical while only the gate row(s) update.
        from policy import parse_active_slots
        from kilobot_gnn import MESSAGE_SIZE
        active_slots = parse_active_slots(getattr(cfg, "ppo_active_slots", ""))
        msg_slots = [s for s in active_slots if s < MESSAGE_SIZE]
        if active_slots and msg_slots and hasattr(policy.actor, "head_msg"):
            hm = policy.actor.head_msg
            row_mask = torch.zeros(MESSAGE_SIZE, dtype=hm.bias.dtype, device=hm.bias.device)
            for s in msg_slots:
                row_mask[s] = 1.0
            hm.weight.register_hook(lambda g, m=row_mask: g * m.to(g.device, g.dtype).view(-1, 1))
            hm.bias.register_hook(lambda g, m=row_mask: g * m.to(g.device, g.dtype))
            print("FREEZE_REST: training head_msg rows %s only (lr=%s)" % (msg_slots, msg_lr or cfg.actor_lr))
        return torch.optim.Adam(msg_params, lr = msg_lr or cfg.actor_lr)
    if msg_lr > 0.0 and msg_params:
        other = [p for n, p in policy.named_parameters() if "head_msg" not in n]
        return torch.optim.Adam([
            {"params": other, "lr": cfg.actor_lr},
            {"params": msg_params, "lr": msg_lr},
        ])
    return torch.optim.Adam(policy.parameters(), lr=cfg.actor_lr)


def resolve_behavior(env):
    # Delegates to unity_env.resolve_behavior, the version that steps the
    # environment (bounded) until the Kilobot behavior registers. launch.py
    # carried its own non-stepping copy of the same concept: ml-agents only
    # registers a behavior once one of its agents has requested a decision,
    # so with a small swarm where nobody has an event on tick 0 -- 2 arenas,
    # a dozen robots -- the immediate check raised instead of stepping until
    # the heartbeat brought a behavior in. One definition, not two; the
    # explicit KILOBOT_BEHAVIOR override still wins.
    return unity_env.resolve_behavior(env, behavior_name=BEHAVIOR_NAME)


def check_latent_dim(encoder, pool, device):
    if len(pool) == 0:
        raise RuntimeError("No formation images found in %s." % FORMATIONS_DIR)
    with torch.no_grad():
        z = encoder(pool[0].to(device)).view(-1)
    if z.shape[0] != Z:
        raise RuntimeError(
            "Encoder latent width is %d but kilobot_gnn.Z is %d. "
            "Fix preprocess / the encoder, or change Z." % (z.shape[0], Z)
        )


def dump_behaviors(env):
    print("behaviors seen by Python:")
    for name in env.behavior_specs:
        spec = env.behavior_specs[name]
        shapes = [tuple(o.shape) for o in spec.observation_specs]
        print("  %s: obs=%s cont_actions=%d" % (name, shapes, spec.action_spec.continuous_size))


def make_env(worker_id):
    if MIN_BOTS is not None or MAX_BOTS is not None:
        if MIN_BOTS is None or MAX_BOTS is None:
            raise SystemExit("KILOBOT_MIN_BOTS and KILOBOT_MAX_BOTS must be set "
                             "together: a player whose swarm shrinks or grows between "
                             "episodes invalidates the trainer's per-trajectory robot "
                             "tips")
        os.environ["KILOBOT_MIN_BOTS"] = str(MIN_BOTS)
        os.environ["KILOBOT_MAX_BOTS"] = str(MAX_BOTS)
        if worker_id == 0:
            print("player swarm size pinned: min=max=%d (KILOBOT_MIN_BOTS/KILOBOT_MAX_BOTS)"
                  % MIN_BOTS)
    else:
        if worker_id == 0:
            print("KILOBOT_MIN_BOTS unset: the player trains at its own build "
                  "default swarm size (SwarmManager's Inspector values)")
    if SWARM_RNG is not None:
        # Offset per worker, and set immediately before this player launches:
        # SwarmManager reads KILOBOT_SWARM_RNG once, in Awake, from the
        # environment the player inherits from this process, so every worker
        # would otherwise run the identical sequence of arenas.
        #
        # Deliberately not KILOBOT_SEED, which seeds torch and numpy above: a
        # reproducible network init and a reproducible arena are separate
        # requests, and the player would silently pick up the former.
        os.environ["KILOBOT_SWARM_RNG"] = str(SWARM_RNG + worker_id)
    # The Unity player must load the SAME formations folder Python's image
    # pool / formation pool were built from, or its baked distance field
    # (node[:, 4]) and on-pixel targets never match the actor's observation.
    # eval_closed_loop.py does this via unity_env.set_player_env; launch.py's
    # RL path never did, so the player fell back to the build's default
    # Resources/Formations (which doesn't exist) and coverage was pinned at 0.
    # Set it here, before the player inherits the environment at startup.
    if FORMATIONS_DIR:
        os.environ["KILOBOT_FORMATIONS"] = os.path.abspath(FORMATIONS_DIR)
    # See BAKE_ROTATION_STEPS above: the player defaults to 1, which rotates
    # the baked distance field 90 degrees from the geometry the oracle, the
    # formation pool, and the settle metric all use. This must be set before
    # the player inherits the environment at startup.
    os.environ["KILOBOT_BAKE_ROTATION_STEPS"] = str(BAKE_ROTATION_STEPS)
    critic_channel = CriticChannel()
    params_channel = EnvironmentParametersChannel()
    engine_channel = EngineConfigurationChannel()
    # The player's own output (engine banner, physics backend, every Debug.Log
    # from every arena) otherwise interleaves with this run's training numbers,
    # since the player inherits this process's stdout. Redirected per worker;
    # KILOBOT_UNITY_LOG_DIR="" puts it back on the console.
    log_folder = unity_env.configure_player_logging()
    env = UnityEnvironment(
        file_name=BUILD_PATH,
        side_channels=[critic_channel, params_channel, engine_channel],
        no_graphics=NO_GRAPHICS,
        base_port=BASE_PORT,
        worker_id=worker_id,
        timeout_wait=TIMEOUT,
        log_folder=log_folder,
    )
    if worker_id == 0 and log_folder is not None:
        print("unity player log: %s/Player-<worker>.log" % log_folder)
    engine_channel.set_configuration_parameters(time_scale=TIME_SCALE)
    return env, critic_channel, params_channel
def run_eval(cfg):
    from checkpoint import load_for_eval
    from metrics import aggregate_payloads, rollout_stats
    weights = EVAL_WEIGHTS or RESUME
    if weights is None:
        raise SystemExit("eval needs KILOBOT_EVAL_WEIGHTS (or KILOBOT_RESUME) "
                         "pointing at a ckpt.pt or actor_final.pt")

    if MAX_EPISODE_STEPS is not None:
        # a real, separate bug of the exact same class as the rollout_steps
        # one below: `if MAX_EPISODE_STEPS is not None: cfg.max_episode_steps
        # = MAX_EPISODE_STEPS` (main()'s own copy of this) sits after `if
        # EVAL: run_eval(cfg); return`, so it never actually runs for the
        # eval path either. Confirmed directly from a real log: episodes
        # were resetting every ~2048 ticks -- Config's own plain default --
        # not the 1000000000 watch_actor.sh actually sets via
        # KILOBOT_MAX_EPISODE_STEPS, which was silently never reaching cfg
        # at all. Applied here, unconditionally (not gated on EVAL_LOG --
        # this affects every eval invocation, logged or not).
        cfg.max_episode_steps = MAX_EPISODE_STEPS

    if EVAL_LOG:
        # cfg.rollout_steps is never touched for the eval path at all (the
        # only two places that set it, --smoke and an explicit override,
        # both sit after `if EVAL: run_eval(cfg); return` in main() and so
        # never run here) -- it stays at Config's own plain default, 4096.
        # At KILOBOT_TIME_SCALE=1 (what watch_actor.sh always sets) that is
        # not a short wait: measured directly, even the pure-Python
        # simulation with no rendering and no real-time lock at all takes
        # ~110 seconds for 4096 ticks with a real 40-60 robot arena, and a
        # live Unity scene is a floor of at least that, likely more once
        # rendering and the real-time lock are added. With EVAL_ITERS
        # itself defaulting sky-high too (watch_actor.sh's own EPISODES
        # default, 999999, maps straight to it) the practical effect was:
        # the very first collect() call, and therefore the very first
        # logged line, could take minutes to arrive -- not a bug, just the
        # wrong granularity for a live, watched session. Shortened here
        # specifically when EVAL_LOG is on, so each collect() call returns
        # in a few real seconds instead: enough decisions for every robot
        # to be seen, not the thousands of ticks a genuine, full-episode
        # success/coverage summary would need. That summary becomes
        # meaningless at this length -- expected and fine, since the point
        # of EVAL_LOG is fast, live diagnostic output, not final metrics.
        original_rollout_steps = cfg.rollout_steps
        cfg.rollout_steps = max(1, cfg.heartbeat_ticks * 4)
        print("EVAL_LOG: cfg.rollout_steps %d -> %d for fast, responsive per-collect() logging "
              "(the eval results printed at the end will not be meaningful at this length -- "
              "that trade is intentional here, not a bug)"
              % (original_rollout_steps, cfg.rollout_steps))

    # Eval is single-process over one env; it collects CPU observations, so the
    # policy must be on CPU regardless of KILOBOT_DEVICE (which is for the GPU
    # learner). A few deterministic rollouts on CPU are cheap.
    device = "cpu"
    env, cc, pc = make_env(0)
    try:
        try:
            env.reset()
        except Exception as e:
            print("EVAL_LOG: env.reset() itself failed -- %r  (this means Unity never accepted "
                  "the connection at all: confirm the scene is in Play mode, and that "
                  "KILOBOT_BUILD_PATH/the Editor's own listen port match what this script is "
                  "trying to connect to)" % e)
            raise
        behavior_name = resolve_behavior(env)
        if EVAL_LOG:
            spec = env.behavior_specs[behavior_name]
            obs_shapes = [tuple(o.shape) for o in spec.observation_specs]
            print("EVAL_LOG: connected -- behavior_name=%r  observation_specs shapes=%s  "
                  "action continuous_size=%d"
                  % (behavior_name, obs_shapes, spec.action_spec.continuous_size))
        encoder = load_encoder(ENCODER_PATH, device, expected_dim=Z)
        pool = build_image_pool(FORMATIONS_DIR, preprocess, limit=MAX_FORMATIONS, device=device)
        check_latent_dim(encoder, pool, device)
        print("loaded encoder and %d formations" % len(pool))
        # Always computed, not gated behind
        # LOG_FORMATIONS -- Trainer._absolute_image_index needs this to
        # translate the local pool index into the absolute folder index
        # Unity's own file lookup expects. Cheap (filename strings only),
        # and formation_paths is cached per (folder, pattern, limit) since
        # cached, so this reuses build_image_pool's own call above rather
        # than re-scanning the folder.
        image_names = [os.path.basename(p) for p in formation_paths(FORMATIONS_DIR, limit=MAX_FORMATIONS)]

        # The split-observation actor navigates by the target-relative columns
        # of its own proprioception, resolved through cfg._oracle_formation_pool
        # (observation.py's KNOWN GAP). Without the pool here, EVERY robot's
        # has_target degrades to False and the prop target vector goes to zeros
        # -- an input the policy never saw in training -- so go_north and
        # wall_following still look perfect but navigating steers garbage
        # (measured as corner clustering in the GUI, phase 163). The RL paths
        # build this pool; the eval path must too.
        if cfg.actor_type == "gru_split_observation" and not hasattr(cfg, "_oracle_formation_pool"):
            from formations import build_formation_pool
            cfg._oracle_formation_pool = build_formation_pool(FORMATIONS_DIR, limit=MAX_FORMATIONS)
            print("formation pool built (%d formations) for split-observation target assignment"
                  % len(cfg._oracle_formation_pool))

        actor = build_actor(cfg).to(device)
        policy = GaussianPolicy(actor, cfg.log_std_init).to(device)
        trained_iter = load_for_eval(weights, policy, device)
        policy.eval()
        print("eval: loaded %s (trained to iter %d)" % (weights, trained_iter))
        if EVAL_LOG:
            all_params = torch.cat([p.detach().flatten() for p in actor.parameters()])
            nan_ct = int(torch.isnan(all_params).sum())
            print("EVAL_LOG: loaded actor weights -- %d params, mean=%.6f std=%.6f "
                  "min=%.4f max=%.4f nan_count=%d  (all near-zero, or any nan_count, "
                  "means the checkpoint itself is the problem, before Unity is even involved)"
                  % (all_params.numel(), float(all_params.mean()), float(all_params.std()),
                     float(all_params.min()), float(all_params.max()), nan_ct))

        trainer = Trainer(env, cc, pc, cfg, encoder, pool, behavior_name, image_names = image_names, formations_dir = FORMATIONS_DIR)
        trainer.setup()
        if EVAL_LOG:
            print("EVAL_LOG: cfg.motor_override = %r  (expect 'none' for the actor's own trained "
                  "output to actually drive the robots -- 'simple_oracle'/'oracle' would drive with "
                  "the oracle instead, which still moves, just not via the trained network)" % cfg.motor_override)
            print("EVAL_LOG: cfg.num_arenas=%r cfg.heartbeat_ticks=%r cfg.seed_layout=%r cfg.actor_type=%r"
                  % (cfg.num_arenas, cfg.heartbeat_ticks, cfg.seed_layout, cfg.actor_type))
            trainer._audit = True
            trainer._probe = True
            trainer._pos_track = True
        payloads = []
        for it in range(EVAL_ITERS):
            if EVAL_LOG:
                trainer._audit_log = []
                trainer._probe_log = []
                trainer._pos_log = []
            try:
                with torch.no_grad():
                    trainer.collect(policy, None, deterministic=True)
            except Exception as e:
                if EVAL_LOG:
                    print("EVAL_LOG iter %d: collect() itself raised -- %r  (this is a hard failure "
                          "in the Unity communication layer or the step loop, not a quiet symptom; "
                          "the traceback below is the real error)" % (it, e))
                raise
            payloads.append(trainer.rollout_payload())
            if EVAL_LOG:
                print_eval_log_summary(it, trainer._audit_log, trainer._probe_log, trainer._pos_log)

        agg = aggregate_payloads(payloads)
        stats = rollout_stats(agg)
        n_eps = len(agg["ep_records"])
        print("eval results over %d completed episodes (%d rollouts, deterministic actions):"
              % (n_eps, EVAL_ITERS))
        print("  success_rate        = %.3f" % stats.get("episodes/success_rate", float("nan")))
        print("  mean_final_coverage = %.3f" % stats.get("episodes/mean_final_coverage", float("nan")))
        print("  mean_step_coverage  = %.3f" % stats.get("rollout/mean_coverage", float("nan")))
    finally:
        env.close()


def uses_parallel_trainer(num_workers, mode):
    # ParallelTrainer only implements run(), not setup()/collect(), so every
    # diagnostic mode (bc, probe, reward_probe, audit, control) needs the
    # single-process Trainer regardless of worker count. Only "rl" can use it.
    return num_workers > 1 and mode == "rl"


def main():
    torch.set_num_threads(TORCH_THREADS)
    cfg = Config()
    cfg.device = DEVICE
    if NUM_ARENAS is not None:
        cfg.num_arenas = NUM_ARENAS

    if not NO_GRAPHICS and cfg.num_arenas > 2:
        show_radius = _env_bool("KILOBOT_SHOW_RADIUS", False)
        print("WARNING: KILOBOT_NO_GRAPHICS=false with KILOBOT_NUM_ARENAS=%d and "
              "KILOBOT_TIME_SCALE=%.1f. Rendering %d arenas (each up to a few hundred "
              "kilobots/seeds%s) in real time is far outside what graphics mode was tested "
              "at -- it was built for a single arena at a time to sanity-check spawns and "
              "behavior, not for full training runs. If Unity is slow to render this, the "
              "environment can go fully unresponsive and time out (KILOBOT_TIMEOUT=%ds), "
              "which looks identical to a crash from here since Unity gives no diagnostic "
              "back over the socket. For an actual training run, use KILOBOT_NO_GRAPHICS=true "
              "(the default). If you want to watch, use KILOBOT_NUM_ARENAS=1."
              % (cfg.num_arenas, TIME_SCALE, cfg.num_arenas,
                 " plus a radius disc per robot (KILOBOT_SHOW_RADIUS=true)" if show_radius else "",
                 TIMEOUT))

    # Each hyperparameter can be overridden by an environment variable so a sweep
    # can vary it without editing config.py. Unset variables keep the Config
    # default. These apply to training; eval also reads cfg.log_std_init.
    cfg.actor_lr = _env_float("KILOBOT_ACTOR_LR", cfg.actor_lr)
    cfg.critic_lr = _env_float("KILOBOT_CRITIC_LR", cfg.critic_lr)
    cfg.entropy_coef = _env_float("KILOBOT_ENTROPY_COEF", cfg.entropy_coef)
    cfg.clip = _env_float("KILOBOT_CLIP", cfg.clip)
    cfg.ppo_epochs = _env_int("KILOBOT_PPO_EPOCHS", cfg.ppo_epochs)
    cfg.ppo_active_slots = _env("KILOBOT_PPO_ACTIVE_SLOTS", cfg.ppo_active_slots)
    cfg.minibatch = _env_int("KILOBOT_MINIBATCH", cfg.minibatch)
    cfg.gamma = _env_float("KILOBOT_GAMMA", cfg.gamma)
    cfg.info_reward = _env_float("KILOBOT_INFO_REWARD", cfg.info_reward)
    cfg.info_reward_clip = _env_float("KILOBOT_INFO_REWARD_CLIP", cfg.info_reward_clip)
    cfg.info_credit = _env("KILOBOT_INFO_CREDIT", cfg.info_credit)
    cfg.split_advantage = _env_bool("KILOBOT_SPLIT_ADVANTAGE", cfg.split_advantage)
    cfg.msg_grad_shards = _env_int("KILOBOT_MSG_GRAD_SHARDS", cfg.msg_grad_shards)
    cfg.msg_dump_dir = _env("KILOBOT_MSG_DUMP_DIR", cfg.msg_dump_dir)
    cfg.msg_baseline = _env("KILOBOT_MSG_BASELINE", cfg.msg_baseline)
    cfg.msg_baseline_folds = _env_int("KILOBOT_MSG_BASELINE_FOLDS", cfg.msg_baseline_folds)
    cfg.msg_baseline_steps = _env_int("KILOBOT_MSG_BASELINE_STEPS", cfg.msg_baseline_steps)
    cfg.msg_bias_offset_x = _env_float("KILOBOT_MSG_BIAS_OFFSET_X", cfg.msg_bias_offset_x)
    cfg.msg_bias_offset_conf = _env_float("KILOBOT_MSG_BIAS_OFFSET_CONF", cfg.msg_bias_offset_conf)
    cfg.gae_lambda = _env_float("KILOBOT_GAE_LAMBDA", cfg.gae_lambda)
    cfg.max_grad_norm = _env_float("KILOBOT_MAX_GRAD_NORM", cfg.max_grad_norm)
    cfg.log_std_init = _env_float("KILOBOT_LOG_STD_INIT", cfg.log_std_init)
    cfg.r_on = _env_float("KILOBOT_R_ON", cfg.r_on)
    cfg.k_pos = _env_float("KILOBOT_K_POS", cfg.k_pos)
    cfg.tau_v = _env_float("KILOBOT_TAU_V", cfg.tau_v)
    cfg.l_scale = _env_float("KILOBOT_L_SCALE", cfg.l_scale)
    cfg.reward_shaping = _env_float("KILOBOT_REWARD_SHAPING", cfg.reward_shaping)
    cfg.target_shaping = _env_float("KILOBOT_TARGET_SHAPING", cfg.target_shaping)
    cfg.stop_bonus = _env_float("KILOBOT_STOP_BONUS", cfg.stop_bonus)
    cfg.stop_radius = _env_float("KILOBOT_STOP_RADIUS", cfg.stop_radius)
    cfg.global_shaping = _env_float("KILOBOT_GLOBAL_SHAPING", cfg.global_shaping)
    cfg.quiet_msg_head = _env_bool("KILOBOT_QUIET_MSG_HEAD", cfg.quiet_msg_head)
    cfg.msg_conf_bias = _env_float("KILOBOT_MSG_CONF_BIAS", cfg.msg_conf_bias)
    cfg.msg_log_std = _env_float("KILOBOT_MSG_LOG_STD", cfg.msg_log_std)
    # config.motor_log_std's own comment is the full rationale. The short
    # version: the warm start is executed stochastically in RL but was
    # evaluated deterministically, and the checkpoint's saved motor log_std
    # is an untrained placeholder (std 0.61) -- without this override the
    # first stochastic rollout drives the swarm on random wheel speeds and
    # the warm start is dead before PPO's first update.
    cfg.motor_log_std = _env_float("KILOBOT_MOTOR_LOG_STD", getattr(cfg, "motor_log_std", 0.0))
    cfg.msg_supervision = _env_float("KILOBOT_MSG_SUPERVISION", getattr(cfg, "msg_supervision", 0.0))
    # kilobot_gnn's SplitObservationActor comment has the full rationale. The
    # beacon is a readout of the robot's own filter state instead of a
    # function the trunk has to learn -- the design that keeps the warm
    # start intact.
    cfg.msg_head_prop_input = _env_bool("KILOBOT_MSG_HEAD_PROP_INPUT",
                                        getattr(cfg, "msg_head_prop_input", False))
    cfg.success_threshold = _env_float("KILOBOT_SUCCESS_THRESHOLD", cfg.success_threshold)
    cfg.actor_type = _env("KILOBOT_ACTOR", cfg.actor_type)
    cfg.gru_hidden = _env_int("KILOBOT_GRU_HIDDEN", cfg.gru_hidden)
    cfg.split_upscale_hidden = _env_int("KILOBOT_SPLIT_UPSCALE_HIDDEN", cfg.split_upscale_hidden)
    cfg.split_gru_hidden = _env_int("KILOBOT_SPLIT_GRU_HIDDEN", cfg.split_gru_hidden)
    cfg.split_head_hidden = _env_int("KILOBOT_SPLIT_HEAD_HIDDEN", cfg.split_head_hidden)
    # Direct, reported bug: watch_actor.sh had no way to pass either flag
    # through, so launch.py's own build_actor(cfg) (line ~31) always built
    # a plain actor -- no head_arrived, prop width 40 not 42 -- regardless
    # of what the checkpoint being loaded was actually trained with.
    # load_for_eval's own strict load_state_dict then correctly refused a
    # checkpoint saved with either flag on: "Unexpected key(s)...
    # head_arrived.weight" and a size mismatch on up1.weight (42 vs 40),
    # exactly the reported error. run_bc_monitored.py's own --use-arrived-
    # head/--use-turn-anchor never had an equivalent here since those two
    # flags didn't exist yet when this environment-variable block was
    # first written. Same _env_bool/default-preserving pattern as every
    # other flag on this block, so an unset variable changes nothing.
    cfg.use_arrived_head = _env_bool("KILOBOT_USE_ARRIVED_HEAD", cfg.use_arrived_head)
    cfg.use_turn_anchor = _env_bool("KILOBOT_USE_TURN_ANCHOR", cfg.use_turn_anchor)
    # config.py's own split_activation has the rationale. Same shape of switch
    # as the two flags above: a checkpoint trained under one activation is a
    # different function under another, and nothing in a state_dict records
    # which one it was, so evaluating or warm-starting from a bc_offline.py
    # checkpoint means setting this to what its meta says.
    cfg.split_activation = os.environ.get("KILOBOT_SPLIT_ACTIVATION", cfg.split_activation)
    # Everything run_bc_monitored.py exposes as a --flag, exposed here as an
    # environment variable, so KILOBOT_MODE=bc against real Unity trains under
    # the same pipeline as the replica rather than the pre-reservoir one.
    # Deliberately placed in this block, which runs BEFORE main()'s own
    # `if EVAL: run_eval(cfg); return` -- two separate bugs in this file
    # (rollout_steps, then max_episode_steps) came from
    # assignments sitting after that return and silently never applying.
    # Same _env_*/default-preserving pattern as every flag above, so an unset
    # variable changes nothing.
    # Config's own default is still "deepset", the original actor this file was
    # written around, and nothing here ever overrode it -- so KILOBOT_MODE=bc
    # against real Unity has only ever trained the deepset, never the
    # split-observation GRU that run_bc_monitored.py defaults to. Surfaced by a
    # real Unity run crashing on "'Actor' object has no attribute 'up1'".
    cfg.actor_type = _env("KILOBOT_ACTOR_TYPE", cfg.actor_type)
    cfg.val_tape_path = _env("KILOBOT_VAL_TAPE", getattr(cfg, "val_tape_path", ""))
    cfg.val_tape_interval = _env_int("KILOBOT_VAL_TAPE_INTERVAL", getattr(cfg, "val_tape_interval", 5))
    cfg.actor_recurrent = _env_bool("KILOBOT_ACTOR_RECURRENT", getattr(cfg, "actor_recurrent", True))
    cfg.bc_replay_capacity = _env_int("KILOBOT_BC_REPLAY_CAPACITY", getattr(cfg, "bc_replay_capacity", 0))
    cfg.bc_replay_balanced = _env_bool("KILOBOT_BC_REPLAY_BALANCED", getattr(cfg, "bc_replay_balanced", True))
    cfg.bc_replay_max_age = _env_int("KILOBOT_BC_REPLAY_MAX_AGE", getattr(cfg, "bc_replay_max_age", 0))
    cfg.bc_replay_evict = _env("KILOBOT_BC_REPLAY_EVICT", getattr(cfg, "bc_replay_evict", "random"))
    cfg.bc_replay_min_samples = _env_int("KILOBOT_BC_REPLAY_MIN_SAMPLES", getattr(cfg, "bc_replay_min_samples", 512))
    cfg.bc_replay_persist = _env_bool("KILOBOT_BC_REPLAY_PERSIST", getattr(cfg, "bc_replay_persist", False))
    cfg.bc_replay_save_interval = _env_int("KILOBOT_BC_REPLAY_SAVE_INTERVAL", getattr(cfg, "bc_replay_save_interval", 20))
    cfg.bc_motor_skip_arrived = _env_bool("KILOBOT_BC_MOTOR_SKIP_ARRIVED", getattr(cfg, "bc_motor_skip_arrived", False))
    cfg.bc_arrived_natural_prior = _env_bool("KILOBOT_BC_ARRIVED_NATURAL_PRIOR", getattr(cfg, "bc_arrived_natural_prior", False))
    cfg.bc_actor_eval_interval = _env_int("KILOBOT_BC_ACTOR_EVAL_INTERVAL", getattr(cfg, "bc_actor_eval_interval", 1))
    cfg.arrived_confidence_threshold = _env_float("KILOBOT_ARRIVED_CONFIDENCE_THRESHOLD", cfg.arrived_confidence_threshold)
    cfg.arrived_release_threshold = _env_float("KILOBOT_ARRIVED_RELEASE_THRESHOLD", getattr(cfg, "arrived_release_threshold", 0.0))
    cfg.stop_sampled = _env_bool("KILOBOT_STOP_SAMPLED", cfg.stop_sampled)
    cfg.arrived_bias_init = _env_float("KILOBOT_ARRIVED_BIAS_INIT", cfg.arrived_bias_init)
    # config.py's own arrived_freeze_hidden has the full rationale. Wired now
    # because every eval harness ran this OFF (the offline pipeline's tools
    # default it off: "a frozen recurrence at deployment is one the training
    # never saw") while launch.py's default silently kept Config's True -- so
    # a launch.py-launched run with arrived_release_threshold > 0 latches
    # robots whose GRU can then never evolve on unchanging observations, the
    # head logit can never drop back below the release bar, and every wrong
    # latch becomes a permanent strand. The eval numbers were measured with
    # this off; RL fine-tuning must match them or the release hysteresis is
    # dead on arrival.
    cfg.arrived_freeze_hidden = _env_bool("KILOBOT_ARRIVED_FREEZE_HIDDEN", cfg.arrived_freeze_hidden)
    cfg.turn_anchor_latch = _env_bool("KILOBOT_TURN_ANCHOR_LATCH", getattr(cfg, "turn_anchor_latch", True))
    # The arrival gate, deployed: swap (or OR) the learned arrived head for the
    # oracle's own closed-form rule (config.py's use_closed_form_arrived /
    # closed_form_arrival_dist / closed_form_hybrid). Same default-preserving
    # pattern as every flag above, so an unset variable changes nothing -- this
    # is what makes a "watching the hybrid" run actually run the hybrid instead
    # of silently the plain learned-head gate. 0 arrival distance (the Config
    # default) means cfg.tau_v, the oracle's own rule; the actor's own filter
    # under-reports closeness, so the hybrid's 0.08 is the measured value.
    cfg.use_closed_form_arrived = _env_bool("KILOBOT_USE_CLOSED_FORM_ARRIVED",
                                            getattr(cfg, "use_closed_form_arrived", False))
    cfg.closed_form_arrival_dist = _env_float("KILOBOT_CLOSED_FORM_ARRIVAL_DIST",
                                              getattr(cfg, "closed_form_arrival_dist", 0.0))
    cfg.closed_form_hybrid = _env_bool("KILOBOT_CLOSED_FORM_HYBRID",
                                       getattr(cfg, "closed_form_hybrid", False))
    cfg.closed_form_and_gate = _env_bool("KILOBOT_CLOSED_FORM_AND",
                                         getattr(cfg, "closed_form_and_gate", False))
    cfg.closed_form_release = _env_bool("KILOBOT_CLOSED_FORM_RELEASE",
                                        getattr(cfg, "closed_form_release", False))
    cfg.release_repudiate_conf = _env_float("KILOBOT_RELEASE_REPUDIATE_CONF",
                                            getattr(cfg, "release_repudiate_conf", 0.15))
    cfg.release_repudiate_dist = _env_float("KILOBOT_RELEASE_REPUDIATE_DIST",
                                            getattr(cfg, "release_repudiate_dist", 0.12))
    # The three auxiliary heads (arrived, state, wall) plus the oracle head and
    # steer feature. Same direct bug the two flags above fixed: build_actor(cfg)
    # here has no access to what a checkpoint was trained with, and load_for_eval
    # strictly refuses a mismatch ("head_state.weight" unexpected, up1 width 40
    # vs 42) for any watching/eval run of a bc_offline checkpoint -- which ships
    # all of these on. _env_bool/default-preserving like the rest of the block.
    cfg.use_state_head = _env_bool("KILOBOT_USE_STATE_HEAD", cfg.use_state_head)
    cfg.use_wall_head = _env_bool("KILOBOT_USE_WALL_HEAD", cfg.use_wall_head)
    cfg.use_oracle_head = _env_bool("KILOBOT_USE_ORACLE_HEAD", cfg.use_oracle_head)
    cfg.oracle_head_form = os.environ.get("KILOBOT_ORACLE_HEAD_FORM", cfg.oracle_head_form)
    # The oracle-form residual's two scales (pp_01: a clone with steering
    # authority opens the differential half). warm_start_load refuses a
    # checkpoint whose meta disagrees with them.
    cfg.oracle_residual = _env_float("KILOBOT_ORACLE_RESIDUAL", cfg.oracle_residual)
    cfg.oracle_residual_turn = _env_float("KILOBOT_ORACLE_RESIDUAL_TURN", cfg.oracle_residual_turn)
    cfg.closed_form_mean_dist = _env_bool("KILOBOT_CLOSED_FORM_MEAN_DIST", cfg.closed_form_mean_dist)
    cfg.fix_path_proprio = _env_bool("KILOBOT_FIX_PATH_PROPRIO", cfg.fix_path_proprio)
    cfg.peak_obs_proprio = _env_bool("KILOBOT_PEAK_OBS_PROPRIO", cfg.peak_obs_proprio)
    cfg.peak_servo = _env_bool("KILOBOT_PEAK_SERVO", cfg.peak_servo)
    cfg.use_steer_feature = _env_bool("KILOBOT_USE_STEER_FEATURE", cfg.use_steer_feature)
    # The reservoir persists next to whatever BC_OUT the run writes its actor
    # to, matching run_bc_monitored.py's own <out_dir>/bc_reservoir.pt.
    if BC_OUT:
        cfg.bc_replay_path = os.path.join(os.path.dirname(os.path.abspath(BC_OUT)) or ".",
                                           "bc_reservoir.pt")
    cfg.split_prop_scale = _env_float("KILOBOT_SPLIT_PROP_SCALE", cfg.split_prop_scale)
    cfg.split_prop_time_scale = _env_float("KILOBOT_SPLIT_PROP_TIME_SCALE", cfg.split_prop_time_scale)
    cfg.split_seed_weight_boost = _env_float("KILOBOT_SPLIT_SEED_WEIGHT_BOOST", cfg.split_seed_weight_boost)
    cfg.prop_max_speed = _env_float("KILOBOT_PROP_MAX_SPEED", cfg.prop_max_speed)
    cfg.prop_wheelbase = _env_float("KILOBOT_PROP_WHEELBASE", cfg.prop_wheelbase)
    cfg.prop_scale = _env_float("KILOBOT_PROP_SCALE", cfg.prop_scale)
    cfg.prop_time_scale = _env_float("KILOBOT_PROP_TIME_SCALE", cfg.prop_time_scale)
    cfg.prop_cum_scale = _env_float("KILOBOT_PROP_CUM_SCALE", cfg.prop_cum_scale)
    cfg.reward_mode = _env("KILOBOT_REWARD_MODE", cfg.reward_mode)
    cfg.target_acc_weight = _env_float("KILOBOT_TARGET_ACC_WEIGHT", cfg.target_acc_weight)
    cfg.target_acc_sigma = _env_float("KILOBOT_TARGET_ACC_SIGMA", cfg.target_acc_sigma)
    cfg.target_time_cost = _env_float("KILOBOT_TARGET_TIME_COST", cfg.target_time_cost)
    cfg.success_metric = _env("KILOBOT_SUCCESS_METRIC", cfg.success_metric)
    cfg.global_potential_sigma = _env_float("KILOBOT_GLOBAL_POTENTIAL_SIGMA", cfg.global_potential_sigma)
    # The belief-error reward terms (docs/research/tuning.md, the transmission phase):
    # per-robot PBRS on own belief error, plus the belief band of the shared
    # arena potential -- the band that moves during localization, where a
    # helpful broadcast does its work and where the settled kernel alone is
    # structurally flat.
    cfg.belief_shaping = _env_float("KILOBOT_BELIEF_SHAPING", getattr(cfg, "belief_shaping", 0.0))
    cfg.belief_potential_sigma = _env_float("KILOBOT_BELIEF_POTENTIAL_SIGMA",
                                            getattr(cfg, "belief_potential_sigma", 0.20))
    cfg.belief_potential_weight = _env_float("KILOBOT_BELIEF_POTENTIAL_WEIGHT",
                                             getattr(cfg, "belief_potential_weight", 1.0))
    cfg.beacon_honesty = _env_float("KILOBOT_BEACON_HONESTY", getattr(cfg, "beacon_honesty", 0.0))
    cfg.speed_weight = _env_float("KILOBOT_SPEED_WEIGHT", cfg.speed_weight)
    cfg.steer_weight = _env_float("KILOBOT_STEER_WEIGHT", cfg.steer_weight)
    cfg.seed_layout = _env("KILOBOT_SEED_LAYOUT", cfg.seed_layout)
    cfg.belief_comms = _env_bool("KILOBOT_BELIEF_COMMS", cfg.belief_comms)
    # config.belief_comms_learned: with belief_comms on, let the POLICY's
    # message head supply the beacon content instead of the honest-position
    # override. Same default-preserving pattern as every flag above.
    cfg.belief_comms_learned = _env_bool("KILOBOT_BELIEF_COMMS_LEARNED",
                                         getattr(cfg, "belief_comms_learned", False))
    cfg.msg_silent = _env_bool("KILOBOT_MSG_SILENT", cfg.msg_silent)
    # Phase-169 protocol knobs (docs/research/tuning.md): the receiver-side fusion and
    # arrival-gate protection the stage-A diagnostics run behind. Same
    # default-preserving pattern as every flag above.
    cfg.tc_peer_zero = _env_bool("KILOBOT_TC_PEER_ZERO", getattr(cfg, "tc_peer_zero", False))
    cfg.peer_fusion = _env("KILOBOT_PEER_FUSION", cfg.peer_fusion)
    cfg.filter_heading_noise = _env_float("KILOBOT_FILTER_HEADING_NOISE", cfg.filter_heading_noise)
    cfg.filter_pos_noise = _env_float("KILOBOT_FILTER_POS_NOISE", cfg.filter_pos_noise)
    cfg.heading_fix = _env_bool("KILOBOT_HEADING_FIX", cfg.heading_fix)
    cfg.heading_fix_conf = _env_float("KILOBOT_HEADING_FIX_CONF", cfg.heading_fix_conf)
    cfg.heading_fix_min_leg = _env_float("KILOBOT_HEADING_FIX_MIN_LEG", cfg.heading_fix_min_leg)
    cfg.heading_fix_max_deg = _env_float("KILOBOT_HEADING_FIX_MAX_DEG", cfg.heading_fix_max_deg)
    cfg.heading_fix_ratio_tol = _env_float("KILOBOT_HEADING_FIX_RATIO_TOL", cfg.heading_fix_ratio_tol)
    cfg.heading_fix_gain = _env_float("KILOBOT_HEADING_FIX_GAIN", cfg.heading_fix_gain)
    cfg.peak_fix = _env_bool("KILOBOT_PEAK_FIX", cfg.peak_fix)
    cfg.filter_mcl_rescue = _env_bool("KILOBOT_FILTER_MCL_RESCUE", cfg.filter_mcl_rescue)
    cfg.peak_fix_turn_max = _env_float("KILOBOT_PEAK_FIX_TURN_MAX", cfg.peak_fix_turn_max)
    cfg.peak_fix_align_max = _env_float("KILOBOT_PEAK_FIX_ALIGN_MAX", cfg.peak_fix_align_max)
    cfg.beacon_arrived_only = _env_bool("KILOBOT_BEACON_ARRIVED_ONLY",
                                        getattr(cfg, "beacon_arrived_only", False))
    cfg.peer_innovation_min = _env_float("KILOBOT_PEER_INNOVATION_MIN",
                                         getattr(cfg, "peer_innovation_min", 0.0))
    cfg.peer_conf_min = _env_float("KILOBOT_PEER_CONF_MIN",
                                   getattr(cfg, "peer_conf_min", 0.85))
    cfg.beacon_anchored_min_conf = _env_float("KILOBOT_BEACON_ANCHORED_MIN_CONF",
                                              getattr(cfg, "beacon_anchored_min_conf", 0.0))
    cfg.hop_comms = _env_bool("KILOBOT_HOP_COMMS",
                              getattr(cfg, "hop_comms", False))
    cfg.recv_gate = _env_bool("KILOBOT_RECV_GATE",
                              getattr(cfg, "recv_gate", False))
    cfg.arrival_min_anchored = _env_bool("KILOBOT_ARRIVAL_MIN_ANCHORED",
                                         getattr(cfg, "arrival_min_anchored", False))
    cfg.arrival_persist = _env_int("KILOBOT_ARRIVAL_PERSIST", getattr(cfg, "arrival_persist", 1))
    # Phase-170 peer-fix knobs (config.py has the full rationale): the
    # multi-beacon position fix that replaces single-ring peer fusion.
    cfg.peer_fix = _env_bool("KILOBOT_PEER_FIX", getattr(cfg, "peer_fix", False))
    cfg.peer_fix_topk = _env_int("KILOBOT_PEER_FIX_TOPK", getattr(cfg, "peer_fix_topk", 6))
    cfg.peer_fix_resid_max = _env_float("KILOBOT_PEER_FIX_RESID_MAX",
                                        getattr(cfg, "peer_fix_resid_max", 1.5))
    cfg.peer_inject_min_spread = _env_float("KILOBOT_PEER_INJECT_MIN_SPREAD",
                                            getattr(cfg, "peer_inject_min_spread", 0.2))
    cfg.peer_inject_cooldown_ticks = _env_int("KILOBOT_PEER_INJECT_COOLDOWN_TICKS",
                                              getattr(cfg, "peer_inject_cooldown_ticks", 400))
    # Phase-171/172 evidence channel + the T2 learning surface (config.py has
    # the full rationale for each knob; evidence.py documents the wire
    # format). Same default-preserving pattern as every flag above -- until
    # this block the ONLY path that could enable the channel was
    # tools/eval_closed_loop.py's args, so the RL fine-tune could never train
    # the thing the density ladder measured. Ports the eval tool's guards so
    # invalid combinations fail loudly here too instead of silently
    # interacting through trainer's writer path.
    cfg.evidence_comms = _env_bool("KILOBOT_EVIDENCE_COMMS", getattr(cfg, "evidence_comms", False))
    cfg.evidence_beacon_conf = _env_float("KILOBOT_EVIDENCE_BEACON_CONF",
                                          getattr(cfg, "evidence_beacon_conf", 0.7))
    cfg.disclosure_recency_ticks = _env_int("KILOBOT_DISCLOSURE_RECENCY_TICKS",
                                            getattr(cfg, "disclosure_recency_ticks", 2000))
    cfg.claim_store_capacity = _env_int("KILOBOT_CLAIM_STORE_CAPACITY",
                                        getattr(cfg, "claim_store_capacity", 8))
    cfg.claim_odo_var_rate = _env_float("KILOBOT_CLAIM_ODO_VAR_RATE",
                                        getattr(cfg, "claim_odo_var_rate", 0.004))
    cfg.consensus_agreement_min = _env_float("KILOBOT_CONSENSUS_AGREEMENT_MIN",
                                             getattr(cfg, "consensus_agreement_min", 0.10))
    cfg.referral_homing = _env_bool("KILOBOT_REFERRAL_HOMING",
                                    getattr(cfg, "referral_homing", False))
    cfg.homing_grace_ticks = _env_int("KILOBOT_HOMING_GRACE_TICKS",
                                      getattr(cfg, "homing_grace_ticks", 120))
    cfg.homing_budget_ticks = _env_int("KILOBOT_HOMING_BUDGET_TICKS",
                                       getattr(cfg, "homing_budget_ticks", 400))
    cfg.homing_proprio = _env_bool("KILOBOT_HOMING_PROPRIO",
                                   getattr(cfg, "homing_proprio", False))
    cfg.learned_veto = _env_bool("KILOBOT_LEARNED_VETO",
                                 getattr(cfg, "learned_veto", False))
    cfg.learned_self_trust = _env_bool("KILOBOT_LEARNED_SELF_TRUST",
                                       getattr(cfg, "learned_self_trust", False))
    # The veto's initial pre-squash bias (apply_warm_start_message_policy).
    # Default +2.0 = the T1 writer (P(veto) ~ 4e-4 at std 0.6); the
    # exploration variant sets ~0.5 (P(veto) ~ 20% at iteration 0) to test
    # whether the veto CAN learn when silence is reachable from the start.
    # Applies on RESUME too: load_checkpoint restores the checkpoint's own
    # bias, so the re-application below is what makes an exploration run of
    # an already-trained veto possible.
    cfg.veto_init = _env_float("KILOBOT_VETO_INIT",
                               getattr(cfg, "veto_init", 2.0))
    if cfg.evidence_comms and (cfg.hop_comms or cfg.recv_gate):
        raise SystemExit("KILOBOT_EVIDENCE_COMMS is incompatible with KILOBOT_HOP_COMMS/"
                         "KILOBOT_RECV_GATE: retired slot usage collides (eval_closed_loop "
                         "raises on the same combination -- tools/eval_closed_loop.py:388)")
    if cfg.referral_homing and not cfg.evidence_comms:
        raise SystemExit("KILOBOT_REFERRAL_HOMING requires KILOBOT_EVIDENCE_COMMS: the "
                         "referral store's senders are the evidence channel's disclosure "
                         "writers (eval_closed_loop applies the same AND)")
    if cfg.learned_veto and not (cfg.evidence_comms or (cfg.belief_comms and not cfg.belief_comms_learned)):
        raise SystemExit("KILOBOT_LEARNED_VETO requires KILOBOT_EVIDENCE_COMMS or plain "
                         "honest KILOBOT_BELIEF_COMMS (slot 6 talk gate)")
    if cfg.learned_self_trust and not cfg.evidence_comms:
        raise SystemExit("KILOBOT_LEARNED_SELF_TRUST requires KILOBOT_EVIDENCE_COMMS: "
                         "slot 7 is a self-trust annotation only under the disclosure "
                         "wire format (docs/research/t2b_design.md)")
    # Append each robot's 11 belief_read values to the CRITIC's node inputs so
    # the value baseline can represent localization state -- REQUIRED for PPO
    # to baseline the belief-error reward terms properly, and missing here
    # until now: tools/launch_rl_o3.sh has set KILOBOT_CRITIC_BELIEF_FEATURES
    # since that script was written, but launch.py never read it, so every
    # launch.py-run run silently ignored it (the same env-wiring-divergence
    # class as phase 167's KILOBOT_ARRIVED_FREEZE_HIDDEN).
    cfg.critic_belief_features = _env_bool("KILOBOT_CRITIC_BELIEF_FEATURES",
                                           getattr(cfg, "critic_belief_features", False))
    cfg.belief_conf_bonus = _env_float("KILOBOT_BELIEF_CONF_BONUS", cfg.belief_conf_bonus)
    cfg.belief_conf_bonus_iters = _env_int("KILOBOT_BELIEF_CONF_BONUS_ITERS", cfg.belief_conf_bonus_iters)
    cfg.seed_find_bonus = _env_float("KILOBOT_SEED_FIND_BONUS", cfg.seed_find_bonus)
    cfg.wall_find_penalty = _env_float("KILOBOT_WALL_FIND_PENALTY", cfg.wall_find_penalty)
    cfg.heartbeat_ticks = _env_int("KILOBOT_HEARTBEAT_TICKS", cfg.heartbeat_ticks)
    if cfg.heartbeat_ticks > 0 and cfg.actor_type == "deepset":
        raise ValueError("KILOBOT_HEARTBEAT_TICKS requires the gru or gru_split_observation "
                         "actor; the deepset database has no representation for an "
                         "event-less decision")
    _fm = _env("KILOBOT_FORCE_MOTOR", "")
    if _fm:
        parts = _fm.split(",")
        cfg.force_motor = (float(parts[0]), float(parts[1]))
    cfg.k_sep = _env_float("KILOBOT_K_SEP", cfg.k_sep)
    cfg.tau_sep = _env_float("KILOBOT_TAU_SEP", cfg.tau_sep)
    cfg.r_pack = _env_float("KILOBOT_R_PACK", cfg.r_pack)
    cfg.pack_range = _env_float("KILOBOT_PACK_RANGE", cfg.pack_range)
    cfg.actor_priv_mode = os.environ.get("KILOBOT_ACTOR_PRIV_MODE", cfg.actor_priv_mode)
    cfg.motor_override = os.environ.get("KILOBOT_MOTOR_OVERRIDE", cfg.motor_override)

    # Deliberately placed AFTER every cfg field these guards read has been
    # assigned. Placed earlier, the heartbeat guard fired on a real Unity run
    # that had KILOBOT_HEARTBEAT_TICKS=48 set correctly, because
    # cfg.heartbeat_ticks is assigned further down this same block -- the same
    # read-before-assign ordering that produced the phase-137 rollout_steps and
    # the later max_episode_steps bugs in this file.
    if MODE == "bc" and cfg.actor_type == "gru_split_observation" and cfg.heartbeat_ticks <= 0:
        raise SystemExit("KILOBOT_MODE=bc with the split-observation actor requires "
                         "KILOBOT_HEARTBEAT_TICKS > 0 (48 is what every replica run used): "
                         "with heartbeat_ticks=0 a robot that never comes into range of a seed "
                         "or neighbour never makes a single decision, measured at ~26% of "
                         "robots stuck for a whole rollout")
    if cfg.bc_replay_capacity > 0 and BC_TEACHER != "simple_oracle":
        raise SystemExit("KILOBOT_BC_REPLAY_CAPACITY requires KILOBOT_BC_TEACHER=simple_oracle: "
                         "bc_train's own default teacher (%r) never calls simple_oracle_motors, "
                         "so no per-decision oracle state labels exist and every sample lands in "
                         "the reservoir as _unlabelled -- balanced sampling then has nothing to "
                         "balance and silently degrades to uniform" % BC_TEACHER)
    if cfg.actor_type != "gru_split_observation" and (cfg.bc_replay_capacity > 0
            or cfg.bc_motor_skip_arrived or not getattr(cfg, "actor_recurrent", True)):
        raise SystemExit("KILOBOT_BC_REPLAY_CAPACITY / KILOBOT_BC_MOTOR_SKIP_ARRIVED / "
                         "KILOBOT_ACTOR_RECURRENT=false require "
                         "KILOBOT_ACTOR_TYPE=gru_split_observation -- cfg.actor_type is "
                         "currently %r (Config's own default is \"deepset\")" % cfg.actor_type)
    if cfg.bc_motor_skip_arrived and not cfg.use_arrived_head:
        raise SystemExit("KILOBOT_BC_MOTOR_SKIP_ARRIVED requires KILOBOT_USE_ARRIVED_HEAD: "
                         "without the arrived head nothing stops a robot, since the motor head "
                         "is deliberately never trained to output [0,0]")
    if cfg.arrived_release_threshold > 0 and cfg.arrived_release_threshold >= cfg.arrived_confidence_threshold:
        raise SystemExit("KILOBOT_ARRIVED_RELEASE_THRESHOLD must be strictly below "
                         "KILOBOT_ARRIVED_CONFIDENCE_THRESHOLD (it is a hysteresis floor)")
    cfg.oracle_known_start_heading = _env_bool("KILOBOT_ORACLE_KNOWN_START_HEADING", cfg.oracle_known_start_heading)
    cfg.oracle_shared_event = _env_bool("KILOBOT_ORACLE_SHARED_EVENT", cfg.oracle_shared_event)
    cfg.oracle_fuse_seeds = _env_bool("KILOBOT_ORACLE_FUSE_SEEDS", cfg.oracle_fuse_seeds)
    cfg.oracle_orbit_axis_trust_threshold = _env_float("KILOBOT_ORACLE_ORBIT_AXIS_TRUST_THRESHOLD", cfg.oracle_orbit_axis_trust_threshold)
    cfg.oracle_send_visual_state = _env_bool("KILOBOT_ORACLE_SEND_VISUAL_STATE", cfg.oracle_send_visual_state)
    cfg.oracle_debug_wall_log = _env_bool("KILOBOT_ORACLE_DEBUG_WALL_LOG", cfg.oracle_debug_wall_log)
    cfg.oracle_perfect_heading = _env_bool("KILOBOT_ORACLE_PERFECT_HEADING", cfg.oracle_perfect_heading)
    # renewal oracle (the amended-task baseline, renewal_oracle.py) and the
    # true-odometry-slip dials it exists for. The slip sigmas/seed mirror the
    # Unity-side env vars (MotionNoise.cs parses the same names) so a launch
    # log reproduces the player's motion; KILOBOT_MOTION_NOISE sets
    # belief.MOTION_NOISE so every particle filter models the slip honestly
    # (conf decays as error accumulates) -- under slip an optimistic filter
    # is the old invisible-divergence failure mode.
    cfg.renewal_wall_exit_conf = _env_float("KILOBOT_RENEWAL_WALL_EXIT_CONF", cfg.renewal_wall_exit_conf)
    cfg.renewal_conf_min = _env_float("KILOBOT_RENEWAL_CONF_MIN", cfg.renewal_conf_min)
    cfg.renewal_heading_noise = _env_float("KILOBOT_RENEWAL_HEADING_NOISE", cfg.renewal_heading_noise)
    cfg.renewal_peer_comms = _env_bool("KILOBOT_RENEWAL_PEER_COMMS", cfg.renewal_peer_comms)
    cfg.renewal_peer_conf_min = _env_float("KILOBOT_RENEWAL_PEER_CONF_MIN", cfg.renewal_peer_conf_min)
    cfg.renewal_peer_gate = _env_float("KILOBOT_RENEWAL_PEER_GATE", cfg.renewal_peer_gate)
    cfg.renewal_peer_send = _env("KILOBOT_RENEWAL_PEER_SEND", cfg.renewal_peer_send)
    cfg.renewal_peer_fresh_ticks = _env_int("KILOBOT_RENEWAL_PEER_FRESH_TICKS", cfg.renewal_peer_fresh_ticks)
    cfg.renewal_peer_calib_err = _env_float("KILOBOT_RENEWAL_PEER_CALIB_ERR", cfg.renewal_peer_calib_err)
    cfg.renewal_controller = _env("KILOBOT_RENEWAL_CONTROLLER", cfg.renewal_controller)
    cfg.renewal_tangent_offset_set = _env_float("KILOBOT_RENEWAL_TANGENT_OFFSET_SET", cfg.renewal_tangent_offset_set)
    cfg.renewal_tangent_inward = _env_float("KILOBOT_RENEWAL_TANGENT_INWARD", cfg.renewal_tangent_inward)
    cfg.renewal_sigma_construct_max = _env_float("KILOBOT_RENEWAL_SIGMA_CONSTRUCT_MAX", cfg.renewal_sigma_construct_max)
    cfg.renewal_track_enter = _env_float("KILOBOT_RENEWAL_TRACK_ENTER", cfg.renewal_track_enter)
    cfg.renewal_offset_set = _env_float("KILOBOT_RENEWAL_OFFSET_SET", cfg.renewal_offset_set)
    cfg.renewal_conv_len = _env_float("KILOBOT_RENEWAL_CONV_LEN", cfg.renewal_conv_len)
    cfg.renewal_alpha_cmd_max = _env_float("KILOBOT_RENEWAL_ALPHA_CMD_MAX", cfg.renewal_alpha_cmd_max)
    cfg.renewal_pivot_max = _env_float("KILOBOT_RENEWAL_PIVOT_MAX", cfg.renewal_pivot_max)
    cfg.renewal_pivot_min = _env_float("KILOBOT_RENEWAL_PIVOT_MIN", cfg.renewal_pivot_min)
    cfg.renewal_peak_margin = _env_float("KILOBOT_RENEWAL_PEAK_MARGIN", cfg.renewal_peak_margin)
    cfg.renewal_peak_min_gap = _env_float("KILOBOT_RENEWAL_PEAK_MIN_GAP", cfg.renewal_peak_min_gap)
    cfg.renewal_nopeak_path = _env_float("KILOBOT_RENEWAL_NOPEAK_PATH", cfg.renewal_nopeak_path)
    cfg.renewal_fix_spread_max = _env_float("KILOBOT_RENEWAL_FIX_SPREAD_MAX", cfg.renewal_fix_spread_max)
    cfg.renewal_fix_blend = _env_bool("KILOBOT_RENEWAL_FIX_BLEND", cfg.renewal_fix_blend)
    cfg.renewal_fix_meas_floor = _env_float("KILOBOT_RENEWAL_FIX_MEAS_FLOOR", cfg.renewal_fix_meas_floor)
    cfg.renewal_contact_sigma = _env_float("KILOBOT_RENEWAL_CONTACT_SIGMA", cfg.renewal_contact_sigma)
    cfg.renewal_count_max_path = _env_float("KILOBOT_RENEWAL_COUNT_MAX_PATH", cfg.renewal_count_max_path)
    cfg.renewal_count_shift_max = _env_float("KILOBOT_RENEWAL_COUNT_SHIFT_MAX", cfg.renewal_count_shift_max)
    cfg.renewal_gap_lo = _env_float("KILOBOT_RENEWAL_GAP_LO", cfg.renewal_gap_lo)
    cfg.renewal_gap_hi = _env_float("KILOBOT_RENEWAL_GAP_HI", cfg.renewal_gap_hi)
    cfg.renewal_pos_noise = _env_float("KILOBOT_RENEWAL_POS_NOISE", cfg.renewal_pos_noise)
    cfg.renewal_meas_sigma = _env_float("KILOBOT_RENEWAL_MEAS_SIGMA", cfg.renewal_meas_sigma)
    cfg.renewal_private_filter = _env_bool("KILOBOT_RENEWAL_PRIVATE_FILTER", cfg.renewal_private_filter)
    cfg.renewal_calib_residual = _env_float("KILOBOT_RENEWAL_CALIB_RESIDUAL", cfg.renewal_calib_residual)
    cfg.renewal_calib_sigma_c = _env_float("KILOBOT_RENEWAL_CALIB_SIGMA_C", cfg.renewal_calib_sigma_c)
    cfg.renewal_calib_sigma_b = _env_float("KILOBOT_RENEWAL_CALIB_SIGMA_B", cfg.renewal_calib_sigma_b)
    cfg.renewal_calib_jump_max = _env_float("KILOBOT_RENEWAL_CALIB_JUMP_MAX", cfg.renewal_calib_jump_max)
    cfg.renewal_calib_min_n = _env_int("KILOBOT_RENEWAL_CALIB_MIN_N", cfg.renewal_calib_min_n)
    cfg.renewal_sigma_from_heading_max = _env_float("KILOBOT_RENEWAL_SIGMA_FROM_HEADING_MAX",
                                                    cfg.renewal_sigma_from_heading_max)
    cfg.renewal_arrive_dist = _env_float("KILOBOT_RENEWAL_ARRIVE_DIST", cfg.renewal_arrive_dist)
    cfg.renewal_leg_err_max = _env_float("KILOBOT_RENEWAL_LEG_ERR_MAX", cfg.renewal_leg_err_max)
    cfg.renewal_near_dist = _env_float("KILOBOT_RENEWAL_NEAR_DIST", cfg.renewal_near_dist)
    cfg.renewal_arc_inner = _env_float("KILOBOT_RENEWAL_ARC_INNER", cfg.renewal_arc_inner)
    cfg.renewal_trend_alpha = _env_float("KILOBOT_RENEWAL_TREND_ALPHA", cfg.renewal_trend_alpha)
    cfg.renewal_stale_ticks = _env_int("KILOBOT_RENEWAL_STALE_TICKS", cfg.renewal_stale_ticks)
    cfg.renewal_lost_ticks = _env_int("KILOBOT_RENEWAL_LOST_TICKS", cfg.renewal_lost_ticks)
    cfg.renewal_flip_turn = _env_float("KILOBOT_RENEWAL_FLIP_TURN", cfg.renewal_flip_turn)
    cfg.renewal_fix_peaks = _env_int("KILOBOT_RENEWAL_FIX_PEAKS", cfg.renewal_fix_peaks)
    cfg.renewal_fix_alpha_max = _env_float("KILOBOT_RENEWAL_FIX_ALPHA_MAX", cfg.renewal_fix_alpha_max)
    cfg.renewal_anchor_dist = _env_float("KILOBOT_RENEWAL_ANCHOR_DIST", cfg.renewal_anchor_dist)
    cfg.renewal_anchor_heading_max = _env_float("KILOBOT_RENEWAL_ANCHOR_HEADING_MAX", cfg.renewal_anchor_heading_max)
    cfg.renewal_heading_fix_sigma = _env_float("KILOBOT_RENEWAL_HEADING_FIX_SIGMA", cfg.renewal_heading_fix_sigma)
    cfg.renewal_heading_drift = _env_float("KILOBOT_RENEWAL_HEADING_DRIFT", cfg.renewal_heading_drift)
    cfg.renewal_heading_max = _env_float("KILOBOT_RENEWAL_HEADING_MAX", cfg.renewal_heading_max)
    cfg.renewal_renew_miss = _env_float("KILOBOT_RENEWAL_RENEW_MISS", cfg.renewal_renew_miss)
    cfg.renewal_max_renewals = _env_int("KILOBOT_RENEWAL_MAX_RENEWALS", cfg.renewal_max_renewals)
    cfg.renewal_cheat = _env("KILOBOT_RENEWAL_CHEAT", cfg.renewal_cheat)
    cfg.renewal_comm_ceiling = _env("KILOBOT_RENEWAL_COMM_CEILING", cfg.renewal_comm_ceiling)
    cfg.renewal_info_log = _env_bool("KILOBOT_RENEWAL_INFO_LOG", cfg.renewal_info_log)
    cfg.credit_probe = _env_bool("KILOBOT_CREDIT_PROBE", cfg.credit_probe)
    cfg.credit_probe_every = _env_int("KILOBOT_CREDIT_PROBE_EVERY", cfg.credit_probe_every)
    cfg.peer_safety = _env("KILOBOT_PEER_SAFETY", cfg.peer_safety)
    cfg.peer_safety_conf_max = _env_float("KILOBOT_PEER_SAFETY_CONF_MAX", cfg.peer_safety_conf_max)
    cfg.peer_safety_shift_max_u = _env_float("KILOBOT_PEER_SAFETY_SHIFT_MAX_U", cfg.peer_safety_shift_max_u)
    cfg.peer_safety_agree_ticks = _env_int("KILOBOT_PEER_SAFETY_AGREE_TICKS", cfg.peer_safety_agree_ticks)
    cfg.peer_safety_bias_floor_u = _env_float("KILOBOT_PEER_SAFETY_BIAS_FLOOR_U", cfg.peer_safety_bias_floor_u)
    cfg.peer_once_ticks = _env_int("KILOBOT_PEER_ONCE_TICKS", cfg.peer_once_ticks)
    cfg.peer_once_deaf = _env_bool("KILOBOT_PEER_ONCE_DEAF", cfg.peer_once_deaf)
    cfg.filter_bias_kf = _env_bool("KILOBOT_FILTER_BIAS_KF", cfg.filter_bias_kf)
    cfg.filter_bias_sigma = _env_float("KILOBOT_FILTER_BIAS_SIGMA", cfg.filter_bias_sigma)
    cfg.filter_bias_fix_sigma = _env_float("KILOBOT_FILTER_BIAS_FIX_SIGMA", cfg.filter_bias_fix_sigma)
    cfg.filter_wall_twist_noise = _env_float("KILOBOT_FILTER_WALL_TWIST_NOISE", cfg.filter_wall_twist_noise)
    cfg.beacon_require_bias_kf = _env_bool("KILOBOT_BEACON_REQUIRE_BIAS_KF", cfg.beacon_require_bias_kf)
    cfg.peer_listen_uncalibrated_only = _env_bool("KILOBOT_PEER_LISTEN_UNCALIBRATED_ONLY", cfg.peer_listen_uncalibrated_only)
    cfg.peer_listen_min_fix_path_u = _env_float("KILOBOT_PEER_LISTEN_MIN_FIX_PATH_U", cfg.peer_listen_min_fix_path_u)
    cfg.recv_gate_hard = _env_bool("KILOBOT_RECV_GATE_HARD", cfg.recv_gate_hard)
    cfg.talk_recency_gate = _env_bool("KILOBOT_TALK_RECENCY_GATE", cfg.talk_recency_gate)
    cfg.peer_recency_gate = _env_bool("KILOBOT_PEER_RECENCY_GATE", cfg.peer_recency_gate)
    cfg.peer_recency_capacity = _env_int("KILOBOT_PEER_RECENCY_CAPACITY", cfg.peer_recency_capacity)
    cfg.peer_recency_scale_ticks = _env_float("KILOBOT_PEER_RECENCY_SCALE_TICKS", cfg.peer_recency_scale_ticks)
    cfg.teacher_ckpt = _env("KILOBOT_TEACHER_CKPT", cfg.teacher_ckpt)
    cfg.teacher_beta0 = _env_float("KILOBOT_TEACHER_BETA0", cfg.teacher_beta0)
    cfg.teacher_anneal_iters = _env_int("KILOBOT_TEACHER_ANNEAL_ITERS", cfg.teacher_anneal_iters)
    cfg.teacher_stop_weight = _env_float("KILOBOT_TEACHER_STOP_WEIGHT", cfg.teacher_stop_weight)
    cfg.teacher_arrival_dist = _env_float("KILOBOT_TEACHER_ARRIVAL_DIST", cfg.teacher_arrival_dist)
    cfg.teacher_arrival_mean_dist = _env_bool("KILOBOT_TEACHER_ARRIVAL_MEAN_DIST", cfg.teacher_arrival_mean_dist)
    cfg.teacher_drive_p0 = _env_float("KILOBOT_TEACHER_DRIVE_P0", cfg.teacher_drive_p0)
    cfg.teacher_drive_anneal_iters = _env_int("KILOBOT_TEACHER_DRIVE_ANNEAL_ITERS", cfg.teacher_drive_anneal_iters)
    cfg.teacher_stop_pos_weight = _env_float("KILOBOT_TEACHER_STOP_POS_WEIGHT", cfg.teacher_stop_pos_weight)
    cfg.teacher_seq = _env_bool("KILOBOT_TEACHER_SEQ", cfg.teacher_seq)
    cfg.teacher_seq_chunk = _env_int("KILOBOT_TEACHER_SEQ_CHUNK", cfg.teacher_seq_chunk)
    cfg.teacher_seq_batch = _env_int("KILOBOT_TEACHER_SEQ_BATCH", cfg.teacher_seq_batch)
    cfg.teacher_seq_epochs = _env_int("KILOBOT_TEACHER_SEQ_EPOCHS", cfg.teacher_seq_epochs)
    cfg.teacher_seq_lr = _env_float("KILOBOT_TEACHER_SEQ_LR", cfg.teacher_seq_lr)
    cfg.teacher_ppo_from = _env_int("KILOBOT_TEACHER_PPO_FROM", cfg.teacher_ppo_from)
    cfg.renewal_commit_tick = _env_int("KILOBOT_RENEWAL_COMMIT_TICK", cfg.renewal_commit_tick)
    cfg.renewal_seek_timeout = _env_int("KILOBOT_RENEWAL_SEEK_TIMEOUT", cfg.renewal_seek_timeout)
    cfg.renewal_seek_escape_turn = _env_float("KILOBOT_RENEWAL_SEEK_ESCAPE_TURN", cfg.renewal_seek_escape_turn)
    cfg.renewal_seek_spread = _env_float("KILOBOT_RENEWAL_SEEK_SPREAD", cfg.renewal_seek_spread)
    cfg.landmarks = _env_bool("KILOBOT_LANDMARKS", cfg.landmarks)
    cfg.renewal_detour = _env_bool("KILOBOT_RENEWAL_DETOUR", cfg.renewal_detour)
    cfg.renewal_detour_max = _env_float("KILOBOT_RENEWAL_DETOUR_MAX", cfg.renewal_detour_max)
    cfg.renewal_detour_gain = _env_float("KILOBOT_RENEWAL_DETOUR_GAIN", cfg.renewal_detour_gain)
    cfg.renewal_detour_leg_min = _env_float("KILOBOT_RENEWAL_DETOUR_LEG_MIN", cfg.renewal_detour_leg_min)
    cfg.renewal_touch_d = _env_float("KILOBOT_RENEWAL_TOUCH_D", cfg.renewal_touch_d)
    cfg.renewal_search_ticks = _env_int("KILOBOT_RENEWAL_SEARCH_TICKS", cfg.renewal_search_ticks)
    cfg.renewal_sidestep = _env_bool("KILOBOT_RENEWAL_SIDESTEP", cfg.renewal_sidestep)
    cfg.renewal_sidestep_dist = _env_float("KILOBOT_RENEWAL_SIDESTEP_DIST", cfg.renewal_sidestep_dist)
    cfg.renewal_sidestep_count = _env_float("KILOBOT_RENEWAL_SIDESTEP_COUNT", cfg.renewal_sidestep_count)
    cfg.renewal_sidestep_len = _env_float("KILOBOT_RENEWAL_SIDESTEP_LEN", cfg.renewal_sidestep_len)
    cfg.slip_sigma_bias = _env_float("KILOBOT_SLIP_SIGMA_BIAS", cfg.slip_sigma_bias)
    cfg.slip_sigma_tick = _env_float("KILOBOT_SLIP_SIGMA_TICK", cfg.slip_sigma_tick)
    cfg.slip_seed = _env_int("KILOBOT_SLIP_SEED", cfg.slip_seed)
    cfg.motion_noise = _env_float("KILOBOT_MOTION_NOISE", cfg.motion_noise)
    if cfg.motion_noise > 0.0:
        import belief as _belief_mod
        _belief_mod.MOTION_NOISE = cfg.motion_noise
        print("MOTION_NOISE set to %r on the belief filter (the slip model)" % cfg.motion_noise)
    cfg.direct_motor = _env_bool("KILOBOT_DIRECT_MOTOR", cfg.direct_motor)
    cfg.critic_chunk_steps = _env_int("KILOBOT_CRITIC_CHUNK", cfg.critic_chunk_steps)
    cfg.collect_max_wait = _env_float("KILOBOT_COLLECT_MAX_WAIT", cfg.collect_max_wait)
    cfg.log_formations = LOG_FORMATIONS
    cfg.seed = _env_int("KILOBOT_SEED", cfg.seed)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if EVAL:
        run_eval(cfg)
        return

    iterations = ITERATIONS
    if SMOKE:
        cfg.rollout_steps = 128
        cfg.max_episode_steps = 256
        iterations = 3
    if ROLLOUT_STEPS is not None:
        cfg.rollout_steps = ROLLOUT_STEPS
    if MAX_EPISODE_STEPS is not None:
        cfg.max_episode_steps = MAX_EPISODE_STEPS

    summary = None
    if SUMMARY_PATH is not None:
        from metrics import RunSummary
        summary = RunSummary(SUMMARY_PATH)

    if uses_parallel_trainer(NUM_WORKERS, MODE):
        from parallel import ParallelTrainer
        actor = build_actor(cfg).to(cfg.device)
        policy = GaussianPolicy(actor, cfg.log_std_init).to(cfg.device)
        critic = make_critic(cfg).to(cfg.device)
        actor_opt = make_actor_opt(policy, cfg)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
        if INIT_ACTOR is not None:
            warm_start_load(policy, INIT_ACTOR, cfg.device)
            apply_warm_start_message_policy(policy, cfg)
            print("warm-started actor from %s" % INIT_ACTOR)
        apply_stop_init(policy, cfg)
        # The split-observation actor needs cfg._oracle_formation_pool for the
        # workers' target assignment (observation.py's KNOWN GAP). Built here,
        # in the parallel path, because this branch returns before the
        # non-parallel block that builds it -- without it every robot gets
        # has_target=False and RL coverage stays pinned at 0.
        if cfg.actor_type == "gru_split_observation":
            from formations import build_formation_pool
            cfg._oracle_formation_pool = build_formation_pool(FORMATIONS_DIR, limit=MAX_FORMATIONS)
            print("formation pool built (%d formations) for split-observation target assignment"
                  % len(cfg._oracle_formation_pool))
        run_dir = os.path.join(LOGDIR, time.strftime("run_%Y%m%d_%H%M%S"))
        logger = Logger(run_dir)
        print("to view metrics: tensorboard --logdir", LOGDIR)
        print("launching %d worker processes" % NUM_WORKERS)
        start_iter = 0
        if RESUME is not None:
            from checkpoint import load_checkpoint
            start_iter = load_checkpoint(RESUME, policy, critic, actor_opt, critic_opt, cfg.device)
            print("resumed from %s at iteration %d" % (RESUME, start_iter))
            if getattr(cfg, "learned_veto", False):
                # Re-apply the veto init after the resume (parallel path; the
                # sequential path mirrors this): the checkpoint's saved bias
                # is whatever its own run trained, and an exploration run
                # exists to change that starting point -- cfg.veto_init wins,
                # loudly.
                vi = float(getattr(cfg, "veto_init", 2.0))
                with torch.no_grad():
                    policy.actor.head_msg.bias[6] = vi
                print("veto init re-applied on resume: bias[6] = %+.2f" % vi)
        ckpt_path = os.path.join(run_dir, "ckpt.pt")
        trainer = ParallelTrainer(cfg, NUM_WORKERS)
        trainer.run(policy, critic, actor_opt, critic_opt, iterations, logger=logger,
                    ckpt_path=ckpt_path, ckpt_every=CKPT_EVERY, start_iter=start_iter,
                    min_start_cov=MIN_START_COV, summary=summary)
        print("done")
        return

    envs = []
    channels = []
    behavior_name = None

    try:
        for i in range(NUM_ENVS):
            env, cc, pc = make_env(i)
            envs.append(env)
            channels.append((cc, pc))
            try:
                env.reset()
            except Exception:
                dump_behaviors(env)
                raise
            if i == 0:
                dump_behaviors(env)
                behavior_name = resolve_behavior(env)
                print("kilobot behavior:", behavior_name)

        encoder = load_encoder(ENCODER_PATH, cfg.device, expected_dim=Z)
        pool = build_image_pool(FORMATIONS_DIR, preprocess, limit=MAX_FORMATIONS, device=cfg.device)
        check_latent_dim(encoder, pool, cfg.device)
        print("loaded encoder and %d formations" % len(pool))
        # See the identical comment on the eval
        # path above for the full rationale
        image_names = [os.path.basename(p) for p in formation_paths(FORMATIONS_DIR, limit=MAX_FORMATIONS)]

        # Mirrors the block immediately above,
        # for the new, from-scratch simple_oracle.py -- same formation-pool
        # source, same only-built-when-needed guard, entirely independent
        # of whether the old oracle's own coordinator also gets built
        # MODE=="bc" is checked alongside motor_override because bc_train sets
        # cfg.motor_override = teacher inside its own loop, long after this
        # block runs -- so in BC mode the override is still whatever
        # KILOBOT_MOTOR_OVERRIDE said (normally "none") and this guard was
        # never true. A real Unity BC run crashed on exactly that:
        # "object of type 'NoneType' has no len()" from ensure_target, because
        # simple_oracle_motors got formation_pool=None.
        # The split-observation actor ALSO needs the formation pool: ensure_target
        # resolves each robot's assigned target point (observation.py's PROP_SIN_T/
        # PROP_COS_T / d_target) from it, and without it the RL fine-tune got
        # has_target=False for every robot -> coverage pinned at 0 (the KNOWN GAP
        # comment in observation.py). So build it for the split actor in every
        # mode, not just oracle/BC.
        need_pool = (cfg.motor_override in ("simple_oracle", "renewal_oracle")
                     or (MODE == "bc" and BC_TEACHER in ("simple_oracle", "renewal_oracle"))
                     or cfg.actor_type == "gru_split_observation")
        if need_pool:
            from formations import build_formation_pool
            formation_pool = build_formation_pool(FORMATIONS_DIR, limit=MAX_FORMATIONS)
            assert len(formation_pool) == len(pool), \
                "formation pool and image pool length mismatch -- should never happen, both built from images.formation_paths"
            cfg._oracle_formation_pool = formation_pool
            print("formation pool built (%d formations) for split-observation/oracle target assignment"
                  % len(formation_pool))

        actor = build_actor(cfg).to(cfg.device)
        policy = GaussianPolicy(actor, cfg.log_std_init).to(cfg.device)
        critic = make_critic(cfg).to(cfg.device)
        actor_opt = make_actor_opt(policy, cfg)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)

        if NUM_ENVS == 1:
            cc, pc = channels[0]
            trainer = Trainer(envs[0], cc, pc, cfg, encoder, pool, behavior_name, image_names = image_names, formations_dir = FORMATIONS_DIR)
        else:
            workers = []
            for i in range(NUM_ENVS):
                cc, pc = channels[i]
                workers.append(EnvWorker(envs[i], cc, pc, behavior_name))
            trainer = Trainer.from_workers(workers, cfg, encoder, pool, image_names = image_names, formations_dir = FORMATIONS_DIR)
            print("running %d parallel Unity instances" % NUM_ENVS)

        run_dir = os.path.join(LOGDIR, time.strftime("run_%Y%m%d_%H%M%S"))
        logger = Logger(run_dir)
        print("to view metrics: tensorboard --logdir", LOGDIR)

        if INIT_ACTOR is not None:
            warm_start_load(policy, INIT_ACTOR, cfg.device)
            apply_warm_start_message_policy(policy, cfg)
            print("warm-started actor from %s" % INIT_ACTOR)
        apply_stop_init(policy, cfg)

        if MODE == "bc":
            bc_train(trainer, policy, actor_opt, cfg, iterations, summary, BC_EPOCHS, BC_OUT, logger = logger, checkpoint_every = BC_CHECKPOINT_EVERY, teacher = BC_TEACHER)
            print("done")
            return

        if MODE == "watch_oracle":
            watch_oracle(trainer, policy, cfg)
            return

        if MODE == "probe":
            probe_run(trainer, policy, cfg, iterations)
            print("done")
            return

        if MODE == "reward_probe":
            reward_probe(trainer, policy, cfg, iterations)
            print("done")
            return

        if MODE == "audit":
            audit_run(trainer, policy, cfg, iterations)
            print("done")
            return

        if MODE == "control":
            control_probe(trainer, policy, cfg, iterations)
            print("done")
            return

        start_iter = 0
        if RESUME is not None:
            from checkpoint import load_checkpoint
            start_iter = load_checkpoint(RESUME, policy, critic, actor_opt, critic_opt, cfg.device)
            print("resumed from %s at iteration %d" % (RESUME, start_iter))
            if getattr(cfg, "learned_veto", False):
                vi = float(getattr(cfg, "veto_init", 2.0))
                with torch.no_grad():
                    policy.actor.head_msg.bias[6] = vi
                print("veto init re-applied on resume: bias[6] = %+.2f" % vi)
        ckpt_path = os.path.join(run_dir, "ckpt.pt")
        trainer.run(policy, critic, actor_opt, critic_opt, iterations, logger=logger,
                    ckpt_path=ckpt_path, ckpt_every=CKPT_EVERY, start_iter=start_iter,
                    min_start_cov=MIN_START_COV, summary=summary)
        print("done")
    finally:
        for env in envs:
            env.close()


if __name__ == "__main__":
    main()
