"""Teacher-guided RL (phase 179, ST_PLAN K1): a frozen teacher labels the student's own decisions.

config.py's teacher_ckpt has the design. The pieces, in the order a run meets them:

  load_teacher     the frozen teacher actor, built from its checkpoint's meta
  teacher_labels   collection side (actor_io.act): one teacher step on the
                   decision batch the student just saw -- the teacher's own GRU
                   state per robot (worker.teacher_hidden, reset with the arena),
                   its motor pre-activation and its arrival decision
  teacher_beta     the annealed weight for iteration `it`
  teacher_loss     update side (ppo._actor_loss): motor NLL + stop BCE

The teacher runs in each worker beside the student rather than in the learner:
episodes (8000 ticks) span many rollouts (1024), so a learner-side replay of the
stored sequences would have to restart the teacher's GRU at every rollout
boundary. Here it rolls along the whole episode, like the student's own state,
for one extra forward of a small net per decision batch and no simulation.
"""

import torch
import torch.nn.functional as F

from kilobot_gnn import (SplitObservationActor, split_forward_batch, closed_form_arrived,
                         widths_from_state_dict, MESSAGE_SIZE, SPLIT_TC_SIZE, _net_prop)


def load_teacher(path, device = "cpu"):
    """The teacher actor of a bc_offline or trainer checkpoint, frozen.

    Every switch comes from the checkpoint's meta (checkpoint.architecture_meta),
    the widths from its tensors; the load is strict, so a meta that disagrees with
    the weights fails loudly instead of building a different function."""
    blob = torch.load(path, map_location = device, weights_only = False)
    state = blob["actor"] if "actor" in blob else {k[len("actor."):]: v for k, v in blob["policy"].items()
                                                   if k.startswith("actor.")}
    meta = blob.get("meta", {}) or {}
    w = widths_from_state_dict(state)
    if not w:
        raise RuntimeError("teacher %s is not a split-observation actor" % path)
    head_hidden = w["head_hidden"]
    actor = SplitObservationActor(
        upscale_hidden = w["upscale_hidden"], gru_hidden = w["gru_hidden"], head_hidden = head_hidden,
        use_arrived_head = "head_arrived.weight" in state,
        use_turn_anchor = bool(meta.get("use_turn_anchor", False)),
        activation = meta.get("activation", "relu"),
        use_state_head = "head_state.weight" in state,
        use_wall_head = "head_wall.weight" in state,
        use_steer_feature = bool(meta.get("use_steer_feature", False)),
        use_oracle_head = bool(meta.get("use_oracle_head", False)),
        oracle_residual = float(meta.get("oracle_residual", 0.05)),
        oracle_residual_turn = float(meta.get("oracle_residual_turn", 0.0)),
        msg_head_prop_input = bool(meta["msg_head_prop_input"]) if "msg_head_prop_input" in meta else (
            int(state["head_msg.weight"].shape[1]) > head_hidden),
        homing_proprio = bool(meta.get("homing_proprio", False)),
        oracle_form = meta.get("oracle_head_form", "simple"),
        fix_path_proprio = bool(meta.get("fix_path_proprio", False)),
        peak_obs_proprio = bool(meta.get("peak_obs_proprio", False)),
        peak_servo = bool(meta.get("peak_servo", False)),
        peer_recency_gate = bool(meta.get("peer_recency_gate", False)),
        talk_recency_gate = bool(meta.get("talk_recency_gate", False)))
    actor.load_state_dict(state)
    actor.to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


def _teacher(worker, cfg, device):
    t = getattr(worker, "teacher", None)
    if t is None:
        t = load_teacher(cfg.teacher_ckpt, device)
        worker.teacher = t
        worker.teacher_hidden = {}
    return t


def teacher_labels(worker, cfg, arena_ids, locals_, tc_b, prop_b, active):
    """One teacher step on this decision batch. Returns (motor_pre [n, 2],
    stop [n]), both float on the CPU, and advances worker.teacher_hidden for
    the active rows (the rows act() records and whose student state it steps).
    The stop is D3's deployed closed-form arrival on this decision's prop,
    not latched: one label per decision, like the sampled hold it trains."""
    teacher = _teacher(worker, cfg, prop_b.device)
    need = int(teacher.up1.in_features)
    got = int(tc_b.shape[1]) + int(_net_prop(teacher, prop_b).shape[1])
    if need != got:
        raise RuntimeError("teacher %s reads %d input columns but the student's tc+prop carry %d: build the "
                           "student with the teacher's observation flags (turn anchor, fix_path, peak_obs)"
                           % (cfg.teacher_ckpt, need, got))
    n = int(tc_b.shape[0])
    h_prev = torch.zeros(n, teacher.hidden_size, device = prop_b.device)
    for i in range(n):
        h = worker.teacher_hidden.get(int(arena_ids[i]), {}).get(int(locals_[i]))
        if h is not None:
            h_prev[i] = h
    with torch.no_grad():
        mean, h_new = split_forward_batch(teacher, tc_b, prop_b, h_prev)
        stop = closed_form_arrived(prop_b, float(cfg.teacher_arrival_dist),
                                   mean_dist = bool(cfg.teacher_arrival_mean_dist))
    for i in range(n):
        if bool(active[i]):
            worker.teacher_hidden.setdefault(int(arena_ids[i]), {})[int(locals_[i])] = h_new[i].clone()
    return mean[:, MESSAGE_SIZE:].detach().cpu(), stop.float().detach().cpu()


def teacher_beta(beta0, anneal_iters, iterations, it):
    """beta0 at iteration 0, linear to 0 at anneal_iters (0 = two thirds of the run), 0 after."""
    horizon = int(anneal_iters) if int(anneal_iters) > 0 else int(round(2.0 * iterations / 3.0))
    if horizon <= 0:
        return 0.0
    return float(beta0) * max(0.0, 1.0 - it / float(horizon))


def drive_mask(worker, cfg, arena_ids, locals_, rng, deterministic):
    """config.teacher_drive_p0: which robots of this batch the teacher drives.

    Each robot is drawn once per EPISODE (worker.teacher_driven, cleared at the
    arena reset) with probability cfg.teacher_drive_p, the annealed value of the
    iteration it is first seen in, and keeps that role to the episode's end: D3
    needs thousands of ticks to localize, navigate and arrive, so a driver that
    changed every 1024-tick rollout would rarely reach the arrival states the
    student never visits. None when off
    (no flag is recorded, no draw is made); all False in deterministic decisions."""
    if float(getattr(cfg, "teacher_drive_p0", 0.0)) <= 0.0:
        return None
    n = int(arena_ids.shape[0])
    out = torch.zeros(n, dtype = torch.bool)
    p = float(getattr(cfg, "teacher_drive_p", 0.0))
    if deterministic or p <= 0.0:
        return out
    if not getattr(cfg, "stop_sampled", False):
        raise RuntimeError("KILOBOT_TEACHER_DRIVE_P0 needs KILOBOT_STOP_SAMPLED=1 (the teacher's stop is a hold)")
    if not hasattr(worker, "teacher_driven"):
        worker.teacher_driven = {}
    for i in range(n):
        a, l = int(arena_ids[i]), int(locals_[i])
        d = worker.teacher_driven.setdefault(a, {})
        if l not in d:
            d[l] = bool(float(torch.rand(1, generator = rng, device = rng.device)) < p)
        out[i] = d[l]
    return out


def drive_actions(env_action, stop_hold, teacher_motor, teacher_stop, driven):
    """The driven rows execute the teacher's deterministic motor (its mean,
    squashed as the deployed actor's would be) and its arrival as the hold."""
    env_action = env_action.clone()
    m = driven.to(env_action.device)
    env_action[m, MESSAGE_SIZE:] = 0.5 * (torch.tanh(teacher_motor.to(env_action.device)[m]) + 1.0)
    stop_hold = stop_hold.clone()
    stop_hold[driven.to(stop_hold.device)] = teacher_stop.to(stop_hold.device)[driven.to(stop_hold.device)]
    return env_action, stop_hold


def run_teacher_drive_p(cfg, iterations, it):
    """teacher_drive_p0 at iteration 0, linear to 0 at teacher_drive_anneal_iters
    (0 = the teacher loss's own horizon)."""
    horizon = int(getattr(cfg, "teacher_drive_anneal_iters", 0)) or int(getattr(cfg, "teacher_anneal_iters", 0))
    return teacher_beta(float(cfg.teacher_drive_p0), horizon, iterations, it)


def run_teacher_beta(cfg, iterations, it):
    """The run loops' extra ppo_update arguments for iteration `it`: none when no
    teacher is configured (the call is then the plain one), else teacher_beta,
    and ppo_actor=False before cfg.teacher_ppo_from."""
    if not getattr(cfg, "teacher_ckpt", ""):
        return {}
    out = {"teacher_beta": teacher_beta(cfg.teacher_beta0, cfg.teacher_anneal_iters, iterations, it)}
    if it < int(getattr(cfg, "teacher_ppo_from", 0)):
        out["ppo_actor"] = False
    return out


def teacher_loss(policy, mean, data, chunk, stop_weight, pos_weight = 1.0):
    """motor: the student's Gaussian NLL of the teacher's motor pre-activation
    (the student's mean and its effective std); stop: BCE of head_arrived's
    logit, set by the forward that produced `mean`, toward the teacher's arrival.
    Returns (loss, motor_nll, stop_bce) -- the last two detached, for the logs."""
    std = policy._std()[MESSAGE_SIZE:]
    tgt = data["teacher_motor"][chunk]
    nll = -torch.distributions.Normal(mean[:, MESSAGE_SIZE:], std).log_prob(tgt).sum(dim = 1).mean()
    loss = nll
    bce = torch.zeros((), device = mean.device)
    logit = getattr(policy.actor, "_arrived_logit", None)
    if logit is not None and stop_weight > 0.0:
        pw = None if pos_weight == 1.0 else torch.tensor(float(pos_weight), device = logit.device)
        bce = F.binary_cross_entropy_with_logits(logit.squeeze(-1), data["teacher_stop"][chunk], pos_weight = pw)
        loss = loss + stop_weight * bce
    return loss, nll.detach(), bce.detach()


def _sequences(buffer, device):
    """Each robot-trajectory's decisions in time order, as a padded index matrix
    [L, R] (-1 = no decision) into buffer.decisions / the stacked batch."""
    groups = {}
    for i, d in enumerate(buffer.decisions):
        st = buffer.steps[d["step_index"]]
        key = int(st["traj_id"][d["local"]])
        groups.setdefault(key, []).append((int(st["env_step"]), i))
    seqs = [[i for _t, i in sorted(g)] for g in groups.values()]
    seqs.sort(key = len, reverse = True)
    L = len(seqs[0]) if seqs else 0
    idx = torch.full((L, len(seqs)), -1, dtype = torch.long)
    for j, s in enumerate(seqs):
        idx[:len(s), j] = torch.tensor(s)
    return idx.to(device)


def seq_imitation(policy, actor_opt, buffer, data, cfg, beta):
    """config.teacher_seq: the teacher loss trained THROUGH TIME.

    The PPO update scores every decision from its stored hidden state, so a
    per-decision teacher loss never trains the GRU's recurrence -- measured on
    K1's rerun: 0.22-0.31 steering error on D3's states, against 0.04-0.10 for
    the same width fitted offline with TBPTT (rl_05_kick/README.md). This pass
    rebuilds each robot's decision sequence from the rollout, starts the
    student's GRU from the exact state it had at the sequence's first decision
    (its stored prev_hidden), rolls it along -- keeping the state over hold
    decisions, as act() does -- and steps the actor optimizer on
    beta * (motor NLL + stop_weight * BCE) every teacher_seq_chunk decisions
    (TBPTT), teacher_seq_batch robots at a time, teacher_seq_epochs passes."""
    device = data["tx"].device
    idx = _sequences(buffer, device)
    L, R = idx.shape
    chunk = int(getattr(cfg, "teacher_seq_chunk", 32))
    batch = int(getattr(cfg, "teacher_seq_batch", 64))
    sw = float(getattr(cfg, "teacher_stop_weight", 1.0))
    pw = float(getattr(cfg, "teacher_stop_pos_weight", 1.0))
    pwt = None if pw == 1.0 else torch.tensor(pw, device = device)
    std = None
    tot_nll = tot_bce = 0.0
    n_steps = 0
    hold = data.get("stop")
    lr = float(getattr(cfg, "teacher_seq_lr", 0.0))
    if lr > 0.0:
        # config.teacher_seq_lr: the imitation pass's own Adam, kept on the
        # policy across iterations, so the PPO learning rate can stay at a
        # fine-tune value while the teacher loss trains at a BC one
        opt = getattr(policy, "_seq_opt", None)
        if opt is None:
            opt = torch.optim.Adam(policy.actor.parameters(), lr = lr)
            policy._seq_opt = opt
        actor_opt = opt
    for _ep in range(int(getattr(cfg, "teacher_seq_epochs", 1))):
        perm = torch.randperm(R, device = device)
        for b in range(0, R, batch):
            cols = perm[b:b + batch]
            rows = idx[:, cols]
            first = rows[0]
            h = data["prev_hidden"][first]
            lens = (rows >= 0).sum(0)
            tmax = int(lens.max())
            for s in range(0, tmax, chunk):
                nll = torch.zeros((), device = device)
                bce = torch.zeros((), device = device)
                cnt = 0
                for t in range(s, min(s + chunk, tmax)):
                    r = rows[t]
                    v = r >= 0
                    rr = r.clamp(min = 0)
                    mean, h_new = split_forward_batch(policy.actor, data["tx"][rr], data["prop"][rr], h)
                    keep = v if hold is None else v & (hold[rr] < 0.5)
                    h = torch.where(keep.unsqueeze(1), h_new, h)
                    if std is None:
                        std = policy._std()[MESSAGE_SIZE:]
                    vf = v.float()
                    e = -torch.distributions.Normal(mean[:, MESSAGE_SIZE:], std).log_prob(data["teacher_motor"][rr]).sum(1)
                    nll = nll + (e * vf).sum()
                    logit = getattr(policy.actor, "_arrived_logit", None)
                    if logit is not None and sw > 0.0:
                        b_ = F.binary_cross_entropy_with_logits(logit.squeeze(-1), data["teacher_stop"][rr],
                                                                pos_weight = pwt, reduction = "none")
                        bce = bce + (b_ * vf).sum()
                    cnt += int(v.sum())
                if cnt == 0:
                    continue
                loss = beta * (nll + sw * bce) / cnt
                actor_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                actor_opt.step()
                policy.clamp_log_std()
                std = None
                h = h.detach()
                tot_nll += float(nll.detach()) / cnt
                tot_bce += float(bce.detach()) / cnt
                n_steps += 1
    k = max(1, n_steps)
    return {"teacher_seq_nll": tot_nll / k, "teacher_seq_bce": tot_bce / k, "teacher_seq_steps": float(n_steps)}
