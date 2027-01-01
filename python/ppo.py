"""The PPO update: a filled RolloutBuffer in, gradients applied, stats out.

Clipped surrogate objective, value regression and entropy bonus, plus the
diagnostics an update can report about itself (gradient norms, explained
variance, motor saturation). Advantage estimation is gae.py; the loop that
calls this is trainer.py.
"""

import json
import os
import numpy as np
import torch
import torch.nn as nn
from kilobot_gnn import MESSAGE_SIZE, DB_ROW_SIZE, DB_CAPACITY
from buffer import DecisionRow
from policy import parse_active_slots


_COLUMN_KEYS = (("z", "z"), ("seed", "seed"), ("tx", "transmission"), ("action", "action"),
                ("old_lp", "old_log_prob"), ("prev_hidden", "prev_hidden"), ("prop", "prop"), ("stop", "stop"),
                ("teacher_motor", "teacher_motor"), ("teacher_stop", "teacher_stop"),
                ("teacher_driven", "teacher_driven"))


def _stack_columns(decisions):
    # buffer.DecisionRow decisions (the parallel trainer's unpacked ones):
    # gather each worker's run of rows straight out of its packed columns.
    # Indexing copies exactly the values torch.stack of the per-row views
    # would, in the same order, so the batch is bit-identical (pp_02).
    runs = []
    for d in decisions:
        if runs and runs[-1][0] is d.cols:
            runs[-1][1].append(d.row)
        else:
            runs.append((d.cols, [d.row]))
    data = {}
    for key, col in _COLUMN_KEYS:
        if col not in runs[0][0]:
            continue
        parts = [cols[col][torch.tensor(rows)] for cols, rows in runs]
        data[key] = torch.cat(parts).reshape(len(decisions), *parts[0].shape[1:])
    data["old_lp"] = data["old_lp"].reshape(len(decisions))
    return data


def _stack_decisions(decisions):
    n = len(decisions)
    if all(isinstance(d, DecisionRow) for d in decisions):
        return _stack_columns(decisions)
    data = {
        "z": torch.stack([d["z"] for d in decisions]),
        "seed": torch.stack([d["seed"] for d in decisions]),
        "tx": torch.stack([d["transmission"] for d in decisions]),
        "action": torch.stack([d["action"] for d in decisions]),
        "old_lp": torch.stack([d["old_log_prob"].view(()) for d in decisions]),
    }
    # db_rows/db_valid feed only the DB actor's evaluate_batch (and bc.py's DB
    # branch). The GRU actors record prev_db = None, so for them this was an
    # n x 64 x 11 block of zeros -- 2.9 KB per decision, ~3/4 of the stacked
    # split-actor batch, copied to the GPU and never read. Built only when a
    # decision actually carries a database (pp_02, bit-identical update).
    if any(d["prev_db"] is not None for d in decisions):
        db_rows = torch.zeros(n, DB_CAPACITY, DB_ROW_SIZE)
        db_valid = torch.zeros(n, DB_CAPACITY, dtype=torch.bool)
        for i, d in enumerate(decisions):
            prev = d["prev_db"]
            if prev is not None:
                m = prev.shape[0]
                if m > 0:
                    db_rows[i, :m] = prev
                    db_valid[i, :m] = True
        data["db_rows"] = db_rows
        data["db_valid"] = db_valid
    if decisions[0].get("prev_hidden") is not None:
        data["prev_hidden"] = torch.stack([d["prev_hidden"] for d in decisions])
        data["prop"] = torch.stack([d["prop"] for d in decisions])
    if decisions[0].get("stop") is not None:
        data["stop"] = torch.stack([d["stop"] for d in decisions])
    if decisions[0].get("teacher_motor") is not None:
        data["teacher_motor"] = torch.stack([d["teacher_motor"] for d in decisions])
        data["teacher_stop"] = torch.stack([d["teacher_stop"] for d in decisions])
    if decisions[0].get("teacher_driven") is not None:
        data["teacher_driven"] = torch.stack([d["teacher_driven"] for d in decisions])
    return data


def _grad_norm(*tensors):
    s = 0.0
    for t in tensors:
        if t is not None:
            s += float((t.detach() ** 2).sum())
    return s ** 0.5


def _motor_diagnostics(policy):
    # Compare the gradient reaching the motor output against the message output, and the
    # saturation of the motor pre-activations. Works for both the DeepSet actor (shared
    # rho_2 rows) and the GRU actor (separate motor/message heads).
    actor = policy.actor
    if hasattr(actor, "deepset"):
        rho2 = actor.deepset.rho_2
        wg = rho2.weight.grad
        bg = rho2.bias.grad
        msg_norm = _grad_norm(wg[:MESSAGE_SIZE] if wg is not None else None,
                              bg[:MESSAGE_SIZE] if bg is not None else None)
        if getattr(actor, "direct_motor", False):
            dh = actor.direct_head
            motor_norm = _grad_norm(dh.weight.grad, dh.bias.grad)
        else:
            motor_norm = _grad_norm(wg[MESSAGE_SIZE:] if wg is not None else None,
                                    bg[MESSAGE_SIZE:] if bg is not None else None)
    else:
        motor_norm = _grad_norm(actor.head_motor.weight.grad, actor.head_motor.bias.grad)
        msg_norm = _grad_norm(actor.head_msg.weight.grad, actor.head_msg.bias.grad)
    pre = getattr(actor, "_motor_preact", None)
    if pre is not None and pre.numel() > 0:
        sat = float((pre.abs() >= 3.0).float().mean())   # Hardsigmoid is flat for |x|>=3
        absmean = float(pre.abs().mean())
    else:
        sat = 0.0
        absmean = 0.0
    return motor_norm, msg_norm, sat, absmean


def _motor_param_vec(policy):
    # Flat snapshot of the motor-producing and message-producing parameters, for drift.
    actor = policy.actor
    if hasattr(actor, "deepset"):
        rho2 = actor.deepset.rho_2
        msg = torch.cat([rho2.weight[:MESSAGE_SIZE].reshape(-1), rho2.bias[:MESSAGE_SIZE].reshape(-1)])
        if getattr(actor, "direct_motor", False):
            dh = actor.direct_head
            motor = torch.cat([dh.weight.reshape(-1), dh.bias.reshape(-1)])
        else:
            motor = torch.cat([rho2.weight[MESSAGE_SIZE:].reshape(-1), rho2.bias[MESSAGE_SIZE:].reshape(-1)])
    else:
        motor = torch.cat([actor.head_motor.weight.reshape(-1), actor.head_motor.bias.reshape(-1)])
        msg = torch.cat([actor.head_msg.weight.reshape(-1), actor.head_msg.bias.reshape(-1)])
    return motor.detach().clone(), msg.detach().clone()


def ppo_update(policy, critic, actor_opt, critic_opt, buffer, cfg, teacher_beta = 0.0, ppo_actor = True):
    buffer.compute_returns(critic)
    device = next(policy.parameters()).device

    raw_advantages = buffer.decision_advantages()
    adv_mean = float(raw_advantages.mean()) if raw_advantages.numel() > 0 else 0.0
    adv_std = float(raw_advantages.std()) if raw_advantages.numel() > 1 else 0.0
    advantages = raw_advantages
    if advantages.numel() > 0:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    advantages = advantages.to(device)

    logs = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0,
            "approx_kl": 0.0, "clip_fraction": 0.0,
            "actor_grad_norm": 0.0, "critic_grad_norm": 0.0,
            "motor_grad_norm": 0.0, "msg_grad_norm": 0.0,
            "motor_saturation": 0.0, "motor_preact_absmean": 0.0,
            "motor_out_mean": 0.0, "motor_preact_mean": 0.0,
            "motor_param_drift": 0.0, "msg_param_drift": 0.0, "log_std_motor": 0.0,
            "explained_variance": 0.0, "adv_mean": adv_mean, "adv_std": adv_std}

    motor_before, msg_before = _motor_param_vec(policy)

    n_dec = len(buffer.decisions)
    indices = torch.arange(n_dec, device=device)
    data = _stack_decisions(buffer.decisions) if n_dec > 0 else None
    if data is not None:
        data = {k: v.to(device) for k, v in data.items()}

    active_slots = parse_active_slots(getattr(cfg, "ppo_active_slots", ""))
    if data is not None and active_slots:
        if getattr(cfg, "actor_type", None) != "gru_split_observation":
            raise ValueError("ppo_active_slots is wired for actor_type='gru_split_observation' only")
        if getattr(cfg, "split_advantage", False):
            raise ValueError("ppo_active_slots cannot be combined with split_advantage")
        if "stop" in data:
            raise ValueError("ppo_active_slots cannot be combined with stop_sampled")
        ols = []
        with torch.no_grad():
            for start in range(0, n_dec, cfg.minibatch):
                sl = slice(start, start + cfg.minibatch)
                lp_, _e, _m = policy.evaluate_batch_split_slots(
                    data["tx"][sl], data["prop"][sl], data["prev_hidden"][sl],
                    data["action"][sl], active_slots)
                ols.append(lp_)
        data["old_lp_slots"] = torch.cat(ols)
        logs["active_slots"] = list(active_slots)

    if data is not None and getattr(cfg, "split_advantage", False):
        if getattr(cfg, "actor_type", None) != "gru_split_observation":
            raise ValueError("split_advantage is wired for actor_type='gru_split_observation' only")
        # The message advantage: each decision's own information credit
        # (buffer.decision_message_returns), normalized over the batch -- the
        # batch mean is its baseline. Old per-head log-probs are recomputed
        # from the pre-update policy (identical weights to collection time).
        m_ret = buffer.decision_message_returns()
        logs["msg_return_mean"] = float(m_ret.mean()) if m_ret.numel() > 0 else 0.0
        logs["msg_return_nonzero"] = float((m_ret != 0).float().mean()) if m_ret.numel() > 0 else 0.0
        if getattr(cfg, "msg_baseline", "batch") == "xfit" and len(np.unique(_decision_clusters(buffer))) > 1:
            b_msg = _msg_baseline_xfit(data, m_ret, buffer, cfg)
            logs["msg_baseline_r2"] = float(1.0 - ((m_ret - b_msg).var() / m_ret.var().clamp_min(1e-12)))
            a_msg = m_ret - b_msg
        else:
            a_msg = m_ret - m_ret.mean()
        sd = float(a_msg.std()) if a_msg.numel() > 1 else 0.0
        data["adv_msg"] = (a_msg / (sd + 1e-8) if sd > 0 else a_msg).to(device)
        olm, olo = [], []
        with torch.no_grad():
            for start in range(0, n_dec, cfg.minibatch):
                sl = slice(start, start + cfg.minibatch)
                a_, b_, _e, _m = policy.evaluate_batch_split_heads(data["tx"][sl], data["prop"][sl],
                                                                   data["prev_hidden"][sl], data["action"][sl])
                olm.append(a_)
                olo.append(b_)
        data["old_lp_msg"] = torch.cat(olm)
        data["old_lp_motor"] = torch.cat(olo)
        # Validation gate 3 (docs/research/credit_assignment_design.md 4): the
        # full-batch gradient of the message surrogate at unit ratio,
        # -mean(A_msg * log pi(msg)), w.r.t. the message head's bias -- taken
        # before any step, so it is the signal, not Adam's path through it.
        bias = getattr(policy.actor, "head_msg", None)
        if bias is not None and n_dec > 0:
            bias = bias.bias
            g = torch.zeros_like(bias)
            mus = []
            for start in range(0, n_dec, cfg.minibatch):
                sl = slice(start, start + cfg.minibatch)
                lpm, _b, _e, mu = policy.evaluate_batch_split_heads(data["tx"][sl], data["prop"][sl],
                                                                    data["prev_hidden"][sl], data["action"][sl])
                gi, = torch.autograd.grad(-(lpm * data["adv_msg"][sl]).sum() / n_dec, bias,
                                          allow_unused=True)
                if gi is not None:
                    g = g + gi.detach()
                mus.append(mu[:, :MESSAGE_SIZE].detach())
            logs["msg_bias_grad"] = [float(x) for x in g]
            print("MSG_BIAS_GRAD " + " ".join(f"{float(x):+.4e}" for x in g), flush=True)
            mu_msg = torch.cat(mus)
            if int(getattr(cfg, "msg_grad_shards", 0)) > 1 and len(np.unique(_decision_clusters(buffer))) > 1:
                snr = _msg_grad_snr(policy, data, mu_msg, buffer, int(cfg.msg_grad_shards))
                logs["msg_grad_snr"] = snr
                print("MSG_GRAD_SNR " + json.dumps(snr), flush=True)
            if getattr(cfg, "msg_dump_dir", ""):
                _dump_msg_decisions(cfg.msg_dump_dir, policy, data, mu_msg, m_ret, buffer)

    kl_sum = 0.0
    clip_sum = 0.0
    item_count = 0
    # config.teacher_ckpt: the labels ride in the batch whenever a teacher ran;
    # the loss term only when teacher_beta > 0 (teacher.py). tlog sums the
    # per-minibatch teacher diagnostics, read whatever beta is.
    tlog = {} if data is not None and "teacher_motor" in data else None

    for _ in range(cfg.ppo_epochs):
        perm = indices[torch.randperm(n_dec, device=device)] if n_dec > 0 else indices
        for start in range(0, n_dec, cfg.minibatch):
            chunk = perm[start:start + cfg.minibatch]
            actor_loss, entropy, kl, clipped = _actor_loss(policy, data, advantages, chunk, cfg,
                                                           teacher_beta = teacher_beta, tlog = tlog,
                                                           active_slots = active_slots)

            actor_opt.zero_grad()
            if ppo_actor:
                actor_loss.backward()
            # config.teacher_ppo_from: before that iteration the actor takes no
            # PPO step (a DAgger phase: the teacher loss alone moves it); the
            # forward above still feeds the logs and the teacher diagnostics
            mgn, sgn, sat, pam = _motor_diagnostics(policy)
            grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            if ppo_actor:
                actor_opt.step()
                policy.clamp_log_std()

            logs["actor_loss"] = float(actor_loss.detach())
            logs["entropy"] = float(entropy.detach())
            logs["actor_grad_norm"] = float(grad_norm)
            logs["motor_grad_norm"] = mgn
            logs["msg_grad_norm"] = sgn
            logs["motor_saturation"] = sat
            logs["motor_preact_absmean"] = pam
            kl_sum = kl_sum + kl
            clip_sum = clip_sum + clipped
            item_count = item_count + len(chunk)

        critic_loss, critic_grad_norm = _critic_update(critic, critic_opt, buffer, cfg)
        logs["critic_loss"] = critic_loss
        logs["critic_grad_norm"] = critic_grad_norm

    if item_count > 0:
        logs["approx_kl"] = kl_sum / item_count
        logs["clip_fraction"] = clip_sum / item_count

    if tlog is not None and teacher_beta > 0.0 and getattr(cfg, "teacher_seq", False):
        # config.teacher_seq: the teacher loss as its own pass, through time
        # over each robot's decision sequence (teacher.seq_imitation)
        import teacher
        logs.update(teacher.seq_imitation(policy, actor_opt, buffer, data, cfg, teacher_beta))
    if tlog is not None:
        k = max(1, tlog.pop("count"))
        logs["teacher_beta"] = float(teacher_beta)
        for key, v in tlog.items():
            logs[key] = v / k
    logs["explained_variance"] = _explained_variance(critic, buffer)
    logs["log_std_mean"] = float(policy.log_std.detach().mean())
    logs["std_mean"] = float(policy.log_std.detach().exp().mean())
    logs["mean_value"] = _mean_cat(buffer.values)
    logs["mean_return"] = _mean_cat(buffer.returns)
    logs["return_std"] = _std_cat(buffer.returns)
    # EFFECTIVE per-kind std (after the clamp stack, including any
    # KILOBOT_MSG_LOG_STD_MAX message cap) -- what actually shaped the
    # samples this iteration, unlike the raw parameter means above.
    with torch.no_grad():
        std_eff = policy._std()
        logs["std_msg"] = float(std_eff[:MESSAGE_SIZE].mean())
        logs["std_motor_eff"] = float(std_eff[MESSAGE_SIZE:].mean())
        if active_slots:
            logs["std_active"] = float(std_eff[list(active_slots)].mean())

    # Parameter drift over this iteration: how far the motor-producing params actually
    # moved under the gradient, vs the message params of the same layer. A healthy motor
    # gradient with near-zero motor drift means the optimizer is not integrating it.
    motor_after, msg_after = _motor_param_vec(policy)
    logs["motor_param_drift"] = float((motor_after - motor_before).norm())
    logs["msg_param_drift"] = float((msg_after - msg_before).norm())
    logs["log_std_motor"] = float(policy.log_std.detach()[MESSAGE_SIZE:].exp().mean())
    pre = getattr(policy.actor, "_motor_preact", None)
    if pre is not None and pre.numel() > 0:
        logs["motor_preact_mean"] = float(pre.mean())
        logs["motor_out_mean"] = float((0.5 * (torch.tanh(pre) + 1.0)).mean())
    return logs


def _decision_clusters(buffer):
    # One cluster per (worker, arena): the robots of one arena share an
    # environment, so their message credits are correlated and an honest
    # standard error treats the arena, not the decision, as the sample.
    keys = []
    for d in buffer.decisions:
        st = buffer.steps[d["step_index"]]
        keys.append(int(st.get("worker", 0)) * 1000 + int(st["arena_id"]))
    return np.asarray(keys)


def _msg_baseline_xfit(data, m_ret, buffer, cfg):
    """The per-state message baseline b_msg(o) of docs/research/credit_assignment_design.md
    3b: a small MLP regressing each decision's information credit on what the
    robot knew when it chose the message -- its Tc, prop and GRU state, never
    the message sampled. Cross-fitted over arena clusters: the clusters are
    dealt into cfg.msg_baseline_folds folds and each fold is predicted by a
    fit on the others, so no baseline value has seen its own decision's
    exploration noise (or anything that noise caused inside its arena), which
    keeps A_msg = r_info - b_msg(o) unbiased. Refit from scratch every update."""
    device = data["tx"].device
    feats = torch.cat([data["tx"], data["prop"], data["prev_hidden"]], dim = 1).float()
    mu, sd = feats.mean(0, keepdim = True), feats.std(0, keepdim = True).clamp_min(1e-6)
    feats = (feats - mu) / sd
    y = m_ret.to(device).float()
    clusters = _decision_clusters(buffer)
    uniq = np.unique(clusters)
    k = max(2, min(int(getattr(cfg, "msg_baseline_folds", 4)), len(uniq)))
    fold_of = {c: i % k for i, c in enumerate(uniq)}
    fold = torch.as_tensor(np.asarray([fold_of[c] for c in clusters]), device = device)
    out = torch.zeros_like(y)
    for f in range(k):
        gen = torch.Generator(device = "cpu").manual_seed(f)
        tr, te = (fold != f).nonzero().view(-1), (fold == f).nonzero().view(-1)
        y_mu, y_sd = float(y[tr].mean()), float(y[tr].std().clamp_min(1e-8))
        yn = (y - y_mu) / y_sd
        with torch.random.fork_rng(devices = []):     # deterministic init, caller's RNG untouched
            torch.manual_seed(f)
            net = nn.Sequential(nn.Linear(feats.shape[1], 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(),
                                nn.Linear(64, 1)).to(device)
        opt = torch.optim.Adam(net.parameters(), lr = 1e-3, weight_decay = 1e-4)
        for _ in range(int(getattr(cfg, "msg_baseline_steps", 400))):
            idx = tr[torch.randint(len(tr), (min(2048, len(tr)),), generator = gen).to(device)]
            loss = ((net(feats[idx]).squeeze(-1) - yn[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[te] = net(feats[te]).squeeze(-1) * y_sd + y_mu
    return out.cpu()


def _msg_grad_snr(policy, data, mu_msg, buffer, k):
    """Signal-to-noise of the message-head bias gradient (gate 3).

    The bias gradient of -mean(A_msg * log pi(msg)) is, per decision i,
    x_i = -A_i (u_i - mu_i) / sigma^2 (the squash correction does not depend
    on the mean), and MSG_BIAS_GRAD is mean_i x_i. The arena clusters are
    dealt round-robin into k disjoint shards; each shard's mean of x is an
    independent estimate of the gradient, so mean +- std/sqrt(k) over shards
    is its standard error. Also reported: the cluster-robust SE over every
    arena and the naive iid SE, and the number of decisions per update each
    slot needs for |t| >= 2 if the SE shrinks as 1/sqrt(n)."""
    sig2 = (policy._std()[:MESSAGE_SIZE].detach() ** 2)
    u = data["action"][:, :MESSAGE_SIZE]
    x = (-(data["adv_msg"].view(-1, 1)) * (u - mu_msg) / sig2).double().cpu().numpy()
    n = x.shape[0]
    clusters = _decision_clusters(buffer)
    uniq = np.unique(clusters)
    shard_of = {c: i % k for i, c in enumerate(uniq)}
    shard = np.asarray([shard_of[c] for c in clusters])
    mean = x.mean(axis = 0)
    shard_means = np.stack([x[shard == j].mean(axis = 0) for j in range(k) if (shard == j).any()])
    kk = shard_means.shape[0]
    se_shard = shard_means.std(axis = 0, ddof = 1) / np.sqrt(kk)
    # cluster-robust: the sum over clusters of (sum_i in c (x_i - mean))^2 / n^2
    resid = x - mean
    csum = np.stack([resid[clusters == c].sum(axis = 0) for c in uniq])
    se_cluster = np.sqrt((csum ** 2).sum(axis = 0)) / n
    se_iid = x.std(axis = 0, ddof = 1) / np.sqrt(n)
    t = mean / np.maximum(se_shard, 1e-30)
    need = n * (2.0 / np.maximum(np.abs(t), 1e-12)) ** 2
    r = lambda a: [float(f"{v:.5g}") for v in a]
    return {"n": int(n), "clusters": int(len(uniq)), "k": int(kk), "mean": r(mean),
            "se_shard": r(se_shard), "se_cluster": r(se_cluster), "se_iid": r(se_iid),
            "t_shard": r(t), "t_cluster": r(mean / np.maximum(se_cluster, 1e-30)),
            "n_for_t2": r(need)}


def _dump_msg_decisions(out_dir, policy, data, mu_msg, m_ret, buffer):
    # Per-iteration record of every decision's message sample and credit, for
    # offline baseline / signal analysis (tools: data/experiments READMEs).
    os.makedirs(out_dir, exist_ok = True)
    it = len([f for f in os.listdir(out_dir) if f.startswith("msg_it")])
    node = torch.stack([buffer.steps[d["step_index"]]["node"][d["local"]] for d in buffer.decisions])
    env_step = np.asarray([buffer.steps[d["step_index"]]["env_step"] for d in buffer.decisions])
    traj = np.asarray([int(buffer.steps[d["step_index"]]["traj_id"][d["local"]]) for d in buffer.decisions])
    _r, terms = buffer.decision_message_returns(return_terms = True)
    term_len = np.asarray([len(t) for t in terms], np.int64)
    term_val = np.asarray([v for t in terms for v in t], np.float32)
    np.savez_compressed(os.path.join(out_dir, f"msg_it{it:03d}.npz"),
                        m_ret = m_ret.numpy(), adv_msg = data["adv_msg"].cpu().numpy(),
                        u = data["action"][:, :MESSAGE_SIZE].cpu().numpy(), mu = mu_msg.cpu().numpy(),
                        sigma = policy._std()[:MESSAGE_SIZE].detach().cpu().numpy(),
                        tc = data["tx"].cpu().numpy(), prop = data["prop"].cpu().numpy(),
                        prev_hidden = data["prev_hidden"].cpu().numpy(),
                        node = node.numpy(), env_step = env_step, traj = traj,
                        cluster = _decision_clusters(buffer), term_len = term_len, term_val = term_val)


def _split_surrogate(policy, data, advantages, chunk, cfg):
    """The split-advantage surrogate (docs/research/credit_assignment_design.md 3b):
    the message dims' ratio is scored by the message advantage (its own
    immediate information credit), the motor dims' ratio by the GAE
    advantage (which carries that credit too -- the hybrid). Two clipped
    surrogates on disjoint dimensions of one factorized density."""
    tx = data["tx"][chunk]
    action = data["action"][chunk]
    h_prev = data["prev_hidden"][chunk]
    prop = data["prop"][chunk]
    lp_msg, lp_motor, entropy, mean = policy.evaluate_batch_split_heads(tx, prop, h_prev, action)
    r_msg = (lp_msg - data["old_lp_msg"][chunk]).exp()
    r_mot = (lp_motor - data["old_lp_motor"][chunk]).exp()
    a_msg = data["adv_msg"][chunk]
    a_mot = advantages[chunk]
    s_msg = torch.min(r_msg * a_msg, r_msg.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * a_msg)
    s_mot = torch.min(r_mot * a_mot, r_mot.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * a_mot)
    log_ratio = (lp_msg + lp_motor) - data["old_lp"][chunk]
    return -(s_msg + s_mot).mean(), entropy, mean, log_ratio, h_prev


def _actor_loss(policy, data, advantages, chunk, cfg, teacher_beta = 0.0, tlog = None,
                active_slots = ()):
    z = data["z"][chunk]
    seed = data["seed"][chunk]
    tx = data["tx"][chunk]
    action = data["action"][chunk]
    old_lp = data["old_lp"][chunk]
    adv = advantages[chunk]

    mean = None
    split = "adv_msg" in data
    if split:
        surrogate, entropy, mean, log_ratio, h_prev = _split_surrogate(policy, data, advantages, chunk, cfg)
        ratio = log_ratio.exp()
    elif "old_lp_slots" in data:
        h_prev = data["prev_hidden"][chunk]
        prop = data["prop"][chunk]
        log_prob, entropy, mean = policy.evaluate_batch_split_slots(tx, prop, h_prev, action, active_slots)
        old_lp = data["old_lp_slots"][chunk]
    elif getattr(cfg, "actor_type", None) == "gru_split_observation":
        h_prev = data["prev_hidden"][chunk]
        prop = data["prop"][chunk]
        log_prob, entropy, mean = policy.evaluate_batch_split(tx, prop, h_prev, action)
        if "stop" in data:
            # config.stop_sampled: the hold sample's Bernoulli log-prob, from
            # the arrived logit the forward above just set (with its graph).
            logit = policy.actor._arrived_logit.squeeze(-1)
            log_prob = log_prob + torch.where(data["stop"][chunk] > 0.5, nn.functional.logsigmoid(logit),
                                              nn.functional.logsigmoid(-logit))
    elif "prev_hidden" in data:
        msg = tx[:, :MESSAGE_SIZE]
        h_prev = data["prev_hidden"][chunk]
        prop = data["prop"][chunk]
        log_prob, entropy = policy.evaluate_batch_gru(z, seed, msg, prop, h_prev, action)
    else:
        msg = tx[:, :MESSAGE_SIZE]
        sender = tx[:, MESSAGE_SIZE]
        db_rows = data["db_rows"][chunk]
        db_valid = data["db_valid"][chunk]
        log_prob, entropy = policy.evaluate_batch(z, seed, msg, sender, db_rows, db_valid, action)
    if not split:
        log_ratio = log_prob - old_lp
        ratio = log_ratio.exp()
        unclipped = ratio * adv
        clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv
        if "teacher_driven" in data:
            # config.teacher_drive_p0: the teacher executed these decisions, so
            # the student's ratio on them is off-policy; the surrogate is the
            # mean over the student's own decisions only (the teacher loss below
            # still uses every decision).
            own = 1.0 - data["teacher_driven"][chunk]
            surrogate = -(torch.min(unclipped, clipped) * own).sum() / own.sum().clamp(min = 1.0)
        else:
            surrogate = -torch.min(unclipped, clipped).mean()

    entropy_mean = entropy.mean()
    loss = surrogate - cfg.entropy_coef * entropy_mean

    # config.teacher_ckpt (teacher.py): the annealed teacher loss on the
    # student's own decisions. Skipped outright at beta 0, so the update is
    # then the plain one bit for bit (tests/test_teacher.py).
    if tlog is not None and mean is not None:
        import teacher
        t_loss, t_nll, t_bce = teacher.teacher_loss(policy, mean, data, chunk,
                                                    float(getattr(cfg, "teacher_stop_weight", 1.0)),
                                                    float(getattr(cfg, "teacher_stop_pos_weight", 1.0)))
        if teacher_beta > 0.0 and not getattr(cfg, "teacher_seq", False):
            loss = loss + teacher_beta * t_loss
        with torch.no_grad():
            ts = data["teacher_stop"][chunk]
            m_s = 0.5 * (torch.tanh(mean[:, MESSAGE_SIZE:]) + 1.0)
            m_t = 0.5 * (torch.tanh(data["teacher_motor"][chunk]) + 1.0)
            logit = getattr(policy.actor, "_arrived_logit", None)
            p = torch.sigmoid(logit.squeeze(-1)) if logit is not None else torch.zeros_like(ts)
            pos = ts > 0.5
            vals = {"teacher_motor_nll": float(t_nll), "teacher_stop_bce": float(t_bce),
                    "teacher_motor_mae": float((m_s - m_t).abs().mean()),
                    "teacher_stop_rate": float(ts.mean()),
                    "teacher_driven_frac": (float(data["teacher_driven"][chunk].mean())
                                            if "teacher_driven" in data else 0.0),
                    "teacher_p_stop_on_pos": float(p[pos].mean()) if bool(pos.any()) else 0.0,
                    "teacher_p_stop_on_neg": float(p[~pos].mean()) if bool((~pos).any()) else 0.0}
        for key, v in vals.items():
            tlog[key] = tlog.get(key, 0.0) + v
        tlog["count"] = tlog.get("count", 0) + 1

    # Auxiliary supervision of the learned beacon (the transmission phase).
    # The message head must broadcast its own believed position and
    # confidence -- slots 0-2, exactly what actor_io's honest-beacon override
    # force-writes when belief_comms_learned is off. Without a prior the
    # beacon can never switch on: the receiver-side fusion gate needs the
    # squashed conf past PEER_CONF_MIN=0.85, i.e. a pre-tanh mean above
    # ~1.73, unreachable from a quiet start (entropy explores amplitude, not
    # offset). The target comes from the decision's OWN stored prop (x_m,
    # y_m at [8]/[9], conf_pos*r at [12]*[13] -- the same columns the
    # override reads). The head is evaluated through
    # kilobot_gnn.message_mean_headonly, so the prior's gradient reaches
    # head_msg and STOPS: a trunk-connected supervision was measured to
    # wreck the warm start within five iterations (kl 7/iter, belief error
    # 0.62 -> 0.82) because the trunk is the motor policy. The weight is a
    # prior, not a cage (the oracle_residual pattern): the PPO surrogate's
    # own, trust-region-clipped gradient still shapes the protocol through
    # everything.
    sup_w = float(getattr(cfg, "msg_supervision", 0.0))
    if (sup_w > 0.0 and getattr(cfg, "actor_type", None) == "gru_split_observation"
            and "prop" in data):
        from kilobot_gnn import message_mean_headonly
        prop = data["prop"][chunk]
        sup_mean = message_mean_headonly(policy.actor, tx, prop, h_prev)
        # Supervised in ACTION space, deliberately NOT pre-tanh: the readout
        # initialization already sits near the honest beacon, and an atanh
        # target (up to 3.8 for conf ~ 0.999) would systematically grind the
        # conf mean ~1.8 units uphill through a std-0.05 Gaussian -- measured
        # as kl 1->10 per iteration before this switch, the ratio exploding
        # on exactly the slot that was already right. In action space the
        # gradient decays with tanh saturation, so the prior corrects real
        # errors and leaves saturated slots alone.
        tgt = torch.stack([
            prop[:, 8].clamp(-0.999, 0.999),
            prop[:, 9].clamp(-0.999, 0.999),
            (prop[:, 12] * prop[:, 13]).clamp(0.0, 0.999)], dim=1)
        msg_loss = ((torch.tanh(sup_mean[:, :3]) - tgt) ** 2).mean()
        loss = loss + sup_w * msg_loss

    kl_total = float((ratio - 1.0 - log_ratio).detach().sum())
    out = (ratio > 1.0 + cfg.clip) | (ratio < 1.0 - cfg.clip)
    clip_total = float(out.float().detach().sum())
    return loss, entropy_mean, kl_total, clip_total


def _critic_update(critic, critic_opt, buffer, cfg):
    # Chunked critic step. The critic runs over every step's graph, which can be
    # too large for one GPU forward, so we process cfg.critic_chunk_steps graphs
    # at a time and back-propagate per chunk. Each chunk's loss is the chunk's
    # summed squared error divided by the total node count, so the accumulated
    # gradient equals the gradient of the full mean squared error. With LayerNorm
    # and per-graph pooling there is no cross-chunk coupling, so this matches the
    # single-pass result exactly.
    device = next(critic.parameters()).device
    total_n = sum(int(r.shape[0]) for r in buffer.returns)
    if total_n == 0:
        return 0.0, 0.0
    chunk = getattr(cfg, "critic_chunk_steps", 0)
    critic_opt.zero_grad()
    total_loss = 0.0
    for x, edge_attr, edge_index, z, batch, targets in buffer.critic_chunks(chunk):
        values = critic(x.to(device), edge_attr.to(device), edge_index.to(device),
                        z.to(device), batch.to(device)).squeeze(-1)
        loss = ((values - targets.to(device)) ** 2).sum() / total_n
        loss.backward()
        total_loss = total_loss + float(loss.detach())
    grad_norm = nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
    critic_opt.step()
    return total_loss, float(grad_norm)


def _explained_variance(critic, buffer):
    if len(buffer.returns) == 0:
        return 0.0
    device = next(critic.parameters()).device
    chunk = getattr(buffer.cfg, "critic_chunk_steps", 0)
    vals = []
    with torch.no_grad():
        for x, edge_attr, edge_index, z, batch, _t in buffer.critic_chunks(chunk):
            v = critic(x.to(device), edge_attr.to(device), edge_index.to(device),
                       z.to(device), batch.to(device)).squeeze(-1).cpu()
            vals.append(v)
    values = torch.cat(vals) if vals else torch.zeros(0)
    targets = torch.cat(buffer.returns, dim=0)
    var_y = float(targets.var())
    if var_y <= 0.0:
        return 0.0
    return float(1.0 - (targets - values).var() / var_y)


def _mean_cat(tensors):
    if len(tensors) == 0:
        return 0.0
    return float(torch.cat(tensors).mean())

def _std_cat(tensor_list):
    if len(tensor_list) == 0:
        return 0.0
    cat = torch.cat(tensor_list, dim=0)
    return float(cat.std()) if cat.numel() > 1 else 0.0

