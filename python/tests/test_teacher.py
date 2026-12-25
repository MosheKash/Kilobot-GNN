import copy

import pytest
import torch

from kilobot_gnn import (SplitObservationActor, Critic, split_forward_batch, NODE_FEATURES, SPLIT_TC_SIZE,
                         SPLIT_SEED_OFFSET, SPLIT_ODOM_SIZE, MESSAGE_SIZE, Z)
from policy import GaussianPolicy
from buffer import RolloutBuffer
from config import Config
from checkpoint import architecture_meta
from parallel import pack_buffer, unpack_buffer, merge_buffers
from ppo import ppo_update, _stack_decisions
import teacher


# config.teacher_ckpt (teacher.py, ST_PLAN K1): a frozen teacher labels the
# student's decisions; ppo adds beta * (motor NLL + stop BCE).

def _cfg():
    cfg = Config()
    cfg.actor_type = "gru_split_observation"
    cfg.minibatch = 32
    cfg.ppo_epochs = 2
    cfg.entropy_coef = 0.0
    cfg.stop_sampled = True
    return cfg


def _actor(cfg, gru = None):
    return SplitObservationActor(gru_hidden = gru or cfg.split_gru_hidden, use_arrived_head = True)


def _batch(cfg, n):
    is_seed = torch.rand(n) > 0.5
    tc = torch.zeros(n, SPLIT_TC_SIZE)
    tc[is_seed, SPLIT_SEED_OFFSET + 1] = 1.0
    tc[~is_seed, 0] = 1.0
    prop = 0.05 * torch.randn(n, SPLIT_ODOM_SIZE)
    return is_seed, tc, prop, torch.zeros(n, cfg.split_gru_hidden)


def _collect(policy, cfg, it, tnet = None, n = 64, labels = True, flat_reward = False):
    is_seed, tc, prop, h0 = _batch(cfg, n)
    with torch.no_grad():
        u, _env, lp, _h = policy.act_batch_split(tc, prop, h0, deterministic = False)
        logit = policy.actor._arrived_logit.squeeze(-1)
        hold = (torch.rand(n) < torch.sigmoid(logit)).float()
        lp = lp + torch.where(hold > 0.5, torch.nn.functional.logsigmoid(logit),
                              torch.nn.functional.logsigmoid(-logit))
        if tnet is not None:
            tmean, _ = split_forward_batch(tnet, tc, prop, torch.zeros(n, tnet.hidden_size))
            t_motor = tmean[:, MESSAGE_SIZE:]
        else:
            t_motor = torch.randn(n, 2)
    t_stop = is_seed.float()      # the toy teacher stops exactly on seed events
    reward = torch.ones(n) if flat_reward else torch.rand(n)
    buf = RolloutBuffer(cfg)
    node = torch.zeros(n, NODE_FEATURES)
    si = buf.add_step(0, it, node, torch.zeros(2, 0, dtype = torch.long), torch.zeros(0, 1), torch.zeros(Z),
                      torch.arange(n), reward, torch.ones(n), torch.ones(n), torch.ones(n, dtype = torch.bool))
    for i in range(n):
        buf.add_decision(si, i, torch.zeros(Z), tc[i], tc[i], None, u[i], lp[i], prev_hidden = h0[i],
                         prop = prop[i], stop = hold[i],
                         teacher_motor = t_motor[i] if labels else None,
                         teacher_stop = t_stop[i] if labels else None)
    return buf, is_seed, tc, prop, h0


def _strip(buf):
    out = RolloutBuffer(buf.cfg)
    out.steps = buf.steps
    out.decisions = [{k: v for k, v in d.items() if not k.startswith("teacher_")} for d in buf.decisions]
    return out


def _update(policy, critic, buf, cfg, beta, seed = 5):
    policy, critic = copy.deepcopy(policy), copy.deepcopy(critic)
    aopt = torch.optim.Adam(policy.parameters(), lr = 1e-3)
    copt = torch.optim.Adam(critic.parameters(), lr = cfg.critic_lr)
    torch.manual_seed(seed)
    logs = ppo_update(policy, critic, aopt, copt, buf, cfg, teacher_beta = beta)
    return policy, critic, logs


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


@pytest.mark.parametrize("packed", [False, True])
def test_beta_zero_is_bit_identical_to_no_teacher(packed):
    torch.manual_seed(0)
    cfg = _cfg()
    policy = GaussianPolicy(_actor(cfg), cfg.log_std_init)
    critic = Critic()
    buf, *_ = _collect(policy, cfg, 0, n = 96)
    plain = _strip(buf)
    if packed:      # the parallel trainer's path: pack -> unpack -> merge (buffer.DecisionRow)
        b = unpack_buffer(pack_buffer(buf), cfg)
        buf = merge_buffers([(b.steps, b.decisions)], cfg)
        b = unpack_buffer(pack_buffer(plain), cfg)
        plain = merge_buffers([(b.steps, b.decisions)], cfg)
        assert "teacher_motor" in _stack_decisions(buf.decisions)
        assert "teacher_motor" not in _stack_decisions(plain.decisions)
    p0, c0, l0 = _update(policy, critic, plain, cfg, 0.0)
    p1, c1, l1 = _update(policy, critic, buf, cfg, 0.0)
    assert _same(p0, p1) and _same(c0, c1)
    for k in l0:
        assert l0[k] == l1[k], k
    assert l1["teacher_beta"] == 0.0 and "teacher_motor_nll" in l1
    p2, _c, _l = _update(policy, critic, buf, cfg, 1.0)
    assert not _same(p0, p2)


def test_labels_round_trip_and_are_absent_when_off():
    torch.manual_seed(1)
    cfg = _cfg()
    policy = GaussianPolicy(_actor(cfg), cfg.log_std_init)
    buf, *_ = _collect(policy, cfg, 0, n = 8)
    back = unpack_buffer(pack_buffer(buf), cfg)
    for k in ("teacher_motor", "teacher_stop"):
        assert torch.equal(_stack_decisions(back.decisions)[k], _stack_decisions(buf.decisions)[k])
    off, *_ = _collect(policy, cfg, 0, n = 8, labels = False)
    assert "teacher_motor" not in _stack_decisions(off.decisions)
    assert "teacher_motor" not in pack_buffer(off)["decisions"]


def test_teacher_loss_alone_pulls_student_to_teacher():
    # flat rewards -> zero advantages -> the PPO surrogate has no gradient; the
    # teacher loss alone must bring the student's motor and stop to the teacher's
    torch.manual_seed(2)
    cfg = _cfg()
    tnet = _actor(cfg).eval()
    policy = GaussianPolicy(_actor(cfg), cfg.log_std_init)
    critic = Critic()
    aopt = torch.optim.Adam(policy.parameters(), lr = 3e-3)
    copt = torch.optim.Adam(critic.parameters(), lr = cfg.critic_lr)

    def gap():
        is_seed, tc, prop, h0 = _batch(cfg, 256)
        with torch.no_grad():
            m, _ = split_forward_batch(policy.actor, tc, prop, h0)
            p = torch.sigmoid(policy.actor._arrived_logit.squeeze(-1))
            t, _ = split_forward_batch(tnet, tc, prop, h0)
        mae = float((m[:, MESSAGE_SIZE:] - t[:, MESSAGE_SIZE:]).abs().mean())
        return mae, float(p[is_seed].mean()), float(p[~is_seed].mean())

    mae0, _, _ = gap()
    for it in range(60):
        buf, *_ = _collect(policy, cfg, it, tnet = tnet, flat_reward = True)
        logs = ppo_update(policy, critic, aopt, copt, buf, cfg, teacher_beta = 1.0)
    mae, p_pos, p_neg = gap()
    assert mae < 0.2 * mae0
    assert p_pos > 0.8 and p_neg < 0.2
    assert logs["teacher_stop_rate"] > 0.2


def test_beta_schedule():
    assert teacher.teacher_beta(1.0, 20, 30, 0) == 1.0
    assert teacher.teacher_beta(1.0, 20, 30, 10) == 0.5
    assert teacher.teacher_beta(1.0, 20, 30, 20) == 0.0
    assert teacher.teacher_beta(1.0, 20, 30, 29) == 0.0
    assert teacher.teacher_beta(2.0, 0, 30, 10) == 1.0       # 0 -> two thirds of the run (20)
    cfg = Config()
    assert teacher.run_teacher_beta(cfg, 30, 0) == {}        # off by default: the plain call
    cfg.teacher_ckpt = "x.pt"
    assert teacher.run_teacher_beta(cfg, 30, 10) == {"teacher_beta": 0.5}


class _Worker:
    pass


def _save(actor, path):
    torch.save({"actor": actor.state_dict(), "meta": architecture_meta(actor)}, path)


def test_load_teacher_and_labels_roll_own_hidden(tmp_path):
    torch.manual_seed(3)
    cfg = _cfg()
    tnet = SplitObservationActor(upscale_hidden = 8, gru_hidden = 12, head_hidden = 8, use_arrived_head = True,
                                 activation = "elu")
    path = str(tmp_path / "t.pt")
    _save(tnet, path)
    loaded = teacher.load_teacher(path)
    assert all(not p.requires_grad for p in loaded.parameters())
    cfg.teacher_ckpt = path
    w = _Worker()
    n = 5
    arena = torch.tensor([0, 0, 1, 1, 1])
    local = torch.tensor([0, 1, 0, 1, 2])
    active = torch.tensor([True, True, True, False, True])
    _s, tc1, prop1, _h = _batch(cfg, n)
    _s, tc2, prop2, _h = _batch(cfg, n)
    m1, s1 = teacher.teacher_labels(w, cfg, arena, local, tc1, prop1, active)
    m2, s2 = teacher.teacher_labels(w, cfg, arena, local, tc2, prop2, active)
    with torch.no_grad():
        e1, h1 = split_forward_batch(tnet, tc1, prop1, torch.zeros(n, 12))
        h1 = torch.where(active.unsqueeze(1), h1, torch.zeros_like(h1))   # inactive rows keep no state
        e2, _ = split_forward_batch(tnet, tc2, prop2, h1)
    assert torch.allclose(m1, e1[:, MESSAGE_SIZE:]) and torch.allclose(m2, e2[:, MESSAGE_SIZE:])
    assert s1.shape == (n,) and set(s1.tolist()) <= {0.0, 1.0}
    # an arena reset clears the teacher's state like the student's
    w.teacher_hidden[1] = {}
    m3, _ = teacher.teacher_labels(w, cfg, arena[2:], local[2:], tc1[2:], prop1[2:], active[2:])
    assert torch.allclose(m3, e1[2:, MESSAGE_SIZE:])


def test_teacher_input_width_mismatch_fails_loudly(tmp_path):
    cfg = _cfg()
    tnet = SplitObservationActor(upscale_hidden = 8, gru_hidden = 12, head_hidden = 8, use_arrived_head = True,
                                 use_turn_anchor = True)
    path = str(tmp_path / "t.pt")
    _save(tnet, path)
    cfg.teacher_ckpt = path
    _s, tc, prop, _h = _batch(cfg, 3)
    with pytest.raises(RuntimeError, match = "input columns"):
        teacher.teacher_labels(_Worker(), cfg, torch.zeros(3, dtype = torch.long), torch.arange(3), tc, prop,
                               torch.ones(3, dtype = torch.bool))


# config.teacher_drive_p0: teacher-driven collection

def test_drive_mask_off_by_default_and_stable_per_episode():
    cfg = _cfg()
    w = _Worker()
    a, l = torch.zeros(6, dtype = torch.long), torch.arange(6)
    g = torch.Generator().manual_seed(0)
    assert teacher.drive_mask(w, cfg, a, l, g, False) is None          # off: no flag, no draw
    s0 = g.get_state()
    cfg.teacher_drive_p0, cfg.teacher_drive_p = 0.5, 0.5
    m1 = teacher.drive_mask(w, cfg, a, l, g, False)
    m2 = teacher.drive_mask(w, cfg, a, l, g, False)
    assert torch.equal(m1, m2)                                          # one draw per robot per episode
    assert not teacher.drive_mask(w, cfg, a, l, g, True).any()          # deterministic: never driven
    cfg.teacher_drive_p = 0.0
    w2 = _Worker()
    g2 = torch.Generator().manual_seed(0)
    assert not teacher.drive_mask(w2, cfg, a, l, g2, False).any()
    assert torch.equal(g2.get_state(), s0)                              # p = 0 draws nothing
    cfg.stop_sampled = False
    cfg.teacher_drive_p = 0.5
    with pytest.raises(RuntimeError, match = "STOP_SAMPLED"):
        teacher.drive_mask(_Worker(), cfg, a, l, g, False)


def test_drive_actions_execute_teacher_motor_and_stop():
    env = torch.rand(3, MESSAGE_SIZE + 2)
    hold = torch.tensor([0.0, 1.0, 0.0])
    tm = torch.tensor([[2.0, -2.0], [0.0, 0.0], [1.0, 1.0]])
    ts = torch.tensor([1.0, 0.0, 1.0])
    driven = torch.tensor([True, True, False])
    e2, h2 = teacher.drive_actions(env, hold, tm, ts, driven)
    assert torch.allclose(e2[:2, MESSAGE_SIZE:], 0.5 * (torch.tanh(tm[:2]) + 1.0))
    assert torch.equal(e2[2], env[2]) and torch.equal(e2[:, :MESSAGE_SIZE], env[:, :MESSAGE_SIZE])
    assert h2.tolist() == [1.0, 0.0, 0.0]


def test_driven_decisions_are_skipped_by_the_surrogate():
    torch.manual_seed(4)
    cfg = _cfg()
    policy = GaussianPolicy(_actor(cfg), cfg.log_std_init)
    critic = Critic()
    buf, *_ = _collect(policy, cfg, 0, n = 64)
    for d in buf.decisions:
        d["teacher_driven"] = torch.tensor(1.0)
    p1, _c, logs = _update(policy, critic, buf, cfg, 0.0)              # all driven, beta 0: no actor gradient
    assert _same(p1.actor, policy.actor)
    assert logs["teacher_driven_frac"] == 1.0
    for i, d in enumerate(buf.decisions):
        d["teacher_driven"] = torch.tensor(float(i % 2))
    p2, _c, _l = _update(policy, critic, buf, cfg, 0.0)
    assert not _same(p2.actor, policy.actor)
    back = unpack_buffer(pack_buffer(buf), cfg)
    assert torch.equal(_stack_decisions(back.decisions)["teacher_driven"], _stack_decisions(buf.decisions)["teacher_driven"])


def test_drive_p_schedule():
    cfg = Config()
    cfg.teacher_drive_p0 = 0.6
    assert teacher.run_teacher_drive_p(cfg, 30, 0) == 0.6
    assert abs(teacher.run_teacher_drive_p(cfg, 30, 10) - 0.3) < 1e-9   # horizon = 2/3 of 30
    cfg.teacher_drive_anneal_iters = 5
    assert teacher.run_teacher_drive_p(cfg, 30, 5) == 0.0


def test_stop_pos_weight():
    torch.manual_seed(5)
    cfg = _cfg()
    policy = GaussianPolicy(_actor(cfg), cfg.log_std_init)
    buf, *_ = _collect(policy, cfg, 0, n = 32)
    data = _stack_decisions(buf.decisions)
    chunk = torch.arange(32)
    mean, _h = split_forward_batch(policy.actor, data["tx"], data["prop"], data["prev_hidden"])
    _l, _n, b1 = teacher.teacher_loss(policy, mean, data, chunk, 1.0)
    _l, _n, b5 = teacher.teacher_loss(policy, mean, data, chunk, 1.0, pos_weight = 5.0)
    assert float(b5) > float(b1)


# config.teacher_seq: the teacher loss through time

def _seq_buffer(policy, tnet, cfg, n = 16, T = 24, it = 0):
    buf = RolloutBuffer(cfg)
    h_s = torch.zeros(n, cfg.split_gru_hidden)
    h_t = torch.zeros(n, tnet.hidden_size)
    for t in range(T):
        _s, tc, prop, _h = _batch(cfg, n)
        with torch.no_grad():
            u, _e, lp, hs_new = policy.act_batch_split(tc, prop, h_s, deterministic = False)
            tm, ht_new = split_forward_batch(tnet, tc, prop, h_t)
        node = torch.zeros(n, NODE_FEATURES)
        si = buf.add_step(0, it * T + t, node, torch.zeros(2, 0, dtype = torch.long), torch.zeros(0, 1), torch.zeros(Z),
                          torch.arange(n), torch.ones(n), torch.zeros(n), torch.zeros(n), torch.ones(n, dtype = torch.bool))
        for i in range(n):
            buf.add_decision(si, i, torch.zeros(Z), tc[i], tc[i], None, u[i], lp[i], prev_hidden = h_s[i],
                             prop = prop[i], stop = torch.tensor(0.0), teacher_motor = tm[i, MESSAGE_SIZE:],
                             teacher_stop = torch.tensor(float(t % 5 == 0)))
        h_s, h_t = hs_new, ht_new
    return buf


def test_seq_sequences_order_and_padding():
    torch.manual_seed(6)
    cfg = _cfg()
    policy = GaussianPolicy(_actor(cfg), cfg.log_std_init)
    buf = _seq_buffer(policy, _actor(cfg).eval(), cfg, n = 4, T = 5)
    idx = teacher._sequences(buf, "cpu")
    assert idx.shape == (5, 4)
    for j in range(4):
        steps = [buf.steps[buf.decisions[int(i)]["step_index"]]["env_step"] for i in idx[:, j]]
        assert steps == sorted(steps)


def test_seq_imitation_learns_teacher_through_time():
    # the teacher's motor depends on its recurrent state; the sequence pass must
    # fit it far better than it starts, with zero advantages (flat reward)
    torch.manual_seed(7)
    cfg = _cfg()
    cfg.teacher_seq = True
    cfg.teacher_seq_chunk = 8
    tnet = _actor(cfg).eval()
    policy = GaussianPolicy(_actor(cfg), cfg.log_std_init)
    critic = Critic()
    aopt = torch.optim.Adam(policy.parameters(), lr = 3e-3)
    copt = torch.optim.Adam(critic.parameters(), lr = cfg.critic_lr)

    def gap():
        b = _seq_buffer(policy, tnet, cfg, n = 32, T = 24, it = 99)
        idx = teacher._sequences(b, "cpu")
        d = _stack_decisions(b.decisions)
        h = torch.zeros(idx.shape[1], cfg.split_gru_hidden)
        err = 0.0
        with torch.no_grad():
            for t in range(idx.shape[0]):
                r = idx[t]
                m, h = split_forward_batch(policy.actor, d["tx"][r], d["prop"][r], h)
                err += float((m[:, MESSAGE_SIZE:] - d["teacher_motor"][r]).abs().mean())
        return err / idx.shape[0]

    g0 = gap()
    for it in range(40):
        buf = _seq_buffer(policy, tnet, cfg, it = it)
        logs = ppo_update(policy, critic, aopt, copt, buf, cfg, teacher_beta = 1.0)
    assert logs["teacher_seq_steps"] > 0
    assert gap() < 0.5 * g0


def test_ppo_actor_off_freezes_actor_and_seq_lr_uses_own_optimizer():
    torch.manual_seed(8)
    cfg = _cfg()
    policy = GaussianPolicy(_actor(cfg), cfg.log_std_init)
    critic = Critic()
    buf, *_ = _collect(policy, cfg, 0, n = 64)
    p0 = copy.deepcopy(policy)
    aopt = torch.optim.Adam(policy.parameters(), lr = 1e-3)
    copt = torch.optim.Adam(critic.parameters(), lr = cfg.critic_lr)
    torch.manual_seed(5)
    ppo_update(policy, critic, aopt, copt, buf, cfg, teacher_beta = 0.0, ppo_actor = False)
    assert _same(policy, p0)                       # no PPO actor step, no teacher term at beta 0
    cfg.teacher_ckpt, cfg.teacher_ppo_from = "x.pt", 10
    assert teacher.run_teacher_beta(cfg, 30, 3)["ppo_actor"] is False
    assert "ppo_actor" not in teacher.run_teacher_beta(cfg, 30, 10)
    # seq pass with its own lr: moves the actor even though the PPO actor step is off
    cfg.teacher_seq, cfg.teacher_seq_lr, cfg.teacher_seq_chunk = True, 1e-3, 8
    sbuf = _seq_buffer(policy, _actor(cfg).eval(), cfg, n = 8, T = 10)
    ppo_update(policy, critic, aopt, copt, sbuf, cfg, teacher_beta = 1.0, ppo_actor = False)
    assert not _same(policy, p0) and hasattr(policy, "_seq_opt")
