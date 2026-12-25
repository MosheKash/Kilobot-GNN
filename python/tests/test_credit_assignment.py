"""Phase-176 credit assignment (docs/research/credit_assignment_design.md): the shared
peer ring, the reception-attributed information credit, the on-air message
attribution, and the split-advantage surrogate."""

import math
import numpy as np
import torch
from types import SimpleNamespace

import ppo
import belief as B
from buffer import RolloutBuffer
from config import Config
from kilobot_gnn import (SplitObservationActor, SPLIT_TC_SIZE, SPLIT_ODOM_SIZE, SPLIT_GRU_HIDDEN,
                         MESSAGE_SIZE, MOTOR_SIZE, SEED_SIZE, WALL_SIZE, Z, NODE_FEATURES)
from observation import _credit_info, sample_split_event
from policy import GaussianPolicy


def _split_cfg(**kw):
    cfg = Config()
    cfg.actor_type = "gru_split_observation"
    cfg.minibatch = 4
    cfg.ppo_epochs = 1
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_head_log_probs_sum_to_the_joint_log_prob():
    torch.manual_seed(0)
    policy = GaussianPolicy(SplitObservationActor())
    n = 7
    tc, prop = torch.randn(n, SPLIT_TC_SIZE), torch.randn(n, SPLIT_ODOM_SIZE)
    h, a = torch.randn(n, SPLIT_GRU_HIDDEN), torch.randn(n, MESSAGE_SIZE + MOTOR_SIZE)
    lp, ent, _m = policy.evaluate_batch_split(tc, prop, h, a)
    lp_msg, lp_mot, ent2, _m2 = policy.evaluate_batch_split_heads(tc, prop, h, a)
    assert torch.allclose(lp_msg + lp_mot, lp, atol = 1e-5)
    assert torch.allclose(ent, ent2)


def _buffer_with_info(info_by_step, decision_steps, m = 2):
    cfg = _split_cfg()
    buf = RolloutBuffer(cfg)
    for step, info in enumerate(info_by_step):
        is_dec = torch.zeros(m, dtype = torch.bool)
        for l in range(m):
            is_dec[l] = step in decision_steps[l]
        si = buf.add_step(0, step, torch.randn(m, NODE_FEATURES), torch.zeros(2, 0, dtype = torch.long),
                          torch.zeros(0, 1), torch.randn(Z), torch.arange(m), torch.zeros(m),
                          torch.zeros(m), torch.zeros(m), is_dec,
                          info_reward = None if info is None else torch.tensor(info, dtype = torch.float32))
        for l in range(m):
            if is_dec[l]:
                buf.add_decision(si, l, torch.randn(Z), torch.randn(SPLIT_TC_SIZE), torch.randn(SPLIT_TC_SIZE),
                                 None, torch.randn(MESSAGE_SIZE + MOTOR_SIZE), torch.tensor(0.0),
                                 prev_hidden = torch.randn(SPLIT_GRU_HIDDEN), prop = torch.randn(SPLIT_ODOM_SIZE))
    return buf


def test_message_credit_goes_to_the_decision_whose_broadcast_was_on_air():
    # robot 0 decides at steps 0 and 3; its credit at steps 1-3 belongs to the
    # step-0 message (the step-3 decision's message is heard from step 4), and
    # steps 4-5 to the step-3 one. Step 0's own credit predates both.
    info = [[9.0, 0.0], [1.0, 0.0], [2.0, 0.0], [4.0, 0.0], [8.0, 0.0], [16.0, 0.0]]
    buf = _buffer_with_info(info, {0: {0, 3}, 1: {1}})
    ret = buf.decision_message_returns()
    by_key = {(d["step_index"], d["local"]): float(ret[i]) for i, d in enumerate(buf.decisions)}
    assert by_key[(0, 0)] == 1.0 + 2.0 + 4.0
    assert by_key[(3, 0)] == 8.0 + 16.0
    assert by_key[(1, 1)] == 0.0


def test_message_returns_are_zero_without_info_rewards():
    buf = _buffer_with_info([None, None, None], {0: {0}, 1: {0}})
    assert torch.equal(buf.decision_message_returns(), torch.zeros(len(buf.decisions)))


class _SnapWorker:
    def __init__(self, true_xy):
        self._node = torch.zeros(len(true_xy), NODE_FEATURES)
        self._node[:, 0:2] = torch.tensor(true_xy, dtype = torch.float32) / B.ARENA_HALF

    def snapshot(self, k):
        return {"node": self._node}


def _cloud_at(xy, k = 16):
    p = torch.zeros(1, k, 3)
    p[0, :, 0], p[0, :, 1] = xy[0] / B.ARENA_HALF, xy[1] / B.ARENA_HALF
    return p


def test_info_credit_is_signed_and_goes_to_the_sender():
    # receiver 0 (truth at the origin) hears sender 2 (senderId 3)
    w = _SnapWorker([[0.0, 0.0], [50.0, 50.0], [3.0, 0.0]])
    cfg = _split_cfg(info_reward_clip = 5.0, info_credit = "mean_err")
    heard = torch.tensor([True])
    sid = torch.tensor([3.0])
    _credit_info(w, torch.tensor([0]), torch.tensor([0]), _cloud_at((4.0, 0.0)), _cloud_at((1.0, 0.0)),
                 heard, sid, cfg)
    assert abs(w.pending_info[0][2] - 3.0) < 1e-4            # 4u -> 1u: +3 to the sender
    _credit_info(w, torch.tensor([0]), torch.tensor([0]), _cloud_at((1.0, 0.0)), _cloud_at((20.0, 0.0)),
                 heard, sid, cfg)
    assert abs(w.pending_info[0][2] - (3.0 - 5.0)) < 1e-4    # -19u, clipped to -5
    assert set(w.pending_info[0]) == {2}


def test_sample_split_event_reports_the_drawn_sender():
    cfg = _split_cfg()
    n = 3
    seeds, walls = torch.zeros(n, SEED_SIZE), torch.zeros(n, WALL_SIZE)
    rows = torch.zeros(n, 2, MESSAGE_SIZE + 2)
    rows[:, 0, MESSAGE_SIZE] = 5.0                  # senderId 5
    rows[:, 0, MESSAGE_SIZE + 1] = 0.5              # the only positive strength
    rows[:, 0, 2] = 0.9
    valid = torch.zeros(n, 2, dtype = torch.bool)
    valid[:, 0] = True
    out = sample_split_event(seeds, walls, rows, valid, cfg, None, return_peer = True)
    peer = out[4]
    assert torch.allclose(peer[:, MESSAGE_SIZE + 1], torch.full((n,), 5.0))
    assert torch.allclose(peer[:, MESSAGE_SIZE], torch.full((n,), 0.5))
    assert torch.allclose(peer[:, 2], torch.full((n,), 0.9))


def test_split_surrogate_at_unit_ratio_is_minus_the_summed_advantages():
    torch.manual_seed(0)
    policy = GaussianPolicy(SplitObservationActor())
    n = 5
    tc, prop = torch.randn(n, SPLIT_TC_SIZE), torch.randn(n, SPLIT_ODOM_SIZE)
    h, a = torch.randn(n, SPLIT_GRU_HIDDEN), torch.randn(n, MESSAGE_SIZE + MOTOR_SIZE)
    with torch.no_grad():
        lp_msg, lp_mot, _e, _m = policy.evaluate_batch_split_heads(tc, prop, h, a)
    data = {"tx": tc, "prop": prop, "prev_hidden": h, "action": a,
            "old_lp_msg": lp_msg, "old_lp_motor": lp_mot, "old_lp": lp_msg + lp_mot,
            "adv_msg": torch.randn(n)}
    adv = torch.randn(n)
    loss, _e, _m, log_ratio, _h = ppo._split_surrogate(policy, data, adv, torch.arange(n), _split_cfg())
    assert torch.allclose(loss, -(data["adv_msg"] + adv).mean(), atol = 1e-5)
    assert torch.allclose(log_ratio, torch.zeros(n), atol = 1e-5)


def test_split_ppo_update_moves_the_message_head_on_info_credit_alone():
    # zero env reward, nonzero info credit: with split_advantage the message
    # head gets a gradient from the message advantage
    torch.manual_seed(0)
    from kilobot_gnn import Critic
    cfg = _split_cfg(split_advantage = True, minibatch = 8)
    policy = GaussianPolicy(SplitObservationActor())
    critic = Critic()
    aopt = torch.optim.Adam(policy.parameters(), lr = 1e-3)
    copt = torch.optim.Adam(critic.parameters(), lr = 1e-3)
    info = [[float(s % 3), float((s + 1) % 2)] for s in range(8)]
    buf = _buffer_with_info(info, {0: {0, 2, 4, 6}, 1: {1, 3, 5, 7}})
    for d in buf.decisions:
        with torch.no_grad():
            lp, _e, _m = policy.evaluate_batch_split(d["transmission"].view(1, -1), d["prop"].view(1, -1),
                                                     d["prev_hidden"].view(1, -1), d["action"].view(1, -1))
        d["old_log_prob"] = lp.view(())
    before = policy.actor.head_msg.weight.detach().clone()
    logs = ppo.ppo_update(policy, critic, aopt, copt, buf, cfg)
    assert logs["msg_return_nonzero"] > 0.0
    assert not torch.allclose(before, policy.actor.head_msg.weight.detach())


def test_peer_ring_fuse_is_the_renewal_oracles_rule():
    import renewal_oracle as RO
    torch.manual_seed(0)
    p = torch.rand(2, 64, 3) * 0.2
    xy, conf = torch.tensor([[0.05, 0.05], [0.1, 0.0]]), torch.tensor([0.95, 0.99])
    d, use = torch.tensor([0.03, 0.05]), torch.tensor([True, True])
    g1 = torch.Generator().manual_seed(3)
    g2 = torch.Generator().manual_seed(3)
    a = B.peer_ring_fuse(p, xy, conf, d, use, g1)
    b = RO.peer_ring_update(p, xy, conf, d, use, g2, B.PEER_RING_GATE, B.PEER_RING_JITTER)
    assert torch.equal(a, b)


def test_the_receiver_draw_does_not_depend_on_message_content():
    # Gate 2's crowding-out question: a silent neighbour (zero content, live
    # strength and senderId) wins the single-receiver draw exactly as often as
    # a beaconing one, so broadcasting cannot crowd out seeds or walls
    cfg = _split_cfg()
    n = 4000
    seeds, walls = torch.zeros(n, SEED_SIZE), torch.zeros(n, WALL_SIZE)
    seeds[:, 0] = 0.3
    walls[:, 1] = 0.2
    rows = torch.zeros(n, 2, MESSAGE_SIZE + 2)
    rows[:, :, MESSAGE_SIZE] = 0.25
    rows[:, 0, MESSAGE_SIZE + 1], rows[:, 1, MESSAGE_SIZE + 1] = 3.0, 4.0
    loud = rows.clone()
    loud[:, :, 0:3] = torch.tensor([0.4, -0.2, 0.95])
    picks = []
    for r in (rows, loud):
        valid = r.abs().sum(dim = 2) > 0          # actor_io's own validity rule
        g = torch.Generator().manual_seed(0)
        tc, seed_part, wall_part, _xy = sample_split_event(seeds, walls, r, valid, cfg, g)
        picks.append((seed_part.abs().sum(1) > 0, wall_part.abs().sum(1) > 0))
    assert torch.equal(picks[0][0], picks[1][0]) and torch.equal(picks[0][1], picks[1][1])


def _hfix(p0, dr):
    s = torch.zeros(1, B.HEADING_FIX_STATE_SIZE)
    s[0, 0] = 1.0
    s[0, 1:3] = torch.tensor(p0)
    s[0, 3:5] = torch.tensor(dr)
    return s


def test_heading_fix_recovers_a_heading_error_from_a_leg():
    # dead reckoning at heading 0 put the robot at (40, 0); the filter's
    # confident fix says (0, 40) relative: the heading was off by +90 deg
    # -> rejected by max_rad; a 10 deg error is applied exactly
    th = math.radians(10.0)
    s = _hfix((0.0, 0.0), (40.0, 0.0))
    now = torch.tensor([[40.0 * math.cos(th), 40.0 * math.sin(th)]])
    corr, applied, out = B.heading_fix_apply(s, now, torch.tensor([0.9]), 0.8, 30.0, math.radians(45), 0.3)
    assert bool(applied[0]) and abs(float(corr[0]) - th) < 1e-5
    assert torch.allclose(out[0, 1:3], now[0]) and torch.allclose(out[0, 3:5], now[0])


def test_heading_fix_integrates_motion_at_the_starting_heading():
    s = _hfix((0.0, 0.0), (0.0, 0.0))
    out = B.heading_fix_advance(s, torch.tensor([math.pi / 2]), torch.tensor([3.0]), torch.tensor([0.0]))
    assert torch.allclose(out[0, 3:5], torch.tensor([0.0, 3.0]), atol = 1e-6)


def test_heading_fix_guards():
    th = math.radians(10.0)
    now = torch.tensor([[40.0 * math.cos(th), 40.0 * math.sin(th)]])
    args = (0.8, 30.0, math.radians(45), 0.3)
    # not confident: nothing applied, the leg stays open
    s = _hfix((0.0, 0.0), (40.0, 0.0))
    corr, applied, out = B.heading_fix_apply(s, now, torch.tensor([0.5]), *args)
    assert not bool(applied[0]) and torch.equal(out, s)
    # short leg: nothing applied, the leg stays open
    s = _hfix((0.0, 0.0), (10.0, 0.0))
    corr, applied, out = B.heading_fix_apply(s, now * 0.25, torch.tensor([0.9]), *args)
    assert not bool(applied[0]) and torch.equal(out, s)
    # pushing a wall: dead reckoning ran 80u, the filter moved 40u -> rejected, leg restarts
    s = _hfix((0.0, 0.0), (80.0, 0.0))
    corr, applied, out = B.heading_fix_apply(s, now, torch.tensor([0.9]), *args)
    assert not bool(applied[0]) and float(corr[0]) == 0.0 and torch.allclose(out[0, 1:3], now[0])
    # first confident tick opens a leg
    s = torch.zeros(1, B.HEADING_FIX_STATE_SIZE)
    corr, applied, out = B.heading_fix_apply(s, now, torch.tensor([0.9]), *args)
    assert not bool(applied[0]) and float(out[0, 0]) == 1.0 and torch.allclose(out[0, 3:5], now[0])


def test_heading_fix_is_off_by_default():
    assert Config().heading_fix is False


def test_loglik_credit_pays_for_honest_tightening_and_charges_overconfidence():
    # receiver truth at the origin. A cloud tightened around the truth earns;
    # a cloud tightened to a point 8u off (mean error unchanged vs a wide
    # cloud centred there) is charged -- the mean-error credit pays it 0
    torch.manual_seed(0)
    w = _SnapWorker([[0.0, 0.0], [50.0, 50.0], [3.0, 0.0]])
    cfg = _split_cfg(info_reward_clip = 50.0)
    assert cfg.info_credit == "loglik"
    heard, sid = torch.tensor([True]), torch.tensor([3.0])
    wide = torch.zeros(1, 64, 3)
    wide[0, :, :2] = torch.randn(64, 2) * 6.0 / B.ARENA_HALF
    _credit_info(w, torch.tensor([0]), torch.tensor([0]), wide, _cloud_at((0.0, 0.0), 64), heard, sid, cfg)
    assert w.pending_info[0][2] > 0.0
    w.pending_info = {}
    off_wide = wide.clone()
    off_wide[0, :, 0] += 8.0 / B.ARENA_HALF
    _credit_info(w, torch.tensor([0]), torch.tensor([0]), off_wide, _cloud_at((8.0, 0.0), 64), heard, sid, cfg)
    assert w.pending_info[0][2] < 0.0


def test_info_credit_survives_the_multi_worker_pipe():
    # parallel.pack_buffer / unpack_buffer / merge_buffers (4-worker training):
    # the message returns must equal the single-process ones. (Before the fix
    # the pipe dropped info_reward and every message return was 0.)
    import parallel
    info = [[9.0, 0.0], [1.0, 0.0], [2.0, 0.0], [4.0, 0.0], [8.0, 0.0], [16.0, 0.0]]
    buf = _buffer_with_info(info, {0: {0, 3}, 1: {1}})
    for st in buf.steps:
        st["traj_id"] = st["traj_id"] + 1          # trainer trajectory ids start at 1
    ref = buf.decision_message_returns()
    back = parallel.unpack_buffer(parallel.pack_buffer(buf), buf.cfg if hasattr(buf, "cfg") else _split_cfg())
    merged = parallel.merge_buffers([(back.steps, back.decisions), (back.steps, back.decisions)], _split_cfg())
    got = merged.decision_message_returns()
    assert torch.equal(got[:len(ref)], ref) and torch.equal(got[len(ref):], ref)
    assert float(ref.abs().sum()) > 0


def _gate1_update(split, seed = 0):
    # One ppo_update on a fixed buffer with ZERO info credit. Single epoch,
    # single minibatch covering the whole batch: the unsplit update couples
    # the heads through the joint ratio r_msg * r_mot, so once its message
    # head has stepped, later minibatches' motor terms differ by r_msg != 1 --
    # the parity below is a property of one step, which is all a split can
    # promise against an update that also trains the message head.
    # max_grad_norm is out of reach (clip_grad_norm_ then multiplies by
    # exactly 1.0) and the entropy bonus is off (it touches the message
    # log_std whatever the advantage).
    from kilobot_gnn import Critic
    torch.manual_seed(seed)
    cfg = _split_cfg(split_advantage = split, minibatch = 64, entropy_coef = 0.0, max_grad_norm = 1e9)
    policy = GaussianPolicy(SplitObservationActor())
    critic = Critic()
    aopt = torch.optim.Adam(policy.parameters(), lr = 1e-3)
    copt = torch.optim.Adam(critic.parameters(), lr = 1e-3)
    info = [[0.0, 0.0] for _ in range(8)]
    buf = _buffer_with_info(info, {0: {0, 2, 4, 6}, 1: {1, 3, 5, 7}})
    for i, s in enumerate(buf.steps):
        s["reward"] = torch.tensor([float(i % 3) - 1.0, float(i % 2)])
    # old log-probs from the same batched evaluation ppo_update runs, so the
    # unsplit joint ratio is exactly 1 (a per-decision evaluation differs from
    # the batched one in the last float bits, which would leak into the motor
    # gradient through r and spoil a bitwise comparison)
    d0 = buf.decisions
    with torch.no_grad():
        lp, _e, _m = policy.evaluate_batch_split(torch.stack([d["transmission"] for d in d0]),
                                                 torch.stack([d["prop"] for d in d0]),
                                                 torch.stack([d["prev_hidden"] for d in d0]),
                                                 torch.stack([d["action"] for d in d0]))
    for d, l in zip(d0, lp):
        d["old_log_prob"] = l.clone()
    before = {n: p.detach().clone() for n, p in policy.named_parameters()}
    logs = ppo.ppo_update(policy, critic, aopt, copt, buf, cfg)
    grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in policy.named_parameters()}
    after = {n: p.detach().clone() for n, p in policy.named_parameters()}
    return before, after, grads, logs


def test_gate1_zero_info_split_motor_update_is_bit_identical_and_message_head_is_untouched():
    """Validation gate 1, honest version (docs/research/credit_assignment_design.md 4).

    As written, gate 1 cannot hold: with k_info = 0 the split gives the
    message head a zero advantage, while the unsplit update trains it on the
    motor advantage. What must hold instead, on a fixed buffer:
    - the MOTOR update is bit-identical, split vs unsplit: head_motor and the
      motor dims of log_std (the parameters only the motor dims read);
    - the message head gets no gradient at all under the split: head_msg's
      weight and bias gradients are exactly zero and the parameters do not
      move, nor does the message log_std.
    The shared trunk is excluded on purpose: under the unsplit update it also
    carries the message head's motor-advantage gradient, which is exactly the
    term the split removes."""
    b_s, a_s, g_s, logs_s = _gate1_update(split = True)
    b_u, a_u, g_u, _logs_u = _gate1_update(split = False)
    assert logs_s["msg_return_nonzero"] == 0.0
    for n in b_s:
        assert torch.equal(b_s[n], b_u[n])                      # same start
    for n in ("actor.head_motor.weight", "actor.head_motor.bias"):
        assert torch.equal(g_s[n], g_u[n]), n
        assert torch.equal(a_s[n], a_u[n]), n
        assert not torch.equal(a_s[n], b_s[n]), n                # and it is a real update
    assert torch.equal(g_s["log_std"][MESSAGE_SIZE:], g_u["log_std"][MESSAGE_SIZE:])
    assert torch.equal(a_s["log_std"][MESSAGE_SIZE:], a_u["log_std"][MESSAGE_SIZE:])
    # the message head under the split: no gradient, no movement
    for n in ("actor.head_msg.weight", "actor.head_msg.bias"):
        assert g_s[n] is None or torch.count_nonzero(g_s[n]) == 0, n
        assert torch.equal(a_s[n], b_s[n]), n
    assert torch.count_nonzero(g_s["log_std"][:MESSAGE_SIZE]) == 0
    assert torch.equal(a_s["log_std"][:MESSAGE_SIZE], b_s["log_std"][:MESSAGE_SIZE])
    assert logs_s["msg_bias_grad"] == [0.0] * MESSAGE_SIZE
    # why the design's literal parity fails: unsplit does move the message head
    assert not torch.equal(a_u["actor.head_msg.weight"], b_u["actor.head_msg.weight"])


def test_msg_grad_snr_shard_mean_is_the_full_batch_bias_gradient():
    # the analytic per-decision bias gradient, averaged, must equal the
    # autograd MSG_BIAS_GRAD that gate 3 reads
    torch.manual_seed(1)
    from kilobot_gnn import Critic
    cfg = _split_cfg(split_advantage = True, minibatch = 8, msg_grad_shards = 2)
    policy = GaussianPolicy(SplitObservationActor())
    critic = Critic()
    aopt = torch.optim.Adam(policy.parameters(), lr = 1e-3)
    copt = torch.optim.Adam(critic.parameters(), lr = 1e-3)
    info = [[float(s % 3), float((s + 1) % 2)] for s in range(12)]
    buf = _buffer_with_info(info, {0: {0, 2, 4, 6, 8, 10}, 1: {1, 3, 5, 7, 9, 11}})
    for i, st in enumerate(buf.steps):
        st["arena_id"] = (i // 3) % 4
    for d in buf.decisions:
        d["old_log_prob"] = torch.tensor(0.0)
    logs = ppo.ppo_update(policy, critic, aopt, copt, buf, cfg)
    snr = logs["msg_grad_snr"]
    assert snr["n"] == len(buf.decisions) and snr["clusters"] == 4 and snr["k"] == 2
    assert np.allclose(snr["mean"], logs["msg_bias_grad"], rtol = 1e-3, atol = 1e-6)
    assert all(v >= 0 for v in snr["se_shard"])


def test_xfit_message_baseline_is_cross_fitted_and_learns_a_state_signal():
    # credit = a function of the state alone: the cross-fitted baseline must
    # explain most of it, and every prediction comes from a fit that excluded
    # that decision's arena (perturbing one arena's credits leaves its own
    # baseline values unchanged)
    torch.manual_seed(0)
    n = 4000
    tx, prop = torch.randn(n, SPLIT_TC_SIZE), torch.randn(n, SPLIT_ODOM_SIZE)
    h = torch.randn(n, SPLIT_GRU_HIDDEN)
    m_ret = 2.0 * tx[:, 2] + 0.1 * torch.randn(n)
    arena = torch.arange(n) % 8
    buf = SimpleNamespace(decisions = [{"step_index": int(a)} for a in arena],
                          steps = [{"arena_id": a} for a in range(8)])
    data = {"tx": tx, "prop": prop, "prev_hidden": h}
    cfg = _split_cfg(msg_baseline_folds = 4, msg_baseline_steps = 300)
    b = ppo._msg_baseline_xfit(data, m_ret, buf, cfg)
    assert 1.0 - float((m_ret - b).var() / m_ret.var()) > 0.8
    m2 = m_ret.clone()
    m2[arena == 0] += 50.0 * torch.randn(int((arena == 0).sum()))
    b2 = ppo._msg_baseline_xfit(data, m2, buf, cfg)
    # arena 0 is in fold 0: its predictions come from folds 1-3 only
    assert torch.allclose(b[arena == 0], b2[arena == 0], atol = 1e-5)
    assert not torch.allclose(b[arena != 0], b2[arena != 0], atol = 1e-3)


def test_message_return_terms_sum_to_the_returns():
    info = [[9.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 0.0], [8.0, 0.0], [16.0, 0.0]]
    buf = _buffer_with_info(info, {0: {0, 3}, 1: {1}})
    ret, terms = buf.decision_message_returns(return_terms = True)
    assert torch.equal(ret, buf.decision_message_returns())
    assert [sum(t) for t in terms] == [float(r) for r in ret]
    assert sorted(len(t) for t in terms) == [0, 2, 2]


def test_known_answer_bias_offsets_shift_only_their_slots():
    # a2_04 known-answer gate: the offsets are added to the beacon readout's
    # bias after the init, on slot 0 (x) and slot 2 (conf) only; 0 = off.
    import launch
    torch.manual_seed(5)
    base = GaussianPolicy(SplitObservationActor(gru_hidden=16, msg_head_prop_input=True))
    shifted = GaussianPolicy(SplitObservationActor(gru_hidden=16, msg_head_prop_input=True))
    shifted.load_state_dict(base.state_dict())
    launch.apply_warm_start_message_policy(base, _split_cfg(quiet_msg_head=True))
    launch.apply_warm_start_message_policy(shifted, _split_cfg(
        quiet_msg_head=True, msg_bias_offset_x=0.19, msg_bias_offset_conf=-0.8))
    d = (shifted.actor.head_msg.bias - base.actor.head_msg.bias).detach()
    expect = torch.zeros(MESSAGE_SIZE)
    expect[0], expect[2] = 0.19, -0.8
    assert torch.allclose(d, expect)
    assert torch.equal(shifted.actor.head_msg.weight, base.actor.head_msg.weight)
    assert Config().msg_bias_offset_x == 0.0 and Config().msg_bias_offset_conf == 0.0


def test_info_credit_is_paid_into_the_step_of_the_tick_that_computed_it():
    # a2_04: act() computes the credit AFTER _record_snapshots stored this
    # tick's step; the credit must land on that step (decision_message_returns
    # then pays the decision on air during it), not on the next tick's step.
    from trainer import Trainer
    buf = RolloutBuffer(_split_cfg())
    for si in range(2):
        buf.add_step(0, si, torch.zeros(3, NODE_FEATURES), torch.zeros(2, 0, dtype = torch.long),
                     torch.zeros(0, 1), torch.randn(Z), torch.arange(3), torch.full((3,), 0.25),
                     torch.zeros(3), torch.zeros(3), torch.zeros(3, dtype = torch.bool),
                     info_reward = torch.zeros(3))
    snaps = {0: {"step_index": 1}}
    w = SimpleNamespace(pending_info = {0: {1: 0.5, 7: 9.0}}, snapshot = lambda k: snaps.get(k))
    stub = SimpleNamespace(cfg = SimpleNamespace(info_reward = 2.0), _roll_reward_sum = 0.0)
    Trainer._flush_info_credit(stub, buf, w)
    assert buf.steps[1]["info_reward"].tolist() == [0.0, 1.0, 0.0]
    assert buf.steps[1]["reward"].tolist() == [0.25, 1.25, 0.25]
    assert buf.steps[0]["info_reward"].tolist() == [0.0, 0.0, 0.0]
    assert buf.steps[0]["reward"].tolist() == [0.25, 0.25, 0.25]
    assert w.pending_info[0] == {}                  # drained; out-of-range local 7 dropped
    assert stub._roll_info_reward_sum == 1.0 and stub._roll_info_reward_count == 1
