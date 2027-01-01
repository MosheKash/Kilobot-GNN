"""Unit tests for active-slot PPO masking and per-row head_msg freezing."""

import math
import torch

import launch
import policy as policy_mod
import ppo
from config import Config
from kilobot_gnn import MESSAGE_SIZE, SplitObservationActor, SPLIT_TC_SIZE, SPLIT_ODOM_SIZE


def _make_policy(seed=0):
    torch.manual_seed(seed)
    actor = SplitObservationActor(msg_head_prop_input=True, use_arrived_head=True, use_turn_anchor=True)
    return policy_mod.GaussianPolicy(actor, log_std_init=-0.5)


def test_parse_active_slots():
    assert policy_mod.parse_active_slots("") == ()
    assert policy_mod.parse_active_slots("3") == (3,)
    assert policy_mod.parse_active_slots("6, 3, 3") == (3, 6)
    try:
        policy_mod.parse_active_slots("99")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_evaluate_batch_split_slots_matches_full_when_all_selected():
    pol = _make_policy()
    n = 5
    tc = torch.randn(n, SPLIT_TC_SIZE)
    prop = torch.randn(n, SPLIT_ODOM_SIZE + 2)
    h = torch.zeros(n, pol.actor.gru.hidden_size)
    act = torch.randn(n, policy_mod.ACTION_SIZE)
    lp_full, ent_full, mean_full = pol.evaluate_batch_split(tc, prop, h, act)
    lp_all, ent_all, mean_all = pol.evaluate_batch_split_slots(
        tc, prop, h, act, tuple(range(policy_mod.ACTION_SIZE)))
    assert torch.allclose(lp_full, lp_all, atol=1e-5)
    assert torch.allclose(ent_full, ent_all, atol=1e-5)
    assert torch.allclose(mean_full, mean_all, atol=1e-6)


def test_evaluate_batch_split_slots_ignores_inactive_dims():
    pol = _make_policy()
    n = 4
    tc = torch.randn(n, SPLIT_TC_SIZE)
    prop = torch.randn(n, SPLIT_ODOM_SIZE + 2)
    h = torch.zeros(n, pol.actor.gru.hidden_size)
    act1 = torch.randn(n, policy_mod.ACTION_SIZE)
    act2 = act1.clone()
    # Perturb every dim except slot 3
    for d in range(policy_mod.ACTION_SIZE):
        if d != 3:
            act2[:, d] += 3.0
    lp1, ent1, _ = pol.evaluate_batch_split_slots(tc, prop, h, act1, (3,))
    lp2, ent2, _ = pol.evaluate_batch_split_slots(tc, prop, h, act2, (3,))
    assert torch.allclose(lp1, lp2, atol=1e-6)
    assert torch.allclose(ent1, ent2, atol=1e-6)


def test_freeze_rest_updates_only_active_head_msg_rows(monkeypatch):
    monkeypatch.setenv("KILOBOT_FREEZE_REST", "1")
    pol = _make_policy()
    cfg = Config(ppo_active_slots="3,6", actor_lr=1e-2)
    opt = launch.make_actor_opt(pol, cfg)

    w_before = pol.actor.head_msg.weight.detach().clone()
    b_before = pol.actor.head_msg.bias.detach().clone()
    motor_before = pol.actor.head_motor.weight.detach().clone()
    log_std_before = pol.log_std.detach().clone()

    tc = torch.randn(6, SPLIT_TC_SIZE)
    prop = torch.randn(6, SPLIT_ODOM_SIZE + 2)
    h = torch.zeros(6, pol.actor.gru.hidden_size)
    act = torch.randn(6, policy_mod.ACTION_SIZE)
    # Deliberately drive loss from ALL dims to verify the row mask blocks inactive rows
    lp, ent, mean = pol.evaluate_batch_split(tc, prop, h, act)
    loss = (mean ** 2).sum() - lp.sum()
    opt.zero_grad()
    loss.backward()
    opt.step()

    for r in range(MESSAGE_SIZE):
        if r in (3, 6):
            assert not torch.equal(pol.actor.head_msg.weight[r], w_before[r]), f"row {r} should move"
            assert not torch.equal(pol.actor.head_msg.bias[r], b_before[r]), f"bias {r} should move"
        else:
            assert torch.equal(pol.actor.head_msg.weight[r], w_before[r]), f"row {r} must stay frozen"
            assert torch.equal(pol.actor.head_msg.bias[r], b_before[r]), f"bias {r} must stay frozen"
    assert torch.equal(pol.actor.head_motor.weight, motor_before)
    assert torch.equal(pol.log_std, log_std_before)


def test_actor_loss_with_active_slots_runs_and_matches_single_slot_ratio(monkeypatch):
    monkeypatch.setenv("KILOBOT_FREEZE_REST", "1")
    pol = _make_policy()
    cfg = Config(actor_type="gru_split_observation", ppo_active_slots="3", entropy_coef=0.01)
    n = 8
    tc = torch.randn(n, SPLIT_TC_SIZE)
    prop = torch.randn(n, SPLIT_ODOM_SIZE + 2)
    h = torch.zeros(n, pol.actor.gru.hidden_size)
    act = torch.randn(n, policy_mod.ACTION_SIZE)
    with torch.no_grad():
        old_lp_slots, _, _ = pol.evaluate_batch_split_slots(tc, prop, h, act, (3,))
    data = {
        "z": torch.zeros(n, 1),
        "seed": torch.zeros(n, 4),
        "tx": tc,
        "prop": prop,
        "prev_hidden": h,
        "action": act,
        "old_lp": torch.zeros(n),
        "old_lp_slots": old_lp_slots,
    }
    adv = torch.ones(n)
    chunk = torch.arange(n)
    loss, entropy, kl, clipped = ppo._actor_loss(pol, data, adv, chunk, cfg, active_slots=(3,))
    assert math.isfinite(float(loss))
    assert abs(kl) < 1e-5
    assert clipped == 0.0
    # Single-dim Gaussian entropy = 0.5 * log(2 * pi * e * sigma^2)
    expected_ent = float(torch.distributions.Normal(0.0, pol._std()[3]).entropy())
    assert abs(float(entropy) - expected_ent) < 1e-5
