"""Tests for default-off 1D Kalman wheel-bias tracker and wall-twist heading noise guard."""

import math
import torch

from belief import belief_predict, belief_update
from config import Config
from observation import bias_kf_apply, wall_twist_heading_noise


def test_defaults_are_off():
    cfg = Config()
    assert cfg.filter_bias_kf is False
    assert cfg.filter_wall_twist_noise == 0.0
    assert cfg.filter_bias_sigma > 0.0
    assert cfg.filter_bias_fix_sigma > 0.0


def test_bias_kf_apply_recovers_sign_and_resets_s_diff():
    sig_b = math.sqrt(2.0) * 0.001
    state = [0.0, sig_b * sig_b, 200.0]
    true_db = 0.001
    assert bias_kf_apply(state, corr=true_db * 200.0, fix_sigma=0.015) is True
    assert state[2] == 0.0
    assert 0.0008 < state[0] < 0.0012
    assert state[1] < sig_b * sig_b


def test_bias_kf_apply_rejects_short_leg_and_outlier():
    state = [0.0, 2e-6, 3.0]
    assert bias_kf_apply(state, corr=0.05, fix_sigma=0.015) is False
    assert state[2] == 0.0 and state[0] == 0.0

    state = [0.0, 2e-6, 200.0]
    assert bias_kf_apply(state, corr=0.5, fix_sigma=0.015) is False
    assert state[2] == 0.0 and state[0] == 0.0


def test_wall_twist_heading_noise_off_returns_scalar_unchanged():
    walls = torch.zeros(2, 4)
    seeds = torch.zeros(2, 4)
    motor = torch.ones(2, 2)
    assert wall_twist_heading_noise(0.0, walls, seeds, motor, 0.0) == 0.0
    assert wall_twist_heading_noise(None, walls, seeds, motor, 0.0) is None


def test_wall_twist_heading_noise_triggers_only_in_contact_bands():
    # s = 1 / (1 + d)
    walls = torch.tensor([
        [1.0 / (1.0 + 3.5), 0.0, 0.0, 0.0],  # wall twist band [2.5, 5.0)
        [1.0 / (1.0 + 1.5), 0.0, 0.0, 0.0],  # over seed line < 2.5 (safe)
        [1.0 / (1.0 + 6.0), 0.0, 0.0, 0.0],  # far >= 5.0 (safe)
        [0.0, 0.0, 0.0, 0.0],                # corner twist band via seeds
        [1.0 / (1.0 + 3.5), 0.0, 0.0, 0.0],  # stationary (safe)
    ])
    seeds = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0 / (1.0 + 3.8), 0.0, 0.0, 0.0],  # corner twist band [3.0, 4.5)
        [0.0, 0.0, 0.0, 0.0],
    ])
    motor = torch.tensor([
        [0.9, 0.9],
        [0.9, 0.9],
        [0.9, 0.9],
        [0.9, 0.9],
        [0.0, 0.0],
    ])
    h = wall_twist_heading_noise(0.0, walls, seeds, motor, 0.008)
    assert torch.is_tensor(h)
    assert torch.allclose(h, torch.tensor([0.008, 0.0, 0.0, 0.008, 0.0]))


def test_belief_accepts_per_robot_heading_noise_tensor():
    gen = torch.Generator().manual_seed(0)
    p = torch.zeros(2, 64, 3)
    x = torch.full((2,), 0.5)
    y = torch.zeros(2)
    dth = torch.zeros(2)
    h = torch.tensor([0.0, 0.01])
    out = belief_predict(p, x, y, dth, gen, heading_noise_scale=h)
    assert float(out[0, :, 2].std()) == 0.0
    assert float(out[1, :, 2].std()) > 0.002
    seeds = torch.tensor([[1.0 / 1.5, 0.0, 0.0, 0.0], [1.0 / 1.5, 0.0, 0.0, 0.0]])
    out2 = belief_update(out, seeds, gen, heading_noise_scale=h)
    assert out2.shape == p.shape


def test_renewal_oracle_preserves_bias_kf_across_visit_reset():
    import renewal_oracle as RO
    aux = RO._fresh_aux(0)
    aux["bias_kf"] = [0.001, 1e-6, 50.0]
    RO._reset_visit(aux, 100)
    assert aux["bias_kf"] == [0.001, 1e-6, 50.0]
