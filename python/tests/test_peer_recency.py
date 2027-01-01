"""Unit tests for local bounded LRU per-sender recency memory (config.peer_recency_gate)."""

import os
import types

import torch

import checkpoint
import kilobot_gnn as kg
import observation
import trainer as trainer_mod
from config import Config
from observation import (
    peer_recency_lookup,
    peer_recency_mark_fused,
    peer_recency_read_and_touch,
)


def _ev(strength, sender_id):
    row = torch.zeros(1, kg.MESSAGE_SIZE + 2)
    row[0, kg.MESSAGE_SIZE] = strength
    row[0, kg.MESSAGE_SIZE + 1] = sender_id
    return row


def test_defaults_and_launch_env_wired():
    cfg = Config()
    assert cfg.peer_recency_gate is False
    assert cfg.peer_recency_capacity == 16
    assert cfg.peer_recency_scale_ticks == 1000.0
    launch_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "launch.py")
    src = open(launch_path).read()
    for name in (
        "KILOBOT_PEER_RECENCY_GATE",
        "KILOBOT_PEER_RECENCY_CAPACITY",
        "KILOBOT_PEER_RECENCY_SCALE_TICKS",
    ):
        assert name in src


def test_heard_and_fused_recency_timeline():
    cfg = Config(peer_recency_gate=True, peer_recency_capacity=16, peer_recency_scale_ticks=1000.0)
    w = types.SimpleNamespace(step_count={0: 100})
    a = torch.tensor([0])
    l = torch.tensor([2])
    no = torch.tensor([False])

    # First time hearing sender 7 at tick 100
    f0 = peer_recency_read_and_touch(w, a, l, _ev(0.5, 7.0), no, no, cfg, torch.device("cpu"))
    assert f0[0].tolist() == [0.0, 1.0, 0.0, 1.0]

    # Hear sender 7 again 10 ticks later (0.2s at dt=0.02)
    w.step_count[0] = 110
    f1 = peer_recency_read_and_touch(w, a, l, _ev(0.5, 7.0), no, no, cfg, torch.device("cpu"))
    assert torch.allclose(f1[0], torch.tensor([1.0, 0.01, 0.0, 1.0]))

    # Fuse sender 7 at tick 110, then hear again at tick 210 (2.0s later)
    peer_recency_mark_fused(w, a, l, torch.tensor([7.0]), torch.tensor([True]), cfg)
    w.step_count[0] = 210
    f2 = peer_recency_read_and_touch(w, a, l, _ev(0.5, 7.0), no, no, cfg, torch.device("cpu"))
    assert torch.allclose(f2[0], torch.tensor([1.0, 0.1, 1.0, 0.1]))
    assert peer_recency_lookup(w, 0, 2, 7, 310, 1000.0) == (1.0, 0.1, 1.0, 0.2)


def test_non_robot_events_return_zeros_and_do_not_touch_table():
    cfg = Config(peer_recency_gate=True, peer_recency_capacity=4, peer_recency_scale_ticks=1000.0)
    w = types.SimpleNamespace(step_count={0: 50})
    a = torch.tensor([0])
    l = torch.tensor([0])

    # Zero strength, landmark, ceiling, and non-robot sender ids
    for strength, sid, is_lm, is_ceil in [
        (0.0, 5.0, False, False),
        (0.5, 5.0, True, False),
        (0.5, 5.0, False, True),
        (0.5, 0.0, False, False),
        (0.5, -1.0, False, False),
        (0.5, 100000.0, False, False),
    ]:
        out = peer_recency_read_and_touch(
            w, a, l, _ev(strength, sid), torch.tensor([is_lm]), torch.tensor([is_ceil]),
            cfg, torch.device("cpu"))
        assert out[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert not hasattr(w, "peer_recency")


def test_lru_eviction_respects_capacity():
    cfg = Config(peer_recency_gate=True, peer_recency_capacity=2, peer_recency_scale_ticks=1000.0)
    w = types.SimpleNamespace(step_count={0: 10})
    a = torch.tensor([0])
    l = torch.tensor([0])
    no = torch.tensor([False])

    peer_recency_read_and_touch(w, a, l, _ev(0.5, 1.0), no, no, cfg, torch.device("cpu"))
    w.step_count[0] = 20
    peer_recency_read_and_touch(w, a, l, _ev(0.5, 2.0), no, no, cfg, torch.device("cpu"))
    w.step_count[0] = 30
    # Touch sender 1 so sender 2 becomes least-recently-used
    peer_recency_read_and_touch(w, a, l, _ev(0.5, 1.0), no, no, cfg, torch.device("cpu"))
    w.step_count[0] = 40
    # Adding sender 3 must evict sender 2, keeping sender 1
    peer_recency_read_and_touch(w, a, l, _ev(0.5, 3.0), no, no, cfg, torch.device("cpu"))

    assert list(w.peer_recency[0][0].keys()) == [1, 3]
    assert peer_recency_lookup(w, 0, 0, 2, 50, 1000.0) == (0.0, 1.0, 0.0, 1.0)
    assert peer_recency_lookup(w, 0, 0, 1, 50, 1000.0)[0] == 1.0


def test_recency_features_reach_head_msg_only_and_preserve_trunk_motor_servo():
    torch.manual_seed(0)
    kw = dict(
        use_arrived_head=True, use_turn_anchor=True, use_state_head=True, use_wall_head=True,
        use_oracle_head=True, oracle_form="renewal", fix_path_proprio=True, peak_obs_proprio=True,
        peak_servo=True, msg_head_prop_input=True,
    )
    base = kg.SplitObservationActor(**kw, peer_recency_gate=False)
    rec = kg.SplitObservationActor(**kw, peer_recency_gate=True)

    # Trunk width is unchanged; head_msg is wider by PEER_RECENCY_SIZE
    assert rec.up1.in_features == base.up1.in_features
    assert rec.head_msg.in_features == base.head_msg.in_features + kg.PEER_RECENCY_SIZE
    assert checkpoint.architecture_meta(rec)["peer_recency_gate"] is True

    # Copy all non-head_msg weights verbatim
    sd = {k: v for k, v in base.state_dict().items() if not k.startswith("head_msg.")}
    rec.load_state_dict(sd, strict=False)
    with torch.no_grad():
        rec.head_msg.weight[:, :-kg.PEER_RECENCY_SIZE].copy_(base.head_msg.weight)
        rec.head_msg.weight[:, -kg.PEER_RECENCY_SIZE:].fill_(0.5)
        rec.head_msg.bias.copy_(base.head_msg.bias)

    n = 4
    tc = torch.randn(n, kg.SPLIT_TC_SIZE)
    prop = torch.randn(n, kg.SPLIT_ODOM_SIZE + 2 + kg.FIX_PATH_SIZE + kg.PEAK_OBS_SIZE)
    h = torch.zeros(n, base.gru.hidden_size)
    rec1 = torch.zeros(n, kg.PEER_RECENCY_SIZE)
    rec2 = torch.tensor([[1.0, 0.02, 1.0, 0.05]]).expand(n, kg.PEER_RECENCY_SIZE).clone()

    mean_base, h_base = kg.split_forward_batch(base, tc, prop, h)
    arr_base = base._arrived_logit.clone()
    mean_r1, h_r1 = kg.split_forward_batch(rec, tc, torch.cat([prop, rec1], dim=1), h)
    arr_r1 = rec._arrived_logit.clone()
    mean_r2, h_r2 = kg.split_forward_batch(rec, tc, torch.cat([prop, rec2], dim=1), h)
    arr_r2 = rec._arrived_logit.clone()

    # Exact parity on hidden, motor, arrived, and msg when recency=0
    assert torch.allclose(h_base, h_r1, atol=1e-6)
    assert torch.allclose(mean_base, mean_r1, atol=1e-6)
    assert torch.allclose(arr_base, arr_r1, atol=1e-6)
    # Changing recency moves ONLY head_msg, never hidden/motor/arrived/servo
    assert torch.allclose(h_base, h_r2, atol=1e-6)
    assert torch.allclose(mean_base[:, kg.MESSAGE_SIZE:], mean_r2[:, kg.MESSAGE_SIZE:], atol=1e-6)
    assert torch.allclose(arr_base, arr_r2, atol=1e-6)
    assert not torch.allclose(mean_r1[:, :kg.MESSAGE_SIZE], mean_r2[:, :kg.MESSAGE_SIZE])


def test_reset_arena_clears_peer_recency_for_reset_arena_only():
    class DummyTrainer:
        def __init__(self):
            self.cfg = types.SimpleNamespace()
            self.encoder = lambda img: torch.zeros(1)

        def _pick_image(self):
            return 0, torch.zeros(1, 1, 1)

        def _absolute_image_index(self, idx):
            return idx

    w = types.SimpleNamespace(
        z={}, image_id={}, databases={}, hidden={}, last_motor={}, last_dec_step={},
        odometer={}, track_neighbor={}, track_seed={}, belief={},
        pending_find_reward={}, step_count={}, ep_reward={},
        peer_recency={0: {0: {1: (10, 10)}}, 1: {0: {2: (20, None)}}},
        send_reset=lambda k, idx: None,
        send_image=lambda k, idx: None,
    )
    trainer_mod.Trainer._reset_arena(DummyTrainer(), w, 0, send_reset=False)
    assert 0 not in w.peer_recency
    assert w.peer_recency[1] == {0: {2: (20, None)}}


def test_apply_pending_peer_fuse_applies_same_tick_gate_and_marks_fused():
    def _run_with_trust(gate_val):
        gen = torch.Generator().manual_seed(0)
        p = torch.zeros(256, 3)
        p[:, 0] = torch.randn(256, generator=gen) * 0.05
        p[:, 1] = torch.randn(256, generator=gen) * 0.05
        ev = torch.zeros(1, kg.MESSAGE_SIZE + 2)
        ev[0, 0] = 0.8
        ev[0, 2] = 0.99
        ev[0, kg.MESSAGE_SIZE] = 1.0 / (1.0 + 0.78 * 100.0)
        ev[0, kg.MESSAGE_SIZE + 1] = 7.0
        w = types.SimpleNamespace(
            belief={0: {0: p.clone()}},
            step_count={0: 250},
            _pending_peer_fuse={
                "ev": ev,
                "use": torch.ones(1, dtype=torch.bool),
                "is_lm": torch.zeros(1, dtype=torch.bool),
                "is_ceil": torch.zeros(1, dtype=torch.bool),
                "msg": ev[:, :kg.MESSAGE_SIZE],
                "strength": ev[:, kg.MESSAGE_SIZE],
                "rec_on": True,
            },
        )
        cfg = Config(recv_gate=True, recv_gate_hard=False, peer_recency_gate=True, peer_recency_capacity=16)
        ok = observation.apply_pending_peer_fuse(
            w, torch.tensor([0]), torch.tensor([0]), torch.tensor([gate_val]), cfg, gen)
        assert ok is True
        assert getattr(w, "_pending_peer_fuse", None) is None
        fused_x = float(w.belief[0][0][:, 0].mean())
        return fused_x, w

    x_open, w_open = _run_with_trust(1.0)
    x_closed, w_closed = _run_with_trust(0.05)
    assert abs(x_open) > abs(x_closed)
    assert abs(x_closed) < 0.25 * abs(x_open)
    assert w_open.peer_recency[0][0][7][1] == 250
    assert w_closed.peer_recency[0][0][7][1] == 250
