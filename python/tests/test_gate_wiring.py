"""Unit tests for phase-185 RL talk/listen gate wiring and default-off sweep switches."""

import os
import types

import torch

import belief
import observation
import trainer as trainer_mod
from config import Config
from observation import bias_kf_features, bias_kf_has_update


def test_defaults_and_launch_env_wired():
    cfg = Config()
    assert cfg.beacon_require_bias_kf is False
    assert cfg.peer_listen_uncalibrated_only is False
    assert cfg.peer_listen_min_fix_path_u == 0.0
    launch_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "launch.py")
    src = open(launch_path).read()
    for name in (
        "KILOBOT_BEACON_REQUIRE_BIAS_KF",
        "KILOBOT_PEER_LISTEN_UNCALIBRATED_ONLY",
        "KILOBOT_PEER_LISTEN_MIN_FIX_PATH_U",
    ):
        assert name in src


def _ring_fused_mean(gate):
    g = torch.Generator().manual_seed(0)
    p = torch.zeros(1, 256, 3)
    p[0, :, 0] = torch.randn(256, generator=g) * 0.05
    p[0, :, 1] = torch.randn(256, generator=g) * 0.05
    peer = torch.tensor([[0.8, 0.0]])
    conf = torch.tensor([0.99])
    d_meas = torch.tensor([0.78])
    use = torch.ones(1, dtype=torch.bool)
    trust = None if gate is None else torch.tensor([gate])
    out = belief.peer_ring_fuse(p.clone(), peer, conf, d_meas, use, g, peer_trust=trust)
    return float(out[0, :, 0].mean())


def test_peer_ring_fuse_peer_trust_semantics():
    assert abs(_ring_fused_mean(1.0) - _ring_fused_mean(None)) < 1e-6
    drag_1 = abs(_ring_fused_mean(1.0))
    drag_half = abs(_ring_fused_mean(0.5))
    drag_low = abs(_ring_fused_mean(0.05))
    assert drag_1 > drag_half >= drag_low
    assert drag_low < 0.25 * drag_1


def test_bias_kf_helpers():
    w = types.SimpleNamespace(
        bias_kf={0: {1: [0.001, 1e-6, 12.0]}},
        bias_kf_updates={0: {1: 2}},
    )
    assert bias_kf_has_update(w, 0, 1) is True
    assert bias_kf_has_update(w, 0, 2) is False
    assert bias_kf_features(w, 0, 1) == (0.001, 1e-6, 12.0, 2, True)
    assert bias_kf_features(w, 0, 2) == (0.0, 0.0, 0.0, 0, False)


def test_reset_arena_clears_peer_once_peer_hold_and_bias_kf_updates():
    class DummyTrainer:
        def __init__(self):
            self.cfg = types.SimpleNamespace()
            self.encoder = lambda img: torch.zeros(1)
            self.image_pool = [torch.zeros(1, 1, 1)]

        def _pick_image(self):
            return 0, torch.zeros(1, 1, 1)

        def _absolute_image_index(self, idx):
            return idx

    t = DummyTrainer()
    w = types.SimpleNamespace(
        z={}, image_id={}, databases={}, hidden={}, last_motor={}, last_dec_step={},
        odometer={}, track_neighbor={}, track_seed={}, belief={},
        bias_kf={0: {1: [1.0, 2.0, 3.0]}, 1: {2: [4.0, 5.0, 6.0]}},
        bias_kf_updates={0: {1: 3}, 1: {2: 5}},
        pending_find_reward={}, step_count={}, ep_reward={},
        _peer_once={(0, 1, 2): 100, (0, 2, 3): 200, (1, 1, 2): 300},
        _peer_hold={(0, 1): torch.ones(4), (1, 1): torch.ones(4)},
        recv_gate={0: {1: 0.4}, 1: {2: 0.9}},
        send_reset=lambda k, idx: None,
        send_image=lambda k, idx: None,
    )
    trainer_mod.Trainer._reset_arena(t, w, 0, send_reset=False)
    assert w.bias_kf[0] == {} and w.bias_kf[1] == {2: [4.0, 5.0, 6.0]}
    assert w.bias_kf_updates[0] == {} and w.bias_kf_updates[1] == {2: 5}
    assert w._peer_once == {(1, 1, 2): 300}
    assert list(w._peer_hold.keys()) == [(1, 1)]
    assert 0 not in w.recv_gate and w.recv_gate[1] == {2: 0.9}


def test_actor_io_beacon_require_bias_kf_and_learned_veto_without_evidence_comms():
    import actor_io
    from kilobot_gnn import MESSAGE_SIZE, MOTOR_SIZE

    def _run(cfg, slot6, has_upd, anchored=True, stopped=False):
        w = types.SimpleNamespace(
            bias_kf_updates={0: {0: 1}} if has_upd else {},
            belief_ever_anchored={0: {0: anchored}},
            arrived_switched_off={0: {0: stopped}},
            step_count={0: 100},
        )
        prop = torch.zeros(22)
        prop[8] = 0.25
        prop[9] = -0.35
        prop[12] = 0.92
        prop[13] = 1.0
        row = torch.zeros(MESSAGE_SIZE + MOTOR_SIZE)
        row[3] = 0.4
        row[6] = slot6
        actor_io._write_honest_beacon(row, prop, w, cfg, 0, 0, stopped)
        return row.tolist()

    out_uncal = _run(Config(belief_comms=True, beacon_require_bias_kf=True), slot6=1.0, has_upd=False)
    assert out_uncal[:3] == [0.0, 0.0, 0.0] and abs(out_uncal[3] - 0.4) < 1e-6

    out_cal = _run(Config(belief_comms=True, beacon_require_bias_kf=True), slot6=1.0, has_upd=True)
    assert abs(out_cal[0] - 0.25) < 1e-6 and abs(out_cal[2] - 0.92) < 1e-6

    out_veto = _run(Config(belief_comms=True, learned_veto=True), slot6=-0.2, has_upd=True)
    assert out_veto[:3] == [0.0, 0.0, 0.0] and abs(out_veto[3] - 0.4) < 1e-6

    out_pass = _run(Config(belief_comms=True, learned_veto=True), slot6=0.2, has_upd=True)
    assert abs(out_pass[0] - 0.25) < 1e-6 and abs(out_pass[3] - 0.4) < 1e-6

    out_anch_uncal = _run(
        Config(belief_comms=True, beacon_anchored_min_conf=0.5, beacon_require_bias_kf=True),
        slot6=1.0, has_upd=False, anchored=True,
    )
    assert out_anch_uncal[:3] == [0.0, 0.0, 0.0]
