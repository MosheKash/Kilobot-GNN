"""The phase-186 gate fixes: a real reject, an agreement check trust cannot widen,
no gate values on the wire, and the talk gate's own memory."""

import types

import torch

import actor_io
import belief
import checkpoint
import kilobot_gnn as kg
import observation
from config import Config


def _cloud(sd=0.03):
    g = torch.Generator().manual_seed(0)
    p = torch.zeros(1, 256, 3)
    p[..., :2] = torch.randn(1, 256, 2, generator=g) * sd
    return p, g


def test_low_trust_never_accepts_a_claim_full_trust_rejects():
    for off in (0.12, 0.2, 0.3):
        for trust in (1.0, 0.5, 0.25, 0.05, 0.0):
            p, g = _cloud()
            out = belief.peer_ring_fuse(p, torch.tensor([[0.2 + off, 0.0]]), torch.tensor([0.99]),
                                        torch.tensor([0.2]), torch.tensor([True]), g, peer_trust=torch.tensor([trust]))
            assert torch.equal(out, p), (off, trust)


def _pending(trust, once=-1):
    p, g = _cloud()
    ev = torch.zeros(1, kg.MESSAGE_SIZE + 2)
    ev[0, 0], ev[0, 2] = 0.24, 0.95
    ev[0, kg.MESSAGE_SIZE] = 1.0 / (1.0 + 0.2 * belief.ARENA_HALF)
    ev[0, kg.MESSAGE_SIZE + 1] = 7.0
    f = torch.zeros(1, dtype=torch.bool)
    w = types.SimpleNamespace(belief={0: {0: p[0].clone()}}, step_count={0: 250})
    w._pending_peer_fuse = {"ev": ev, "use": ~f, "is_lm": f, "is_ceil": f, "msg": ev[:, :kg.MESSAGE_SIZE],
                            "strength": ev[:, kg.MESSAGE_SIZE], "rec_on": True}
    cfg = Config(recv_gate=True, peer_recency_gate=True, peer_once_ticks=once)
    observation.apply_pending_peer_fuse(w, torch.tensor([0]), torch.tensor([0]), torch.tensor([trust]), cfg, g)
    return p[0], w


def test_rejected_claim_leaves_cloud_and_listen_once_untouched():
    p, w = _pending(0.49)
    assert torch.equal(w.belief[0][0], p)
    assert not getattr(w, "_peer_once", {}) and not getattr(w, "peer_recency", {})
    assert w._gate_stats["claims"] == 1 and w._gate_stats["claims_rejected"] == 1


def test_accepted_claim_is_fused_exactly_as_ungated():
    p, w = _pending(0.5)
    _, g = _cloud()
    ref = belief.peer_ring_fuse(p[None], torch.tensor([[0.24, 0.0]]), torch.tensor([0.95]),
                                belief._range_from_strength(torch.tensor([1.0 / (1.0 + 0.2 * belief.ARENA_HALF)])),
                                torch.tensor([True]), g)
    assert torch.equal(w.belief[0][0], ref[0]) and not torch.equal(ref[0], p)
    assert (0, 0, 7) in w._peer_once and w.peer_recency[0][0][7][1] == 250
    assert w._gate_stats["claims_rejected"] == 0


def test_talk_memory_timeline_and_reset_key():
    cfg = Config(talk_recency_gate=True)
    w = types.SimpleNamespace(step_count={0: 100})
    a, l = torch.tensor([0]), torch.tensor([3])
    read = lambda: observation.talk_recency_read(w, a, l, cfg, "cpu")[0].tolist()
    assert read() == [0.0, 1.0]
    w.talk_recency = {0: {3: 100}}
    w.step_count[0] = 350
    assert read() == [1.0, 0.25]


def test_gate_memory_reaches_head_msg_only():
    torch.manual_seed(0)
    kw = dict(use_arrived_head=True, use_turn_anchor=True, use_state_head=True, use_wall_head=True, use_oracle_head=True,
              oracle_form="renewal", fix_path_proprio=True, peak_obs_proprio=True, peak_servo=True, msg_head_prop_input=True)
    base = kg.SplitObservationActor(**kw)
    act = kg.SplitObservationActor(**kw, peer_recency_gate=True, talk_recency_gate=True)
    assert act.head_msg.in_features == base.head_msg.in_features + 6
    assert checkpoint.architecture_meta(act)["talk_recency_gate"] is True
    act.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith("head_msg.")}, strict=False)
    prop = torch.randn(4, kg.SPLIT_ODOM_SIZE + 2 + kg.FIX_PATH_SIZE + kg.PEAK_OBS_SIZE)
    tc, h = torch.randn(4, kg.SPLIT_TC_SIZE), torch.zeros(4, base.gru.hidden_size)
    m0, h0 = kg.split_forward_batch(base, tc, prop, h)
    m1, h1 = kg.split_forward_batch(act, tc, torch.cat([prop, torch.rand(4, 6)], 1), h)
    m2, h2 = kg.split_forward_batch(act, tc, torch.cat([prop, torch.rand(4, 6)], 1), h)
    M = kg.MESSAGE_SIZE
    assert torch.equal(h0, h1) and torch.equal(h1, h2)
    assert torch.equal(m0[:, M:], m1[:, M:]) and torch.equal(m1[:, M:], m2[:, M:])
    assert not torch.allclose(m1[:, :M], m2[:, :M])


def test_launch_and_reset_wiring():
    import os
    d = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(d, "launch.py")).read()
    assert "KILOBOT_RECV_GATE_HARD" in src and "KILOBOT_TALK_RECENCY_GATE" in src
    assert '"talk_recency"' in open(os.path.join(d, "trainer.py")).read()
