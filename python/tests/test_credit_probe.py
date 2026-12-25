"""Phase 178 (EVAL V1-V3): the credit probe recorder (credit_probe.py) and the
receiver-safety variants of the shared fusion rule (belief.peer_ring_fuse)."""

import numpy as np
import torch

import belief as B
import credit_probe
from config import Config
from kilobot_gnn import NODE_FEATURES


class _Worker:
    def __init__(self, true_xy, target_xy, tick = 0):
        self._node = torch.zeros(len(true_xy), NODE_FEATURES)
        self._node[:, 0:2] = torch.tensor(true_xy, dtype = torch.float32) / B.ARENA_HALF
        self.simple_target = {0: {i: list(t) for i, t in enumerate(target_xy)}}
        self.step_count = {0: tick}

    def snapshot(self, k):
        return {"node": self._node}


def _spread_cloud(center_u, sd_u, k = 256, seed = 0):
    g = torch.Generator().manual_seed(seed)
    p = torch.zeros(1, k, 3)
    p[0, :, :2] = (torch.tensor(center_u) + torch.randn(k, 2, generator = g) * sd_u) / B.ARENA_HALF
    return p


def _ring_args(sender_u, d_u, conf = 0.95):
    return (torch.tensor([sender_u], dtype = torch.float32) / B.ARENA_HALF, torch.tensor([conf]),
            torch.tensor([d_u / B.ARENA_HALF]), torch.tensor([True]))


def test_peer_safety_is_off_by_default_and_none_is_the_phase176_rule():
    assert B.peer_safety_args(Config()) is None
    p = _spread_cloud((0.0, 0.0), 8.0)
    xy, c, d, use = _ring_args((5.0, 0.0), 5.0)
    a = B.peer_ring_fuse(p, xy, c, d, use, torch.Generator().manual_seed(1))
    b = B.peer_ring_fuse(p, xy, c, d, use, torch.Generator().manual_seed(1), safety = None)
    assert torch.equal(a, b) and not torch.equal(a, p)


def test_skip_confident_leaves_a_localized_cloud_alone():
    cfg = Config()
    cfg.peer_safety = "skip_confident"
    s = B.peer_safety_args(cfg)
    xy, c, d, use = _ring_args((5.0, 0.0), 5.0)
    tight = _spread_cloud((0.0, 0.0), 1.0)                  # conf ~0.99
    assert float(B.belief_conf(tight)) > cfg.peer_safety_conf_max
    assert torch.equal(B.peer_ring_fuse(tight, xy, c, d, use, None, safety = s), tight)
    wide = _spread_cloud((0.0, 0.0), 12.0)                  # conf ~0.24
    assert float(B.belief_conf(wide)) < cfg.peer_safety_conf_max
    assert not torch.equal(B.peer_ring_fuse(wide, xy, c, d, use, None, safety = s), wide)


def test_cap_shift_bounds_the_mean_move_of_one_reception():
    cfg = Config()
    cfg.peer_safety, cfg.peer_safety_shift_max_u = "cap_shift", 1.0
    p = _spread_cloud((0.0, 0.0), 10.0)
    xy, c, d, use = _ring_args((10.0, 0.0), 1.0)            # pulls the cloud toward x ~ 9
    free = B.peer_ring_fuse(p, xy, c, d, use, torch.Generator().manual_seed(2))
    capped = B.peer_ring_fuse(p, xy, c, d, use, torch.Generator().manual_seed(2),
                              safety = B.peer_safety_args(cfg))
    m0 = p[0, :, :2].mean(0) * B.ARENA_HALF
    assert float((free[0, :, :2].mean(0) * B.ARENA_HALF - m0).norm()) > 3.0
    assert float((capped[0, :, :2].mean(0) * B.ARENA_HALF - m0).norm()) <= 1.0 + 1e-3


def test_two_agree_holds_one_claim_and_fuses_only_an_agreeing_second_sender():
    cfg = Config()
    cfg.peer_safety = "two_agree"
    p = _spread_cloud((0.0, 0.0), 8.0)
    hold = torch.zeros(1, B.PEER_HOLD_SIZE)

    def fuse(sender_u, d_u, sid, tick, cloud = p):
        xy, c, d, use = _ring_args(sender_u, d_u)
        s = B.peer_safety_args(cfg, hold, torch.tensor([float(tick)]), torch.tensor([float(sid)]))
        return B.peer_ring_fuse(cloud, xy, c, d, use, torch.Generator().manual_seed(3), safety = s)

    assert torch.equal(fuse((5.0, 0.0), 5.0, 7, 0), p)      # first claim: held, not fused
    assert hold[0, 0] == 1.0 and hold[0, 5] == 7.0
    assert torch.equal(fuse((5.0, 0.0), 5.0, 7, 10), p)     # same sender again: still held
    late = hold.clone()
    late[0, 6] = -1000.0
    hold[:] = late
    assert torch.equal(fuse((0.0, 5.0), 5.0, 9, 10), p)     # stale hold: replaced, not fused
    assert hold[0, 5] == 9.0
    out = fuse((5.0, 0.0), 5.0, 7, 20)                      # 2nd sender, consistent with the origin
    assert not torch.equal(out, p)
    assert hold[0, 0] == 0.0                                # consumed
    assert float((out[0, :, :2].mean(0) * B.ARENA_HALF).norm()) < 3.0


def test_probe_records_without_touching_the_clouds():
    w = _Worker([[0.0, 0.0], [10.0, 0.0]], [[1.0, 0.0], [10.0, 0.0]], tick = 40)
    cfg = Config()
    p0 = torch.cat([_spread_cloud((4.0, 0.0), 6.0), _spread_cloud((10.0, 0.0), 1.0, seed = 1)])
    p1 = p0.clone()
    p1[0, :, :2] = _spread_cloud((0.5, 0.0), 1.0, seed = 2)[0, :, :2]
    keep0, keep1 = p0.clone(), p1.clone()
    heard = torch.tensor([True, False])
    credit_probe.record(w, torch.tensor([0, 0]), torch.tensor([0, 1]), p0, p1, heard,
                        torch.tensor([[10.0, 0.0], [0.0, 0.0]]) / B.ARENA_HALF, torch.tensor([0.95, 0.0]),
                        torch.tensor([10.0, 0.0]) / B.ARENA_HALF, torch.tensor([2.0, 0.0]), cfg)
    assert torch.equal(p0, keep0) and torch.equal(p1, keep1)
    rec = w._credit_probe
    assert len(rec["events"]) == 1 and len(rec["traj"]) == 2
    e = dict(zip(credit_probe.EVENT_FIELDS, rec["events"][0]))
    assert e["recv"] == 0 and e["sender"] == 1 and e["fused"] == 1.0
    assert e["err1"] < e["err0"] and e["p5_1"] > e["p5_0"] and e["ll1"] > e["ll0"]
    assert e["conf1"] > e["conf0"] and abs(e["claim_err"]) < 1e-4
    assert abs(e["tdist"] - 1.0) < 1e-4
    # the slow cadence: nothing new until credit_probe_every ticks have passed
    credit_probe.record_states(w, torch.tensor([0, 0]), torch.tensor([0, 1]), p0, cfg)
    assert len(rec["traj"]) == 2
    w.step_count[0] = 40 + cfg.credit_probe_every
    credit_probe.record_states(w, torch.tensor([0, 0]), torch.tensor([0, 1]), p0, cfg)
    assert len(rec["traj"]) == 4


def test_probe_dump_round_trips(tmp_path):
    w = _Worker([[0.0, 0.0]], [[0.0, 0.0]])
    p = _spread_cloud((1.0, 0.0), 2.0)
    credit_probe.record_states(w, torch.tensor([0]), torch.tensor([0]), p, Config())
    ne, nt = credit_probe.dump([w], str(tmp_path / "x.probe.npz"))
    z = np.load(tmp_path / "x.probe.npz")
    assert (ne, nt) == (0, 1) and z["traj"].shape == (1, len(credit_probe.TRAJ_FIELDS) + 1)
    assert list(z["traj_fields"])[0] == "worker"
