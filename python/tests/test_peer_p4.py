"""The default-off peer_safety variants bias_floor and ci (belief.peer_ring_fuse)."""
import types

import torch

import belief


def _cloud(n, k, center, sd, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = torch.zeros(n, k, 3)
    p[:, :, 0] = center[0] + sd * torch.randn(n, k, generator=g)
    p[:, :, 1] = center[1] + sd * torch.randn(n, k, generator=g)
    return p


def _fuse(p, safety, ring_r, conf=0.95, seed=1):
    n = p.shape[0]
    peer = torch.tensor([[0.0, 0.0]]).expand(n, 2).clone()
    return belief.peer_ring_fuse(p, peer, torch.full((n,), conf), torch.full((n,), ring_r), torch.ones(n, dtype=torch.bool),
                                 torch.Generator().manual_seed(seed), safety=safety)


def _cfg(mode, **kw):
    return types.SimpleNamespace(peer_safety=mode, **kw)


def test_off_is_none():
    assert belief.peer_safety_args(_cfg("off")) is None


def test_args_accept_new_modes():
    a = belief.peer_safety_args(_cfg("bias_floor", peer_safety_bias_floor_u=4.5))
    assert a["mode"] == "bias_floor" and abs(a["bias_floor"] - 0.045) < 1e-9
    assert belief.peer_safety_args(_cfg("ci"))["mode"] == "ci"


def test_bias_floor_pulls_less():
    # a confident cloud 0.02 (2u) outside a ring of radius 0.30: the plain rule pulls it hard onto the ring;
    # the floored ring (sigma ~ sqrt(0.042^2 + 0.045^2)) pulls it less
    p = _cloud(64, 400, (0.32, 0.0), 0.01)
    plain = _fuse(p, None, 0.30)
    floor = _fuse(p, belief.peer_safety_args(_cfg("bias_floor", peer_safety_bias_floor_u=4.5)), 0.30)
    m0 = p[:, :, 0].mean()
    assert (m0 - floor[:, :, 0].mean()) < (m0 - plain[:, :, 0].mean())
    assert (m0 - floor[:, :, 0].mean()) > 0


def test_ci_skips_confident_cloud():
    # cloud sd 0.01 << ring sigma (~0.042): CI's omega* = 1 -> no fusion, the cloud is returned unchanged
    p = _cloud(16, 300, (0.31, 0.0), 0.01)
    out = _fuse(p, belief.peer_safety_args(_cfg("ci")), 0.30)
    assert torch.equal(out, p)


def test_ci_fuses_spread_cloud_conservatively():
    # cloud sd 0.15 >> ring sigma: CI fuses (spread shrinks along the ring normal) but less than the plain rule
    p = _cloud(32, 2000, (0.30, 0.0), 0.15, seed=3)
    plain = _fuse(p, None, 0.30)
    ci = _fuse(p, belief.peer_safety_args(_cfg("ci")), 0.30)
    r = lambda q: torch.sqrt(q[:, :, 0] ** 2 + q[:, :, 1] ** 2)
    sd0, sdp, sdc = r(p).std(dim=1).mean(), r(plain).std(dim=1).mean(), r(ci).std(dim=1).mean()
    assert sdc < sd0          # it does fuse
    assert sdc > sdp          # and is more conservative than the phase-176 rule


def test_config_and_launch_wired():
    import config
    c = config.Config()
    assert c.peer_safety == "off" and c.peer_safety_bias_floor_u == 4.5
    src = open(launch_path()).read()
    assert "KILOBOT_PEER_SAFETY_BIAS_FLOOR_U" in src


def launch_path():
    import os
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "launch.py")
