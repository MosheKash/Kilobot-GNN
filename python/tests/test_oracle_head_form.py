"""oracle_head_form: "simple" is the original oracle-form head; "renewal" swaps in
renewal_oracle's seek / wall / navigate closed forms (AGENT1, phase 176+)."""
import torch

from config import Config
from kilobot_gnn import (SplitObservationActor, build_actor, oracle_form_motor, PROP_SIN_H, PROP_COS_H,
                         PROP_SIN_T, PROP_COS_T, PROP_DIST_T, PROP_CONF_POS)


def _motor(form, state, prop):
    a = SplitObservationActor(use_arrived_head = True, use_turn_anchor = True, use_state_head = True,
                              use_wall_head = True, use_oracle_head = True, oracle_residual = 0.0,
                              oracle_form = form)
    with torch.no_grad():
        a.head_state.weight.zero_()
        b = torch.zeros(5)
        b[state] = 20.0
        a.head_state.bias.copy_(b)
        a.head_wall.weight.zero_()
        a.head_wall.bias.copy_(torch.tensor([20.0, 0.0, 0.0, 0.0]))     # north
        pre = oracle_form_motor(a, torch.zeros(1, a.head1.out_features), prop)
    return 0.5 * (torch.tanh(pre[0]) + 1.0)


def _prop(heading_x = True, mx = 0.0, my = 0.0, conf = 0.0, dist = 0.5):
    p = torch.zeros(1, 24)
    p[0, PROP_SIN_H], p[0, PROP_COS_H] = (0.0, 1.0) if heading_x else (1.0, 0.0)
    p[0, 8], p[0, 9] = mx, my
    p[0, PROP_CONF_POS] = conf
    p[0, PROP_SIN_T], p[0, PROP_COS_T], p[0, PROP_DIST_T] = 0.0, 1.0, dist
    return p


def test_default_form_is_simple():
    assert Config().oracle_head_form == "simple"
    cfg = Config()
    cfg.actor_type = "gru_split_observation"
    assert build_actor(cfg).oracle_form == "simple"


def test_seek_steers_to_nearest_wall_only_in_renewal_form():
    p = _prop(heading_x = True, mx = 0.1, my = 0.5)      # facing +x, north wall nearest
    simple, renewal = _motor("simple", 0, p), _motor("renewal", 0, p)
    assert torch.allclose(simple, torch.ones(2), atol = 2e-3)          # go_north: straight
    assert renewal[1] > renewal[0] + 0.3                                  # turns left, toward north


def test_wall_slowdown_only_in_simple_form():
    p = _prop(heading_x = True, conf = 0.9)              # aligned with north's tangent, confident
    assert float(_motor("simple", 2, p).mean()) < 0.2
    assert abs(float(_motor("renewal", 2, p).mean()) - 0.9) < 2e-3


def test_navigate_near_target_slowdown_only_in_renewal_form():
    p = _prop(dist = 0.05)                               # 5u ahead
    assert abs(float(_motor("simple", 3, p).mean()) - 0.9) < 2e-3
    assert abs(float(_motor("renewal", 3, p).mean()) - 0.45) < 2e-3


def test_renewal_form_arrived_slot_keeps_navigating():
    p = _prop(dist = 0.2)
    assert float(_motor("simple", 4, p).abs().max()) < 2e-3
    assert abs(float(_motor("renewal", 4, p).mean()) - 0.9) < 2e-3


def test_closed_form_mean_dist():
    from kilobot_gnn import closed_form_arrived
    p = _prop(dist = 0.03, conf = 0.9)
    p[0, PROP_SIN_T], p[0, PROP_COS_T] = 0.0, 0.3     # bearings spread: the mean vector is short
    assert not bool(closed_form_arrived(p, 0.015)[0])
    assert bool(closed_form_arrived(p, 0.015, mean_dist = True)[0])
    assert Config().closed_form_mean_dist is False


def test_fix_path_proprio_widens_actor_by_one():
    from kilobot_gnn import FIX_PATH_SIZE
    cfg = Config()
    cfg.actor_type = "gru_split_observation"
    base = build_actor(cfg).up1.in_features
    cfg.fix_path_proprio = True
    a = build_actor(cfg)
    assert a.up1.in_features == base + FIX_PATH_SIZE and a.fix_path_proprio
    assert Config().fix_path_proprio is False


def test_peak_tracker_records_last_fix_path():
    import math
    import peak_fix
    tr = peak_fix.PeakHeadingTracker()
    assert tr.last_fix_path == 0.0
    p = {"margin": 0.5, "min_gap": 4.0, "gap_lo": 2.7, "gap_hi": 3.05, "alpha_max": 0.35,
         "spread_max": 0.17, "peaks": 3, "stale_ticks": 60, "turn_max": 0.5, "align_max": 0.6}
    # drive along north (heading +x, its clockwise tangent) at a 4u offset past
    # seeds every 8u, with the filter heading 0.05 rad off: a fix must fire
    fired = None
    for t in range(400):
        x = 0.1 * t
        along = (x + 4.0) % 8.0 - 4.0
        d = math.sqrt(4.0 ** 2 + along ** 2)
        c = tr.step(t, [d, None, None, None], 0.1, 0.0, 0.05, p)
        if c is not None and fired is None:
            fired = tr.path
    assert fired is not None
    assert tr.last_fix_path >= fired > 0.0      # the latest fix's path (later fixes move it on)


_PF = {"margin": 0.5, "min_gap": 4.0, "gap_lo": 2.7, "gap_hi": 3.05, "alpha_max": 0.35,
       "spread_max": 0.17, "peaks": 3, "stale_ticks": 60, "turn_max": 0.5, "align_max": 0.6}


def _drive_north(tr, ticks, offset0, slope, t0 = 0, heading = 0.0):
    """Along the north wall (heading +x = its clockwise tangent, wall on the left)
    past seeds every 8u; the offset from the seed line grows by `slope` per unit."""
    import math
    for t in range(t0, t0 + ticks):
        x = 0.1 * t
        along = (x + 4.0) % 8.0 - 4.0
        off = offset0 + slope * x
        tr.step(t, [math.sqrt(off ** 2 + along ** 2), None, None, None], 0.1, 0.0, heading, _PF)


def test_peak_readout_offset_and_angle():
    import math
    import peak_fix
    tr = peak_fix.PeakHeadingTracker()
    assert tr.peak_readout() is None
    _drive_north(tr, 400, 4.0, 0.0)
    off, alpha = tr.peak_readout()
    assert abs(off - 4.0) < 0.1 and abs(alpha) < 0.01
    # drifting away from the wall: alpha > 0, the segment's angle
    tr = peak_fix.PeakHeadingTracker()
    _drive_north(tr, 400, 3.0, 0.05)
    off, alpha = tr.peak_readout()
    assert alpha > 0.0 and abs(alpha - math.atan(0.05)) < 0.02
    # a counter-clockwise turn with the wall on the left is a turn toward it
    tr.step(400, [None] * 4, 0.0, 0.1, 0.1, _PF)
    assert abs(tr.peak_readout()[1] - (alpha - 0.1)) < 1e-9
    # another side heard now (a corner): no valid peak
    tr.step(401, [None, 5.0, None, None], 0.1, 0.0, 0.1, _PF)
    assert tr.peak_readout() is None


def test_peak_readout_leaves_fixes_unchanged():
    # the bookkeeping only reads the tracker: the same drive with and without
    # reading it yields the same corrections, tick for tick
    import math
    import peak_fix
    outs = []
    for read in (False, True):
        tr, seq = peak_fix.PeakHeadingTracker(), []
        for t in range(600):
            x = 0.1 * t
            along = (x + 4.0) % 8.0 - 4.0
            seq.append(tr.step(t, [math.sqrt(4.0 ** 2 + along ** 2), None, None, None],
                               0.1, 0.002 * math.sin(t / 30.0), 0.05, _PF))
            if read:
                tr.peak_readout()
        outs.append((seq, tr.last_fix_path))
    assert outs[0] == outs[1] and any(c is not None for c in outs[0][0])


def test_peak_obs_proprio_widens_actor_by_two_and_servo_alone_does_not():
    from kilobot_gnn import PEAK_OBS_SIZE
    cfg = Config()
    cfg.actor_type = "gru_split_observation"
    base = build_actor(cfg).up1.in_features
    cfg.peak_servo = True
    assert build_actor(cfg).up1.in_features == base
    cfg.peak_obs_proprio = True
    assert build_actor(cfg).up1.in_features == base + PEAK_OBS_SIZE
    assert Config().peak_obs_proprio is False and Config().peak_servo is False


def test_peak_servo_columns_are_cut_before_the_network():
    from kilobot_gnn import split_forward_batch, SPLIT_TC_SIZE, PEAK_OBS_SIZE
    a = SplitObservationActor(use_state_head = True, use_wall_head = True, use_oracle_head = True,
                              oracle_form = "renewal", peak_servo = True)
    prop_w = a.up1.in_features - SPLIT_TC_SIZE
    tc = torch.zeros(3, SPLIT_TC_SIZE)
    h = torch.zeros(3, a.gru.hidden_size)
    p0 = torch.zeros(3, prop_w + PEAK_OBS_SIZE)
    p1 = p0.clone()
    p1[:, -2:] = torch.tensor([0.29, 0.1])
    with torch.no_grad():
        _m0, h0 = split_forward_batch(a, tc, p0, h)
        _m1, h1 = split_forward_batch(a, tc, p1, h)
    assert torch.equal(h0, h1)          # the network never sees the peak pair


def _servo_motor(off_u, alpha, servo = True):
    import kilobot_gnn as K
    a = SplitObservationActor(use_arrived_head = True, use_turn_anchor = True, use_state_head = True,
                              use_wall_head = True, use_oracle_head = True, oracle_residual = 0.0,
                              oracle_form = "renewal", peak_servo = servo)
    with torch.no_grad():
        a.head_state.weight.zero_()
        a.head_state.bias.copy_(torch.tensor([0.0, 0.0, 20.0, 0.0, 0.0]))     # wall_following
        a.head_wall.weight.zero_()
        a.head_wall.bias.copy_(torch.tensor([20.0, 0.0, 0.0, 0.0]))          # north
        p = torch.zeros(1, 26)
        p[0, PROP_SIN_H], p[0, PROP_COS_H] = 0.0, 1.0                        # along north's tangent
        p[0, -2], p[0, -1] = off_u / K.SERVO_OFFSET_UNIT, alpha
        pre = oracle_form_motor(a, torch.zeros(1, a.head1.out_features), p)
    lr = 0.5 * (torch.tanh(pre[0]) + 1.0)
    return float(lr[0]), float(lr[1])


def test_peak_servo_steers_to_the_setpoint_offset():
    l, r = _servo_motor(5.5, 0.0)
    assert abs(l - r) < 1e-4                    # at the setpoint, parallel: straight on
    l, r = _servo_motor(2.9, 0.0)
    assert l > r + 1e-3                         # pressed (wall on the left): turn right, away
    l, r = _servo_motor(9.0, 0.0)
    assert r > l + 1e-3                         # far out: turn left, back toward the wall
    l, r = _servo_motor(5.5, 0.2)
    assert r > l + 1e-3                         # at the setpoint but heading away: turn back in
    # no valid peak: the oracle's inward-biased tangent, vs the bare tangent without the servo
    l, r = _servo_motor(0.0, 0.0)
    assert r > l + 1e-4
    l, r = _servo_motor(0.0, 0.0, servo = False)
    assert abs(l - r) < 1e-4
