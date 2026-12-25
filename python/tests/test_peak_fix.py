"""The shared wall-seed peak heading fix (peak_fix.py, phase 176)."""

import math

import numpy as np

import peak_fix as PF
import renewal_oracle as RO
from config import Config


def _drive(true_heading, heading_err, wall = 0, ticks = 600, speed = 0.2, offset0 = 5.5, turn = 0.0):
    """A robot driving straight along `wall` (0 = north; seeds every 8u on the
    line y = 0, robot inside at y < 0), reporting that side's distance to the
    nearest seed every tick. Returns the corrections the tracker applied
    and the final filter heading error."""
    seeds = np.arange(-200.0, 200.01, PF.PEAK_WINDOW)
    tr = PF.PeakHeadingTracker()
    p = PF.params_from_cfg(Config())
    x, y, th = -100.0, -offset0, true_heading
    err = heading_err
    applied = []
    for t in range(ticks):
        x += speed * math.cos(th)
        y += speed * math.sin(th)
        th += turn
        d = float(np.min(np.hypot(seeds - x, y)))
        sides = [None] * 4
        sides[wall] = d
        c = tr.step(t, sides, speed, turn, th + err, p)
        if c is not None:
            applied.append(c)
            err += c
    return applied, err


def test_a_straight_wall_pass_removes_the_heading_error():
    applied, err = _drive(true_heading = -0.03, heading_err = math.radians(6.0))
    assert applied
    assert abs(err) < math.radians(1.0)


def test_counter_clockwise_travel_is_resolved_from_the_filter_heading():
    applied, err = _drive(true_heading = math.pi + 0.03, heading_err = math.radians(-6.0))
    assert applied
    assert abs(err) < math.radians(1.0)


def test_a_turning_robot_gets_no_fix():
    applied, _err = _drive(true_heading = 0.0, heading_err = math.radians(6.0), turn = 0.01)
    assert not applied


def test_a_robot_crossing_the_wall_band_gets_no_fix():
    applied, _err = _drive(true_heading = -1.2, heading_err = math.radians(6.0), offset0 = 1.0)
    assert not applied


def test_the_oracle_uses_the_shared_geometry():
    assert RO.peak_step is PF.peak_step and RO.segment_angle is PF.segment_angle
    assert RO.consistent_correction is PF.consistent_correction and RO.PEAK_WINDOW == PF.PEAK_WINDOW


def test_cw_headings_match_the_oracle_tangents():
    for k, name in enumerate(RO.WALL_NAMES):
        assert abs(RO._wrap(RO.tangent_heading(name, RO.SIGMA_LEFT) - PF.WALL_CW_HEADING[k])) < 1e-9


def test_the_shared_filter_defaults_are_the_phase176_ones():
    assert Config().peak_fix is True and Config().filter_mcl_rescue is False
