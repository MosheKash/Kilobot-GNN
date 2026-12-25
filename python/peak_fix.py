"""The wall-seed peak heading fix (phase 176; owner-approved 2026-10-22 as an
exception to the oracle-private rule: its inputs are non-privileged, and the
renewal oracle's private copy of it was the whole of its estimator's edge).

A robot travelling roughly parallel to a wall hears that side's distance to
the nearest seed dip to a minimum at every seed it passes. The minimum is its
perpendicular offset from the seed line; seeds are PEAK_WINDOW apart along
the wall, so two consecutive minima give the segment's angle to the wall from
geometry, and since every wall's direction is known, an absolute heading.

The geometry helpers (peak_step, segment_angle, in_wall_gap,
consistent_correction) are the renewal oracle's own, moved here so both use
one rule. The shared tracker differs from the oracle's controller-bound one
only where it must to run under any driver:
- one detector per wall side, fed by that side's receptions (no followed-
  wall state machine);
- the travel direction along the wall is whichever tangent the filter's own
  heading is nearer (no corner-confirmed wall side);
- a segment with too much turning in it is discarded (no pivot bookkeeping).
It corrects the filter's particle heading. Two optional actor inputs read its
bookkeeping without changing any fix: fix_path_proprio (path since the last
correction) and peak_obs_proprio (the latest seed peak's offset and the path
angle off the wall; see PeakHeadingTracker.peak_readout).
"""

import math


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# Physical wall-seed geometry (SwarmManager.cs WALL_SPACING): one seed per
# this many units along every wall, so a window of exactly this much path
# parallel to a wall contains exactly one seed passage.
PEAK_WINDOW = 8.0


def peak_step(det, path, d, heading, margin, min_gap, extra = None):
    """Online seed-pass detector over the followed side's distance samples.

    det: {"min": (path, d, heading) or None, "last_peak_path": float or None},
    mutated in place. The running minimum becomes a peak once d has climbed
    `margin` above it (the robot has just passed a seed) and it lies at
    least `min_gap` of path past the previous peak (one peak per seed).
    Returns the peak (path, offset, heading, extra) or None. offset is the
    closest approach to that seed, i.e. the perpendicular offset from the
    seed line; extra is whatever the caller attached to that sample (the
    oracle attaches its cloud's along-wall mean, so seed counting measures
    between closest approaches, not between detections -- detection lags the
    minimum by a variable amount of path).
    """
    m = det["min"]
    if m is None or d < m[1]:
        det["min"] = (path, d, heading, extra)
        return None
    if d - m[1] >= margin:
        det["min"] = (path, d, heading, extra)
        lp = det["last_peak_path"]
        if lp is None or m[0] - lp >= min_gap:
            det["last_peak_path"] = m[0]
            return m
    return None


def segment_angle(prev_peak, peak):
    """The straight segment's angle off the wall tangent between two
    consecutive peaks, from GEOMETRY: seeds are PEAK_WINDOW apart along the
    wall, so the along-wall advance is PEAK_WINDOW * dk, dk = seeds passed
    (odometric path / PEAK_WINDOW, rounded, >= 1 -- covers missed peaks;
    odometry only has to be right to the nearest seed, so slip and
    wall-pushing cannot corrupt the angle). alpha > 0: drifting away from
    the wall. Returns (alpha, dk)."""
    dpath = peak[0] - prev_peak[0]
    dk = max(1, int(round(dpath / PEAK_WINDOW)))
    return math.atan2(peak[1] - prev_peak[1], PEAK_WINDOW * dk), dk


def in_wall_gap(offset, gap_lo, gap_hi):
    """The physical wall is a hard constraint 5u outside the seed line and a
    robot's centre stops ~2.1u short of it, so a robot pushed against it
    reads a peak offset in a narrow window around ~2.9u (measured
    2.75-2.95 in phase 175's traces)."""
    return gap_lo <= offset <= gap_hi


def consistent_correction(corrs, spread_max):
    """The mean of the per-segment heading corrections if they agree within
    spread_max (rad), else None. Each segment's correction is the offset
    between the dead-reckoned frame and the geometric one, so on a clean
    wall pass they are all the same number up to measurement noise; a
    disagreement means a contaminated segment (a peer blocking receptions,
    a pivot inside the segment, the outer side of the seed line)."""
    if not corrs:
        return None
    c0 = corrs[0]
    rel = [_wrap(c - c0) for c in corrs]
    if max(rel) - min(rel) > spread_max:
        return None
    return _wrap(c0 + sum(rel) / len(rel))


# World heading of clockwise travel along each wall (simple_oracle.WALL_TANGENT,
# the renewal oracle's sigma = left); counter-clockwise is the reverse.
WALL_CW_HEADING = [0.0, -math.pi / 2.0, math.pi, math.pi / 2.0]   # north, east, south, west


def _fresh_side():
    return {"det": {"min": None, "last_peak_path": None}, "prev_peak": None, "corrs": [],
            "last_tick": None, "seg_c": 0.0, "seg_s": 0.0, "seg_len": 0.0, "seg_turn": 0.0}


class PeakHeadingTracker:
    """One robot's four side detectors. step() is called once per tick with
    that tick's wall event (distance per side, None when not heard), the
    tick's path and turn, and the filter's heading; it returns the heading
    correction to apply (radians) or None."""

    def __init__(self):
        self.path = 0.0
        # path at the last applied correction; the spawn's known heading counts
        # as one (renewal_oracle's path_since_fix starts at 0 the same way).
        # Read by observation's fix_path_proprio column; never changes a fix.
        self.last_fix_path = 0.0
        self.sides = [_fresh_side() for _ in range(4)]
        # Read by observation's peak_obs columns (owner-approved 2026-10-25,
        # AGENT1); never changes a fix. The latest seed peak that had a previous
        # peak on its side: [side, offset, alpha at the peak, sigma, odometric
        # turn since]. None until one exists, and again once a different side
        # is heard more recently or this side goes stale.
        self.peak_obs = None

    def peak_readout(self):
        """(offset, alpha_now) of the latest valid peak, or None. offset is the
        closest approach to that seed (the perpendicular offset from the seed
        line); alpha_now is the path's angle off the wall now, > 0 = away from
        it: the peak's segment angle minus sigma times the turn since."""
        if self.peak_obs is None:
            return None
        _k, offset, alpha, sigma, turn = self.peak_obs
        return offset, alpha - sigma * turn

    def step(self, now, d_sides, move, dtheta, heading, p):
        self.path += move
        out = None
        mc, ms, adt, stale = move * math.cos(heading), move * math.sin(heading), abs(dtheta), p["stale_ticks"]
        if self.peak_obs is not None:
            self.peak_obs[4] += dtheta
        for k, side in enumerate(self.sides):
            if side["last_tick"] is not None and now - side["last_tick"] > stale:
                self.sides[k] = side = _fresh_side()
                if self.peak_obs is not None and self.peak_obs[0] == k:
                    self.peak_obs = None
            side["seg_c"] += mc
            side["seg_s"] += ms
            side["seg_len"] += move
            side["seg_turn"] += adt
            d = d_sides[k]
            if d is None:
                continue
            side["last_tick"] = now
            if self.peak_obs is not None and self.peak_obs[0] != k:
                self.peak_obs = None        # another side is the one heard now (a corner)
            pk = peak_step(side["det"], self.path, d, heading, p["margin"], p["min_gap"])
            if pk is None:
                continue
            seg_mean = math.atan2(side["seg_s"], side["seg_c"]) if side["seg_len"] > 1e-6 else heading
            straight = side["seg_turn"] <= p["turn_max"]
            side["seg_c"] = side["seg_s"] = side["seg_len"] = side["seg_turn"] = 0.0
            prev, side["prev_peak"] = side["prev_peak"], pk
            if prev is not None:
                # renewal_oracle's tangent-mode servo input: every peak with a
                # previous one counts, straight or not, pressed or not -- a
                # pressed robot's offset is exactly what says "steer away".
                sig = 1 if abs(_wrap(heading - WALL_CW_HEADING[k])) <= math.pi / 2.0 else -1
                self.peak_obs = [k, pk[1], segment_angle(prev, pk)[0], sig, 0.0]
            if prev is None or not straight:
                if not straight:
                    side["corrs"] = []
                continue
            alpha, _dk = segment_angle(prev, pk)
            inner = not (in_wall_gap(prev[1], p["gap_lo"], p["gap_hi"])
                         and in_wall_gap(pk[1], p["gap_lo"], p["gap_hi"]))
            # travel direction: the tangent the filter's heading is nearer
            cw = WALL_CW_HEADING[k]
            sigma = 1 if abs(_wrap(seg_mean - cw)) <= math.pi / 2.0 else -1
            tangent = cw if sigma == 1 else _wrap(cw + math.pi)
            if abs(alpha) > p["alpha_max"] or not inner or abs(_wrap(seg_mean - tangent)) > p["align_max"]:
                continue
            c_k = _wrap(tangent - sigma * alpha - seg_mean)
            side["corrs"] = (side["corrs"] + [c_k])[-p["peaks"]:]
            if len(side["corrs"]) >= p["peaks"]:
                corr = consistent_correction(side["corrs"], p["spread_max"])
                if corr is not None and out is None:
                    side["corrs"] = []
                    side["prev_peak"] = (pk[0], pk[1], pk[2] + corr)
                    out = corr
                    self.last_fix_path = self.path
                    # every other side's pending corrections were measured in
                    # the frame this one just rotated
                    for j, other in enumerate(self.sides):
                        if j != k:
                            other["corrs"] = [_wrap(c - corr) for c in other["corrs"]]
        return out


def params_from_cfg(cfg):
    """The tracker's thresholds; defaults are the renewal oracle's."""
    g = lambda k, v: float(getattr(cfg, k, v))
    return {"margin": g("renewal_peak_margin", 0.5), "min_gap": g("renewal_peak_min_gap", 4.0),
            "gap_lo": g("renewal_gap_lo", 2.7), "gap_hi": g("renewal_gap_hi", 3.05),
            "alpha_max": g("renewal_fix_alpha_max", 0.35), "spread_max": g("renewal_fix_spread_max", 0.17),
            "peaks": int(getattr(cfg, "renewal_fix_peaks", 3)), "stale_ticks": int(getattr(cfg, "renewal_stale_ticks", 60)),
            "turn_max": g("peak_fix_turn_max", 0.5), "align_max": g("peak_fix_align_max", 0.6)}
