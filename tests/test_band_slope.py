"""The band floor rises with range, because the error it defends against does.

A levelling error of theta lifts floor returns by r*tan(theta) — proportional
to RANGE, in ONE direction. A flat 0.30 m floor tolerates 5.7 deg at 3 m and
pays the price at every range; the moment the residual tilt (after the deck's
pitch calibration) exceeds what it bought, the far floor walls off on
whichever side the residual points — "sometimes the front, sometimes the
back", as reported. A sloped floor has the error's own shape.
"""
from __future__ import annotations

import math

import numpy as np

from capra.nav.map.lidar_obstacles import ObstacleParams, band_mask


def _pts(rows):
    return np.asarray(rows, dtype=np.float64)


def test_a_2_deg_residual_tilt_is_floor_everywhere() -> None:
    """The design point: ~2.3 deg of tilt tolerated at ANY range, on top of
    whatever the calibration already removed."""
    p = ObstacleParams()
    rs = np.linspace(0.6, 3.4, 12)
    tilt = _pts([[r, 0.0, r * math.tan(math.radians(2.0)) + 0.29] for r in rs])
    # 0.29: graze the flat floor's cut, so a flat band would flag the far half
    assert not band_mask(tilt, p).any(), "tilted floor still reads as obstacle"


def test_the_flat_band_would_have_failed_that_same_floor() -> None:
    """The counterfactual, so the test suite records WHY the slope exists."""
    p = ObstacleParams(band_lo_slope=0.0)
    rs = np.linspace(0.6, 3.4, 12)
    tilt = _pts([[r, 0.0, r * math.tan(math.radians(2.0)) + 0.29] for r in rs])
    assert band_mask(tilt, p).any(), (
        "if the flat band passes this too, the slope is defending nothing")


def test_a_wall_is_an_obstacle_at_every_range() -> None:
    p = ObstacleParams()
    wall = _pts([[r, 0.0, 1.0] for r in (0.6, 1.5, 2.5, 3.4)])
    assert band_mask(wall, p).all()


def test_the_stopping_envelope_still_sees_a_36_cm_object() -> None:
    """The number that makes the trade acceptable: at the guard's stopping
    envelope (~1.5 m at 0.9 m/s with the 0.8 s emergency threshold) the cut is
    band_lo + slope*1.5 = 0.36 m. Anything taller is seen WITH stopping room.
    If someone raises the slope or the walk speed, this is the test that asks
    them to redo that arithmetic."""
    p = ObstacleParams()
    assert p.band_lo + p.band_lo_slope * 1.5 <= 0.36 + 1e-9
    obj = _pts([[1.5, 0.0, 0.365]])
    assert band_mask(obj, p).all()


def test_the_ceiling_stays_flat() -> None:
    """No calibration error puts the CEILING in doubt, and raising it with
    range would only re-admit overhead structure."""
    p = ObstacleParams()
    over = _pts([[r, 0.0, 1.75] for r in (0.6, 2.0, 3.4)])
    assert not band_mask(over, p).any()


def test_the_slope_uses_full_range_not_forward_distance() -> None:
    """The tilt lifts the floor by distance FROM THE SENSOR, whichever way the
    point lies — a lateral floor point at 3 m needs the same allowance as a
    forward one. hypot(x, y), not x."""
    p = ObstacleParams()
    lateral = _pts([[0.0, 3.0, 3.0 * math.tan(math.radians(2.0)) + 0.29]])
    assert not band_mask(lateral, p).any()


def test_an_old_params_dict_without_the_field_means_flat() -> None:
    """LIDAR_CAL round-trips these params through a live-editable dict; an old
    saved dict must degrade to the flat band, not AttributeError."""
    class Old:                    # an ObstacleParams from before the slope
        band_lo, band_hi = 0.30, 1.70
        max_range, self_radius = 3.5, 0.5
        voxel_m, min_pts = 0.05, 2
    pts = _pts([[3.0, 0.0, 0.35]])
    assert band_mask(pts, Old()).all()      # flat band: 0.35 > 0.30 -> obstacle
