"""Lidar->body geometry for the deck viewer's BEV and lidar calibration.

These are the sign conventions that fail SILENTLY on hardware: a flipped axis
still produces a plausible-looking overlay, and a level-before-extrinsic order
still produces a flat-looking floor at short range. Both cost a robot session to
notice and neither is visible in a screenshot, so they get pinned here.

The end-to-end case is the one that matters: angles measured by
`sensor_tests/test_lidar_extrinsic.py` must be typeable straight into the
viewer's lidar calibration (/api/lidarcal). Two modules, one convention — if
they ever drift apart the fitted floor stops coming out flat.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from capra.web import g1_real_viewer as V

_REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tle():
    """The extrinsic probe — a robot-side script, not an importable package."""
    path = _REPO / "backends/g1_real/sensor_tests/test_lidar_extrinsic.py"
    spec = importlib.util.spec_from_file_location("tle", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _identity_cal():
    """Every test starts from an identity extrinsic; LIDAR_CAL is module state."""
    saved = dict(V.LIDAR_CAL)
    V.LIDAR_CAL.update(roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0,
                       tx=0.0, ty=0.0, tz=0.0, level=0.0)
    yield
    V.LIDAR_CAL.update(saved)


def test_extrinsic_fit_recovers_a_known_mount(tle):
    h, pitch, roll = 0.95, math.radians(12.0), math.radians(3.0)
    rng = np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, 4000)
    r = rng.uniform(3.0, 12.0, 4000)
    world = np.stack([r * np.cos(th), r * np.sin(th), np.full_like(r, -h)], 1)
    world += rng.normal(0, 0.01, world.shape)
    lidar = world @ tle.rot_xy(roll, pitch)        # world -> lidar frame

    a, b, c, _keep, rms = tle.fit_plane(lidar[lidar[:, 2] < -0.70])
    got_roll, got_pitch = tle.tilt_from_plane(a, b)
    assert math.degrees(got_roll) == pytest.approx(3.0, abs=0.2)
    assert math.degrees(got_pitch) == pytest.approx(12.0, abs=0.2)
    assert abs(c) / math.hypot(a, b, 1.0) == pytest.approx(h, abs=0.01)
    assert rms < 0.02


def test_fitted_angles_level_the_cloud_in_the_viewer(tle):
    """The handoff: numbers off the probe, typed into the panel, must flatten it.

    This is the check that keeps `sensor_tests/test_lidar_extrinsic.py` and
    `g1_real_viewer._cal_rotation` on one convention.
    """
    h, pitch, roll = 0.95, math.radians(12.0), math.radians(3.0)
    rng = np.random.default_rng(1)
    th = rng.uniform(0, 2 * np.pi, 3000)
    r = rng.uniform(3.0, 12.0, 3000)
    world = np.stack([r * np.cos(th), r * np.sin(th), np.full_like(r, -h)], 1)
    lidar = world @ tle.rot_xy(roll, pitch)

    a, b, _c, _keep, _rms = tle.fit_plane(lidar[lidar[:, 2] < -0.70])
    got_roll, got_pitch = tle.tilt_from_plane(a, b)
    V.LIDAR_CAL.update(roll_deg=math.degrees(got_roll),
                       pitch_deg=math.degrees(got_pitch))
    body = V._lidar_to_body(lidar, None)
    assert body[:, 2].std() < 0.01
    assert body[:, 2].mean() == pytest.approx(-h, abs=0.01)


def test_body_lean_is_removed_only_when_levelling_is_on():
    """A pitched-forward stance must not be baked into the obstacle band."""
    pts = np.array([[3.0, 0.0, 0.0]])
    rpy = [0.0, math.radians(10.0), 0.0]        # nose-down body pitch

    V.LIDAR_CAL["level"] = 0.0
    assert V._lidar_to_body(pts, rpy)[0, 2] == pytest.approx(0.0, abs=1e-9)

    V.LIDAR_CAL["level"] = 1.0
    z = V._lidar_to_body(pts, rpy)[0, 2]
    # Levelling a nose-down stance lifts a forward point back toward horizontal.
    assert z == pytest.approx(3.0 * math.sin(math.radians(10.0)), abs=1e-6)


def test_levelling_happens_about_the_sensor_not_the_floor():
    """Order: rotate about the sensor, THEN lift to the floor.

    Translating first rotates the height offset itself, dragging the whole scene
    sideways by tz*sin(lean) — 0.16 m at the 7.4 deg body pitch measured on this
    robot, ~0.32 m at 15 deg, which is agent_radius-sized and would change which
    segment reads blocked.
    """
    V.LIDAR_CAL.update(tz=1.24, level=1.0)
    lean = math.radians(15.0)
    # A point straight ahead at the sensor's own height, with the body pitched.
    pts = np.array([[3.0, 0.0, 0.0]])
    body = V._lidar_to_body(pts, [0.0, lean, 0.0])
    # Levelling about the sensor lifts it by 3*sin(15); the floor offset is then
    # added straight up, so x is untouched by tz.
    assert body[0, 0] == pytest.approx(3.0 * math.cos(lean), abs=1e-6)
    assert body[0, 2] == pytest.approx(3.0 * math.sin(lean) + 1.24, abs=1e-6)
    # The bug: tz rotated with the cloud would shift x by tz*sin(lean) = 0.32 m.
    assert abs(body[0, 0] - (3.0 * math.cos(lean) - 1.24 * math.sin(lean))) > 0.3


def test_bev_counts_only_in_band_points_within_range():
    V.LIDAR_CAL.update(band_lo=-0.3, band_hi=1.3, agent_radius=0.35, max_range=3.5)
    pts = np.array([
        [2.0, 0.0, 0.5],     # in band, in range          -> counted
        [2.0, 0.0, 2.5],     # ceiling, above band        -> not
        [2.0, 0.0, -1.0],    # below band (floor)         -> not
        [6.0, 0.0, 0.5],     # in band but beyond range   -> not
    ])
    _uri, n_band = V._render_bev(pts)
    assert n_band == 1


def _cone_only_cloud(n=40000, seed=5):
    """A cloud whose lowest return at every range is the -7 deg FOV edge.

    This is what the real robot produces: no floor anywhere inside 10 m, so the
    bottom of the beam is the bottom of the data. Three separate height
    estimators each returned a confident, different, wrong h on exactly this.
    """
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.5, 10.0, n)
    elev = np.radians(rng.uniform(-7.0, 50.0, n))
    az = rng.uniform(-np.pi, np.pi, n)
    return np.stack([rho * np.cos(az), rho * np.sin(az), rho * np.tan(elev)], 1)


def _floor_cloud(h=0.5, n=40000, seed=6):
    """Same cone, but with a real floor at -h clipping everything below it."""
    pts = _cone_only_cloud(n, seed)
    return pts[pts[:, 2] >= -h]


def _min_elev_by_band(pts):
    rho = np.hypot(pts[:, 0], pts[:, 1])
    out = []
    for lo, hi in ((1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0), (6.0, 10.0)):
        m = (rho >= lo) & (rho < hi)
        if m.sum() >= 50:
            out.append(float(np.degrees(
                np.arctan2(pts[m][:, 2], np.maximum(rho[m], 1e-6))).min()))
    return out


def _flat(elevs):
    """The probe's floor-reality rule, kept in one place so the test pins it."""
    return len(elevs) >= 3 and elevs[-1] < -6.0 and elevs[-1] <= min(elevs) + 0.7


def test_cone_only_cloud_is_reported_as_no_floor():
    assert _flat(_min_elev_by_band(_cone_only_cloud())) is True


def test_visible_floor_is_not_mistaken_for_the_cone():
    """With a floor at 0.5 m the horizon is ~4.1 m, so the far band must rise
    off the FOV edge — that rise is the whole discriminator."""
    elevs = _min_elev_by_band(_floor_cloud(h=0.5))
    assert _flat(elevs) is False
    assert elevs[-1] > -6.0


def test_spread_rule_would_have_missed_it():
    """Why the rule tests the farthest band and not the spread.

    On the real robot the 1-2 m band read -4.1 deg (nothing close enough to
    reach the bottom of the beam), which inflates the spread past any sane
    threshold while every band beyond 2 m sits on the edge.
    """
    elevs = [-4.1, -6.8, -7.0, -6.8, -7.0]
    assert max(elevs) - min(elevs) > 2.5      # a spread rule would pass it
    assert _flat(elevs) is True               # the far-band rule catches it
