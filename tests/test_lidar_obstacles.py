"""asena.nav.map.lidar_obstacles — the single obstacle definition.

Pins the things that fail silently on hardware: transform ORDER, the self-hit
cylinder (without which the robot's own body vetoes every chunk), and speckle
rejection surviving voxelisation (without which the thin obstacles the threshold
exists for are the ones it cannot see).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from asena.nav.map import lidar_obstacles
from asena.nav.map.lidar_obstacles import (
    LidarExtrinsic,
    ObstacleParams,
    lidar_to_body,
    obstacle_cloud,
    rot_rpy,
)


def _flat(**kw) -> LidarExtrinsic:
    base = {"roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0,
            "tx": 0.0, "ty": 0.0, "tz": 1.24, "flip_y": False}
    base.update(kw)
    return LidarExtrinsic(**base)


def test_defaults_carry_the_measured_mount():
    """Rotation inherited from the G1 URDF; height MEASURED from the floor.

    tz is pinned because it is load-bearing: it sets what the height band means
    and therefore which returns count as obstacles. 1.265 m came from a
    floor-plane fit with a 14 mm residual and agrees to 25 mm with the URDF
    route (0.4602 m above the model root + standing pelvis).
    """
    e = LidarExtrinsic()
    assert e.pitch_deg == pytest.approx(2.30)
    assert e.roll_deg == 0.0 and e.yaw_deg == 0.0
    assert e.tz == pytest.approx(1.265)
    assert e.flip_y is False       # the 180 deg roll is undone at the source


def test_band_ceiling_stays_within_what_the_sensor_can_see():
    """band_hi must not promise headroom the FOV cannot sample.

    The sensor tops out at h + rho*tan(7.2 deg). At the 3.5 m max_range that is
    ~1.71 m, so a ceiling above that would mark a region 'clear' on the strength
    of returns that can never arrive.
    """
    p = ObstacleParams()
    e = LidarExtrinsic()
    reach = e.tz + p.max_range * math.tan(math.radians(7.2))
    assert p.band_hi <= reach + 1e-9


def test_tz_lifts_to_the_floor():
    body = lidar_to_body(np.array([[2.0, 0.0, 0.0]]), _flat(), None, level=False)
    assert body[0] == pytest.approx([2.0, 0.0, 1.24])


def test_flip_y_mirrors_only_y():
    pts = np.array([[1.0, 2.0, 3.0]])
    a = lidar_to_body(pts, _flat(tz=0.0), None, level=False)
    b = lidar_to_body(pts, _flat(tz=0.0, flip_y=True), None, level=False)
    assert a[0] == pytest.approx([1.0, 2.0, 3.0])
    assert b[0] == pytest.approx([1.0, -2.0, 3.0])


def test_levelling_is_about_the_sensor_not_the_floor():
    """Translate-then-level drags the scene sideways by tz*sin(lean)."""
    lean = math.radians(15.0)
    body = lidar_to_body(np.array([[3.0, 0.0, 0.0]]), _flat(), [0.0, lean, 0.0])
    assert body[0, 0] == pytest.approx(3.0 * math.cos(lean))
    assert abs(body[0, 2] - 1.24) == pytest.approx(3.0 * math.sin(lean))
    wrong = 3.0 * math.cos(lean) - 1.24 * math.sin(lean)
    assert abs(body[0, 0] - wrong) > 0.3


def test_levelling_CANCELS_the_lean_rather_than_doubling_it():
    """The sign that was wrong on hardware.

    Take a flat floor, tilt it the way a leaning robot's sensor would see it,
    and hand the same lean in as rpy. Levelling must give the floor back FLAT.
    The negated version added the lean instead: measured at roll +3.38 /
    pitch +5.39 deg, it moved the floor residual by +3.33 / +5.25.
    """
    from asena.nav.map.lidar_obstacles import _IMU_PITCH_SIGN, fit_ground_plane
    lean_r, lean_p = math.radians(4.0), math.radians(-3.0)
    flat = _floor_scene()                       # already-level floor, body frame
    # What the sensor sees when the body leans. _IMU_PITCH_SIGN appears here
    # too because the scene has to be built in the SAME convention the IMU
    # reports; a synthetic test cannot arbitrate a hardware handedness, it can
    # only pin that the code cancels whatever convention it is told.
    seen = flat @ rot_rpy(lean_r, _IMU_PITCH_SIGN * lean_p)
    lev = lidar_to_body(seen, _flat(tz=0.0), [lean_r, lean_p, 0.0], level=True)
    g = fit_ground_plane(lev)
    assert g.ok
    assert abs(g.d_roll_deg) < 0.5 and abs(g.d_pitch_deg) < 0.5, g.to_dict()


def test_body_lean_ignored_when_levelling_is_off():
    body = lidar_to_body(np.array([[3.0, 0.0, 0.0]]), _flat(),
                         [0.0, math.radians(15.0), 0.0], level=False)
    assert body[0] == pytest.approx([3.0, 0.0, 1.24])


def test_self_hits_are_dropped_before_anything_else():
    """The robot's own body sits at ~0.10 m. Unfiltered it vetoes everything."""
    p = ObstacleParams(min_pts=1)
    pts = np.vstack([
        np.tile([0.10, 0.02, -0.30], (200, 1)) + np.random.default_rng(0)
        .normal(0, 0.005, (200, 3)),                      # the robot
        np.tile([2.00, 0.00, -0.20], (200, 1)),           # a real wall patch
    ])
    out = obstacle_cloud(pts, _flat(), p)
    assert out.n_self >= 200
    assert not out.is_empty
    assert np.all(np.hypot(out.xy[:, 0], out.xy[:, 1]) > 1.0)


def test_band_is_measured_above_the_floor():
    p = ObstacleParams(band_lo=0.10, band_hi=2.00, min_pts=1)
    # z is LIDAR-frame; tz=1.24 lifts it. -1.20 -> 0.04 (floor, out);
    # -0.50 -> 0.74 (body height, in); +1.00 -> 2.24 (ceiling, out).
    pts = np.array([[2.0, 0.0, -1.20], [2.0, 0.5, -0.50], [2.0, 1.0, 1.00]])
    out = obstacle_cloud(pts, _flat(), p)
    assert len(out.xy) == 1
    assert out.xy[0] == pytest.approx([2.0, 0.5])


def test_range_cap_applies():
    p = ObstacleParams(max_range=3.5, min_pts=1)
    pts = np.array([[2.0, 0.0, -0.5], [6.0, 0.0, -0.5]])
    out = obstacle_cloud(pts, _flat(), p)
    assert len(out.xy) == 1 and out.xy[0][0] == pytest.approx(2.0)


def test_speckle_is_rejected_but_a_thin_obstacle_survives():
    """The case min_pts exists for, and the one 2D voxelisation would destroy.

    A chair leg is thin in xy but TALL, so 3D voxels at 0.05 m stack several
    samples through the band. Collapsing to 2D first would leave one point per
    leg and min_pts=2 would then delete the very obstacle it protects.
    """
    p = ObstacleParams(voxel_m=0.05, min_pts=2)
    leg = np.array([[2.0, 0.3, z] for z in np.arange(-1.0, -0.2, 0.02)])
    speck = np.array([[1.5, -0.4, -0.5]])          # one lone return
    out = obstacle_cloud(np.vstack([leg, speck]), _flat(), p)
    assert not out.is_empty
    assert np.all(np.abs(out.xy[:, 1] - 0.3) < 0.1), "the leg must survive"
    assert not np.any(out.xy[:, 1] < -0.2), "the single speckle must not"


def test_empty_and_degenerate_inputs_are_safe():
    p = ObstacleParams()
    for arr in (np.empty((0, 3)), np.empty((0, 4))):
        out = obstacle_cloud(arr, _flat(), p)
        assert out.is_empty and out.n_raw == 0
    # everything is self-hit -> empty, but n_self reports why
    out = obstacle_cloud(np.zeros((10, 3)), _flat(), p)
    assert out.is_empty and out.n_self == 10


def test_counts_let_a_caller_fail_closed():
    """A bare empty cloud is ambiguous: dead sensor or genuinely clear lane.

    The counts are what let a caller tell those apart, which matters because the
    checker is fail-open by construction.
    """
    p = ObstacleParams(min_pts=1)
    out = obstacle_cloud(np.array([[2.0, 0.0, -0.5]]), _flat(), p)
    d = out.to_dict()
    assert d["n_raw"] == 1 and d["n_in_band"] == 1 and d["n_obstacles"] == 1
    dead = obstacle_cloud(np.empty((0, 3)), _flat(), p)
    assert dead.to_dict()["n_raw"] == 0      # distinguishable from "clear"


# --- floor alignment ---------------------------------------------------------


def _floor_scene(roll=0.0, pitch=0.0, h_err=0.0, clutter=True, seed=0):
    """Body-frame cloud of a flat floor, optionally mis-levelled, plus clutter.

    Clutter is the point: a lab floor beyond 2 m carries chair feet, cable and
    box corners, and a plain least-squares fit over "everything low" is dragged
    upward by them. The fit has to find the surface UNDER the clutter.
    """
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, 6000)
    r = rng.uniform(1.3, 5.5, 6000)
    pts = np.stack([r * np.cos(th), r * np.sin(th), np.zeros_like(r)], 1)
    pts[:, 2] += rng.normal(0, 0.004, len(pts))          # range noise
    if clutter:
        n = 2500
        th2 = rng.uniform(0, 2 * np.pi, n)
        r2 = rng.uniform(1.3, 5.5, n)
        pts = np.vstack([pts, np.stack(
            [r2 * np.cos(th2), r2 * np.sin(th2), rng.uniform(0.02, 0.22, n)], 1)])
    pts = pts @ lidar_obstacles.rot_rpy(math.radians(roll), math.radians(pitch)).T
    pts[:, 2] += h_err
    return pts


def test_ground_fit_is_zero_when_already_level():
    from asena.nav.map.lidar_obstacles import fit_ground_plane
    g = fit_ground_plane(_floor_scene())
    assert g.ok
    assert abs(g.d_roll_deg) < 0.2 and abs(g.d_pitch_deg) < 0.2
    assert abs(g.d_tz) < 0.01


def test_ground_fit_returns_the_correction_not_the_tilt():
    """Sign convention, pinned because it is the whole usability of the number.

    The scene is built by tilting a flat floor by (+2.0, -1.5) deg and raising
    it 6 cm. What comes back is what you ADD to the extrinsic to undo that —
    the negation — so "aligned" reads as zeros and an operator watches a number
    fall to zero instead of interpreting an absolute.
    """
    from asena.nav.map.lidar_obstacles import fit_ground_plane
    g = fit_ground_plane(_floor_scene(roll=2.0, pitch=-1.5, h_err=0.06))
    assert g.ok
    assert g.d_roll_deg == pytest.approx(-2.0, abs=0.3)
    assert g.d_pitch_deg == pytest.approx(1.5, abs=0.3)
    assert g.d_tz == pytest.approx(-0.06, abs=0.02)


def test_ground_fit_finds_the_surface_under_clutter():
    """Averaging low points instead of taking the lowest biases the plane up."""
    from asena.nav.map.lidar_obstacles import fit_ground_plane
    g = fit_ground_plane(_floor_scene(clutter=True))
    assert g.ok and abs(g.d_tz) < 0.02       # not dragged up by the clutter


def test_ground_fit_refuses_when_there_is_no_floor():
    """A wall-only cloud must report not-ok rather than a confident plane."""
    from asena.nav.map.lidar_obstacles import fit_ground_plane
    rng = np.random.default_rng(3)
    wall = np.stack([np.full(3000, 3.0), rng.uniform(-2, 2, 3000),
                     rng.uniform(-0.2, 0.2, 3000)], 1)
    assert not fit_ground_plane(wall).ok
    assert not fit_ground_plane(np.empty((0, 3))).ok


def test_ground_fit_survives_a_large_tilt():
    """The case the single-pass version got wrong on hardware.

    At 5 deg the floor is 0.44 m off level by 5 m — outside any sane isolation
    band — so a one-pass fit clips one side and returns a wedge (measured:
    58 mm rms, refused). The coarse pass has to find the tilt before the fine
    pass can measure it.
    """
    from asena.nav.map.lidar_obstacles import fit_ground_plane
    g = fit_ground_plane(_floor_scene(roll=5.5, pitch=-2.0, seed=7))
    assert g.ok, f"large tilt not recovered: {g.to_dict()}"
    assert g.d_roll_deg == pytest.approx(-5.5, abs=0.4)
    assert g.d_pitch_deg == pytest.approx(2.0, abs=0.4)
    assert g.rms_mm < 20.0
