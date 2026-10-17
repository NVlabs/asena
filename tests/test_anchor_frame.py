"""The cloud must be registered with the WAYPOINTS' frame before it is checked.

The waypoints of a chunk are relative to the pose the camera frame was taken at
(the anchor); the lidar sweep used to check them is taken now. Comparing the two
directly turns any motion during planning into a silent frame error — on a walking G1 comparable in size to
`agent_radius`, i.e. able to pass a chunk that clips and block one that does not.

These pin the transform itself. `test_facade_enforcement.py` covers what reaches
the drive server; this covers the geometry that decides it.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
from nav_facade import NavFacade  # noqa: E402

from asena.nav.geometry import frames  # noqa: E402


def T(xy, anchor, cur):
    """Raw-array shim: the tests read better in plain coordinates, and the
    frame TAGGING is exercised separately below."""
    out = NavFacade._cloud_to_anchor(frames.Framed(np.asarray(xy, float),
                                                   frames.BODY), anchor, cur)
    assert out.frame == frames.ANCHOR
    return out.a


def test_identity_when_the_robot_has_not_moved() -> None:
    """Anchor == current: the cloud is already in the right frame."""
    xy = np.array([[1.0, 0.0], [2.0, -0.5], [0.3, 0.9]])
    out = T(xy, {"x": 4.0, "y": -2.0, "yaw": 1.1}, (4.0, -2.0, 1.1))
    assert np.allclose(out, xy, atol=1e-12)


def test_pure_forward_motion_pushes_obstacles_toward_the_anchor() -> None:
    """Robot advanced 0.5 m along its heading since the frame was taken.

    An obstacle 2 m ahead NOW was 2.5 m ahead when the picture was taken, so in
    the anchor frame it must sit further away — not nearer. Getting this sign
    backwards is the whole bug, and it is not visible in a screenshot.
    """
    xy = np.array([[2.0, 0.0]])
    out = T(xy, {"x": 0.0, "y": 0.0, "yaw": 0.0}, (0.5, 0.0, 0.0))
    assert out[0, 0] == pytest.approx(2.5)
    assert out[0, 1] == pytest.approx(0.0)


def test_pure_lateral_motion() -> None:
    """Moved +0.4 m in world y with zero yaw: obstacles shift +0.4 in anchor y."""
    xy = np.array([[1.0, 0.0]])
    out = T(xy, {"x": 0.0, "y": 0.0, "yaw": 0.0}, (0.0, 0.4, 0.0))
    assert out[0] == pytest.approx([1.0, 0.4])


def test_pure_rotation() -> None:
    """Turned +90 deg since the frame. A point dead ahead NOW was to the RIGHT
    of the anchor heading, i.e. negative y in the anchor frame."""
    xy = np.array([[1.0, 0.0]])
    out = T(xy, {"x": 0.0, "y": 0.0, "yaw": 0.0},
            (0.0, 0.0, math.radians(90.0)))
    assert out[0, 0] == pytest.approx(0.0, abs=1e-9)
    assert out[0, 1] == pytest.approx(1.0)


def test_round_trip_against_an_explicit_world_construction() -> None:
    """Independent derivation: body -> world -> anchor, done the long way."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        xa, ya, yawa = rng.uniform(-3, 3, 3)
        xc, yc, yawc = rng.uniform(-3, 3, 3)
        p = rng.uniform(-4, 4, (7, 2))

        got = T(p, {"x": xa, "y": ya, "yaw": yawa}, (xc, yc, yawc))

        # long way: rotate into world, translate, then into the anchor frame
        cw, sw = math.cos(yawc), math.sin(yawc)
        wx = cw * p[:, 0] - sw * p[:, 1] + xc
        wy = sw * p[:, 0] + cw * p[:, 1] + yc
        ca, sa = math.cos(-yawa), math.sin(-yawa)
        ex = ca * (wx - xa) - sa * (wy - ya)
        ey = sa * (wx - xa) + ca * (wy - ya)
        assert np.allclose(got[:, 0], ex, atol=1e-9)
        assert np.allclose(got[:, 1], ey, atol=1e-9)


def test_empty_cloud_is_passed_through() -> None:
    """A dead sensor must not crash the checker on its way to failing closed."""
    out = T(np.empty((0, 2)), {"x": 1.0, "y": 2.0, "yaw": 0.3}, (0.0, 0.0, 0.0))
    assert out.shape == (0, 2)


def test_yaw_delta_wraps_rather_than_accumulating() -> None:
    """yaw_anchor near +pi and yaw_current near -pi differ by ~0, not ~2pi."""
    a = {"x": 0.0, "y": 0.0, "yaw": math.pi - 0.01}
    out = T(np.array([[1.0, 0.0]]), a, (0.0, 0.0, -math.pi + 0.01))
    # ~0.02 rad apart, so the point barely moves
    assert out[0, 0] == pytest.approx(1.0, abs=1e-3)
    assert abs(out[0, 1]) < 0.05


# --- the tag itself, which is the point of asena.nav.geometry.frames -----------------

def test_transform_REFUSES_a_cloud_that_is_not_body_framed() -> None:
    """The whole reason frames.Framed exists.

    A lidar-frame cloud and a body-frame cloud are both (N,2) float arrays, so
    before the tag existed handing over the wrong one produced a plausible
    picture and a metre-scale error. Now it raises, and the message names both
    frames.
    """
    raw = frames.Framed(np.array([[1.0, 0.0]]), frames.LIDAR)
    with pytest.raises(frames.FrameError) as e:
        NavFacade._cloud_to_anchor(raw, {"x": 0.0, "y": 0.0, "yaw": 0.0},
                                   (0.0, 0.0, 0.0))
    assert "lidar" in str(e.value) and "body" in str(e.value)


def test_require_passes_through_the_matching_frame() -> None:
    a = np.array([[1.0, 2.0]])
    assert frames.Framed(a, frames.ANCHOR).require(frames.ANCHOR) is a


def test_obstacle_cloud_declares_the_frame_it_produces() -> None:
    """lidar_obstacles levels and lifts about the CURRENT pose, so BODY."""
    from asena.nav.map.lidar_obstacles import ObstacleCloud
    c = ObstacleCloud(xy=np.empty((0, 2)))
    assert c.frame == frames.BODY
    assert c.framed().frame == frames.BODY


def test_framed_rejects_a_non_2d_array() -> None:
    with pytest.raises(frames.FrameError):
        frames.Framed(np.array([1.0, 2.0]), frames.BODY)
