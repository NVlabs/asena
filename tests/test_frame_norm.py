"""SLAM map-frame normalization: arise_slam's init is bistable —
z-down (canonical) or z-up. The bridge detects the landed orientation from
early scan medians and applies the pi-about-x involution so the WIRE is
always z-down. These tests pin the math the world's orientation hangs on.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from asena.nav.slam_frame import flu_pose, flu_pts

_SRC = Path("backends/g1_real/slam/frame_norm.py")


@pytest.fixture(scope="module")
def fn():
    spec = importlib.util.spec_from_file_location("frame_norm", _SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["frame_norm"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_decides_zdown_on_positive_floor(fn):
    f = fn.FrameNorm()
    note = None
    for _ in range(fn.DECIDE_SAMPLES):
        note = f.feed(0.52)
    assert f.flip is False
    assert "z-down" in note


def test_decides_zup_on_negative_floor(fn):
    f = fn.FrameNorm()
    note = None
    for _ in range(fn.DECIDE_SAMPLES):
        note = f.feed(-0.49)
    assert f.flip is True
    assert "z-UP" in note


def test_ambiguous_defaults_canonical_loudly(fn):
    f = fn.FrameNorm()
    note = None
    for _ in range(fn.DECIDE_SAMPLES):
        note = f.feed(0.05)
    assert f.flip is False
    assert "AMBIGUOUS" in note


def test_undecided_until_enough_samples(fn):
    f = fn.FrameNorm()
    for _ in range(fn.DECIDE_SAMPLES - 1):
        assert f.feed(0.5) is None
        assert f.flip is None


def test_flip_is_involution(fn):
    pts = np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, -4.0]], np.float32)
    np.testing.assert_array_equal(fn.flip_pts(fn.flip_pts(pts)), pts)
    q = [0.1, 0.2, 0.3, 0.9]
    qq = fn.flip_quat_xyzw(fn.flip_quat_xyzw(q))
    # involution up to quaternion sign (q and -q are the same rotation)
    assert qq == pytest.approx(q) or qq == pytest.approx([-v for v in q])


def test_zup_init_normalizes_to_true_flu_pose(fn):
    """END-TO-END identity: a z-up map frame IS the FLU frame, so a robot at
    (x, y) with yaw theta there must come out of normalize -> flu_pose as
    exactly (x, y, theta). This is the property the whole fix exists for."""
    theta = 0.7
    pos_zup = [1.5, -2.0, 0.1]
    q_zup = [0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)]
    pos_wire = [pos_zup[0], -pos_zup[1], -pos_zup[2]]
    q_wire = fn.flip_quat_xyzw(q_zup)
    x, y, z, yaw = flu_pose(pos_wire, q_wire)
    assert (x, y, z) == pytest.approx(tuple(pos_zup))
    assert yaw == pytest.approx(theta)


def test_zup_points_normalize_to_identity_through_flu(fn):
    """flip then FLU-convert composes to identity: z-up points pass through
    unchanged, which is what 'z-up is already FLU' means geometrically."""
    pts = np.array([[2.0, 1.0, -0.5], [0.0, -3.0, 1.8]], np.float32)
    np.testing.assert_allclose(flu_pts(fn.flip_pts(pts)), pts, atol=1e-6)
