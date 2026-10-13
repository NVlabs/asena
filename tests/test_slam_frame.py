"""slam_frame — the one FLU<->raw conversion. An involution with
a sign convention six call sites used to hand-roll; one of them shipped a
mirrored-overlay bug, hence tests on the single source of truth."""

from __future__ import annotations

import math

import numpy as np

from capra.nav import slam_frame as sf


def test_points_roundtrip_and_shape():
    raw = np.array([[1.0, 2.0, 3.0, 9.0]], np.float32)   # extra col kept
    flu = sf.flu_pts(raw)
    assert flu.tolist() == [[1.0, -2.0, -3.0, 9.0]]
    assert sf.flu_pts(flu).tolist() == raw.tolist()      # involution


def test_xy_involution():
    assert sf.raw_xy(*sf.flu_xy(1.5, -2.5)) == (1.5, -2.5)


def test_pose_yaw_negates():
    # raw yaw +90 deg about raw z
    q = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    x, y, z, yaw = sf.flu_pose([1.0, 2.0, 0.5], q)
    assert (x, y, z) == (1.0, -2.0, -0.5)
    assert abs(yaw + math.pi / 2) < 1e-9


def test_identity_pose():
    x, y, z, yaw = sf.flu_pose([0, 0, 0], [0, 0, 0, 1])
    assert (x, y, z, yaw) == (0.0, -0.0, -0.0, -0.0)
