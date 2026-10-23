# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""THE FLU <-> raw-SLAM-frame conversion, written once.

The SLAM map frame is the initial RAW sensor frame of the inverted Mid-360 —
FLU rolled 180 deg about x. Conjugating by F = diag(1, -1, -1):

    position:  (x, y, z)_flu = (x, -y, -z)_raw      (involution: same map back)
    yaw:       yaw_flu = -yaw_raw

Every consumer imports these rather than re-deriving the conversion: a
hand-inlined copy with one sign wrong draws the deck's map overlay mirrored
across y.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["flu_pts", "flu_xy", "raw_xy", "flu_pose", "yaw_from_quat"]


def flu_pts(raw: np.ndarray) -> np.ndarray:
    """(N,3+) raw-frame points -> FLU (y, z negated; extra columns kept)."""
    out = raw.copy()
    out[:, 1] = -out[:, 1]
    out[:, 2] = -out[:, 2]
    return out


def flu_xy(x: float, y: float) -> tuple[float, float]:
    """Raw-frame planar position -> FLU."""
    return float(x), -float(y)


def raw_xy(x: float, y: float) -> tuple[float, float]:
    """FLU planar position -> raw frame (the same involution)."""
    return float(x), -float(y)


def yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    """Yaw of a raw-frame quaternion, in the raw frame."""
    return math.atan2(2.0 * (qw * qz + qx * qy),
                      1.0 - 2.0 * (qy * qy + qz * qz))


def flu_pose(position: list | tuple, quat_xyzw: list | tuple
             ) -> tuple[float, float, float, float]:
    """Raw-frame (position, quaternion) -> FLU (x, y, z, yaw)."""
    x, y = flu_xy(position[0], position[1])
    z = -float(position[2])
    yaw = -yaw_from_quat(*quat_xyzw)
    return x, y, z, yaw
