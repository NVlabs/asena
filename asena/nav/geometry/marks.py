# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The egocentric screen transform: a RAW-frame offset in the robot's own frame.

Pure — no PIL, no robot. The deck minimap draws its overlay with it.
"""

from __future__ import annotations

import math


def body_frame(dx: float, dy: float, yaw: float) -> tuple[float, float]:
    """RAW-frame offset -> (forward, right) in the robot's own frame.

    RAW is FLU with y negated (``asena.nav.slam_frame.raw_xy``), so +RAW y is
    the world's RIGHT and the robot's right is its heading rotated +90 deg:
    (-sin, +cos). Dotting against (sin, -cos) — the negative — mirrors the
    whole view left-to-right.

    A sign error here hides easily. With one, a RASTER built in grid space and
    an OVERLAY built with this transform disagree by a mirror — one draws on
    the correct side, the other on the wrong one — and a hand check with a
    probe point straight AHEAD still passes, because that point sits on the
    mirror axis, where a flip changes nothing. Check with a point to one side.
    """
    c, s_ = math.cos(yaw), math.sin(yaw)
    return (dx * c + dy * s_, -dx * s_ + dy * c)
