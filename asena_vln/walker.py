# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Predicted waypoints -> discrete actions (0.25 m forward, 15-degree turns).

Each segment between consecutive waypoints becomes one action: FORWARD when its forward
motion outweighs its turn (measured in action steps), else a turn to that side. Segments
under 5 cm and 0.05 rad are skipped. At most the first four actions run before the model
is queried again. A predicted stop within those four actions runs them and then STOP.
"""

from __future__ import annotations

import numpy as np

from .tokens import ACT_FORWARD, ACT_LEFT, ACT_RIGHT, ACT_STOP

WALK_FIRST_N = 4
MIN_STEP_M = 0.05
MIN_TURN_RAD = 0.05
FORWARD_STEP_M = 0.25


def waypoints_to_actions(waypoints: np.ndarray, stop: bool, *, walk_first_n: int = WALK_FIRST_N
                         ) -> list[int]:
    """The actions to run before the next query. An empty list means STOP."""
    poses = np.asarray(waypoints, dtype=np.float64).reshape(-1, 3)
    if poses.shape[0] == 0:
        return [] if stop else [ACT_FORWARD]

    prev = np.zeros(3, dtype=np.float32)
    actions: list[int] = []
    for pose in poses:
        dx, _, dyaw = (float(v) for v in pose - prev)
        prev = pose
        if abs(dx) < MIN_STEP_M and abs(dyaw) < MIN_TURN_RAD:
            continue
        if abs(dx) / FORWARD_STEP_M >= abs(dyaw) * 12.0 / np.pi:
            actions.append(ACT_FORWARD)
        else:
            actions.append(ACT_LEFT if dyaw > 0 else ACT_RIGHT)

    n = max(1, walk_first_n)
    if stop and len(actions) <= n:
        return actions + [ACT_STOP]
    return actions[:n]
