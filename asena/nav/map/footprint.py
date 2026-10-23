# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The G1's physical extent, in one place.

This module is the single source of every radius the navigation stack uses,
and each constant carries the measurement it came from.

TWO RADII, DIFFERENT QUESTIONS. They are easy to confuse:

    SELF_RADIUS_M   a FILTER on incoming lidar returns — "anything this close
                    to the sensor is my own body, discard it". Too small and
                    the robot maps itself as an obstacle at its own position
                    (measured: clearance 0.00 m at the robot, every plan
                    blocked from the first tick). Too large and it deletes real
                    obstacles that happen to be close.

    AGENT_RADIUS_M  an INFLATION applied when planning — "a path is valid only
                    if every obstacle is at least this far from its centreline".
                    Too small and the robot clips corners. Too large and it
                    refuses doorways it would fit through.

THE ANNULUS BETWEEN THEM IS DELIBERATE AND IS NOT A HOLE. Returns inside
SELF_RADIUS are discarded, so the region from AGENT_RADIUS to SELF_RADIUS is
blind *in the current sweep*. It is not blind in the map: an obstacle now 0.4 m
away was observed at 2 m and is remembered (asena.nav.map.terrain_map). The vertical
cone test helps here too — cells that close usually fall outside the sensor's
-52..+13 deg coverage, so they are explicitly not decay-eligible.

The tempting fix, requiring AGENT_RADIUS >= SELF_RADIUS, is unusable: it would
demand 1.0 m of clearance either side, and a standard doorway is 0.76-0.81 m.
The robot could never go through a door.

RESIDUAL RISK, stated because it is real: something that APPEARS inside the
annulus without ever being approached — a person stepping in beside a standing
robot — is invisible until it leaves SELF_RADIUS. The mitigation is speed limit
and stop margin, not geometry.
"""

from __future__ import annotations

AGENT_RADIUS_M = 0.35

SELF_RADIUS_M = 0.50


def annulus_m() -> float:
    """Width of the region blind in-sweep but covered by map memory."""
    return max(0.0, SELF_RADIUS_M - AGENT_RADIUS_M)


def signed_clearance(edt_m, agent_radius_m: float = AGENT_RADIUS_M):
    """Margin BEYOND the body: distance-to-obstacle minus the robot's radius.

    The EDT answers "how far is the nearest obstacle from this point", which is
    not directly actionable — an operator wants to know how much room is left
    once the robot is in it. Negative means the body is already intersecting.
    """
    return edt_m - agent_radius_m
