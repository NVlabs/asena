# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`asena.nav` — the G1 local planner. Self-contained: numpy, plus scipy in two helpers.

DESIGNED TO BE EXTRACTED. Nothing here imports from outside this package, and
its third-party dependencies are numpy and scipy (`ndimage`, imported lazily by
`planner/global_route.py` and `map/walls.py`). Lifting the directory out as a
standalone `g1_planner` distribution is a move and a pyproject, not a refactor.

Why that matters: no one has released a dependency-free local planner for the
G1's built-in Mid-360 (docs/G1_PLANNER.md). Everything comparable
needs a ROS graph — SysNav vendors CMU's stack and wants a NUC plus a
workstation; SCAN-Planner is a colcon workspace. This runs from `(N,3) points
plus an SE(2) pose` and returns waypoints.

    sensing      lidar_obstacles (the Mid-360 sweep -> obstacle points), geometry.frames
    mapping      terrain_map (rolling 2.5D, occlusion memory), occupancy (+EDT)
    planning     astar (generate), repair (refine), footprint (the radii)
    safety       inflight (in-flight guard), nav_fsm (goal persistence)

The two entry points, both returning body-frame cumulative waypoints:

    plan_to_goal(grid, (x, y))          generate a route
    repair_trajectory(poses, grid)      make a proposed one safe
"""

from asena.nav.geometry.frames import ANCHOR, BODY, LIDAR, WORLD, Framed, FrameError
from asena.nav.geometry.trajectory import (
    Delta,
    Pose2D,
    compose,
    deltas_from_poses,
    integrate,
    parse_deltas,
    path_length,
    wrap_angle,
)
from asena.nav.map.footprint import AGENT_RADIUS_M, SELF_RADIUS_M, signed_clearance
from asena.nav.map.occupancy import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    GridVerdict,
    OccupancyGrid,
    build_occupancy,
    check_path,
)
from asena.nav.map.terrain_map import LocalTerrainMap
from asena.nav.planner.astar import PlanResult, plan_to_goal
from asena.nav.planner.bspline import bspline, max_turn_deg, smooth_path
from asena.nav.planner.inflight import GuardState, GuardVerdict, guard_step
from asena.nav.planner.nav_fsm import NavFSM, Situation
from asena.nav.planner.repair import repair_trajectory

__all__ = [
    "plan_to_goal", "PlanResult", "repair_trajectory",
    "smooth_path", "bspline", "max_turn_deg",
    "LocalTerrainMap", "OccupancyGrid", "build_occupancy", "check_path",
    "GridVerdict", "FREE", "OCCUPIED", "UNKNOWN",
    "guard_step", "GuardState", "GuardVerdict", "NavFSM", "Situation",
    "AGENT_RADIUS_M", "SELF_RADIUS_M", "signed_clearance",
    "Framed", "FrameError", "LIDAR", "BODY", "ANCHOR", "WORLD",
    "Delta", "Pose2D", "compose", "deltas_from_poses", "integrate",
    "parse_deltas", "path_length", "wrap_angle",
]
