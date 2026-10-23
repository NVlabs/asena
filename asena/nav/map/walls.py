# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What counts as a wall — and why that is two questions, not one.

DRAWING and BLOCKING want different answers, and giving them the same one is
how raising a threshold becomes a safety change by accident.

A FLOOR PLAN wants architecture. Desks, monitors, stacked boxes and low
partitions are clutter: drawn as walls they bury the shape of the building,
which is the one thing the plan is for. Two metres is roughly "taller than
the furniture", so that is the bar for anything a human reads.

A PLANNER wants anything it cannot walk through. The G1 is about 1.3 m tall;
a 1.5 m partition is a wall to it whatever it looks like on a plan. In
`global_route` the route mask is `obstacle` below: the height plane's walls
with NO hit gate, plus persistent in-band structure that IS hit-gated.
Lifting the wall bar to match the drawing one would let a route pass
straight through a partition — and it would look perfectly reasonable on the
map, because the map would not be drawing the partition either.

Height is stored per cell in DECIMETRES in the SLAM grid's height plane, so
these are compared as `height_dm >= *_DM`.
"""

from __future__ import annotations

WALL_DRAW_M = 1.4
WALL_DRAW_DM = int(WALL_DRAW_M * 10)

BLOCK_H_M = 1.4
BLOCK_H_DM = int(BLOCK_H_M * 10)

WALL_HITS_MIN = 25


WALL_BASE_MAX_M = 1.6
WALL_BASE_MAX_DM = int(WALL_BASE_MAX_M * 10)


def overhead(height_dm, base_dm):
    """Cells whose structure HANGS — tall, but with air under it.

    `base_dm` is the underside of the in-band structure, in decimetres above
    the floor; 0 means the cell has no structure at all (same convention as
    the height plane), which is not overhead.

    Always a BOOLEAN array — all-False when the wire carries no base plane, so
    a bridge without one keeps the height-only behaviour. Returning a bare `False`
    here would be quietly poisonous: `~False` is `-1`, `bool_array & -1` is an
    INT array, and a caller's `~occupied` on that is bitwise-not — nonzero, so
    truthy, everywhere.
    """
    import numpy as np  # noqa: PLC0415

    if height_dm is None:
        return False
    if base_dm is None:
        return np.zeros(np.shape(height_dm), bool)
    return (base_dm > WALL_BASE_MAX_DM) & (height_dm >= WALL_DRAW_DM)


def architecture(height_dm, base_dm, hits):
    """Cells to ink as WALL on a floor plan: tall, persistent, and grounded."""
    return ((height_dm >= WALL_DRAW_DM) & (hits >= WALL_HITS_MIN)
            & ~overhead(height_dm, base_dm))


def blocking(height_dm, base_dm):
    """Cells that STOP the robot — the planner's mask.

    Deliberately no hit-count term: this is the safety side, and a partition
    seen a handful of times is still a partition. The base test is the only
    thing removed from it, because a beam over open floor stops nothing.
    """
    return (height_dm >= BLOCK_H_DM) & ~overhead(height_dm, base_dm)


LOW_OBST_M = 0.5
LOW_OBST_DM = int(LOW_OBST_M * 10)

LOW_OBST_HITS = 5

SELF_CARVE_M = 0.6


def obstacle(hits, height_dm, base_dm):
    """Cells a WALKING G1 cannot pass — the one traversability mask.

    With a height plane: walls per `blocking` (tall, grounded) PLUS persistent
    in-band structure at least LOW_OBST_M tall. Without one (tests, wires
    without the plane): two hits.

    This is the mask for connectivity and routing. It is NOT the
    goal test: an object the agent navigates to usually sits ON furniture
    (a cup on a desk), so `plan_route` refuses a goal only inside a WALL.
    """
    import numpy as np  # noqa: PLC0415

    occ = np.asarray(hits) >= 2
    if height_dm is None:
        return occ
    low = ((np.asarray(hits) >= LOW_OBST_HITS)
           & (np.asarray(height_dm) >= LOW_OBST_DM)
           & ~overhead(height_dm, base_dm))
    return blocking(height_dm, base_dm) | low


def carve(dist_m, occupied, tall, carve_m: float, self_m: float = SELF_CARVE_M):
    """Cells the robot's own STAND may force free before connectivity.

    Within ``carve_m`` of the pose the robot-radius INFLATION is undone
    (non-obstacle cells become free: the robot is standing there, so the
    shell around nearby structure is not where it cannot be). Within
    ``self_m`` only, non-wall OBSTACLE cells are freed too — the ring of the
    robot's own shoulders on grids recorded without the builder's self-filter.
    Walls (``tall``) and their one-cell rim are never freed: a carve with no
    exemption lets the route planner return 'ok' straight through a wall
    0.5 m from the robot, and lets an 8-connected label slip through a
    one-cell diagonal wall.

    ``dist_m`` is each cell's Euclidean distance from the pose, on whatever
    grid the caller uses (0.1 m or full resolution): one rule for every grid.
    """
    import numpy as np  # noqa: PLC0415
    from scipy import ndimage  # noqa: PLC0415

    dist_m = np.asarray(dist_m)
    rim = ndimage.binary_dilation(np.asarray(tall, bool))
    return ((dist_m <= carve_m) & ~rim
            & (~np.asarray(occupied, bool) | (dist_m <= self_m)))
