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

#: Tall enough to be part of the building, for drawing.
#:
#: NOT 2.0. A taller bar does stop desks and monitors inking as wall — and it
#: also stops inking genuine 1.4-2 m partitions, while leaving the actual
#: eyesore untouched: long parallel streaks across open floor that match the
#: ceiling TRUSS. The height plane stores the MAXIMUM height per cell, so a
#: beam 3 m above empty floor marks that floor as 3 m tall, and it clears a
#: 2 m bar exactly as easily as a 1.4 m one. Raising the number trades real
#: walls for nothing.
#:
#: Separating a wall from a beam needs a LOWER bound as well — a wall reaches
#: the floor, a beam does not. That is `WALL_BASE_MAX_M` below, and it needs
#: the SLAM bridge's height BAND per cell rather than a maximum; no threshold
#: here can substitute for it.
WALL_DRAW_M = 1.4
WALL_DRAW_DM = int(WALL_DRAW_M * 10)

#: Tall enough to stop the robot. EQUAL to the drawing bar, but kept
#: separate on purpose: they answer different questions, and the next person
#: who raises one should have to notice they are not raising the other.
BLOCK_H_M = 1.4
BLOCK_H_DM = int(BLOCK_H_M * 10)

#: A wall is also PERSISTENT. The height plane never decays, so a person who
#: walked past leaves a 1.7 m record in those cells forever; without a hit
#: count that path gets drawn as architecture (phantom corridors across open
#: rooms). Walls saturate the counter; transients measure 3-12.
WALL_HITS_MIN = 25


#: How far above the floor a structure may START and still be a WALL.
#:
#: This is the number that tells a wall from a ceiling truss, and nothing else
#: can. Height alone cannot: the grid stores one number per cell, and a beam
#: 2.4 m over empty floor makes that floor read 2.4 m tall — indistinguishable
#: from a partition, and it clears any bar a partition clears. The difference
#: is not how HIGH the structure reaches but whether it comes DOWN: a wall
#: meets the floor, a truss hangs with air beneath it.
#:
#: 1.6 m, and the number is MEASURED, not reasoned. The obvious choice is
#: 1.0 m — "a wall's foot is near the floor" — and a live grid shows that it
#: deletes 40 % of the cells drawn as wall. The reason is sampling, not
#: architecture: a STATIONARY robot sees each wall cell only at the few
#: heights its lidar rings happen to cross, so a real wall reports whatever
#: slice was hit. Measured on a live grid, base decimetres over drawn-wall
#: cells: p10/25/50/75/90 = 2/4/9/13/14, and the cells with a saturated hit
#: count — unambiguous walls — sit at 4.
#:
#: With the obstacle band ending at 2.0 m (GlobalMap.BAND_HI_M), base > 1.6
#: means the structure lives entirely in the band's top 40 cm: a soffit or a
#: duct, not a wall. That bar costs 1 % of drawn-wall cells on a grid built
#: without the robot moving, and less once it walks and the vertical sampling
#: of each cell fills in. Deliberately conservative — the band's upper edge is
#: the load-bearing defence and this is the second one, so it should fire only
#: when it is certain.
#:
#: It is ABOVE the wall-drawing bar on purpose (16 > 14): the claim is not
#: "walls start low" but "this thing lies entirely above the height that would
#: have made it a wall".
#:
#: WHY IT IS NOT ONLY COSMETIC: `global_route` treats the height plane as its
#: blocking mask with NO hit-count gate, so without this bound every square
#: metre of floor under a beam is unroutable. The eyesore on the map is the
#: symptom; a planner refusing to cross an empty room is the cost.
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
    import numpy as np  # noqa: PLC0415 — keep this module import-cheap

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


# ── the one traversability rule ────────────────────────────────────────────
#
# Every module that asks "can the robot walk here?" of the same grid uses the
# answers below, so they agree. Separate rules on one grid disagree wildly:
# "no to any cell with two band hits", "no only to 1.4 m walls" and "every
# seen cell is floor" give 3.9 m², 112 m² and 300 m² of walkable floor on the
# same live map.

#: In-band structure this tall is an OBSTACLE to a walking G1 even though it
#: is not a wall: desks (0.7 m), chairs, boxes, racks. Below it is the band's
#: bottom edge (0.25 m) plus the slack a re-tracked floor_z and the wire's
#: uint8 truncation add — "hits" there are grazing floor, not things (on one
#: measured grid, 187 of 18120 occupied cells sit at ≤ 0.2 m).
LOW_OBST_M = 0.5
LOW_OBST_DM = int(LOW_OBST_M * 10)

#: ... and PERSISTENT enough not to be a passer-by: hits >= 5 (a walker
#: leaves 3-12 over a whole session, but only 1-2 on any one cell as they
#: cross it). The hit counter never decays, so this bar is what stands between
#: a busy aisle and a permanent fence. Walls are exempt (see `blocking`: no
#: hit gate).
LOW_OBST_HITS = 5

#: Radius within which the robot's own pose may free non-wall OBSTACLE cells
#: before any connectivity is computed (see `carve`). The Mid-360 rides on the
#: head and sees the robot's own shoulders and arms: without the grid builder's
#: self-filter (`GlobalMap.add_scan(pose_xy=)`) a standing robot is ringed by
#: saturated 1.0-1.3 m "structure" 0.14-0.64 m from its pose, and its own cell
#: belongs to no free component. SELF_RADIUS_M (0.50) plus slack for the arms,
#: so maps recorded without the filter still work.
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
    import numpy as np  # noqa: PLC0415 — keep this module import-cheap

    occ = np.asarray(hits) >= 2
    if height_dm is None:
        return occ
    # ... and not what merely HANGS (a lintel over a doorway, a beam over the
    # floor): `blocking` exempts overhead structure, and so must this term,
    # or a doorway with a header reads as a desk.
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
