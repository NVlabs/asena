"""One traversability rule for the route planner, and the robot never maps itself.

`walls.obstacle` is the route mask: walls with no hit gate plus persistent in-band furniture
(a desk blocks a route a wall would). A goal on furniture or in a wall ends at its edge, and
the grid builder never records the robot's own shoulders as structure.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from asena.nav.map.footprint import SELF_RADIUS_M
from asena.nav.map.walls import blocking, obstacle
from asena.nav.planner.global_route import plan_route


def test_obstacle_is_walls_plus_persistent_furniture_above_the_band_edge() -> None:
    hits = np.array([[0, 1, 5, 5, 5, 2, 1]])
    ht = np.array([[0, 0, 3, 7, 16, 7, 7]])
    base = np.zeros_like(ht)
    got = obstacle(hits, ht, base)
    # 0 hits: free · 1 hit: free · 5 hits at 0.3 m: band-edge floor, free
    # · 5 hits at 0.7 m: a desk · 5 hits at 1.6 m: a wall · 2 hits at 0.7 m:
    # a passer-by, free · 1 hit at 0.7 m: free
    assert got.tolist() == [[False, False, False, True, True, False, False]]
    assert blocking(ht, base).tolist() == [[False, False, False, False, True, False, False]]


def test_a_wall_needs_no_hit_count_but_furniture_does() -> None:
    hits = np.array([[1, 1]])
    ht = np.array([[16, 9]])
    assert obstacle(hits, ht, None).tolist() == [[True, False]]


def test_without_a_height_plane_two_hits_are_the_old_rule() -> None:
    assert obstacle(np.array([[0, 1, 2, 9]]), None, None).tolist() == [[False, False, True, True]]


def test_the_grid_builder_never_records_the_robot_itself() -> None:
    """The bridge passes the SLAM pose; returns within SELF_RADIUS_M are the
    robot's shoulders and never become in-band structure — but they still
    count as SEEN (the robot is standing on that floor)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends" / "g1_real" / "slam"))
    from global_map import GlobalMap  # noqa: PLC0415
    assert GlobalMap.SELF_RADIUS_M == SELF_RADIUS_M, "footprint.py and the bridge disagree"
    g = GlobalMap(half_m=10.0, res_m=0.10)
    rng = np.random.default_rng(1)
    floor = np.column_stack([rng.uniform(-4, 4, 4000), rng.uniform(-4, 4, 4000),
                             np.full(4000, 1.2)])           # z-down: floor at +1.2
    for _ in range(12):
        g.add_scan(floor.astype(np.float32))
    assert g.floor_z is not None
    # the robot's shoulders: a ring of returns 0.25 m from the pose at 1.0 m up
    ang = np.linspace(0, 2 * np.pi, 200)
    ring = np.column_stack([2.0 + 0.25 * np.cos(ang), 1.0 + 0.25 * np.sin(ang),
                            np.full(200, g.floor_z - 1.0)]).astype(np.float32)
    g.add_scan(ring, pose_xy=(2.0, 1.0))
    i, j = int((2.0 + 10) / 0.1), int((1.0 + 10) / 0.1)
    assert g.hits[i - 4:i + 5, j - 4:j + 5].sum() == 0, "the robot mapped itself"
    assert g.seen[i - 4:i + 5, j - 4:j + 5].sum() > 0, "self returns still say the lidar was here"
    # ... and the same ring WITHOUT a pose is structure (an older bridge)
    g.add_scan(ring)
    assert g.hits[i - 4:i + 5, j - 4:j + 5].sum() > 0


def test_a_desk_blocks_the_route_a_wall_would() -> None:
    n = 200
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    ht = np.zeros((n, n), np.int32)
    hits[98:102, :] = 30                  # a run of desks across the room ...
    ht[98:102, :] = 8                     # ... 0.8 m tall: not a wall
    hits[98:102, 92:108] = 0
    ht[98:102, 92:108] = 0                # ... with a 1.6 m gap
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, -6.0), (4.0, -6.0), height_dm=ht)
    assert r["status"] == "ok"
    assert r["length_m"] > 12.0, "routed straight through the desks"


def test_a_goal_on_furniture_and_a_goal_in_a_wall_both_end_at_the_edge() -> None:
    """A goal in furniture snaps to the desk's edge, and a goal in a WALL gets the
    same treatment (flagged `goal_in_wall`), because the
    wall may be a person standing on the goal."""
    n = 200
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    ht = np.zeros((n, n), np.int32)
    hits[120:130, 90:110] = 60
    ht[120:130, 90:110] = 8               # a desk — the cup sits on it
    hits[160:164, :] = 255
    ht[160:164, :] = 18                   # a wall
    on_desk = plan_route(hits, seen, 0.1, 10.0, (0.0, 0.0), (2.5, 0.0),
                         height_dm=ht)
    assert on_desk["status"] == "ok", on_desk
    assert "goal_in_wall" not in on_desk
    in_wall = plan_route(hits, seen, 0.1, 10.0, (0.0, 0.0), (6.2, 0.0), height_dm=ht)
    assert in_wall["status"] == "ok" and in_wall["goal_in_wall"] is True, in_wall
    assert in_wall["waypoints"][-1][0] < 6.0, "ends before the wall's face"
    assert 0 < in_wall["snapped_m"] <= 1.0


def test_the_goal_test_reads_the_goal_cell_not_its_even_neighbour() -> None:
    """plan_route samples the wall mask at every second cell; a frontier
    cell beside a wall at an odd index was refused as 'ON a wall'."""
    n = 200
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    ht = np.zeros((n, n), np.int32)
    ht[120, :] = 18                       # a one-cell wall at even index 120
    hits[120, :] = 255
    seen[121:, :] = 0
    # goal at cell 121 (odd): unseen floor right beside the wall
    goal = (121 * 0.1 - 10.0 + 0.05, 0.0)
    r = plan_route(hits, seen, 0.1, 10.0, (0.0, 0.0), goal, height_dm=ht)
    assert r["status"] != "goal_blocked", r


def test_overhead_structure_is_not_furniture() -> None:
    hits = np.array([[30, 30]])
    ht = np.array([[19, 19]])
    base = np.array([[18, 2]])               # a lintel · a tall grounded thing
    assert obstacle(hits, ht, base).tolist() == [[False, True]]


def test_a_wall_beside_the_robot_is_not_routed_through() -> None:
    """The planner's start carve must never free a wall: the first cut carved
    a square with no exemption and returned 'ok' through a wall 0.5 m away."""
    n = 200
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    ht = np.zeros((n, n), np.int32)
    hits[104:106, :] = 255                    # a wall 0.4-0.6 m ahead of (0,0)
    ht[104:106, :] = 18
    r = plan_route(hits, seen, 0.1, 10.0, (0.0, 0.0), (4.0, 0.0), height_dm=ht)
    assert r["status"] == "no_route", r


def test_a_goal_inside_furniture_snaps_to_its_edge() -> None:
    n = 200
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    ht = np.zeros((n, n), np.int32)
    hits[120:140, 80:120] = 60                # a 2 x 4 m desk block
    ht[120:140, 80:120] = 8
    r = plan_route(hits, seen, 0.1, 10.0, (0.0, 0.0), (3.0, 0.0), height_dm=ht)
    assert r["status"] == "ok" and r.get("snapped_m", 0) > 0.3, r
    # the route ends at the desk's NEAR edge (the far edge is as close to the
    # goal; the shorter route breaks the tie), not inside it
    ex, ey = r["waypoints"][-1]
    assert ex < 2.0, r["waypoints"]
    assert r["snapped_m"] <= 1.5
    # standing at that edge, the arrival test fires: remaining <= snapped + radius
    remaining = math.hypot(3.0 - ex, 0.0 - ey)
    assert remaining <= r["snapped_m"] + 0.35 + 0.15, (remaining, r["snapped_m"])
