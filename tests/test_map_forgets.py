"""The global map forgets what has gone, counts scans not points,
ignores far returns, and records heights against the floor of the moment.

In a recorded bag: a person standing at the start after
the robot left became a permanent 1.5 m wall exactly on the return goal; 30 %
of the robot's own track read as wall, 47 % as obstacle. None of it was floor
lifted by gait tilt (measured); all of it was the accumulator's memory.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends" / "g1_real" / "slam"))

from global_map import GlobalMap  # noqa: E402

from capra.nav.map.walls import blocking, obstacle  # noqa: E402

FLOOR_Z = 1.2          # z-down: the floor sits at +1.2, obstacles are SMALLER z


def _col(x, y, lo_m, hi_m, n=60):
    zs = FLOOR_Z - np.linspace(lo_m, hi_m, n)
    return np.stack([np.full(n, x), np.full(n, y), zs], axis=1).astype(np.float32)


def _floor(x, y, n=20):
    return _col(x, y, 0.0, 0.0, n)


def _settled(**over) -> GlobalMap:
    g = GlobalMap(half_m=10.0, res_m=0.10)
    for k, v in over.items():
        setattr(g, k, v)
    flat = np.zeros((400, 3), np.float32)
    flat[:, 2] = FLOOR_Z
    for _ in range(11):
        g.add_scan(flat)
    assert g.floor_z is not None
    return g


def _ij(g, x, y):
    return int((x + g.half) / g.res), int((y + g.half) / g.res)


def _planes(g):
    hits = np.minimum(g.hits, 255).astype(np.uint8)
    h = np.where(np.isfinite(g.top), np.clip(g.top * 10, 0, 250), 0).astype(np.uint8)
    b = np.where(np.isfinite(g.bot), np.clip(g.bot * 10, 0, 250), 0).astype(np.uint8)
    return hits, h, b


def test_hits_count_scans_not_points() -> None:
    g = _settled()
    g.add_scan(_col(2.0, 0.0, 0.3, 1.7, n=200))
    i, j = _ij(g, 2.0, 0.0)
    assert g.hits[i, j] == 1, "200 points in one scan are ONE observation"
    for _ in range(4):
        g.add_scan(_col(2.0, 0.0, 0.3, 1.7, n=3))
    assert g.hits[i, j] == 5, "and three points a scan count the same"


def test_a_person_who_leaves_is_forgotten() -> None:
    g = _settled()
    i, j = _ij(g, 3.0, 0.0)
    for _ in range(30):                                   # a person, 3 s
        g.add_scan(np.concatenate([_col(3.0, 0.0, 0.0, 1.7), _floor(1.0, 0.0)]))
    hits, h, b = _planes(g)
    assert blocking(h, b)[i, j] and hits[i, j] == 30
    # the person walks away; the lidar now sees the FLOOR where they stood
    for _ in range(GlobalMap.CLEAR_SCANS - 1):
        g.add_scan(_floor(3.0, 0.0))
    assert g.hits[i, j] == 30, "two floor-only scans are not yet evidence"
    for _ in range(12):
        g.add_scan(_floor(3.0, 0.0))
    hits, h, b = _planes(g)
    assert hits[i, j] == 0 and h[i, j] == 0 and b[i, j] == 0, "forgotten"
    assert not blocking(h, b)[i, j] and not obstacle(hits, h, b)[i, j]


def test_a_wall_with_floor_at_its_foot_never_clears() -> None:
    """The wall's base cell holds floor returns AND band returns in every
    scan that sees it — the floor there is not 'empty floor being looked at'."""
    g = _settled()
    i, j = _ij(g, 2.0, 0.0)
    for _ in range(60):
        g.add_scan(_col(2.0, 0.0, 0.0, 2.4))             # floor point included
    hits, h, b = _planes(g)
    assert hits[i, j] == 60 and blocking(h, b)[i, j]
    assert g._clear[i, j] == 0


def test_a_desk_whose_floor_is_hidden_stays() -> None:
    g = _settled()
    i, j = _ij(g, 1.5, -1.0)
    for _ in range(10):
        g.add_scan(_col(1.5, -1.0, 0.7, 0.75))
    for _ in range(50):                                   # looking elsewhere
        g.add_scan(_floor(5.0, 5.0))
    hits, h, b = _planes(g)
    assert obstacle(hits, h, b)[i, j], "no floor was seen in the desk's cell"


def test_a_momentary_far_floor_lift_clears_on_the_next_look() -> None:
    """A tilted scan lifts a far floor return over the band edge once; the
    next scans see plain floor there."""
    g = _settled()
    i, j = _ij(g, 6.0, 0.0)
    g.add_scan(np.concatenate([_col(6.0, 0.0, 0.3, 0.35, n=5), _floor(1.0, 0.0)]))
    assert g.hits[i, j] == 1
    for _ in range(GlobalMap.CLEAR_SCANS + 2):
        g.add_scan(_floor(6.0, 0.0))
    assert g.hits[i, j] == 0 and not np.isfinite(g.top[i, j])


def test_returns_beyond_the_range_gate_are_not_structure() -> None:
    g = GlobalMap(half_m=20.0, res_m=0.10)                # room for 12 m
    flat = np.zeros((400, 3), np.float32)
    flat[:, 2] = FLOOR_Z
    for _ in range(11):
        g.add_scan(flat)
    far = GlobalMap.RANGE_GATE_M + 2.0
    g.add_scan(_col(far, 0.0, 0.3, 1.7), pose_xy=(0.0, 0.0))
    g.add_scan(_col(4.0, 0.0, 0.3, 1.7), pose_xy=(0.0, 0.0))
    assert g.hits[_ij(g, far, 0.0)] == 0, "14 m out: a degree of tilt is 0.25 m"
    assert g.seen[_ij(g, far, 0.0)] == 0, \
        "and not SEEN either — a gated wall must not read as free floor"
    assert g.hits[_ij(g, 4.0, 0.0)] == 1
    g.add_scan(_col(far, 0.0, 0.3, 1.7))                  # no pose: no gate (old bridge)
    assert g.hits[_ij(g, far, 0.0)] == 1


def test_heights_are_written_against_the_floor_of_the_moment() -> None:
    """The floor estimate drifted 0.36 m in one run; recomputing every height
    against the CURRENT floor at publish time slid a 1.7 m object to 1.4 m."""
    g = _settled()
    i, j = _ij(g, 2.0, 0.0)
    g.add_scan(np.concatenate([_col(2.0, 0.0, 0.0, 1.7), _floor(1.0, 0.0)]))
    assert abs(g.top[i, j] - 1.7) < 0.05                  # 5 cm floor bins
    # SLAM z drifts: the floor now reads 0.3 m lower in z-down (larger z)
    flat = np.zeros((400, 3), np.float32)
    flat[:, 2] = FLOOR_Z + 0.25
    for _ in range(400):
        g.add_scan(flat)
    assert g.floor_z > FLOOR_Z + 0.2, "the tracker followed the drift"
    assert abs(g.top[i, j] - 1.7) < 0.05, "the recorded height did not move"
    # (the old storage kept absolute z and the publisher re-derived the height
    # against the drifted floor: 1.7 - 0.25 = 1.45 m — the bag's start blob
    # read 1.7 m at 258 s and exactly 1.4 m, the wall threshold, at 688 s)


def test_the_deployed_2026_09_04_rules_are_reproducible() -> None:
    """The replay harness flips these three attributes to score the old
    accumulator against the new on the same bag."""
    g = _settled(COUNT_SCANS=False, CLEAR_SCANS=0, RANGE_GATE_M=None)
    i, j = _ij(g, 3.0, 0.0)
    g.add_scan(_col(3.0, 0.0, 0.0, 1.7, n=60))
    n0 = int(g.hits[i, j])
    assert n0 > 40, "point counting: every in-band point of the column is a hit"
    for _ in range(20):
        g.add_scan(_floor(3.0, 0.0))
    assert g.hits[i, j] == n0, "and no forgetting"
