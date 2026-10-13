"""A wall reaches the floor; a ceiling truss does not.

The grid stores one number per cell, and for a long time that number was the
height of the TALLEST return — so a truss 2.4 m over empty floor made that
floor read "2.4 m tall". Indistinguishable from a partition, and it cleared
every bar a partition cleared, so raising the wall threshold could never fix
it (tried at 2.0 m, reverted, see walls.py).

The cost was not the picture. `global_route` uses the height plane as its
blocking mask with NO hit-count gate, so the floor under a beam was unroutable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends" / "g1_real" / "slam"))

from global_map import GlobalMap  # noqa: E402

from capra.nav.map.walls import (  # noqa: E402
    WALL_BASE_MAX_DM,
    architecture,
    blocking,
    overhead,
)

# The wire is z-DOWN: the floor sits at POSITIVE z and anything
# above the floor has SMALLER z. Every height here is "metres above floor".
FLOOR_Z = 1.2


def _col(x: float, y: float, lo_m: float, hi_m: float, n: int = 60):
    """A vertical column of returns at (x, y), spanning lo_m..hi_m above floor."""
    zs = FLOOR_Z - np.linspace(lo_m, hi_m, n)
    return np.stack([np.full(n, x), np.full(n, y), zs], axis=1).astype(np.float32)


def _floor(x: float, y: float, n: int = 60):
    return _col(x, y, 0.0, 0.0, n)


def _settled_map() -> GlobalMap:
    """A GlobalMap past its floor-locking phase (10 scans of modal z)."""
    g = GlobalMap(half_m=10.0, res_m=0.10)
    flat = np.zeros((400, 3), np.float32)
    flat[:, 2] = FLOOR_Z
    for _ in range(11):
        g.add_scan(flat)
    assert g.floor_z is not None
    return g


def _cell(g: GlobalMap, x: float, y: float):
    i = int((x + g.half) / g.res)
    j = int((y + g.half) / g.res)
    top = float(g.floor_z - g.zmin[i, j]) if np.isfinite(g.zmin[i, j]) else 0.0
    bot = float(g.floor_z - g.zmax[i, j]) if np.isfinite(g.zmax[i, j]) else 0.0
    return int(g.hits[i, j]), int(round(top * 10)), int(round(bot * 10))


def test_a_wall_spans_from_the_floor_up() -> None:
    g = _settled_map()
    # hits count SCANS (a 60-point column is ONE hit per scan),
    # so the architectural bar WALL_HITS_MIN = 25 is 25 scans in view
    for _ in range(25):
        g.add_scan(np.concatenate([_col(2.0, 0.0, 0.0, 2.4), _floor(1.0, 0.0)]))
    hits, top, base = _cell(g, 2.0, 0.0)
    assert hits >= 25
    assert top >= 14, "a 2.4 m wall must read as tall"
    assert base <= WALL_BASE_MAX_DM, "a wall's underside is near the floor"
    assert architecture(np.int32(top), np.int32(base), np.int32(hits))
    assert blocking(np.int32(top), np.int32(base))


def test_a_ceiling_truss_never_enters_the_grid_at_all() -> None:
    """The first and most important line of defence, and the one that cannot
    misfire: this building's ceiling is at ~2.4 m, and the obstacle band used
    to reach 2.5 m — so the ROOF was recorded as structure standing on the
    floor: 2247 such cells on one live grid. The band now stops at
    2.0 m, below anything a person can walk under."""
    g = _settled_map()
    for _ in range(3):
        g.add_scan(np.concatenate([_col(3.0, 1.0, 2.2, 2.45), _floor(1.0, 0.0)]))
    assert _cell(g, 3.0, 1.0) == (0, 0, 0)


def test_a_low_beam_inside_the_band_is_rejected_by_its_base() -> None:
    """Second line: structure low enough to be sampled but still hanging —
    a duct, a soffit. Same height as a wall, same hit count; the only
    difference is that nothing is under it."""
    g = _settled_map()
    for _ in range(25):
        g.add_scan(np.concatenate([_col(3.0, 1.0, 1.7, 1.95), _floor(1.0, 0.0)]))
    hits, top, base = _cell(g, 3.0, 1.0)
    assert hits >= 25 and top >= 14, "in band, and tall: height cannot reject it"
    assert base > WALL_BASE_MAX_DM
    assert overhead(np.int32(top), np.int32(base))
    assert not architecture(np.int32(top), np.int32(base), np.int32(hits))
    assert not blocking(np.int32(top), np.int32(base)), \
        "floor under a beam must stay routable"


def test_a_high_roof_never_reaches_the_height_plane_either() -> None:
    """Returns above the obstacle band are excluded from BOTH edges. Fed every
    point, zmin recorded the ceiling and a cell under a 4 m roof read 4 m."""
    g = _settled_map()
    for _ in range(3):
        g.add_scan(np.concatenate([_col(4.0, 2.0, 3.6, 4.0), _floor(1.0, 0.0)]))
    hits, top, base = _cell(g, 4.0, 2.0)
    assert (hits, top, base) == (0, 0, 0), "out-of-band returns leave no trace"


def test_a_desk_is_short_whatever_its_base_is() -> None:
    g = _settled_map()
    for _ in range(3):
        g.add_scan(_col(1.5, -1.0, 0.3, 0.75))
    hits, top, base = _cell(g, 1.5, -1.0)
    assert base <= WALL_BASE_MAX_DM          # it does reach the floor
    assert not architecture(np.int32(top), np.int32(base), np.int32(hits))


def test_a_wall_half_hidden_by_furniture_still_reads_as_a_wall() -> None:
    """The base test must not be tight. Where a cabinet hides the bottom of a
    wall from every angle the robot walked — or where a stationary robot's
    rings simply never crossed the lower half — the lowest return sits high.
    Measured p90 on the live grid was 1.4 m."""
    g = _settled_map()
    for _ in range(25):                                    # scans
        g.add_scan(_col(2.5, 3.0, 1.4, 2.4))
    hits, top, base = _cell(g, 2.5, 3.0)
    assert base <= WALL_BASE_MAX_DM
    assert architecture(np.int32(top), np.int32(base), np.int32(hits))


def test_the_band_edges_come_from_the_same_points() -> None:
    """A cell can never report a top without a bottom — they are computed from
    one masked array, so an out-of-band point cannot move one edge alone."""
    g = _settled_map()
    g.add_scan(np.concatenate([_col(5.0, 5.0, 0.4, 1.9), _col(5.0, 5.0, 3.5, 3.9)]))
    _, top, base = _cell(g, 5.0, 5.0)
    assert 18 <= top <= 20 and 3 <= base <= 5   # top clipped by BAND_HI_M


def test_seen_still_covers_open_floor() -> None:
    """`seen` is room segmentation's ground truth for "inside" and
    must stay over EVERY return — narrowing it to the band would erase floor."""
    g = _settled_map()
    g.add_scan(_floor(6.0, 6.0))
    i = int((6.0 + g.half) / g.res)
    j = int((6.0 + g.half) / g.res)
    assert g.seen[i, j] > 0 and g.hits[i, j] == 0


def test_no_base_plane_means_exactly_the_old_behaviour() -> None:
    """An older bridge publishes three planes. Readers must degrade to
    height-only, and must not silently switch to integer arithmetic — `~False`
    is -1, and `~occupied` on an int array is truthy everywhere."""
    h = np.array([[24, 8]], np.int32)
    assert blocking(h, None).dtype == np.bool_
    assert blocking(h, None).tolist() == [[True, False]]
    assert (~blocking(h, None)).tolist() == [[False, True]]


@pytest.mark.parametrize("base_dm,expect", [(0, False), (16, False), (17, True)])
def test_the_base_bar_is_where_it_says_it_is(base_dm, expect) -> None:
    assert bool(overhead(np.int32(24), np.int32(base_dm))) is expect
