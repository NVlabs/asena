"""Two thresholds, deliberately different — and one of them is a safety rail.

DRAWING wants architecture: at 1.4 m every desk and monitor inked as wall and
buried the shape of the building. BLOCKING wants anything the robot cannot
walk through, and the G1 is ~1.3 m tall, so a 1.5 m partition is a wall to it
whatever the plan shows.

Conflating them is what makes "raise the wall threshold" a safety change by
accident: in global_route the height plane is the ONLY blocking mask when
present (hits are the fallback), so lifting it to the architectural bar routes
straight through a partition — and looks fine, because the map stops drawing
the partition too.
"""
from __future__ import annotations

import sys
from pathlib import Path

from capra.nav.map.walls import (
    BLOCK_H_DM,
    BLOCK_H_M,
    WALL_BASE_MAX_DM,
    WALL_DRAW_DM,
    WALL_DRAW_M,
)


def test_drawing_is_never_stricter_than_blocking() -> None:
    """Equal today. What must never happen is DRAW rising above BLOCK: the map
    would stop inking a partition that still stops the robot, so a route
    through it would look perfectly reasonable on screen. Tried at 2.0 and put
    back — see walls.py for why raising it bought nothing."""
    assert WALL_DRAW_M <= BLOCK_H_M
    assert WALL_DRAW_DM == 14 and BLOCK_H_DM == 14


def test_the_blocking_bar_still_stops_a_partition() -> None:
    """A G1 is about 1.3 m. Anything at or above its own height must block."""
    assert BLOCK_H_M <= 1.4
    partition_dm = 15          # a 1.5 m office divider
    assert partition_dm >= BLOCK_H_DM, "the planner would route through it"


def test_the_base_bar_sits_inside_the_band_it_measures() -> None:
    """The bar is ABOVE the wall-drawing bar on purpose — the claim is not
    "walls start low" but "this lies entirely above the height that would make
    it a wall". What it must stay under is the BAND's top edge: at or above it
    nothing can ever be classed overhead, and the test would be dead code that
    still reads as a working filter."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                           / "backends/g1_real/slam"))
    from global_map import GlobalMap
    assert WALL_BASE_MAX_DM < int(GlobalMap.BAND_HI_M * 10)
    assert WALL_BASE_MAX_DM > int(GlobalMap.BAND_LO_M * 10)
