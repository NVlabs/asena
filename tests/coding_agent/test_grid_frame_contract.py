"""The raw-grid frame contract, pinned against the REAL accumulator.

The client docstring has been wrong TWICE — the original transposed the
axes, and the round-5 fix replaced it with a different transpose, both
"verified" by reading code instead of driving it. Census-5's agent then
derived a THIRD convention empirically (also wrong: 90°-rotated). This
test feeds the actual GlobalMap a wall at a known off-axis position and
asserts (a) which array axis it lands on, and (b) that the docstring's
formulas recover it — so the next wording change breaks a test instead
of a night.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "backends", "g1_real", "slam"))
from global_map import GlobalMap  # noqa: E402

HALF, RES = 40.0, 0.10


def _grid_with_wall(x_raw: float, y_raw: float) -> GlobalMap:
    g = GlobalMap(half_m=HALF, res_m=RES)
    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(-3, 3, 4000),
                             rng.uniform(-3, 3, 4000),
                             np.full(4000, -0.05)
                             + rng.normal(0, 0.01, 4000)])
    for _ in range(12):
        g.add_scan(floor)                    # locks floor_z
    wall = np.column_stack([rng.uniform(x_raw - .1, x_raw + .1, 3000),
                            rng.uniform(y_raw - .1, y_raw + .1, 3000),
                            rng.uniform(0.3, 1.5, 3000)])
    for _ in range(6):
        g.add_scan(np.vstack([floor, wall]))
    return g


def test_rows_are_x_and_cols_are_negated_y():
    """A wall at raw (x=5, y=2) — far from the floor patch in x only —
    must extend the ROW extent of `seen`, not the column extent."""
    g = _grid_with_wall(5.0, 2.0)
    ys, xs = np.nonzero(g.seen)
    i_wall = int((5.0 + HALF) / RES)         # 450
    j_wall = int((2.0 + HALF) / RES)         # 420
    assert ys.max() >= i_wall - 1, \
        "the wall's x did not land on the ROW axis — the frame moved"
    assert xs.max() < i_wall - 5, \
        "the wall's x landed on the COLUMN axis — the array is transposed"
    assert g.seen[i_wall, j_wall] > 0, "i=(x+half)/res, j=(y_raw+half)/res"


def test_the_docstring_formulas_recover_the_wall_cell():
    """Parse the formulas OUT OF the docstring and drive them — the doc
    is the contract skills read, so the doc itself is what gets tested."""
    from capra.device.client import Robot
    doc = Robot.raw_grid.__doc__ or ""
    m = re.search(r"x = -half_m \+ \(i \+ 0\.5\)\*res_m", doc)
    m2 = re.search(r"y = \+half_m - \(j \+ 0\.5\)\*res_m", doc)
    assert m and m2, ("the documented formulas changed — update THIS test "
                      "only after re-driving the accumulator")
    # the map-frame point (x=5, y=-2) is raw (5, 2); invert the doc:
    # i = (x + half)/res - 0.5; j = (half - y)/res - 0.5
    g = _grid_with_wall(5.0, 2.0)
    x_map, y_map = 5.0, -2.0
    i = round((x_map + HALF) / RES - 0.5)
    j = round((HALF - y_map) / RES - 0.5)
    assert g.seen[i, j] > 0, \
        "the docstring's map-frame formulas do not land on the wall cell"


def test_the_rendering_tip_is_the_transform_it_claims():
    """The tip once said arr.T[::-1, :] — a vertical MIRROR of the
    correct render. Drive the tip's transform on a grid with a known
    asymmetric wall: after plain arr.T, displayed row 0 must be the
    LARGEST y and columns must run +x."""
    from capra.device.client import Robot
    doc = Robot.raw_grid.__doc__ or ""
    assert "plain arr.T" in doc and "arr.T[::-1, :]" not in doc.replace(
        "said arr.T[::-1, :]", ""), "the tip regressed"
    g = _grid_with_wall(5.0, 2.0)              # raw (5,2) = map (5,-2)
    disp = g.seen.T                            # the documented transform
    # map (5,-2): x=5 -> display column (5+HALF)/RES; y=-2 -> display row
    # counts DOWN from +half: row = (HALF-(-2))/RES
    col = int((5.0 + HALF) / RES)
    row = int((HALF - (-2.0)) / RES)
    assert disp[row, col] > 0, "plain arr.T does not place the wall right"
    # and the OLD tip's transform must NOT satisfy the same check
    wrong = g.seen.T[::-1, :]
    assert not (wrong[row, col] > 0), "the mirrored transform passed?!"
