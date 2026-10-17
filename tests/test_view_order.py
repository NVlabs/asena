"""Cardinal views are captured in GEOMETRIC order: front, right, back, left.

A view's index is its position in CARDINALS (yaw to the right of forward), so index N always
means the same direction wherever a view is named by its integer.
"""
from __future__ import annotations

import numpy as np

from asena.nav.geometry.equirect import (
    CARDINALS,
    equirect_to_cardinals,
)


def test_capture_is_geometric_front_right_back_left() -> None:
    assert [n for n, _ in CARDINALS] == ["front", "right", "back", "left"]
    assert [y for _, y in CARDINALS] == [0.0, 90.0, 180.0, 270.0]
    eq = np.zeros((64, 128, 3), np.uint8)
    views = equirect_to_cardinals(eq, out_w=32, out_h=24)
    assert [(v["index"], v["name"]) for v in views] == [
        (0, "front"), (1, "right"), (2, "back"), (3, "left")]
