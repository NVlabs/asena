"""The egocentric screen transform (deck minimap): RAW offset -> (forward, right).

RAW is FLU with y negated, so +RAW y is the world's right. Get the sign wrong and the whole
minimap overlay mirrors — which still LOOKS like a working overlay, because the marks are
drawn and the picture is plausible. Only a test that knows which way is right catches it.
"""
from __future__ import annotations

import math

import pytest

from asena.nav.geometry.marks import body_frame


def test_forward_is_forward_and_right_is_RIGHT() -> None:
    """RAW is FLU with y negated, so +RAW y is the world's right. Getting the
    sign wrong mirrors the whole minimap — which shipped, and hid because the
    raster was built in grid space while only the overlay used this, so rooms
    drew on the correct side and their labels did not."""
    # heading along +RAW x: forward is +x, right is +y
    f, r = body_frame(2.0, 0.0, 0.0)
    assert f == pytest.approx(2.0) and r == pytest.approx(0.0)
    f, r = body_frame(0.0, 2.0, 0.0)
    assert f == pytest.approx(0.0) and r == pytest.approx(2.0)


def test_a_quarter_turn_moves_right_to_behind() -> None:
    """Turn 90 deg toward +y and what was on the right is now straight ahead."""
    f, r = body_frame(0.0, 2.0, math.pi / 2)
    assert f == pytest.approx(2.0, abs=1e-9) and r == pytest.approx(0.0, abs=1e-9)
    f, r = body_frame(2.0, 0.0, math.pi / 2)
    assert f == pytest.approx(0.0, abs=1e-9) and r == pytest.approx(-2.0, abs=1e-9)


def test_the_transform_is_not_mirrored_off_axis() -> None:
    """The check that a straight-ahead probe CANNOT make: a point off the
    centreline must keep its side through any heading."""
    for yaw in (0.0, 0.7, -1.9, 3.0):
        # a point 90 deg to the robot's right, by construction
        rx = -math.sin(yaw) * 3.0
        ry = math.cos(yaw) * 3.0
        f, r = body_frame(rx, ry, yaw)
        assert r == pytest.approx(3.0, abs=1e-9), f"mirrored at yaw={yaw}"
        assert f == pytest.approx(0.0, abs=1e-9)
