"""Where the robot's forward lives in a 360 frame.

Everything downstream assumes the horizontal CENTRE column of an
equirectangular frame is the robot's forward: `equirect_to_cardinals` crops
the front view there, the deck ticks FRONT there, and a pixel goal is aimed
through it. A camera clamped to the mast facing backwards satisfies none of
that while producing four views that look entirely reasonable and point 180
degrees from where they claim — which is worse than no camera, because a
wrong view is still actionable. Found on the robot when the X5
replaced the Theta.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "backends" / "g1_real" / "stream"))

from stream_server import roll_equirect  # noqa: E402

W, H = 64, 32


def _frame(bands: dict[float, tuple]) -> bytes:
    """An equirect with a coloured column at each given width-fraction."""
    a = np.zeros((H, W, 3), np.uint8)
    for frac, col in bands.items():
        a[:, int(frac * W)] = col
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=100)
    return buf.getvalue()


def _col_of(jpg: bytes, col: tuple) -> int:
    """Which column the given colour ended up in (brightest match)."""
    a = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")).astype(int)
    d = np.abs(a - np.array(col)).sum(axis=2).mean(axis=0)
    return int(np.argmin(d))


RED, GREEN = (255, 0, 0), (0, 255, 0)


def test_a_backwards_mount_puts_front_back_in_the_middle() -> None:
    """The reported symptom, exactly: front and back swapped."""
    out = roll_equirect(_frame({0.5: RED, 0.0: GREEN}), 180.0)
    # What the camera called FRONT is now at an edge (BACK)...
    assert min(_col_of(out, RED), W - _col_of(out, RED)) <= 1
    # ...and what it called BACK is now dead centre.
    assert _col_of(out, GREEN) == pytest.approx(W // 2, abs=1)


def test_zero_is_a_byte_for_byte_passthrough() -> None:
    """A correctly mounted camera must not pay a decode, a re-encode, or the
    generation loss for a no-op. The Insta path is otherwise pure MJPEG
    pass-through and that is most of its value."""
    jpg = _frame({0.5: RED})
    assert roll_equirect(jpg, 0.0) is jpg
    assert roll_equirect(jpg, 360.0) is jpg


def test_a_quarter_turn_right_moves_forward_to_the_right_column() -> None:
    """lon_deg is how far the camera's forward sits RIGHT of the robot's. So
    what the camera saw straight ahead is really to the robot's right, and
    after correcting it must appear at the RIGHT cardinal (0.75 W) — not the
    left. Getting this sign backwards is a 180-degree error at 90 degrees of
    offset, and it looks just as plausible."""
    out = roll_equirect(_frame({0.5: RED}), 90.0)
    assert _col_of(out, RED) == pytest.approx(int(0.75 * W), abs=1)


def test_a_quarter_turn_left_moves_forward_to_the_left_column() -> None:
    out = roll_equirect(_frame({0.5: RED}), -90.0)
    assert _col_of(out, RED) == pytest.approx(int(0.25 * W), abs=1)


def test_the_roll_wraps_rather_than_cropping() -> None:
    """An equirect is a cylinder: content pushed off one edge returns at the
    other. A shift that dropped it would delete a quarter of the world."""
    out = roll_equirect(_frame({0.9: RED}), 90.0)
    assert _col_of(out, RED) == pytest.approx(int(0.15 * W), abs=1)


def test_shape_survives() -> None:
    out = roll_equirect(_frame({0.5: RED}), 180.0)
    assert Image.open(io.BytesIO(out)).size == (W, H)


def test_two_half_turns_come_back() -> None:
    once = roll_equirect(_frame({0.3: RED}), 180.0)
    twice = roll_equirect(once, 180.0)
    assert _col_of(twice, RED) == pytest.approx(int(0.3 * W), abs=1)
