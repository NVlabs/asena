"""What the PLANNER believes, on the map the operator actually reads.

The lidar points show a clear floor; A* refuses; nothing on screen explains
the disagreement. The facade has been publishing the terrain map's blocked
cells with a per-cell AGE all along — 0 s for evidence the sensor is
confirming now, larger for something it is only remembering — and the deck
drew that only on the SAFETY PLAN panel, as a 62 % dim. On the minimap, the
planner's memory was invisible.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from capra.web import minimap


def _wire(n: int = 60, res: float = 0.1) -> tuple[dict, bytes]:
    """A minimal slam_map frame: empty grid, robot at the origin."""
    planes = np.zeros((4, n, n), np.uint8)
    planes[1] = 5                                    # everything 'seen'
    meta = {"n": n, "res": res, "half": n * res / 2.0,
            "pose": [0.0, 0.0], "path": [], "planes": 4}
    return meta, planes.tobytes()


def _count(png: bytes, colour) -> int:
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    d = np.abs(a - np.array(colour)).sum(axis=2)
    return int((d < 40).sum())


def test_a_remembered_obstacle_is_painted() -> None:
    meta, payload = _wire()
    xs = [[1.0 + i * 0.05, 0.0] for i in range(40)]   # a line ahead
    blocked = (xs, [6.0] * 40)                       # 6 s old
    png = minimap.render(meta, payload, yaw=0.0, blocked=blocked)
    assert png and _count(png, minimap.MEMORY_TINT) > 0


def test_a_cell_the_sensor_is_LOOKING_AT_is_not_painted() -> None:
    """Age 0 means the lidar is confirming it right now — the raster already
    draws that as wall or furniture, and painting it as memory would claim an
    inference where there is a measurement."""
    meta, payload = _wire()
    fresh = ([[1.0 + i * 0.05, 0.0] for i in range(40)], [0.0] * 40)
    png = minimap.render(meta, payload, yaw=0.0, blocked=fresh)
    assert _count(png, minimap.MEMORY_TINT) == 0


def test_the_threshold_is_a_couple_of_sweeps_not_a_single_frame() -> None:
    """A cell flickering at the edge of the FOV must not be painted as memory."""
    assert 0.5 <= minimap.MEMORY_AGE_S <= 3.0
    meta, payload = _wire()
    png = minimap.render(meta, payload, yaw=0.0,
                         blocked=([[1.0 + i * 0.05, 0.0] for i in range(40)],
                                  [minimap.MEMORY_AGE_S - 0.1] * 40))
    assert _count(png, minimap.MEMORY_TINT) == 0


def test_the_tint_collides_with_no_other_layer() -> None:
    """Walls white, furniture grey, robot green. The memory layer means
    something none of those mean, so it must not be mistakable for any of
    them."""
    others = [(232, 235, 242), (110, 112, 120), (85, 87, 92),
              (150, 255, 70)]
    for c in others:
        d = sum(abs(a - b) for a, b in zip(minimap.MEMORY_TINT, c))
        assert d > 90, f"memory tint too close to {c}"


def test_body_frame_forward_paints_AHEAD_of_the_robot() -> None:
    """Body +x is forward and the view is heading-up, so a remembered obstacle
    in front must land in the TOP half. Getting this flipped would put the
    planner's belief behind the robot — plausible-looking and useless."""
    meta, payload = _wire()
    png = minimap.render(meta, payload, yaw=0.0,
                         blocked=([[1.5 + i * 0.03, 0.0] for i in range(60)],
                                  [9.0] * 60))
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    d = np.abs(a - np.array(minimap.MEMORY_TINT)).sum(axis=2) < 40
    rows = np.nonzero(d.any(axis=1))[0]
    assert rows.size and rows.mean() < a.shape[0] / 2


def test_a_malformed_overlay_never_costs_the_map() -> None:
    """The map is what the operator flies by; a bad overlay must degrade to no
    overlay, not to no map."""
    meta, payload = _wire()
    for bad in (([[1.0]], [1.0]), ("nonsense", None), ([], []),
                ([[1.0, 0.0]], ["x"])):
        assert minimap.render(meta, payload, yaw=0.0, blocked=bad) is not None


def test_no_overlay_is_the_default() -> None:
    meta, payload = _wire()
    png = minimap.render(meta, payload, yaw=0.0)
    assert png and _count(png, minimap.MEMORY_TINT) == 0


def test_the_LIVE_minimap_does_not_draw_it() -> None:
    """On the SLAM map the stipple read as unexplained
    purple noise, not as an explanation. The RENDERER keeps the capability
    (every test above), the SAFETY PLAN panel keeps its age-dimming — but the
    live /api/slammap call must not pass `blocked=`."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1]
           / "capra/web/g1_real_viewer.py").read_text()
    i = src.index("_minimap_render, meta, payload")
    call = src[i:i + 300]
    assert "blocked=" not in call, "the stipple is back on the live map"
