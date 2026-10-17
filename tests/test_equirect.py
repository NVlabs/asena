"""Unit tests for the equirect->pinhole reprojection.

Synthetic panorama with distinct colors per longitude quadrant; crops at the
cardinal yaws must be dominated by the right quadrant's color, and a
vertical feature must stay vertical (no roll/shear)."""
import numpy as np

from asena.nav.geometry.equirect import (
    CARDINALS,
    DISPLAY_ORDER,
    cardinal_name,
    equirect_to_cardinals,
    equirect_to_pinhole,
    pinhole_intrinsics,
)

H, W = 480, 960
# quadrant colors, centered on lon 0 / -90(right) / 180 / +90(left)
FWD, RIGHT, BACK, LEFT = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)


def synthetic_eq() -> np.ndarray:
    eq = np.zeros((H, W, 3), np.uint8)
    lon = (np.arange(W) / (W - 1) - 0.5) * 360.0  # deg, matches module mapping
    for j, ln in enumerate(lon):
        if -45 <= ln < 45:
            eq[:, j] = FWD
        elif 45 <= ln < 135:
            eq[:, j] = RIGHT   # +lon = right in the panorama
        elif ln >= 135 or ln < -135:
            eq[:, j] = BACK
        else:
            eq[:, j] = LEFT
    return eq


def dominant(img: np.ndarray) -> tuple:
    ctr = img[img.shape[0] // 3: 2 * img.shape[0] // 3,
              img.shape[1] // 3: 2 * img.shape[1] // 3]
    return tuple(int(round(c / 255.0)) * 255 for c in ctr.reshape(-1, 3).mean(0))


def test_crop_yaws_hit_the_right_quadrant():
    eq = synthetic_eq()
    # yaw_right_deg (positive = RIGHT) -> module yaw (positive = LEFT) is negated
    for yaw_right, expect in ((0, FWD), (90, RIGHT), (180, BACK), (270, LEFT)):
        img = equirect_to_pinhole(eq, -np.radians(yaw_right), 320, 240, hfov_deg=60)
        assert dominant(img) == expect, f"yaw_right={yaw_right}"


def test_vertical_feature_stays_vertical():
    eq = synthetic_eq()
    # paint a narrow vertical white stripe at lon = +20 deg
    j0 = int((20 / 360.0 + 0.5) * (W - 1))
    eq[:, j0 - 2: j0 + 3] = (255, 255, 255)
    img = equirect_to_pinhole(eq, 0.0, 320, 240, hfov_deg=78)
    white = np.all(img > 240, axis=2)
    cols = np.where(white.any(axis=0))[0]
    assert cols.size > 0, "stripe not visible in the forward crop"
    # every row's stripe center must sit within a couple px of the mean column
    centers = [np.mean(np.where(white[r])[0]) for r in range(img.shape[0])
               if white[r].any()]
    assert len(centers) > img.shape[0] * 0.9   # visible along nearly full height
    assert np.ptp(centers) <= 3.0, f"stripe skew {np.ptp(centers):.1f} px"


def test_equirect_to_cardinals_named_and_geometric():
    eq = synthetic_eq()
    views = equirect_to_cardinals(eq, hfov_deg=60.0, out_w=320, out_h=240)
    # GEOMETRIC order: front(0), right(90), back(180), left(270) — front stays 0
    assert [v["name"] for v in views] == ["front", "right", "back", "left"]
    assert [v["index"] for v in views] == [0, 1, 2, 3]
    assert [v["yaw_right_deg"] for v in views] == [0.0, 90.0, 180.0, 270.0]
    expect = {"front": FWD, "right": RIGHT, "back": BACK, "left": LEFT}
    for v in views:
        assert dominant(v["rgb"]) == expect[v["name"]], v["name"]


def test_display_order_is_left_front_right_back():
    assert DISPLAY_ORDER == ("left", "front", "right", "back")
    # geometric CARDINALS keeps front first (index 0)
    assert CARDINALS[0] == ("front", 0.0)


def test_cardinal_name_only_on_quarter_turns():
    assert cardinal_name(0) == "front"
    assert cardinal_name(90) == "right"
    assert cardinal_name(180) == "back"
    assert cardinal_name(270) == "left"
    assert cardinal_name(360) == "front"       # wraps
    assert cardinal_name(45) is None           # non-cardinal (n_views != 4)


def test_intrinsics_match_projection_geometry():
    intr = pinhole_intrinsics(640, 480, hfov_deg=78.0)
    # a ray at the image edge must be hfov/2 off-axis
    edge = np.degrees(np.arctan((640 / 2.0) / intr["fx"]))
    assert abs(edge - 39.0) < 0.1
