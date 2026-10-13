"""Flattening a panorama, and putting a detection box on it.

An equirect shown raw is honest storage and a bad picture: latitude is linear
in y, so the ceiling and floor smear across the full width while the band an
operator reads is squeezed into the middle. And YOLO's boxes are normalised to
a pinhole CROP, not to the panorama, so they cannot be scaled onto one — a
rectangle in a pinhole view is not a rectangle on a panorama.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from capra.nav.geometry.equirect import equirect_to_pinhole
from capra.nav.geometry.pano import (
    CYL_VFOV_DEG,
    box_outline,
    cyl_focal,
    cyl_height,
    lonlat_to_xy,
    split_wrap,
    to_cylindrical,
    view_pixel_to_lonlat,
)

W, H = 256, 128


def _eq() -> np.ndarray:
    return np.zeros((H, W, 3), np.uint8)


def test_the_centre_column_is_forward_in_both_projections() -> None:
    for proj in ("equirect", "cylindrical"):
        x, _ = lonlat_to_xy(0.0, 0.0, W, 90, proj)
        assert float(x) == pytest.approx((W - 1) / 2.0, abs=0.5)


def test_the_horizon_is_the_middle_row() -> None:
    for proj in ("equirect", "cylindrical"):
        _, y = lonlat_to_xy(0.0, 0.0, W, 90, proj)
        assert float(y) == pytest.approx(89 / 2.0, abs=0.5)


def test_positive_lat_is_UP_on_the_image() -> None:
    """y grows downward, so looking up must give a SMALLER y. Getting this
    backwards flips the whole picture and still looks like a panorama."""
    for proj in ("equirect", "cylindrical"):
        _, up = lonlat_to_xy(0.0, 30.0, W, 90, proj)
        _, dn = lonlat_to_xy(0.0, -30.0, W, 90, proj)
        assert float(up) < float(dn)


def test_the_vertical_scale_matches_the_horizontal_one_at_the_horizon() -> None:
    """That equality IS the cylindrical projection — it is what makes the
    result read as a photograph instead of a stretched map."""
    Hc = cyl_height(W, CYL_VFOV_DEG)
    f = cyl_focal(W)
    x1, _ = lonlat_to_xy(1.0, 0.0, W, Hc)
    x0, _ = lonlat_to_xy(0.0, 0.0, W, Hc)
    _, y1 = lonlat_to_xy(0.0, 1.0, W, Hc)
    _, y0 = lonlat_to_xy(0.0, 0.0, W, Hc)
    assert abs(float(x1 - x0)) == pytest.approx(abs(float(y1 - y0)), rel=0.02)
    assert abs(float(x1 - x0)) == pytest.approx(f * math.radians(1.0), rel=0.02)


def test_a_wide_ratio_comes_out_of_the_vertical_fov() -> None:
    """The point of the flattened view: cut the poles, keep the band."""
    assert cyl_height(W, 70.0) < H          # narrower than the 2:1 original
    assert cyl_height(W, 40.0) < cyl_height(W, 90.0)
    assert W / cyl_height(W, 70.0) > 2.0    # wider than 2:1


def test_flattening_keeps_a_vertical_line_vertical() -> None:
    """Verticals stay straight in both projections; if they did not, the
    reprojection would be bending the building."""
    eq = _eq()
    eq[:, W // 2] = 255
    out = to_cylindrical(eq, 70.0)
    bright = np.argwhere(out[:, :, 0] > 100)
    assert bright.size, "the line vanished"
    assert len(set(bright[:, 1].tolist())) == 1, "a vertical line bent"


def test_flattening_keeps_the_horizon_row() -> None:
    eq = _eq()
    eq[H // 2, :] = 255                      # lat 0
    out = to_cylindrical(eq, 70.0)
    rows = np.argwhere(out[:, :, 0] > 100)[:, 0]
    assert abs(int(np.median(rows)) - out.shape[0] // 2) <= 1


def test_flattening_drops_the_poles() -> None:
    """A raw equirect spends its top rows on a smeared ceiling. With a 70 deg
    vertical FOV those directions are simply not in frame."""
    eq = _eq()
    eq[0:2, :] = 255                          # the zenith band
    assert to_cylindrical(eq, 70.0).max() == 0


def test_a_view_pixel_maps_back_to_the_direction_it_came_from() -> None:
    """The round trip that matters: equirect_to_pinhole SAMPLES a crop, and
    this inverts it. If they disagree, every box lands somewhere plausible and
    wrong."""
    for lon in (0.0, 90.0, 180.0, 270.0):
        for u, v in ((320, 240), (10, 10), (630, 470)):
            glon, glat = view_pixel_to_lonlat(u, v, lon, 90.0, 640, 480)
            # rebuild the ray the crop's own sampler would have used
            fx = (640 / 2.0) / math.tan(math.radians(90.0) / 2.0)
            x = (u - 319.5) / fx
            y = (v - 239.5) / fx
            want_lon = lon + math.degrees(math.atan2(x, 1.0))
            want_lat = math.degrees(math.atan2(-y, math.hypot(x, 1.0)))
            assert float(glon) == pytest.approx(want_lon, abs=1e-6)
            assert float(glat) == pytest.approx(want_lat, abs=1e-6)


def test_the_centre_of_a_view_is_that_views_own_bearing() -> None:
    for lon in (0.0, 90.0, 180.0, 270.0):
        glon, glat = view_pixel_to_lonlat(319.5, 239.5, lon, 90.0, 640, 480)
        assert float(glon) == pytest.approx(lon, abs=1e-9)
        assert float(glat) == pytest.approx(0.0, abs=1e-9)


def test_a_box_outline_bows_instead_of_joining_four_corners() -> None:
    """On a panorama the edges of a pinhole rectangle are arcs. Drawing the
    corners straight is visibly wrong at the sides of a wide view — which is
    exactly where boxes sit when the robot looks at something beside it."""
    pts = box_outline([0.02, 0.30, 0.45, 0.70], 0.0, 100.0, 640, 480)
    lats = [p[1] for p in pts[:10]]           # the top edge, left to right
    assert max(lats) - min(lats) > 1.0, "the top edge came back flat"


def test_a_box_outline_is_closed_and_dense() -> None:
    pts = box_outline([0.1, 0.1, 0.9, 0.9], 0.0, 90.0, 640, 480, per_edge=8)
    assert len(pts) == 32
    assert pts[0] == pytest.approx(pts[-1], abs=1.0)


def test_a_shape_across_the_seam_is_split_not_barred() -> None:
    """A box behind the robot has points at both edges of the image. One path
    through them draws a bar straight across the picture."""
    xy = [(250.0, 10.0), (254.0, 10.0), (2.0, 10.0), (6.0, 10.0)]
    runs = split_wrap(xy, 256)
    assert len(runs) == 2 and len(runs[0]) == 2 and len(runs[1]) == 2


def test_a_shape_that_does_not_wrap_is_left_alone() -> None:
    xy = [(10.0, 5.0), (20.0, 5.0), (30.0, 9.0)]
    assert split_wrap(xy, 256) == [xy]


def test_the_flattened_view_agrees_with_a_pinhole_crop_at_the_centre() -> None:
    """Both come from the same sphere, so the pixel dead ahead must be the
    same pixel. This is the check that catches a half-pixel or sign slip in
    one of the two samplers."""
    rng = np.random.default_rng(0)
    eq = rng.integers(0, 255, (128, 256, 3), dtype=np.uint8)
    cyl = to_cylindrical(eq, 70.0)
    crop = equirect_to_pinhole(eq, 0.0, 64, 48, hfov_deg=30.0)
    a = cyl[cyl.shape[0] // 2, cyl.shape[1] // 2]
    b = crop[24, 32]
    assert np.array_equal(a, b)
