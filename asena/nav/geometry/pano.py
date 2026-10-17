"""Panorama projections, and where a detection lands on one.

Two problems that share their arithmetic.

FIRST, an equirectangular frame shown raw is a bad picture to look at. It is
the honest storage format — every direction gets equal pixels — but latitude
is linear in y, so the ceiling and the floor are smeared across the full width
while the band you actually care about is squeezed into the middle third. The
CYLINDRICAL projection fixes that by making the vertical scale match the
horizontal one at the horizon (y proportional to tan(lat) rather than to lat),
and by cutting the poles off entirely with a vertical FOV. Verticals stay
straight in both; what changes is that things stop being stretched.

SECOND, YOLO's boxes are normalised to a CARDINAL VIEW — a pinhole crop — not
to the panorama, so they cannot simply be scaled onto one. A rectangle in a
pinhole view is not a rectangle on a panorama: its edges are great-circle arcs
that bow. Sampling each edge and projecting the samples draws the shape the
box actually is, and is the only way to get it right near the frame edges
where the bowing is largest.

Pure numpy. Conventions follow ``equirect.py``: lon 0 = forward = the centre
column, positive to the RIGHT; lat positive UP.
"""

from __future__ import annotations

import math

import numpy as np

#: Vertical field of view for the flattened view. 70 deg keeps a standing
#: person's head and the floor a couple of metres ahead, which is the band a
#: navigation operator reads, and drops the ceiling smear that makes a raw
#: equirect look like a fisheye accident.
CYL_VFOV_DEG = 70.0


def cyl_focal(width_px: int) -> float:
    """Pixels per radian at the horizon — the scale the projection matches.

    A full turn spans the width, so the horizontal scale is width/2pi. Using
    the same number vertically is exactly what makes the result look like a
    photograph rather than a stretched map.
    """
    return float(width_px) / (2.0 * math.pi)


def cyl_height(width_px: int, vfov_deg: float = CYL_VFOV_DEG) -> int:
    """Output height for a cylindrical panorama of this width and vertical FOV."""
    f = cyl_focal(width_px)
    return max(2, int(round(2.0 * f * math.tan(math.radians(vfov_deg) / 2.0))))


def lonlat_to_xy(lon_deg, lat_deg, width_px: int, height_px: int,
                 proj: str = "cylindrical", vfov_deg: float = CYL_VFOV_DEG):
    """(lon, lat) in degrees -> pixel (x, y) in the chosen projection.

    Works on scalars or arrays. x wraps: a lon of +200 and one of -160 are the
    same direction and land on the same column.
    """
    lon = (np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0
    lat = np.asarray(lat_deg, dtype=np.float64)
    x = (lon / 360.0 + 0.5) * (width_px - 1)
    if proj == "equirect":
        y = (0.5 - lat / 180.0) * (height_px - 1)
    else:
        f = cyl_focal(width_px)
        # Clamp just below +-90 so tan cannot blow up on a ray that is exactly
        # vertical; such a ray is outside any sane vfov anyway and will be
        # clipped by the caller.
        t = np.tan(np.clip(np.radians(lat), -1.5533, 1.5533))
        y = (height_px - 1) / 2.0 - f * t
    return x, y


def to_cylindrical(eq: np.ndarray, vfov_deg: float = CYL_VFOV_DEG,
                   out_w: int | None = None) -> np.ndarray:
    """Equirect -> cylindrical panorama, nearest-neighbour and vectorised.

    The output keeps the input's horizontal scale by default, so nothing is
    resampled sideways and the only change is vertical.
    """
    h, w = eq.shape[:2]
    W = int(out_w or w)
    H = cyl_height(W, vfov_deg)
    f = cyl_focal(W)
    ys = (H - 1) / 2.0 - np.arange(H, dtype=np.float64)
    lat = np.arctan2(ys, f)                       # radians, + is up
    lon = (np.arange(W, dtype=np.float64) / (W - 1) - 0.5) * 2.0 * math.pi
    eu = np.clip(np.rint((lon / (2.0 * math.pi) + 0.5) * (w - 1)),
                 0, w - 1).astype(np.int64)
    ev = np.clip(np.rint((0.5 - lat / math.pi) * (h - 1)),
                 0, h - 1).astype(np.int64)
    return eq[ev[:, None], eu[None, :]]


def view_pixel_to_lonlat(u: float, v: float, view_lon_deg: float,
                         hfov_deg: float, out_w: int, out_h: int):
    """A pixel in a cardinal crop -> the direction it looks, in degrees.

    Inverse of ``equirect.equirect_to_pinhole`` for the yaw-only case: the
    crop is a pinhole at ``view_lon_deg`` with square pixels, so fy = fx and
    the vertical FOV follows from the aspect ratio.
    """
    fx = (out_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    x = (np.asarray(u, dtype=np.float64) - (out_w - 1) / 2.0) / fx
    y = (np.asarray(v, dtype=np.float64) - (out_h - 1) / 2.0) / fx
    lon = view_lon_deg + np.degrees(np.arctan2(x, 1.0))
    lat = np.degrees(np.arctan2(-y, np.hypot(x, 1.0)))
    return lon, lat


def box_outline(box, view_lon_deg: float, hfov_deg: float,
                out_w: int = 640, out_h: int = 480, per_edge: int = 10):
    """A view-normalised [x0,y0,x1,y1] -> the panorama polyline it traces.

    Returns [(lon, lat), ...] closed. SAMPLED, not four corners: on a
    panorama the edges of a pinhole rectangle are arcs, and joining the
    corners with straight lines draws a shape the detector never claimed —
    visibly wrong at the sides of a wide view, which is exactly where boxes
    end up when the robot is looking at something beside it.
    """
    x0, y0, x1, y1 = (float(v) for v in list(box)[:4])
    px0, px1 = x0 * (out_w - 1), x1 * (out_w - 1)
    py0, py1 = y0 * (out_h - 1), y1 * (out_h - 1)
    n = max(2, int(per_edge))
    us, vs = [], []
    for a, b, fixed, horiz in ((px0, px1, py0, True), (py0, py1, px1, False),
                               (px1, px0, py1, True), (py1, py0, px0, False)):
        t = np.linspace(a, b, n)
        if horiz:
            us.append(t); vs.append(np.full(n, fixed))
        else:
            us.append(np.full(n, fixed)); vs.append(t)
    u = np.concatenate(us)
    v = np.concatenate(vs)
    lon, lat = view_pixel_to_lonlat(u, v, view_lon_deg, hfov_deg, out_w, out_h)
    return list(zip(np.asarray(lon).tolist(), np.asarray(lat).tolist()))


def split_wrap(xy, width_px: int):
    """Break a polyline where it crosses the panorama seam.

    A shape straddling the back of the robot has points at both edges of the
    image; drawn as one path it becomes a bar straight across the picture.
    """
    runs, cur = [], []
    for i, (x, y) in enumerate(xy):
        if cur and abs(x - cur[-1][0]) > width_px / 2.0:
            runs.append(cur)
            cur = []
        cur.append((x, y))
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) > 1]
