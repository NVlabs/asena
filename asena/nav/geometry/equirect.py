"""Equirectangular -> pinhole reprojection (pure numpy).

The Ricoh Theta X publishes a 1920x960 equirectangular JPEG; the agent's
observation contract wants N perspective views at arbitrary yaw. This module
is the geometry core of the facade's RealObs client — no cv2, unit-testable
offline against synthetic panoramas.

Conventions: the equirectangular image spans longitude [-pi, +pi] left->right
with lon=0 at the horizontal center (camera/body forward) and latitude
[+pi/2, -pi/2] top->bottom. `yaw_rad` rotates the virtual camera LEFT
(CCW, math-positive) — callers converting from the
`yaw_right_deg` convention (positive = image right) negate first.
"""
from __future__ import annotations

import math

import numpy as np


def equirect_to_pinhole(eq: np.ndarray, yaw_rad: float, out_w: int = 640,
                        out_h: int = 480, hfov_deg: float = 78.0,
                        pitch_rad: float = 0.0, interp: str = "nearest") -> np.ndarray:
    """Sample a pinhole view (out_h, out_w, C) from an equirect image.

    Fully vectorised. hfov sets the horizontal field of view; the vertical
    fov follows from the aspect ratio (square pixels): fy = fx.

    ``interp``: "nearest" (the default, ~10 ms at 640x480) or "bilinear"
    (~4x the gathers). Bilinear adds no information, but a close-up
    UPSAMPLES the pano 2-3x and nearest-neighbour renders each source pixel
    as a hard block, which hurts letter recognition more than a smooth blur
    does — measured on the robot (close-up crops at 1-1.5 m).
    """
    h, w = eq.shape[:2]
    fx = (out_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    cx, cy = (out_w - 1) / 2.0, (out_h - 1) / 2.0
    u, v = np.meshgrid(np.arange(out_w, dtype=np.float64),
                       np.arange(out_h, dtype=np.float64))
    # camera-frame ray: +z forward, +x right, +y down
    x = (u - cx) / fx
    y = (v - cy) / fx
    z = np.ones_like(x)
    n = np.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    # pitch (about camera x): +pitch looks UP
    if pitch_rad:
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        y, z = y * cp - z * sp, y * sp + z * cp
    # yaw (about world up = -y in this x-right/y-down frame): +yaw looks LEFT
    cyw, syw = math.cos(yaw_rad), math.sin(yaw_rad)
    xw = x * cyw - z * syw
    zw = x * syw + z * cyw
    lon = np.arctan2(xw, zw)          # 0 = forward, + = right in the panorama
    lat = np.arcsin(np.clip(-y, -1.0, 1.0))
    eu = (lon / (2.0 * math.pi) + 0.5) * (w - 1)
    ev = (0.5 - lat / math.pi) * (h - 1)
    if interp == "bilinear":
        u0 = np.floor(eu).astype(np.int64)
        v0 = np.floor(ev).astype(np.int64)
        fu = (eu - u0)[..., None]
        fv = (ev - v0)[..., None]
        u1 = (u0 + 1) % w                       # longitude wraps
        u0 = np.clip(u0, 0, w - 1)
        v1 = np.clip(v0 + 1, 0, h - 1)          # latitude clamps at the poles
        v0 = np.clip(v0, 0, h - 1)
        top = eq[v0, u0] * (1.0 - fu) + eq[v0, u1] * fu
        bot = eq[v1, u0] * (1.0 - fu) + eq[v1, u1] * fu
        out = top * (1.0 - fv) + bot * fv
        if np.issubdtype(eq.dtype, np.integer):
            return np.rint(out).astype(eq.dtype)
        return out
    ui = np.clip(np.rint(eu), 0, w - 1).astype(np.int64)
    vi = np.clip(np.rint(ev), 0, h - 1).astype(np.int64)
    return eq[vi, ui]


def pinhole_ray_to_yaw_pitch(u: float, v: float, hfov_deg: float,
                             out_w: int = 640, out_h: int = 480,
                             view_yaw_right_deg: float = 0.0
                             ) -> tuple[float, float]:
    """Fraction pixel (u, v) in a level pinhole view -> (yaw_right_deg,
    pitch_deg) of that pixel's ray.

    The single (view, u, v) -> pointing conversion, so a close-up can be
    re-rendered as a native crop AT the pointed ray instead of upscaling the
    delivered JPEG. Exact inverse of equirect_to_pinhole's ray math.

    u, v in [0, 1] (the pointing convention: left->right,
    top->bottom); +yaw_right = image right (the yaw_right_deg convention);
    +pitch = up (equirect_to_pinhole's pitch_rad convention).
    """
    fx = (out_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    x = (float(u) * (out_w - 1) - (out_w - 1) / 2.0) / fx
    y = (float(v) * (out_h - 1) - (out_h - 1) / 2.0) / fx
    yaw_off = math.degrees(math.atan(x))                    # + = right
    pitch = -math.degrees(math.atan2(y, math.sqrt(1.0 + x * x)))  # y down
    return (view_yaw_right_deg + yaw_off) % 360.0, pitch


def pinhole_intrinsics(out_w: int = 640, out_h: int = 480,
                       hfov_deg: float = 78.0) -> dict:
    """Intrinsics dict for equirect_to_pinhole crops (facade schema)."""
    fx = (out_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return {"width": out_w, "height": out_h, "fx": round(fx, 2),
            "fy": round(fx, 2), "cx": (out_w - 1) / 2.0, "cy": (out_h - 1) / 2.0,
            "hfov_deg": hfov_deg, "camera": "theta_x_equirect_crop"}


# --- cardinal-view contract (surround sensing on the robot) ---
#
# The Theta X equirect is the robot's surround RGB sensor; we post-process it
# into four named perspective views. GEOMETRIC order (front first, index 0) so
# the index keys are stable. yaw_right_deg is positive = clockwise/right;
# equirect_to_pinhole wants math-positive-LEFT yaw, so we pass
# -radians(yaw_right).
CARDINALS: tuple[tuple[str, float], ...] = (
    ("front", 0.0), ("right", 90.0), ("back", 180.0), ("left", 270.0))
# How the four views are laid out for a human (agent prompt / web UI) — a pure
# presentation reorder that must NOT touch the geometric index / yaw_right_deg.
DISPLAY_ORDER: tuple[str, ...] = ("left", "front", "right", "back")
_CARDINAL_BY_YAW: dict[int, str] = {int(y) % 360: n for n, y in CARDINALS}


def cardinal_name(yaw_right_deg: float) -> str | None:
    """Cardinal name (front/right/back/left) for an exact quarter-turn yaw, else
    None: one naming rule for every view."""
    return _CARDINAL_BY_YAW.get(round(float(yaw_right_deg)) % 360)


def equirect_to_cardinals(eq: np.ndarray, hfov_deg: float = 120.0,
                          out_w: int = 640, out_h: int = 480) -> list[dict]:
    """Post-process one equirect frame into the four named cardinal views.

    Returns ``[{name, index, yaw_right_deg, rgb(np.uint8 HxWx3)}...]`` in
    GEOMETRIC order (front=index 0, then right/back/left), default hfov 120°.
    Callers reorder for display via ``DISPLAY_ORDER``.
    """
    views = []
    for idx, (name, yaw_right) in enumerate(CARDINALS):
        img = equirect_to_pinhole(eq, -math.radians(yaw_right), out_w, out_h,
                                  hfov_deg=hfov_deg)
        views.append({"name": name, "index": idx,
                      "yaw_right_deg": round(float(yaw_right), 1), "rgb": img})
    return views
