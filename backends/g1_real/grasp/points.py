#!/usr/bin/env python3
"""A mask in the head camera's image -> the object in torso_link: points, footprint, pose, cloud.

The geometry half of "prompt -> mask -> 3D points" (segment.py is the SAM half). numpy + OpenCV
only, no torch, so it imports anywhere the repo does.

Frames. Everything returned is in torso_link (x forward, y left, z up of the chest, metres),
through the head-OAK calibration's T_torso_cam_optical (p_torso = T @ [p_cam; 1]). Pixels are the
RAW (lens-distorted) 1280x800 CAM_A image; capra.sensors.oak_geometry turns them into rays with
OpenCV's 14-coefficient model, so no lens math is re-derived here. depth_m is metres along the
optical axis, 0 or NaN = none.

    desk_plane      the support plane: its TILT from gravity (pelvis IMU + waist joints + the
                    fixed offset the board showed), its HEIGHT from the stereo points near the
                    object, with the numbers of the first grasp heuristic.
    mask_to_points  the mask's valid-depth points, the object's footprint on the plane, its height,
                    centre, axes and extents, and `method`: which source positioned it.
    object_cloud    a point cloud for a grasp generator: the depth points of a tall object, or a
                    synthetic prism (footprint x height) for a flat one, and it says which.
    scene_cloud     what surrounds the object (the desk, the cup next to it) and the desk the
                    object hides, for collision checks.

WHY TWO SOURCES (measured on seven recorded looks). The stereo
depth is usable on a matte object that stands up (the paper cup: 93-96 % valid, its rim placed
within 1.6 mm look to look) and poor on a flat shiny one: the 2 cm snack bar read anything from
7 to 21 mm above the desk plane, and the stereo's own plane tilts 1.5-3 degrees from gravity. So
a flat object is positioned from its OUTLINE on the desk plane, which needs no depth on the
object at all, and a tall one from its depth points.

THE FOOTPRINT is not the mask dropped on the desk. A camera looking down at 45 degrees sees the
top of the object AND its near side, so the mask on the desk plane is the footprint smeared away
from the camera by height x k, and the mask on the plane lifted to the object's top is the
footprint smeared toward the camera by the same amount (k = horizontal run of the ray per unit of
height, about 0.5 where the bar lay). For an upright prism the footprint is exactly the
intersection of the two (convex footprint: a point in both smears lies between two footprint
points). With the height unknown the footprint is the mask on the desk plane, and the result says
how far that can be off.

    python points.py --look <look> --mask mask.png \
        --calib <look>_calib.json [--height 0.02] [--cloud bar.json]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from capra.sensors import oak_geometry as og  # noqa: E402

__all__ = [
    "PlaneError",
    "depth_points",
    "desk_plane",
    "gravity_up",
    "load_calib",
    "load_look",
    "mask_to_points",
    "object_cloud",
    "on_plane",
    "project",
    "save_cloud",
    "scene_cloud",
    "stereo_plane",
    "waist_R",
]

FRAME = "torso_link"

#: body.json "q" (29 joints, Unitree motor order == MuJoCo hinge order): waist yaw, roll, pitch
WAIST_IDX = (12, 13, 14)

# ---- the desk plane: the first grasp heuristic's numbers, kept as they were -------------
#: what the ChArUco board's plane showed against the IMU's vertical in three looks, torso x and y
TILT_OFFSET = (-0.019, -0.007, 0.0)
STEREO_STEP = 4  # every 4th pixel of the depth image
STEREO_Z_M = (0.25, 1.5)
STEREO_UP_M = (-0.30, 0.20)  # along the model's vertical, from the torso origin
STEREO_X_M = (0.20, 0.70)  # near the robot only: the stereo reads far wood too far (3.6 deg)
STEREO_Y_M = 0.45
STEREO_MIN_POINTS = 500
STEREO_ITERS = 600
STEREO_COS_MIN = 0.94  # a candidate's normal within 20 degrees of the vertical
STEREO_THRESH_M = (0.005, 0.004)  # RANSAC and the first refit at 5 mm, the last refit at 4 mm
NEAR_RADIUS_M = 0.25  # the desk's height comes from the stereo points this close to the object
NEAR_MIN_POINTS = 150
# ---- added to the heuristic: the stereo's own desk surface around the object, as a cross-check
LOCAL_RADIUS_M = 0.12
LOCAL_BAND_M = 0.04  # stereo points this close to the plane are "the desk" (not carpet, not a cup)
LOCAL_MIN_POINTS = 100
LOCAL_DILATE_PX = 10  # the object's mask, grown, is left out of it
LOCAL_WARN_M = 0.008

# ---- the object ----------------------------------------------------------------------------
DEPTH_Z_M = (0.15, 1.5)  # depths outside do not count
ERODE_PX = 2  # depth is sampled this far inside the mask: stereo blurs an object's edge
BELOW_M = 0.03  # a depth point this far under the plane is not the object (carpet past the edge)
ABOVE_M = 0.50  # nor is one this far above it
VOXEL_M = 0.01  # the filter keeps the largest 26-connected set of occupied voxels
MIN_DEPTH_POINTS = 150  # fewer filtered points than this is "not enough valid depth"
#: a glossy white bottle kept 29 % of its mask's depth after the band and cluster filters, and
#: its 2159 points fitted a cylinder fine: 0.30 refused it
MIN_DEPTH_FRAC = 0.20  # of the eroded mask's pixels
#: an object whose depth points reach this far above the plane is positioned from its depth; a
#: flatter one from its outline on the plane (the stereo's noise on the desk is about 1 cm)
TALL_M = 0.04
HEIGHT_WARN_M = 0.008  # a known height and the depth's reading part by more than this: say so
KEPT_WARN_FRAC = 0.9  # a tall object's depth points with more than a tenth filtered out: say so
FOOTPRINT_RES_M = 0.0005  # the footprint's raster
# ---- scene_cloud's desk under the object
UNDER_BAND_M = 0.015  # scene points this close to the plane are the desk
UNDER_GROW_M = 0.01  # the footprint is grown by this: the mask's excluded rim is desk too
UNDER_GRID_M = 0.004


class PlaneError(ValueError):
    """The desk plane could not be measured; the message says which step ran out of points."""


# ---- small helpers -------------------------------------------------------------------------


def _rt(T) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return T[:3, :3], T[:3, 3]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return v / np.linalg.norm(v)


def _plane(plane) -> tuple[np.ndarray, np.ndarray]:
    """(unit normal, a point) from desk_plane's dict, {"n", "c"}, {"n", "d"} or an (n, c) pair."""
    if isinstance(plane, dict):
        n = np.asarray(plane["n"], dtype=np.float64).ravel()
        s = float(np.linalg.norm(n))
        c = plane.get("c")
        c = -float(plane["d"]) / s * (n / s) if c is None else np.asarray(c, dtype=np.float64)
    else:
        n, c = (np.asarray(v, dtype=np.float64).ravel() for v in plane)
        s = float(np.linalg.norm(n))
    if not (np.isfinite(s) and s > 1e-9 and np.isfinite(c).all() and c.size == 3):
        raise ValueError("a plane is a non-zero normal n and a point c (or n . p + d = 0)")
    return n / s, c.ravel()


def _basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane: e1 is the torso's forward (x) laid into it, e2 = n x e1
    (the torso's left), so plane coordinates read like torso x and y."""
    e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    if np.linalg.norm(e1) < 1e-6:  # a wall facing the robot: use the torso's left instead
        e1 = np.array([0.0, 1.0, 0.0]) - n[1] * n
    e1 = e1 / np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def waist_R(waist) -> np.ndarray:
    """R_pelvis<-torso from the waist joints (yaw, roll, pitch) in radians: Rz(yaw) Rx(roll)
    Ry(pitch), the order of Menagerie's g1.xml chain pelvis -> waist_yaw_link -> waist_roll_link
    -> torso_link (no fixed rotations between them). Equals upper_body.torso_frame(q17)["R"] to its
    6 decimals (checked on seven looks) without needing mujoco."""
    y, r, p = (float(v) for v in np.asarray(waist, dtype=np.float64).ravel()[:3])
    cy, sy, cr, sr, cp, sp = (
        math.cos(y),
        math.sin(y),
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
    )
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return Rz @ Rx @ Ry


def gravity_up(waist, rpy=None) -> np.ndarray:
    """The world's up in torso_link (unit 3,): the waist joints (yaw, roll, pitch) carry the torso
    on the pelvis, the pelvis IMU's (roll, pitch, yaw) tilts the pelvis in the world (its yaw does
    not matter). rpy=None assumes a level pelvis (the model's vertical)."""
    up_pelvis = np.array([0.0, 0.0, 1.0])
    if rpy is not None:
        r, p = (float(v) for v in np.asarray(rpy, dtype=np.float64).ravel()[:2])
        Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
        up_pelvis = (Ry @ Rx).T @ up_pelvis
    return _unit(waist_R(waist).T @ up_pelvis)


def rays_torso(uv, K, dist, T_torso_cam) -> tuple[np.ndarray, np.ndarray]:
    """Raw pixels (N, 2) -> (rays (N, 3) in torso_link, the camera centre (3,)). A ray is scaled so
    its component along the optical axis is 1: the point seen at depth z is centre + z * ray.
    NaN rows where a pixel has no ray."""
    R, t = _rt(T_torso_cam)
    r = og.pixel_ray(np.asarray(uv, dtype=np.float64).reshape(-1, 2), K, dist)
    return r @ R.T, t


def on_plane(uv, K, dist, T_torso_cam, plane, lift: float = 0.0) -> np.ndarray:
    """Where the rays of raw pixels (N, 2) meet the plane raised by `lift` along its normal:
    (N, 3) torso points, NaN where a ray has none (no ray, parallel, or behind the camera)."""
    n, c = _plane(plane)
    rays, o = rays_torso(uv, K, dist, T_torso_cam)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = ((c + lift * n - o) @ n) / (rays @ n)
    pts = o + rays * s[:, None]
    pts[~(np.isfinite(s) & (s > 0))] = np.nan
    return pts


def project(p_torso, K, dist, T_torso_cam) -> np.ndarray:
    """Torso points (N, 3) -> raw pixels (N, 2); NaN for a point behind the camera."""
    R, t = _rt(T_torso_cam)
    pc = (np.asarray(p_torso, dtype=np.float64).reshape(-1, 3) - t) @ R
    uv, _ = og.project(pc, K, dist)
    uv = np.array(uv, dtype=np.float64)
    uv[~(pc[:, 2] > 1e-6)] = np.nan
    return uv


def _same_lens(K, dist, K_depth, dist_depth) -> bool:
    return K_depth is None or (
        np.allclose(K_depth, K) and np.allclose(og.pad_dist(dist_depth), og.pad_dist(dist))
    )


def depth_points(uv, depth_m, K, dist, T_torso_cam, K_depth=None, dist_depth=None, z_m=DEPTH_Z_M):
    """(points (M, 3) torso, keep (N,) bool): the pixels of uv (N, 2, integer colour pixels) that
    have a valid depth (z_m[0] < z < z_m[1]), as torso points. The depth image is read at the
    colour pixel itself when it shares the colour frame's lens (geometry 'raw', aligned: K_depth
    and dist_depth None or equal), else at og.to_depth_pixel's nearest pixel."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    H, W = depth_m.shape
    same = _same_lens(K, dist, K_depth, dist_depth)
    rays = og.pixel_ray(uv, K, dist)
    duv = uv if same else og.to_depth_pixel(uv, K, dist, K_depth, dist_depth)
    with np.errstate(invalid="ignore"):
        iu, iv = np.floor(duv[:, 0] + 0.5), np.floor(duv[:, 1] + 0.5)
    inside = np.isfinite(iu) & np.isfinite(iv) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
    z = np.full(len(uv), np.nan)
    z[inside] = depth_m[iv[inside].astype(int), iu[inside].astype(int)]
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(z) & (z > z_m[0]) & (z < z_m[1]) & np.isfinite(rays).all(axis=1)
    R, t = _rt(T_torso_cam)
    return (rays[keep] * z[keep][:, None]) @ R.T + t, keep


# ---- the desk plane ------------------------------------------------------------------------


def stereo_plane(
    depth_m,
    K,
    dist,
    T_torso_cam,
    up,
    near_x: float = STEREO_X_M[1],
    seed: int = 0,
    K_depth=None,
    dist_depth=None,
):
    """The desk as the dominant plane of the stereo depth near waist height: RANSAC at 5 mm over
    every 4th pixel that lies in a box ahead of the torso, then two refits (5 mm, 4 mm). `up` is
    the vertical in the torso frame that limits the box and the normal (within 20 degrees).
    Returns {n, c, inliers (M, 3), n_points, rms_mm} or None with fewer than 500 points in the box
    or no level candidate. Deterministic for a seed. The first grasp heuristic's stereo plane.
    ("_every" and "_every_uv" are every valid depth point of the grid and its pixel, for
    desk_plane's cross-check.)"""
    depth_m = np.asarray(depth_m)
    H, W = depth_m.shape
    up = _unit(up)
    vv, uu = np.mgrid[0:H:STEREO_STEP, 0:W:STEREO_STEP]
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    pts, keep = depth_points(uv, depth_m, K, dist, T_torso_cam, K_depth, dist_depth, STEREO_Z_M)
    every, every_uv = pts, uv[keep]
    h = pts @ up
    pts = pts[
        (h > STEREO_UP_M[0])
        & (h < STEREO_UP_M[1])
        & (pts[:, 0] > STEREO_X_M[0])
        & (pts[:, 0] < near_x)
        & (np.abs(pts[:, 1]) < STEREO_Y_M)
    ]
    if len(pts) < STEREO_MIN_POINTS:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(STEREO_ITERS):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            continue
        n = n / ln
        if n @ up < 0:
            n = -n
        if n @ up < STEREO_COS_MIN:
            continue
        inl = np.abs((pts - a) @ n) < STEREO_THRESH_M[0]
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), n, a, inl)
    if best is None:
        return None
    for thr in STEREO_THRESH_M:
        inl = best[3]
        c = pts[inl].mean(axis=0)
        n = np.linalg.svd(pts[inl] - c, full_matrices=False)[2][2]
        if n @ up < 0:
            n = -n
        inl = np.abs((pts - c) @ n) < thr
        best = (int(inl.sum()), n, c, inl)
    count, n, c, inl = best
    return {
        "n": n,
        "c": c,
        "inliers": pts[inl],
        "n_points": int(len(pts)),
        "rms_mm": float(np.sqrt(np.mean(((pts[inl] - c) @ n) ** 2)) * 1000.0),
        "_every": every,
        "_every_uv": every_uv,
    }


def _anchor(near, K, dist, T_torso_cam, plane) -> np.ndarray | None:
    """`near` as a torso point: a point (3,) is itself, a pixel (u, v) or a mask (H, W) is where
    it (the mask's pixels, by their median) meets `plane`."""
    if near is None:
        return None
    a = np.asarray(near)
    if a.ndim == 2 and a.size > 3:
        vs, us = np.nonzero(a)
        if len(us) == 0:
            raise ValueError("near: the mask is empty")
        step = max(1, len(us) // 2000)
        P = on_plane(np.stack([us, vs], axis=1)[::step], K, dist, T_torso_cam, plane)
        P = P[np.isfinite(P).all(axis=1)]
        if len(P) == 0:
            raise PlaneError("near: no pixel of the mask looks at the desk")
        return np.median(P, axis=0)
    a = a.astype(np.float64).ravel()
    if a.size == 3:
        return a
    if a.size == 2:
        p = on_plane(a.reshape(1, 2), K, dist, T_torso_cam, plane)[0]
        if not np.isfinite(p).all():
            raise PlaneError("near: that pixel does not look at the desk")
        return p
    raise ValueError("near is a mask (H, W), a pixel (u, v) or a torso point (x, y, z)")


def desk_plane(
    depth_m,
    K,
    dist,
    T_torso_cam,
    waist,
    rpy,
    near=None,
    *,
    tilt_offset=TILT_OFFSET,
    near_x: float = STEREO_X_M[1],
    radius_m: float = NEAR_RADIUS_M,
    height: str = "inliers",
    K_depth=None,
    dist_depth=None,
    seed: int = 0,
) -> dict:
    """The desk under an object, in torso_link, with no board in view: "gravity (tilt) + stereo
    near the object (height)", with the numbers of the first grasp heuristic.

    TILT: the desk is level, so its normal is gravity's up in the torso frame — the pelvis IMU's
    roll and pitch (`rpy`, radians) carried through the waist joints (`waist` = yaw, roll, pitch;
    body["q"][12:15]) — plus `tilt_offset`, what the board's plane showed against that vertical
    in three looks (-0.019 in x, -0.007 in y; it absorbs the IMU's and the camera mount's small
    misalignments). The stereo plane is NOT used for tilt: it is 3-4 degrees off.
    HEIGHT: the median, along that normal, of the stereo plane's inliers within `radius_m`
    (25 cm, measured in torso x-y) of `near` — the object's mask (H, W), a pixel (u, v) or a torso
    point; None takes every inlier.

    CROSS-CHECK (not in the heuristic): local_mm is where the stereo's OWN desk surface right
    around the object sits against the returned plane — the median height of every valid depth
    point within 12 cm of `near` (the mask itself left out, grown 10 px) that is within 4 cm of
    the plane. The inliers above follow one plane fitted over the whole near desk, and that fit
    moves between looks (its tilt against gravity ran from 1.5 to 3 degrees on one desk), so
    the two can part by a centimetre. Measured on seven looks of one desk, each height carried
    to the floor through the measured legs (full-body FK): the plane's height ranged over 18 mm
    at the bar and 21 mm at the cup, the local surface over 4 mm and 9 mm — while the cup's rim,
    by the same stereo and FK, stayed within 1.6 mm. But the local surface is not the truth
    either: it read 8 mm lower at the cup than at the bar 20 cm beside it (the stereo field's own
    tilt; the wood's grain runs along the stereo baseline, which is where stereo is weakest).
    Only the board is ground truth. `warn` says so when the two part by more than 8 mm.
    height="local" returns the plane AT that local surface instead (then local_mm is 0 and
    inliers_mm says where the heuristic's plane would have been): for an A/B against the
    board, not a validated replacement.

    Returns {n (unit, up), c (a point of the plane near the object), d (n . p + d = 0), source,
    up (gravity's up before the offset), anchor (`near` as a torso point), n_near, spread_mm (half
    the 16-84 % spread of the inliers' heights), local_mm, inliers_mm, n_local, warn (str or
    None), tilt_vs_stereo_deg, stereo {n, c, n_inliers, n_points, rms_mm}}. Raises PlaneError when
    the stereo shows no desk (fewer than 500 depth points in the box ahead, no level plane) or
    fewer than 150 inliers lie near the object."""
    if height not in ("inliers", "local"):
        raise ValueError("height is 'inliers' (the heuristic's) or 'local'")
    depth_m = np.asarray(depth_m, dtype=np.float64)
    sp = stereo_plane(
        depth_m, K, dist, T_torso_cam, gravity_up(waist), near_x, seed, K_depth, dist_depth
    )
    if sp is None:
        raise PlaneError(
            "no desk in the stereo depth: fewer than 500 depth points in the box ahead of the "
            "torso, or no plane within 20 degrees of level"
        )
    up = gravity_up(waist, rpy)
    n = _unit(up + np.asarray(tilt_offset, dtype=np.float64))
    P = sp["inliers"]
    anchor = _anchor(near, K, dist, T_torso_cam, (sp["n"], sp["c"]))
    if anchor is not None:
        P = P[np.linalg.norm((P - anchor)[:, :2], axis=1) < radius_m]
    if len(P) < NEAR_MIN_POINTS:
        raise PlaneError(
            f"only {len(P)} stereo points on the desk within {radius_m * 100:.0f} cm of the object"
        )
    h = P @ n
    h0 = float(np.median(h))
    c = P.mean(axis=0)
    c = c + n * (h0 - float(c @ n))
    source = "gravity (tilt) + stereo near the object (height)"

    # the stereo's own surface right around the object, against that plane
    local_mm = n_local = None
    inliers_mm = 0.0
    warn = None
    if anchor is not None:
        E, E_uv = sp["_every"], sp["_every_uv"]
        sel = np.linalg.norm((E - anchor)[:, :2], axis=1) < LOCAL_RADIUS_M
        mask = np.asarray(near)
        if mask.ndim == 2 and mask.size > 3:
            grown = cv2.dilate(
                np.ascontiguousarray(mask, dtype=np.uint8),
                np.ones((3, 3), np.uint8),
                iterations=LOCAL_DILATE_PX,
            )
            sel &= grown[E_uv[:, 1], E_uv[:, 0]] == 0
        hl = (E[sel] - c) @ n
        hl = hl[np.abs(hl) < LOCAL_BAND_M]
        n_local = int(len(hl))
        if n_local >= LOCAL_MIN_POINTS:
            local_mm = float(np.median(hl)) * 1000.0
            if height == "local":
                c = c + n * (local_mm / 1000.0)
                inliers_mm, local_mm = -local_mm, 0.0
                source = "gravity (tilt) + the stereo surface within 12 cm of the object (height)"
            elif abs(local_mm) > LOCAL_WARN_M * 1000.0:
                warn = (
                    f"the stereo's desk surface around the object is {local_mm:+.0f} mm from "
                    "this plane: its height here is uncertain by about that much (check a known "
                    "object's height against it, or lay the board down)"
                )
    if height == "local" and local_mm is None:
        raise PlaneError(
            f"only {n_local or 0} stereo points on the desk within "
            f"{LOCAL_RADIUS_M * 100:.0f} cm of the object (height='local' needs `near`)"
        )
    return {
        "n": n,
        "c": c,
        "d": -float(n @ c),
        "source": source,
        "up": up,
        "anchor": anchor,
        "n_near": int(len(P)),
        "spread_mm": float(np.percentile(h, 84) - np.percentile(h, 16)) / 2 * 1000.0,
        "local_mm": local_mm,
        "inliers_mm": inliers_mm,
        "n_local": n_local,
        "warn": warn,
        "tilt_vs_stereo_deg": math.degrees(math.acos(min(1.0, float(n @ sp["n"])))),
        "stereo": {
            "n": sp["n"],
            "c": sp["c"],
            "n_inliers": int(len(sp["inliers"])),
            "n_points": sp["n_points"],
            "rms_mm": sp["rms_mm"],
        },
    }


# ---- the object ----------------------------------------------------------------------------


def _largest_cluster(P: np.ndarray, voxel: float) -> np.ndarray:
    """(N,) bool: the points in the largest 26-connected set of occupied voxels. It drops what a
    mask's rim drags in — the desk behind the object, the carpet past the desk's edge, a stereo
    flyer between the two — without assuming a shape."""
    if len(P) == 0:
        return np.zeros(0, dtype=bool)
    keys = np.floor(P / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    uniq, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    index = {int(k): i for i, k in enumerate(uniq)}
    ux, uy, uz = uniq // (dims[1] * dims[2]), (uniq // dims[2]) % dims[1], uniq % dims[2]
    steps = [
        (a, b, c)
        for a in (-1, 0, 1)
        for b in (-1, 0, 1)
        for c in (-1, 0, 1)
        if (a, b, c) != (0, 0, 0)
    ]
    label = np.full(len(uniq), -1, dtype=np.int64)
    n_labels = 0
    for seed in range(len(uniq)):
        if label[seed] >= 0:
            continue
        label[seed] = n_labels
        stack = [seed]
        while stack:
            i = stack.pop()
            x, y, z = int(ux[i]), int(uy[i]), int(uz[i])
            for a, b, c in steps:
                xx, yy, zz = x + a, y + b, z + c
                if not (0 <= xx < dims[0] and 0 <= yy < dims[1] and 0 <= zz < dims[2]):
                    continue
                j = index.get(int((xx * dims[1] + yy) * dims[2] + zz))
                if j is not None and label[j] < 0:
                    label[j] = n_labels
                    stack.append(j)
        n_labels += 1
    sizes = np.bincount(label, weights=counts, minlength=n_labels)
    return label[inv.ravel()] == int(np.argmax(sizes))


def _outline(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """(the external contour (N, 2) of the mask's largest 8-connected component in pixels, the
    share of the mask's pixels that component holds)."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = np.ascontiguousarray(lab == i, dtype=np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=len)
    return c.reshape(-1, 2).astype(np.float64), float(stats[i, cv2.CC_STAT_AREA]) / float(m.sum())


def _raster(polys: list[np.ndarray], res: float):
    """Polygons in plane coordinates (each (N, 2)) filled on one grid: (rasters, origin (2,),
    res). Cell (row i, column j) is the plane point origin + (j, i) * res. The grid spans the
    LAST polygon (the others are clipped to it: only their overlap with it is ever used), and
    coarsens until its longer side is at most 4000 cells."""
    lo = polys[-1].min(axis=0)
    span = polys[-1].max(axis=0) - lo
    while max(span) / res > 4000:
        res *= 2.0
    lo = lo - 2.0 * res
    size = np.ceil(span / res).astype(int) + 5
    out = []
    for p in polys:
        img = np.zeros((int(size[1]), int(size[0])), dtype=np.uint8)
        cells = np.clip(np.round((p - lo) / res), -1e6, 1e6).astype(np.int32)
        cv2.fillPoly(img, [cells], 1)
        out.append(img)
    return out, lo, res


def _pca2(ab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean (2,), long axis (2,), short axis (2,)) of plane points (N, 2)."""
    mean = ab.mean(axis=0)
    w, V = np.linalg.eigh(np.cov((ab - mean).T))
    return mean, V[:, 1], V[:, 0]


def _box2(ab: np.ndarray, pct: float):
    """The oriented box of plane points (N, 2): (centre (2,), long axis, short axis, length,
    width), its sides at the pct and 100 - pct percentiles along the principal axes."""
    mean, a_long, a_short = _pca2(ab)
    pl, ps = (ab - mean) @ a_long, (ab - mean) @ a_short
    l0, l1 = np.percentile(pl, [pct, 100.0 - pct])
    s0, s1 = np.percentile(ps, [pct, 100.0 - pct])
    centre = mean + a_long * (l0 + l1) / 2.0 + a_short * (s0 + s1) / 2.0
    return centre, a_long, a_short, float(l1 - l0), float(s1 - s0)


def _pose(centre2, a_long2, length, width, height, n, c, e1, e2) -> dict:
    """The fit both sources report: the oriented box of an object resting on the plane."""
    a1 = a_long2[0] * e1 + a_long2[1] * e2
    if a1[0] > 0:  # the long axis points back toward the robot
        a1 = -a1
    a2 = np.cross(n, a1)
    base = c + centre2[0] * e1 + centre2[1] * e2
    h = float(height or 0.0)
    top = base + n * h
    return {
        "centroid": base + n * (h / 2.0),
        "top_centre": top,
        "base_centre": base,
        "axes": np.stack([a1, a2, n]),
        "extents": np.array([length, width, h]),
        "near_end": top + a1 * (length / 2.0),
        "far_end": top - a1 * (length / 2.0),
        "elongation": float(length / max(width, 1e-9)),
    }


def _fit_outline(mask, K, dist, T_torso_cam, n, c, height, res=FOOTPRINT_RES_M) -> dict | None:
    """The object from its OUTLINE on the plane (no depth on the object needed): the footprint is
    the mask's outline on the plane, intersected — when the height is known — with the outline on
    the plane lifted to the object's top and dropped back (the module docstring says why). None
    when the outline does not look at the plane."""
    outline, share = _outline(mask)
    e1, e2 = _basis(n)

    def to2d(P):
        P = P[np.isfinite(P).all(axis=1)]
        return np.stack([(P - c) @ e1, (P - c) @ e2], axis=1)

    polys = [to2d(on_plane(outline, K, dist, T_torso_cam, (n, c), 0.0))]
    lifted = bool(height) and height > 0
    if lifted:
        polys.append(to2d(on_plane(outline, K, dist, T_torso_cam, (n, c), float(height))))
    if any(len(p) < 3 for p in polys):
        return None
    rasters, lo, res = _raster(polys, res)
    F = rasters[0] & rasters[1] if lifted else rasters[0]
    empty = not F.any()
    if empty:  # a height too large for this outline: fall back to the mask on the plane
        F = rasters[0]
    vs, us = np.nonzero(F)
    ab = lo + np.stack([us, vs], axis=1) * res
    centre2, a_long, a_short, length, width = _box2(ab, 0.5)
    fit = _pose(
        centre2, a_long, length + res, width + res, height if not empty else 0.0, n, c, e1, e2
    )
    contours, _ = cv2.findContours(F, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    poly = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
    poly2 = lo + poly.astype(np.float64) * res
    x, y = poly2[:, 0], poly2[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:  # counter-clockwise seen from above
        poly2 = poly2[::-1]
    # how far the footprint moves per metre of height error: the ray's run along the plane per
    # unit of drop, at the object
    o = _rt(T_torso_cam)[1]
    ray = fit["base_centre"] - o
    drop = abs(float(ray @ n))
    fit.update(
        {
            "footprint": c + poly2[:, :1] * e1 + poly2[:, 1:2] * e2,
            "area_m2": float(F.sum()) * res * res,
            "height_m": None if height is None else float(height),
            "lifted": lifted and not empty,
            "shift_per_height": float(np.linalg.norm(ray - (ray @ n) * n) / max(drop, 1e-9)),
            "mask_share": share,
            "_poly2": poly2,
        }
    )
    return fit


def _fit_depth(P: np.ndarray, n, c, height) -> dict:
    """The object from its depth points. With a plane: the oriented box of the points' shadow on
    the plane (1-99 %), standing from the plane up to `height`. Without one: the points' own
    principal axes. Either way it is the VISIBLE surface only."""
    if n is None:
        mean = P.mean(axis=0)
        axes = np.linalg.svd(P - mean, full_matrices=False)[2]
        if axes[0][0] > 0:
            axes[0] = -axes[0]
        axes[2] = np.cross(axes[0], axes[1])
        proj = (P - mean) @ axes.T
        lo, hi = np.percentile(proj, [1.0, 99.0], axis=0)
        centroid = mean + ((lo + hi) / 2.0) @ axes
        return {
            "centroid": centroid,
            "top_centre": None,
            "base_centre": None,
            "axes": axes,
            "extents": hi - lo,
            "near_end": centroid + axes[0] * (hi[0] - lo[0]) / 2.0,
            "far_end": centroid - axes[0] * (hi[0] - lo[0]) / 2.0,
            "elongation": float((hi[0] - lo[0]) / max(hi[1] - lo[1], 1e-9)),
            "footprint": None,
        }
    e1, e2 = _basis(n)
    ab = np.stack([(P - c) @ e1, (P - c) @ e2], axis=1)
    centre2, a_long, a_short, length, width = _box2(ab, 1.0)
    fit = _pose(centre2, a_long, length, width, height, n, c, e1, e2)
    hull = cv2.convexHull(ab.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    x, y = hull[:, 0], hull[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        hull = hull[::-1]
    fit["footprint"] = c + hull[:, :1] * e1 + hull[:, 1:2] * e2
    return fit


def mask_to_points(
    mask,
    depth_m,
    K,
    dist,
    T_torso_cam,
    plane=None,
    *,
    height_m: float | None = None,
    prefer: str | None = None,
    K_depth=None,
    dist_depth=None,
    erode_px: int = ERODE_PX,
) -> dict:
    """One object's mask (H, W bool, the colour frame's pixels) -> the object in torso_link.

    `plane` is the surface it rests on (desk_plane's dict, or any {n, c} / (n, c)); None for an
    object that rests on nothing known. `height_m` is its height above the plane when you know it
    (the 2 cm of a snack bar): it replaces the depth's estimate. `prefer` forces "plane" or
    "depth" as the positioning source. K_depth and dist_depth are the depth image's own lens when
    it is not the colour frame's (load_look returns both; equal on looks without a frame file).

    Returns a dict:
      method          "plane": positioned from the mask's outline on the plane (a flat object, or
                      too little valid depth). "depth": positioned from its depth points (it
                      stands at least TALL_M = 4 cm above the plane with enough valid depth, or
                      there is no plane).
      reason          one sentence: why that source.
      points          (N, 3) float: the mask's valid-depth points, filtered — read ERODE_PX inside
                      the mask, at most BELOW_M under and ABOVE_M over the plane, and only the
                      largest connected cluster (1 cm voxels). points_uv (N, 2) int: their pixels.
      n_mask, n_depth, valid_frac (valid depth over the eroded mask, before filtering),
                      kept_frac (the share of those valid pixels the filter kept), depth_ok
      plane           {n, c, d} as used, or None
      height_m        the object's top above the plane: `height_m` if given, else the depth's
                      estimate when depth_ok, else None. height_source: "given" | "depth" | None.
                      height_depth_m: the depth's estimate whenever depth_ok (compare it with
                      what you gave).
      centroid        (3,) the middle of the object's box (half its height above the plane)
      top_centre      (3,) the same spot on its top face; base_centre: on the plane
      axes            (3, 3) rows: long axis (in the plane, pointing back toward the robot, x <= 0),
                      short axis, the plane's normal. Without a plane: the points' principal axes.
      extents         (3,) length, width, height along those axes (m)
      near_end, far_end   the ends of the long axis on the top face (top_centre +- axis * length/2)
      elongation      length / width: below about 1.2 the long axis is arbitrary (a round thing)
      footprint       (M, 3) polygon on the plane, counter-clockwise seen from above, or None
      by_plane, by_depth  each source's own fit with the same keys (None when it has none), so the
                      two can be compared; the top-level keys are a copy of `method`'s
      notes           list of str: every caveat that applies to THIS result

    Raises ValueError for an empty mask, a mask that is not the depth image's shape, or when
    nothing can position the object (no plane and not enough valid depth)."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must be one (H, W) image, not shape {mask.shape}")
    mask = mask.astype(bool)
    depth_m = np.asarray(depth_m, dtype=np.float64)
    if _same_lens(K, dist, K_depth, dist_depth) and depth_m.shape != mask.shape:
        raise ValueError(f"mask {mask.shape} and depth {depth_m.shape} are not the same image size")
    if prefer not in (None, "plane", "depth"):
        raise ValueError("prefer is None, 'plane' or 'depth'")
    n_mask = int(mask.sum())
    if n_mask == 0:
        raise ValueError("the mask is empty")
    notes: list[str] = []
    n = c = None
    if plane is not None:
        n, c = _plane(plane)

    # ---- the depth points: inside the mask, on the object, one cluster
    core = mask
    if erode_px > 0:
        er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(erode_px))
        if er.sum() >= max(50, 0.4 * n_mask):
            core = er.astype(bool)
        else:
            notes.append("the mask is too thin to erode: its depth is read up to the edge")
    vs, us = np.nonzero(core)
    uv = np.stack([us, vs], axis=1)
    P, keep = depth_points(uv, depth_m, K, dist, T_torso_cam, K_depth, dist_depth)
    uv = uv[keep]
    n_valid = len(P)
    valid_frac = float(n_valid) / float(len(us))
    if n is not None and len(P):
        h = (P - c) @ n
        ok = (h > -BELOW_M) & (h < ABOVE_M)
        P, uv = P[ok], uv[ok]
    if len(P):
        ok = _largest_cluster(P, VOXEL_M)
        P, uv = P[ok], uv[ok]
    n_depth = int(len(P))
    kept_frac = float(n_depth) / float(n_valid) if n_valid else 0.0
    depth_ok = n_depth >= MIN_DEPTH_POINTS and n_depth >= MIN_DEPTH_FRAC * len(us)

    # ---- the height above the plane, as the depth sees it
    height_depth = reach = None
    if n is not None and depth_ok:
        h = (P - c) @ n
        reach = float(np.percentile(h, 90))
        # a tall thing's top is its highest points; a flat thing's is most of them
        height_depth = float(np.percentile(h, 98)) if reach >= TALL_M else float(np.median(h))
        height_depth = max(0.0, height_depth)
    if height_m is not None:
        if not (np.isfinite(height_m) and height_m >= 0):
            raise ValueError("height_m is the object's height above the plane, in metres, >= 0")
        height, height_source = float(height_m), "given"
    elif height_depth is not None:
        height, height_source = height_depth, "depth"
    else:
        height, height_source = None, None

    # ---- the two fits
    by_plane = None if n is None else _fit_outline(mask, K, dist, T_torso_cam, n, c, height)
    by_depth = _fit_depth(P, n, c, height) if depth_ok else None

    tall = reach is not None and reach >= TALL_M
    if n is None:
        method, reason = "depth", "no plane was given"
    elif prefer == "depth" and by_depth is not None:
        method, reason = "depth", "the caller asked for the depth points"
    elif prefer == "plane" and by_plane is not None:
        method, reason = "plane", "the caller asked for the outline on the plane"
    elif tall and by_depth is not None:
        method = "depth"
        reason = (
            f"its depth points reach {reach * 1000:.0f} mm above the plane "
            f"(tall: >= {TALL_M * 1000:.0f} mm)"
        )
    elif by_plane is not None:
        method = "plane"
        reason = (
            f"flat: its depth points reach only {reach * 1000:.0f} mm above the plane"
            if depth_ok
            else f"not enough valid depth on it ({n_depth} points, {valid_frac:.0%} of the mask)"
        )
    else:
        method, reason = "depth", "its outline does not look at the plane"
    chosen = by_depth if method == "depth" else by_plane
    if chosen is None:
        raise ValueError(
            f"nothing positions this mask: {n_depth} valid depth points "
            f"({valid_frac:.0%} of the mask)" + ("" if n is not None else " and no plane")
        )

    # ---- what the caller should know about THIS result
    if by_plane is not None:
        k = by_plane["shift_per_height"]
        if by_plane["mask_share"] < 0.98:
            notes.append(
                f"the mask has more than one piece: the outline is its largest "
                f"({by_plane['mask_share']:.0%} of the pixels)"
            )
        if height is None:
            notes.append(
                "height unknown (no valid depth, none given): the footprint is the mask on the "
                f"plane, which lies {k:.2f} x the object's height too far from the camera"
            )
        elif not by_plane["lifted"] and height > 0:
            notes.append(
                f"a height of {height * 1000:.0f} mm leaves no footprint for this outline: the "
                "mask on the plane is reported instead"
            )
        elif height_source == "depth" and not tall:
            notes.append(
                f"height {height * 1000:.0f} mm is the stereo's reading of a flat object, and it "
                "is not to be trusted: a 20 mm bar read 7 to 21 mm over seven looks "
                "of one desk. Pass height_m when you know it; the footprint's ends move "
                f"{k:.2f} mm per mm of height error"
            )
        elif height_source == "given" and height_depth is not None and not tall:
            gap = (height - height_depth) * 1000.0
            if abs(gap) > HEIGHT_WARN_M * 1000.0:
                plane_is, stereo_is = ("high", "low") if gap > 0 else ("low", "high")
                notes.append(
                    f"you gave a height of {height * 1000:.0f} mm; the stereo reads this object's "
                    f"top {height_depth * 1000:.0f} mm above the plane. Either the plane sits "
                    f"{abs(gap):.0f} mm too {plane_is} here or the stereo reads this surface "
                    f"that much too {stereo_is}; one look cannot tell which (desk_plane's "
                    "local_mm, a second known object or the board can)"
                )
    if method == "depth":
        notes.append(
            "positioned from the VISIBLE surface: the centroid sits toward the camera from the "
            "object's middle, and the extents miss its far side"
        )
        if kept_frac < KEPT_WARN_FRAC:
            notes.append(
                f"{1 - kept_frac:.0%} of the mask's depth pixels read something else (the desk "
                "behind a textureless wall, a stereo flyer) and were dropped: the cloud has holes "
                "there. object_cloud(obj, synthesize=True) gives the outline's prism instead"
            )
        if by_depth["elongation"] < 1.2:
            notes.append("nearly round in the plane: the long axis is arbitrary")
    elif chosen["elongation"] < 1.2:
        notes.append("nearly round in the plane: the long axis is arbitrary")

    out = {
        "method": method,
        "reason": reason,
        "frame": FRAME,
        "points": P,
        "points_uv": uv,
        "n_mask": n_mask,
        "n_depth": n_depth,
        "valid_frac": valid_frac,
        "kept_frac": kept_frac,
        "depth_ok": bool(depth_ok),
        "plane": None if n is None else {"n": n, "c": c, "d": -float(n @ c)},
        "height_m": height,
        "height_source": height_source,
        "height_depth_m": height_depth,
        "by_plane": by_plane,
        "by_depth": by_depth,
        "notes": notes,
        "camera": {
            "K": np.asarray(K, float),
            "dist": np.asarray(dist, float),
            "T_torso_cam": np.asarray(T_torso_cam, float).reshape(4, 4),
        },
    }
    for key in (
        "centroid",
        "top_centre",
        "base_centre",
        "axes",
        "extents",
        "near_end",
        "far_end",
        "elongation",
        "footprint",
    ):
        out[key] = chosen[key]
    return out


# ---- clouds --------------------------------------------------------------------------------


def _colours(image_bgr, uv) -> np.ndarray:
    """RGB uint8 (N, 3) of an image at pixels (N, 2), nearest pixel, grey where outside it."""
    H, W = image_bgr.shape[:2]
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    with np.errstate(invalid="ignore"):
        iu, iv = np.floor(uv[:, 0] + 0.5), np.floor(uv[:, 1] + 0.5)
    ok = np.isfinite(iu) & np.isfinite(iv) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
    out = np.full((len(uv), 3), 128, dtype=np.uint8)
    out[ok] = image_bgr[iv[ok].astype(int), iu[ok].astype(int)][:, ::-1]
    return out


def _sample_polygon(poly2: np.ndarray, count: int, rng) -> np.ndarray:
    """`count` points uniform inside a polygon (M, 2) of plane coordinates."""
    (img,), lo, res = _raster([poly2], FOOTPRINT_RES_M)
    vs, us = np.nonzero(img)
    pick = rng.integers(0, len(us), size=count)
    cells = np.stack([us[pick], vs[pick]], axis=1) + rng.uniform(-0.5, 0.5, size=(count, 2))
    return lo + cells * res


def object_cloud(
    obj: dict,
    n_points: int = 2048,
    image_bgr=None,
    *,
    synthesize: bool | None = None,
    faces=("top", "sides", "bottom"),
    min_height_m: float = 0.005,
    seed: int = 0,
) -> dict:
    """The object as a point cloud for a grasp generator, from mask_to_points' result.

    method "depth" (a tall object the stereo sees): the filtered depth points themselves, thinned
    to n_points — a PARTIAL cloud, the visible surface only.
    method "plane" (a flat object, or poor depth): a SYNTHETIC prism — the footprint polygon
    extruded from the plane to the object's height, `faces` sampled uniformly by area (top, sides,
    and the bottom, which no camera sees but a closed shape needs). A height that is unknown or
    under `min_height_m` becomes min_height_m, and the result says so.
    `synthesize` True / False forces one or the other (False needs depth points; True a plane).

    Returns {pc (N, 3) float32 torso_link, pc_color (N, 3) uint8 RGB — from `image_bgr` where a
    point is seen, the object's median colour elsewhere, grey without an image —, synthetic,
    partial, source (one sentence), frame, height_m, faces {name: count}}. `pc` and `pc_color`
    are the two fields GraspGenX's per-object JSON carries (save_cloud writes it)."""
    rng = np.random.default_rng(seed)
    synth = (obj["method"] == "plane") if synthesize is None else bool(synthesize)
    cam = obj["camera"]
    if not synth:
        P, uv = obj["points"], obj["points_uv"]
        if len(P) == 0:
            raise ValueError("no valid depth points on this object: nothing but a synthetic cloud")
        if len(P) > n_points:
            pick = np.sort(rng.choice(len(P), n_points, replace=False))
            P, uv = P[pick], uv[pick]
        col = np.full((len(P), 3), 128, np.uint8) if image_bgr is None else _colours(image_bgr, uv)
        return {
            "pc": P.astype(np.float32),
            "pc_color": col,
            "synthetic": False,
            "partial": True,
            "source": f"{len(P)} stereo depth points of the mask (the visible surface only)",
            "frame": FRAME,
            "height_m": obj["height_m"],
            "faces": {"depth": int(len(P))},
        }
    fit = obj["by_plane"]
    if fit is None:
        raise ValueError("no plane under this object: a synthetic cloud needs its footprint")
    n, c = obj["plane"]["n"], obj["plane"]["c"]
    e1, e2 = _basis(n)
    poly2 = fit["_poly2"]
    h = fit["height_m"] if fit["lifted"] else None
    assumed = h is None or h < min_height_m
    if assumed:
        h = float(min_height_m)
    edges = np.roll(poly2, -1, axis=0) - poly2
    edge_len = np.linalg.norm(edges, axis=1)
    area = {"top": fit["area_m2"], "bottom": fit["area_m2"], "sides": float(edge_len.sum()) * h}
    faces = [f for f in ("top", "sides", "bottom") if f in faces]
    if not faces:
        raise ValueError("faces is some of 'top', 'sides', 'bottom'")
    total = sum(area[f] for f in faces)
    counts = {f: int(round(n_points * area[f] / total)) for f in faces}
    counts[faces[0]] += n_points - sum(counts.values())
    parts, seen = [], []
    for f in faces:
        k = counts[f]
        if f == "sides":
            which = rng.choice(len(edges), size=k, p=edge_len / edge_len.sum())
            ab = poly2[which] + edges[which] * rng.uniform(0, 1, size=(k, 1))
            z = rng.uniform(0.0, h, size=k)
        else:
            ab = _sample_polygon(poly2, k, rng)
            z = np.full(k, h if f == "top" else 0.0)
        parts.append(c + ab[:, :1] * e1 + ab[:, 1:2] * e2 + z[:, None] * n)
        seen.append(np.full(k, f == "top"))
    P, seen = np.vstack(parts), np.concatenate(seen)
    col = np.full((len(P), 3), 128, np.uint8)
    if image_bgr is not None:
        top = _colours(image_bgr, project(P[seen], cam["K"], cam["dist"], cam["T_torso_cam"]))
        col[seen] = top
        if len(top):
            col[~seen] = np.median(top, axis=0).astype(np.uint8)
    return {
        "pc": P.astype(np.float32),
        "pc_color": col,
        "synthetic": True,
        "partial": False,
        "source": (
            f"SYNTHETIC prism: the footprint on the desk plane ({fit['area_m2'] * 1e4:.0f} cm2) "
            f"extruded {h * 1000:.0f} mm"
            + (
                " (ASSUMED: the height is unknown)"
                if assumed
                else f" (height {obj['height_source']})"
            )
            + f", faces {'+'.join(faces)}; no depth point of the object is in it"
        ),
        "frame": FRAME,
        "height_m": h,
        "faces": counts,
    }


def scene_cloud(
    depth_m,
    K,
    dist,
    T_torso_cam,
    exclude=None,
    centre=None,
    radius_m: float = 0.35,
    *,
    step: int = 2,
    plane=None,
    snap_m: float = 0.0,
    image_bgr=None,
    dilate_px: int = 6,
    under: dict | None = None,
    K_depth=None,
    dist_depth=None,
) -> dict:
    """What surrounds an object, for a collision check: every `step`-th valid depth pixel that is
    not in `exclude` (the object's mask, grown by `dilate_px` so its blurred stereo rim stays
    out) and lies within `radius_m` of `centre` (a torso point). With `plane` and snap_m > 0,
    points within snap_m of the plane are moved onto it: the desk as a clean sheet instead of
    +-1 cm of stereo ripple.

    `under` (mask_to_points' result for the object) puts back the desk the object hides: no
    camera sees the desk under a bar, so without it a grasp with a jaw UNDER the bar collides
    with nothing. Plane points are added on a 4 mm grid under the object's footprint (grown
    1 cm), but only inside the convex hull of the desk points this cloud already holds — so the
    part of an object that hangs over the desk's edge keeps the air beneath it.

    Returns {pc (N, 3) float32 torso_link, pc_color (N, 3) uint8 RGB (grey without image_bgr),
    frame, n_seen, n_under (the points `under` added, last in pc)}."""
    depth_m = np.asarray(depth_m, dtype=np.float64)
    H, W = depth_m.shape if exclude is None else np.asarray(exclude).shape
    vv, uu = np.mgrid[0:H:step, 0:W:step]
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    if exclude is not None:
        ex = np.ascontiguousarray(exclude, dtype=np.uint8)
        if dilate_px > 0:
            ex = cv2.dilate(ex, np.ones((3, 3), np.uint8), iterations=int(dilate_px))
        uv = uv[ex[uv[:, 1], uv[:, 0]] == 0]
    P, keep = depth_points(uv, depth_m, K, dist, T_torso_cam, K_depth, dist_depth)
    uv = uv[keep]
    if centre is not None:
        near = np.linalg.norm(P - np.asarray(centre, dtype=np.float64).ravel(), axis=1) < radius_m
        P, uv = P[near], uv[near]
    if plane is not None and snap_m > 0:
        n, c = _plane(plane)
        h = (P - c) @ n
        flat = np.abs(h) < snap_m
        P[flat] -= h[flat][:, None] * n
    col = np.full((len(P), 3), 128, np.uint8) if image_bgr is None else _colours(image_bgr, uv)
    n_seen = len(P)
    if under is not None and under.get("by_plane") is not None:
        n, c = under["plane"]["n"], under["plane"]["c"]
        e1, e2 = _basis(n)
        on_desk = np.abs((P - c) @ n) < UNDER_BAND_M
        if on_desk.sum() >= 3:
            desk2 = np.stack([(P[on_desk] - c) @ e1, (P[on_desk] - c) @ e2], axis=1)
            hull = cv2.convexHull(desk2.astype(np.float32))
            foot = under["by_plane"]["_poly2"].astype(np.float32).reshape(-1, 1, 2)
            lo, hi = (
                foot.reshape(-1, 2).min(axis=0) - UNDER_GROW_M,
                foot.reshape(-1, 2).max(axis=0) + UNDER_GROW_M,
            )
            aa, bb = np.meshgrid(
                np.arange(lo[0], hi[0], UNDER_GRID_M), np.arange(lo[1], hi[1], UNDER_GRID_M)
            )
            cells = [
                (float(a), float(b))
                for a, b in zip(aa.ravel(), bb.ravel())
                if cv2.pointPolygonTest(foot, (float(a), float(b)), True) > -UNDER_GROW_M
                and cv2.pointPolygonTest(hull, (float(a), float(b)), False) >= 0
            ]
            if cells:
                ab = np.array(cells)
                P = np.vstack([P, c + ab[:, :1] * e1 + ab[:, 1:2] * e2])
                fill = np.median(col[on_desk], axis=0).astype(np.uint8)
                col = np.vstack([col, np.tile(fill, (len(ab), 1))])
    return {
        "pc": P.astype(np.float32),
        "pc_color": col,
        "frame": FRAME,
        "n_seen": int(n_seen),
        "n_under": int(len(P) - n_seen),
    }


def save_cloud(path, cloud: dict, scene: dict | None = None) -> Path:
    """Write a cloud by its suffix, for the grasp generator:

    .json   {"pc": [[x, y, z]], "pc_color": [[r, g, b]], ...}: the per-object file GraspGenX's
            scripts/demo_object_pc.py reads (a top-level "pc"), the cloud's other fields beside it
    .npz    points (N, 3) float32 — the same array again as pc —, pc_color, meta (the other fields
            as a JSON string) and, with `scene` (scene_cloud's result), scene (M, 3) and
            scene_color: `points` and `scene` are what ~/.capra/src/graspgenx_tools/
            ggx_infer_npz.py takes (the object, and everything else for its collision filter)
    .ply    ASCII, coloured (the object only)

    All in torso_link, metres. The folder is made when it is not there."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pc, col = np.asarray(cloud["pc"], np.float32), np.asarray(cloud["pc_color"], np.uint8)
    meta = jsonable({k: v for k, v in cloud.items() if k not in ("pc", "pc_color")})
    if path.suffix == ".json":
        doc = {"pc": np.round(pc.astype(float), 5).tolist(), "pc_color": col.tolist(), **meta}
        path.write_text(json.dumps(doc))
    elif path.suffix == ".npz":
        arrays = {"points": pc, "pc": pc, "pc_color": col, "meta": json.dumps(meta)}
        if scene is not None:
            arrays["scene"] = np.asarray(scene["pc"], np.float32)
            arrays["scene_color"] = np.asarray(scene["pc_color"], np.uint8)
        np.savez_compressed(path, **arrays)
    elif path.suffix == ".ply":
        head = (
            f"ply\nformat ascii 1.0\nelement vertex {len(pc)}\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        )
        rows = [f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {q[0]} {q[1]} {q[2]}" for p, q in zip(pc, col)]
        path.write_text(head + "\n".join(rows) + "\n")
    else:
        raise ValueError(f"{path.name}: a cloud is saved as .json, .npz or .ply")
    return path


# ---- files ---------------------------------------------------------------------------------


def jsonable(v):
    """numpy arrays and scalars -> lists and numbers, recursively, private "_keys" dropped."""
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def summary(obj: dict) -> dict:
    """mask_to_points' result without its big arrays (points, camera), ready for json.dumps."""
    skip = ("points", "points_uv", "camera")
    return jsonable({k: v for k, v in obj.items() if k not in skip})


def load_calib(path) -> np.ndarray:
    """T_torso_cam_optical (4, 4) from the installed head-OAK calibration file
    (~/.capra/head_oak_calib.json on the Thor, schema capra.head_oak_calib/1; the device serves
    the same JSON at /raw/oak_calib)."""
    doc = json.loads(Path(path).expanduser().read_text())
    return np.asarray(doc["T_torso_cam_optical"], dtype=np.float64).reshape(4, 4)


def _stamp(v) -> float | None:
    """A time as a finite float, else None (a missing key, the wire's NaN)."""
    try:
        t = float(v)
    except (TypeError, ValueError):
        return None
    return t if math.isfinite(t) else None


def load_look(prefix) -> dict:
    """One look: <prefix>_rgb.jpg (the raw CAM_A frame), <prefix>_depth.zip (the device's
    /raw/oak_depth npz) and <prefix>_body.json (/raw/body), as grab_look.py writes them. Returns {image_bgr, depth_m (H, W float, 0 = none), K, dist
    (the COLOUR frame's lens), K_depth, dist_depth (the depth image's own), geometry, waist (yaw,
    roll, pitch), rpy, body, body_gap_s, frame (<prefix>_frame.json or None), obs
    (<prefix>_obs.json or None)}.

    The colour lens is <prefix>_frame.json's K and dist when grab_look wrote one. Without one,
    the depth is taken as aligned to the colour frame (geometry "raw", the same K
    and dist as the installed calibration's camera), so the depth's lens IS the colour lens. A
    depth of unknown geometry is refused.

    body_gap_s is the body sample's time minus the frame's capture time, from the files' own
    stamps (the body's `t`; the frame's `t_cap`, the depth's when there is no _frame.json), and
    None when either is missing: the number grab_look noted in _frame.json is a record for the
    reader, never taken in their place. The waist, the tilt and a plan's start pose are the body
    sample's and the picture is the frame's: whoever plans on a look decides what gap is still one
    moment (grab_look.body_gap_fault; grasp_plan.py and locate.py refuse past
    grab_look.MAX_BODY_GAP_S, and an unknown gap). Recorded looks read +0.34 to +0.57 s."""
    prefix = str(prefix)
    image = cv2.imread(prefix + "_rgb.jpg")
    if image is None:
        raise FileNotFoundError(prefix + "_rgb.jpg")
    with zipfile.ZipFile(prefix + "_depth.zip") as z:
        arr = {k[:-4]: np.load(io.BytesIO(z.read(k)), allow_pickle=False) for k in z.namelist()}
    geometry = str(arr["geometry"]) if "geometry" in arr else "raw"
    if geometry == "unknown":
        raise ValueError(
            f"{prefix}_depth.zip: the depth image's lens is unknown, no pixel maps into it"
        )
    body = json.loads(Path(prefix + "_body.json").read_text())
    K_d, dist_d = arr["K"].astype(np.float64), arr["dist"].astype(np.float64)
    frame_path, obs_path = Path(prefix + "_frame.json"), Path(prefix + "_obs.json")
    frame = json.loads(frame_path.read_text()) if frame_path.exists() else None
    K, dist = K_d, dist_d
    if frame is not None and frame.get("K") is not None and frame.get("dist") is not None:
        K, dist = np.asarray(frame["K"], np.float64), np.asarray(frame["dist"], np.float64)
    t_cap = _stamp(frame.get("t_cap")) if frame is not None else None
    if t_cap is None:
        t_cap = _stamp(arr.get("t_cap"))
    t_body = _stamp(body.get("t"))
    gap = None if t_cap is None or t_body is None else t_body - t_cap
    return {
        "image_bgr": image,
        "depth_m": arr["depth_mm"].astype(np.float64) / 1000.0,
        "K": K,
        "dist": dist,
        "K_depth": K_d,
        "dist_depth": dist_d,
        "geometry": geometry,
        "waist": [float(body["q"][i]) for i in WAIST_IDX],
        "rpy": [float(v) for v in body["rpy"]],
        "body": body,
        "body_gap_s": gap,
        "frame": frame,
        "obs": json.loads(obs_path.read_text()) if obs_path.exists() else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="mask + look -> the object in torso_link")
    ap.add_argument(
        "--look", required=True, help="prefix of <p>_rgb.jpg, <p>_depth.zip, <p>_body.json"
    )
    ap.add_argument(
        "--mask", required=True, help="mask image (non-zero = object), the frame's size"
    )
    ap.add_argument(
        "--calib", required=True, help="head-OAK calibration JSON (T_torso_cam_optical)"
    )
    ap.add_argument("--height", type=float, default=None, help="the object's known height, m")
    ap.add_argument("--no-plane", action="store_true", help="skip the desk plane (depth only)")
    ap.add_argument("--cloud", default=None, help="write the grasp cloud here (.json/.npz/.ply)")
    ap.add_argument("--points", type=int, default=2048)
    a = ap.parse_args(argv)
    look = load_look(a.look)
    T = load_calib(a.calib)
    mask = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(a.mask)
    mask = mask > 0
    cam = (look["depth_m"], look["K"], look["dist"], T)
    lens = {"K_depth": look["K_depth"], "dist_depth": look["dist_depth"]}
    plane = None
    if not a.no_plane:
        plane = desk_plane(*cam, look["waist"], look["rpy"], near=mask, **lens)
    obj = mask_to_points(mask, *cam, plane, height_m=a.height, **lens)
    out = summary(obj)
    out["body_gap_s"] = look["body_gap_s"]  # the body sample against the frame: load_look
    if plane is not None:
        out["plane"].update({k: plane[k] for k in ("source", "n_near", "spread_mm")})
    if a.cloud:
        cloud = object_cloud(obj, a.points, look["image_bgr"])
        save_cloud(a.cloud, cloud)
        out["cloud"] = {
            "path": a.cloud,
            "n": len(cloud["pc"]),
            "synthetic": cloud["synthetic"],
            "source": cloud["source"],
        }
    print(json.dumps(jsonable(out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
