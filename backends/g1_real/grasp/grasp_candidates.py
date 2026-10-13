#!/usr/bin/env python3
"""Grasp candidates for the YAM gripper: where they come from, and which of them the desk allows.

The step between "the object's points in torso_link" (points.py) and "a stage chain the arm can
play" (grasp_stages.py). numpy only at import; OpenCV and points.py are loaded by the two
functions that read the image (find_desk_edge, silhouette_width).

    Desk                  the support surface as a SOLID: its top plane, its near edge, the two
                          in-plane directions `a` (square to the edge, into the desk) and `e`
                          (along the edge, to the robot's left), the grasp spot's point `E` on the
                          edge. The scene box, the torso shift and the plan JSON read these.
    find_desk_edge        the desk's near edge from one look: where the stereo's desk surface
                          ends (coarse, +-2.5 cm), then the image's own step along that line.
    propose_graspgenx     GraspGenX through its own interpreter (ggx_propose.py, a file protocol)
                          or its ZMQ server; GraspGenXUnavailable says why when it cannot run.
    screen                GraspGenX's proposals -> candidates: scored, straddling the object,
                          clear of the neighbours, the REAL fingers short of the desk.
    geometric_candidates  the fallback that needs no model: pinches of an end that hangs over the
                          desk's edge, top-down pinches across the width, side pinches of a round
                          thing that stands up.
    approach_offsets, lift_offsets, apply_corrections
                          the stage geometry that needs no robot model.

A CANDIDATE is a dict: `T` (4, 4), GraspGenX's pose of the gripper's base frame G in torso_link
(yam_graspgenx's convention); `grip`, `fingers`, `jaw` (what upper_body.solve_hands takes: the
point between the jaws, the direction from the wrist to the finger ends, the axis the jaws close
along); `score` (GraspGenX's discriminator, or the generator's prior: not comparable between the
two); `source` ("graspgenx" | "geometric"); `kind`; `label`; and what measure() read off it:
`between` (object points between the pads), `width_m` (what the jaws close down to), `hold_m`
(how much of the pads' length the object reaches into, from the finger ends), `desk_clear_m`
(the open REAL gripper's nearest approach to the desk solid), `retreat_m` (how far screen()
pulled it back along the fingers to get that).

WHY THE REAL FINGERS. The platform's model (refs/robot/gripper_yam.json) ends the jaws 0.205 m
from the wrist; the fin-ray fingers end at 0.222 m. A pose the platform validates can therefore
put 17 mm of real finger into the desk's face. Every candidate is tested here with the fingers
as they are (yam_graspgenx.wrist_primitives) against the desk as a solid, and one rule holds:
the real finger ends stay SHORT_M short of the desk (12 mm).
"""

from __future__ import annotations

import functools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yam_graspgenx as yg  # noqa: E402

__all__ = [
    "Desk",
    "EdgeError",
    "GraspGenXUnavailable",
    "apply_corrections",
    "approach_offsets",
    "classify",
    "desk_clearance",
    "diversify",
    "find_desk_edge",
    "geometric_candidates",
    "graspgenx_settings",
    "held_primitive",
    "lift_offsets",
    "measure",
    "neighbour_clusters",
    "neighbour_points",
    "neighbours_free",
    "object_clear",
    "propose_graspgenx",
    "screen",
    "silhouette_width",
    "sweep_hits",
    "upright_base",
    "usable",
    "wrist_clearance",
    "wrist_frame",
]

GRIP_M = yg.GRIP_M  # the solver's grip point, from the wrist origin along the fingers
TIP_REAL_M = yg.FINGER_X[1]  # 0.222: the real finger ends
PAD_GAP_M = 2.0 * yg.PAD_Y_OPEN  # 0.093 between the pads, fully open

#: the real finger end stops this far short of
#: the desk's face when the jaws straddle the desk's top (one above it, one in front of the face)
SHORT_M = 0.012
#: no part of the open real gripper nearer the desk solid than this at the grasp pose. Below
#: SHORT_M because a finger turned about the vertical brings one corner of its 20 mm width nearer
#: the face: 8.6 mm at 20 degrees
DESK_CLEAR_M = 0.006
#: a top-down pinch stops the finger ends this far above the desk's top
TIP_CLEAR_M = 0.008
#: the object must reach at least this far into the pads from the finger ends
MIN_HOLD_M = 0.010
#: how deep the desk counts as solid under its top (legs, drawers, the unknown): a jaw is never
#: sent under the desk. The scene box that the platform validates against is 4 cm deep.
DESK_SOLID_M = 0.30
SCENE_DESK_THICKNESS_M = 0.04
#: of a long object, the pads must reach at least this far in from its end. Its last centimetre
#: is not the object when it is a wrapper's sealed end: a snack bar measured
#: 124-134 mm in its wrapper for a body of 113 (about 10 mm of seal at each end), and the fetch
#: notes say "a thin seal reads as EMPTY". 10 mm of seal + 15 mm of body under a 20 mm pad.
#: GraspGenX knows no seal and proposes pinches of the very end (on one look, its best-roomed
#: candidate held the bar's last 23 mm). A hand-made pinch reached 35 mm in.
END_MARGIN_M = 0.025
#: an end must hang this far over the edge for a pinch of it
MIN_OVERHANG_M = 0.03
#: each pad's spare room either side of the object, below which a candidate is not offered (the
#: hand lands 1-2 cm from its command)
JAW_SPARE_M = 0.004
#: an object at least this tall "stands up" (points.TALL_M); in-plane length / width below
#: ROUND_ELONGATION is "round"
TALL_M = 0.04
ROUND_ELONGATION = 1.5  # a round can seen from one side reads 1.35 (65 x 48 mm)
#: scene points this far above the desk's top are things standing on it (points.UNDER_BAND_M)
NEIGHBOUR_ABOVE_M = 0.015
#: ...but a neighbour is a connected set of points above this (the stereo's desk ripples)
NEIGHBOUR_TOP_M = 0.03
EDGE_YAWS_DEG = (0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 75.0, 90.0, -10.0, -20.0)
SIDE_THETAS_DEG = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0, -20.0, -40.0)
PROTOCOL = "capra.grasp_proposals/1"


class EdgeError(ValueError):
    """The desk's near edge could not be found; the message says which step ran out of data."""


class GraspGenXUnavailable(RuntimeError):
    """GraspGenX did not answer (not installed, cannot run here, timed out): str(err) is why."""


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("a zero-length direction")
    return v / n


# ──────────── the desk ────────────


class Desk:
    """The surface the object rests on, in torso_link: the plane (n up, c a point of it) and its
    near edge, the line x = ke * y + be on the plane.

    e   unit, in the plane, along the edge, toward the robot's left
    a   unit, in the plane, square to the edge, INTO the desk (away from the robot)
    E   the point of the edge nearest `near` (the grasp spot: stand_plan4.py's E0 is on this line)

    depth(p) > 0 is over the desk, < 0 past its edge on the robot's side; height(p) is above the
    top. e runs along the edge line itself; stand_plan4.py dropped [ke, 1, 0] onto the plane
    square to it, which for a desk tilted 7 degrees in the torso frame is
    0.3 degrees off the line: its a and e, and so its grasp points, differ from these by under
    half a millimetre."""

    def __init__(self, n, c, edge_fit, near=None, *, source: str = "", info: dict | None = None):
        self.n = _unit(n)
        self.c = np.asarray(c, dtype=np.float64).reshape(3)
        self.ke, self.be = float(edge_fit[0]), float(edge_fit[1])
        n = self.n
        self.e = _unit([self.ke, 1.0, -(self.ke * n[0] + n[1]) / n[2]])  # along the line itself
        a = np.cross(self.e, self.n)
        self.a = a / np.linalg.norm(a)
        self.source = source
        self.info = dict(info or {})
        self.E = self.edge_point_near(self.c if near is None else near)

    def plane_z(self, x: float, y: float) -> float:
        n, c = self.n, self.c
        return float(c[2] - (n[0] * (x - c[0]) + n[1] * (y - c[1])) / n[2])

    def edge_point(self, y: float) -> np.ndarray:
        x = self.ke * y + self.be
        return np.array([x, y, self.plane_z(x, y)])

    def edge_point_near(self, p) -> np.ndarray:
        """The point of the edge line nearest p."""
        p0, p1 = self.edge_point(0.0), self.edge_point(1.0)
        d = p1 - p0
        t = float((np.asarray(p, dtype=np.float64).reshape(3) - p0) @ d) / float(d @ d)
        return p0 + t * d

    def at(self, near) -> Desk:
        """The same desk with E moved to the edge point nearest `near`."""
        return Desk(self.n, self.c, (self.ke, self.be), near, source=self.source, info=self.info)

    def height(self, p) -> np.ndarray:
        return (np.asarray(p, dtype=np.float64) - self.c) @ self.n

    def depth(self, p) -> np.ndarray:
        return (np.asarray(p, dtype=np.float64) - self.E) @ self.a

    def slab_distance(self, P, thickness: float = DESK_SOLID_M) -> np.ndarray:
        """Signed distance (m) from points (N, 3) to the desk as a solid: everything under its top
        and past its near edge, `thickness` deep. Positive outside, negative inside (how far in
        from the nearest of the top, the face and the underside)."""
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        s, h = self.depth(P), self.height(P)
        out = np.sqrt(
            np.maximum(-s, 0.0) ** 2
            + np.maximum(h, 0.0) ** 2
            + np.maximum(-thickness - h, 0.0) ** 2
        )
        inside = (s >= 0.0) & (h <= 0.0) & (h >= -thickness)
        return np.where(inside, -np.minimum(np.minimum(s, -h), h + thickness), out)

    def json(self) -> dict:
        return {
            "n": self.n.tolist(),
            "c": self.c.tolist(),
            "a": self.a.tolist(),
            "e": self.e.tolist(),
            "E": self.E.tolist(),
            "edge_fit": [self.ke, self.be],
            "source": self.source,
            **{k: v for k, v in self.info.items() if not str(k).startswith("_")},
        }


def _ransac_line(y: np.ndarray, x: np.ndarray, tol: float, kmax: float = 0.7, min_dy: float = 0.03):
    """The line x = k * y + b most points agree on within tol (every pair tried, as
    the first grasp heuristic did): the inlier mask, or None. |k| <= kmax: the edge runs across the
    robot's front, not along it."""
    best = None
    for i in range(len(y)):
        dy = y - y[i]
        ok = np.abs(dy) >= min_dy
        ok[: i + 1] = False
        for j in np.flatnonzero(ok):
            k = (x[i] - x[j]) / (y[i] - y[j])
            if abs(k) > kmax:
                continue
            inl = np.abs(x - (k * y + (x[i] - k * y[i]))) < tol
            if best is None or inl.sum() > best.sum():
                best = inl
    return best


def find_desk_edge(
    image_bgr,
    depth_m,
    K,
    dist,
    T_torso_cam,
    plane,
    near,
    mask=None,
    *,
    half_width_m: float = 0.22,
    K_depth=None,
    dist_depth=None,
) -> dict:
    """The near edge of the desk around `near` (a torso point: the object), as a line on `plane`
    ({n, c} or points.desk_plane's dict).

    COARSE: the stereo points within 15 mm of the plane (the object's `mask` left out, grown
    8 px), in 1 cm strips of y within 35 cm of `near`; the third-smallest x of each strip is where
    the desk's surface ends; a line through the strips (pairs, 12 mm). Measured on seven looks:
    3 to 9 mm from a hand-drawn edge at the bar, and tilted (the stereo fattens
    the desk over the carpet on one side and erodes it on the other).
    FINE: along that line every 5 mm within half_width_m of `near`, the grey image (blurred 2 px)
    is read along a 9 cm scan square to the line on the plane; the strongest step over 6 mm is an
    edge point (scans that cross the object's mask are left out). The line most of them agree on
    within 4 mm, of one sign of step, refitted. Measured on the same looks: within 1.1 mm of the
    hand-drawn edge (which read image columns beside the bar), rms 0.7-0.9 mm.

    Returns {edge_fit (ke, be): x = ke * y + be on the plane, source ("image" | "stereo"),
    n_inliers, n_scans, rms_mm, span_y (lo, hi), step (+1: the desk is brighter than what lies
    past its edge), coarse (k, b), points (M, 3) the inlier edge points}. With too few image
    steps the coarse line is returned, source "stereo", and the caller should say so. Raises
    EdgeError when the stereo shows no edge either."""
    import cv2
    import points as pt

    n, c = pt._plane(plane)
    near = np.asarray(near, dtype=np.float64).reshape(3)
    depth_m = np.asarray(depth_m, dtype=np.float64)
    H, W = depth_m.shape
    vv, uu = np.mgrid[0:H:2, 0:W:2]
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    grown = None
    if mask is not None:
        grown = cv2.dilate(
            np.ascontiguousarray(mask, dtype=np.uint8), np.ones((3, 3), np.uint8), iterations=8
        )
        uv = uv[grown[uv[:, 1], uv[:, 0]] == 0]
    P, _keep = pt.depth_points(uv, depth_m, K, dist, T_torso_cam, K_depth, dist_depth)
    h = (P - c) @ n
    sel = (np.abs(h) < 0.015) & (P[:, 0] > 0.12) & (P[:, 0] < 0.9)
    sel &= np.abs(P[:, 1] - near[1]) < 0.35
    Pd = P[sel]
    ys, xs = [], []
    for y0 in np.arange(near[1] - 0.35, near[1] + 0.35, 0.01):
        m = (Pd[:, 1] >= y0) & (Pd[:, 1] < y0 + 0.01)
        if m.sum() < 8:
            continue
        x = np.sort(Pd[m, 0])
        ys.append(y0 + 0.005)
        xs.append(x[2])
    ys, xs = np.array(ys), np.array(xs)
    inl = _ransac_line(ys, xs, 0.012) if len(ys) >= 8 else None
    if inl is None or inl.sum() < 8:
        raise EdgeError(
            f"no desk edge in the stereo depth near the object: {len(ys)} strips of desk surface, "
            f"{0 if inl is None else int(inl.sum())} on one line"
        )
    k0, b0 = (float(v) for v in np.polyfit(ys[inl], xs[inl], 1))
    coarse = Desk(n, c, (k0, b0), near)
    out = {
        "edge_fit": (k0, b0),
        "source": "stereo",
        "n_inliers": int(inl.sum()),
        "n_scans": int(len(ys)),
        "rms_mm": float(np.sqrt(np.mean((xs[inl] - (k0 * ys[inl] + b0)) ** 2))) * 1000.0,
        "span_y": (float(ys[inl].min()), float(ys[inl].max())),
        "step": 0,
        "coarse": (k0, b0),
        "points": np.array([coarse.edge_point(y) for y in ys[inl]]),
    }
    if image_bgr is None:
        return out
    gray = cv2.GaussianBlur(
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2
    )
    s = np.arange(-0.045, 0.0451, 0.001)
    cands = []
    for y in np.arange(near[1] - half_width_m, near[1] + half_width_m + 1e-9, 0.005):
        p0 = coarse.edge_point(float(y))
        px = pt.project(p0 + s[:, None] * coarse.a, K, dist, T_torso_cam).astype(np.float32)
        if (
            (px[:, 0] < 2).any()
            or (px[:, 0] > W - 3).any()
            or (px[:, 1] < 2).any()
            or (px[:, 1] > H - 3).any()
        ):
            continue
        if (
            grown is not None
            and grown[px[:, 1].round().astype(int), px[:, 0].round().astype(int)].any()
        ):
            continue
        row = cv2.remap(
            gray, px[:, 0].reshape(-1, 1), px[:, 1].reshape(-1, 1), cv2.INTER_LINEAR
        ).ravel()
        g = row[6:] - row[:-6]  # the step over 6 mm, centred on s[3:-3]
        i = int(np.argmax(np.abs(g)))
        if abs(g[i]) < 18.0:
            continue
        cands.append((p0 + s[i + 3] * coarse.a, float(g[i])))
    best = None
    for sign in (1.0, -1.0):
        cc = np.array([p for p, g in cands if g * sign > 0])
        if len(cc) < 6:
            continue
        inl = _ransac_line(cc[:, 1], cc[:, 0], 0.004)
        if inl is not None and (best is None or inl.sum() > best[1].sum()):
            best = (cc, inl, sign)
    if best is None or best[1].sum() < 6 or np.ptp(best[0][best[1], 1]) < 0.10:
        out["n_image_steps"] = len(cands)
        return out
    cc, inl, sign = best
    ke, be = (float(v) for v in np.polyfit(cc[inl, 1], cc[inl, 0], 1))
    out.update(
        edge_fit=(ke, be),
        source="image",
        n_inliers=int(inl.sum()),
        n_scans=len(cands),
        rms_mm=float(np.sqrt(np.mean((cc[inl, 0] - (ke * cc[inl, 1] + be)) ** 2))) * 1000.0,
        span_y=(float(cc[inl, 1].min()), float(cc[inl, 1].max())),
        step=int(sign),
        points=cc[inl],
    )
    return out


def silhouette_width(mask, point, K, dist, T_torso_cam, up) -> float | None:
    """How wide an upright object is at `point` (a torso point on its axis), from its mask: the
    mask's run through the point's pixel, across the image direction of `up` (the object's axis),
    turned into metres on the plane through `point` that faces the camera. The object's width
    seen from the camera at that height: a round thing's diameter (to about 1 %). None when the
    point's pixel is not in the mask or the run leaves the image."""
    import points as pt

    mask = np.asarray(mask).astype(bool)
    H, W = mask.shape
    point = np.asarray(point, dtype=np.float64).reshape(3)
    up = _unit(up)
    p0, p1 = pt.project(np.stack([point, point + 0.02 * up]), K, dist, T_torso_cam)
    axis = p1 - p0
    if np.linalg.norm(axis) < 1e-6:
        return None
    across = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    ends = []
    for sign in (1.0, -1.0):
        t = 0.0
        while True:
            u, v = np.round(p0 + sign * (t + 0.5) * across).astype(int)
            if not (0 <= u < W and 0 <= v < H):
                return None
            if not mask[v, u]:
                break
            t += 0.5
        if t == 0.0 and not mask[int(round(p0[1])), int(round(p0[0]))]:
            return None
        ends.append(p0 + sign * t * across)
    rays, origin = pt.rays_torso(np.array(ends), K, dist, T_torso_cam)
    view = _unit(point - origin)
    hits = [origin + r * (float((point - origin) @ view) / float(r @ view)) for r in rays]
    return float(np.linalg.norm(hits[0] - hits[1]))


# ──────────── the real gripper against the desk ────────────


def wrist_frame(grip, fingers, jaw) -> tuple[np.ndarray, np.ndarray]:
    """(R, p): the wrist_yaw_link pose for a grip point, a fingers direction and a jaw axis, all
    in one frame. R's columns are the wrist's x (fingers), y (jaw, made square to the fingers) and
    z; p is the wrist origin, GRIP_M behind the grip point."""
    f = _unit(fingers)
    j = np.asarray(jaw, dtype=np.float64)
    j = _unit(j - (j @ f) * f)
    return np.column_stack([f, j, np.cross(f, j)]), np.asarray(grip, dtype=np.float64) - GRIP_M * f


def _box_surface(lo: np.ndarray, hi: np.ndarray, step: float) -> np.ndarray:
    """Points on the six faces of a box, no further apart than step, corners and edges included."""
    axes = [
        np.linspace(lo[i], hi[i], max(2, int(math.ceil((hi[i] - lo[i]) / step)) + 1))
        for i in range(3)
    ]
    faces = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        gj, gk = np.meshgrid(axes[j], axes[k], indexing="ij")
        for v in (lo[i], hi[i]):
            f = np.empty((gj.size, 3))
            f[:, i], f[:, j], f[:, k] = v, gj.ravel(), gk.ravel()
            faces.append(f)
    return np.vstack(faces)


@functools.lru_cache(maxsize=8)
def _gripper_points(opening: float, step: float):
    """The open real gripper as surface points in the wrist frame: (points (M, 3), the part each
    belongs to, the parts' names). The motor is its bounding box (a little conservative)."""
    pts, part, names = [], [], []
    for i, p in enumerate(yg.wrist_primitives(opening)):
        names.append(p["name"])
        half = (
            p["half"]
            if p["kind"] == "box"
            else np.array([p["half_length"], p["radius"], p["radius"]])
        )
        s = _box_surface(p["center"] - half, p["center"] + half, step)
        pts.append(s)
        part.append(np.full(len(s), i))
    return np.vstack(pts), np.concatenate(part), tuple(names)


def wrist_clearance(R, p, desk: Desk, opening: float = 1.0, step: float = 0.004):
    """(metres, part): the open REAL gripper's nearest approach to the desk solid with the wrist
    at (R, p) — R's columns the wrist's x (fingers), y (jaw) and z, p its origin —, and the part
    that makes it (finger_plus_y, carrier_minus_y, base, motor). Negative: that far inside."""
    P, part, names = _gripper_points(float(opening), float(step))
    d = desk.slab_distance(np.asarray(p, float) + P @ np.asarray(R, float).T)
    i = int(np.argmin(d))
    return float(d[i]), names[int(part[i])]


def desk_clearance(grip, fingers, jaw, desk: Desk, opening: float = 1.0, step: float = 0.004):
    """(metres, part) for a CANDIDATE: wrist_clearance at its pose, the lesser of the wrist's two
    rolls. The jaw is an axis: the solver may hold the grasp with the wrist rolled half a turn
    about the fingers, and the gripper's base is not symmetric (it reaches 42 mm to one side of
    the fingers and 33 mm to the other). The solved pose is tested again with its own roll
    (grasp_stages.ChainPlanner)."""
    R, p = wrist_frame(grip, fingers, jaw)
    a = wrist_clearance(R, p, desk, opening, step)
    b = wrist_clearance(R @ np.diag([1.0, -1.0, -1.0]), p, desk, opening, step)
    return min(a, b, key=lambda t: t[0])


def _both_rolls(T) -> np.ndarray:
    """(2K, 4, 4): each grasp, then each rolled half a turn about its fingers."""
    T = np.asarray(T, dtype=np.float64).reshape(-1, 4, 4)
    return np.concatenate([T, yg.flipped(T)])


def object_clear(T, points) -> np.ndarray:
    """Per grasp: the object between the pads and nothing of the open gripper through it
    (yam_graspgenx.check_grasps "clear"), with the wrist rolled either way."""
    T = np.asarray(T, dtype=np.float64).reshape(-1, 4, 4)
    ok = yg.check_grasps(_both_rolls(T), points)["clear"]
    return ok[: len(T)] & ok[len(T) :]


def neighbours_free(T, neighbours) -> np.ndarray:
    """Per grasp: no neighbour's point inside the open gripper or between its pads
    (yam_graspgenx.scene_hits "free"), with the wrist rolled either way."""
    T = np.asarray(T, dtype=np.float64).reshape(-1, 4, 4)
    if neighbours is None or not len(neighbours):
        return np.ones(len(T), dtype=bool)
    ok = yg.scene_hits(_both_rolls(T), neighbours)["free"]
    return ok[: len(T)] & ok[len(T) :]


def _pad_hold(T, points, d0: float = yg.D0, opening: float = 1.0, long_axis=None):
    """Per grasp, how far the object reaches into the pads from the finger ends (m): the finger
    end's z in G minus the smallest z of the object's points between the pads; 0 with none
    there. The pads are 89 mm long: more than that cannot be read.

    With long_axis = (centre, unit axis, length) of a long object, also how far IN from the
    object's nearer end the pads reach: the largest of length / 2 - |along the axis| over the
    points between the pads (0 with none). Returns hold, or (hold, reach)."""
    T = np.asarray(T, dtype=np.float64).reshape(-1, 4, 4)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pad = yg.pad_gap(opening) / 2.0
    lo = np.array([-pad, -yg.FINGER_WIDTH / 2.0, yg.FINGER_X[0] - d0])
    hi = np.array([pad, yg.FINGER_WIDTH / 2.0, yg.FINGER_X[1] - d0])
    hold, reach = np.zeros(len(T)), np.zeros(len(T))
    if long_axis is not None:
        centre, axis, length = long_axis
        from_end = length / 2.0 - np.abs((pts - np.asarray(centre)) @ np.asarray(axis))
    for k in range(len(T)):
        q = (pts - T[k, :3, 3]) @ T[k, :3, :3]
        m = np.all((q > lo) & (q < hi), axis=1)
        if m.any():
            hold[k] = hi[2] - float(q[m, 2].min())
            if long_axis is not None:
                reach[k] = float(from_end[m].max())
    return hold if long_axis is None else (hold, reach)


def long_axis_of(obj: dict | None):
    """(centre, axis, length) of an object that is longer than wide, for the end-margin test;
    None for a round one (its long axis is arbitrary) or no object."""
    if obj is None or float(obj["elongation"]) < ROUND_ELONGATION:
        return None
    return np.asarray(obj["centroid"], float), _unit(obj["axes"][0]), float(obj["extents"][0])


def _clusters(P: np.ndarray, voxel: float) -> list[np.ndarray]:
    """The 26-connected sets of occupied voxels, largest first, as index arrays into P."""
    cells: dict[tuple, list[int]] = {}
    for i, v in enumerate(map(tuple, np.floor(P / voxel).astype(np.int64))):
        cells.setdefault(v, []).append(i)
    near = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    seen: set[tuple] = set()
    out = []
    for start in cells:
        if start in seen:
            continue
        seen.add(start)
        stack, comp = [start], []
        while stack:
            v = stack.pop()
            comp.extend(cells[v])
            for d in near:
                w = (v[0] + d[0], v[1] + d[1], v[2] + d[2])
                if w in cells and w not in seen:
                    seen.add(w)
                    stack.append(w)
        out.append(np.array(comp))
    return sorted(out, key=len, reverse=True)


def neighbour_clusters(
    scene,
    desk: Desk,
    above_m: float = NEIGHBOUR_ABOVE_M,
    top_m: float = NEIGHBOUR_TOP_M,
    min_points: int = 30,
    voxel: float = 0.01,
) -> list[np.ndarray]:
    """The things standing ON the desk around the object, each as its points (M, 3), largest
    first: the scene points more than top_m (3 cm) over the desk's top, in connected sets (1 cm
    voxels) of at least min_points; each set then takes the points above above_m (15 mm) under
    its own outline (grown 1 cm), so a thing keeps its foot.

    Why two heights: the stereo's desk surface ripples. On one look it sat 7 mm above the plane
    around the bar and 450 of its points within 10 cm of the bar read 15-21 mm high; taken as
    neighbours they refused every top-down pinch, and a first version that asked only that a
    connected set REACH 3 cm turned a 19 x 31 cm sheet of ripple round the bar into one obstacle.
    A thing with 30 points above 3 cm is a thing. A flat neighbour (a second bar, 2 cm) cannot be
    told from that ripple and is NOT seen here. What lies below the desk's top is the carpet or
    the robot, and the desk itself is tested as a solid (its edge from the image: the stereo's
    ran 2 cm past the true edge on one side)."""
    scene = np.asarray(scene, dtype=np.float64).reshape(-1, 3)
    if not len(scene):
        return []
    h = desk.height(scene)
    high, low = scene[h > top_m], scene[(h > above_m) & (h <= top_m)]
    out = []
    for idx in _clusters(high, voxel) if len(high) else []:
        if len(idx) < min_points:
            continue
        P = high[idx]
        if len(low):
            ab = np.stack([P @ desk.a, P @ desk.e], axis=1)
            lo, hi = ab.min(axis=0) - 0.01, ab.max(axis=0) + 0.01
            la = np.stack([low @ desk.a, low @ desk.e], axis=1)
            P = np.vstack([P, low[np.all((la >= lo) & (la <= hi), axis=1)]])
        out.append(P)
    return out


def neighbour_points(scene, desk: Desk, **kw) -> np.ndarray:
    """neighbour_clusters() as one array (N, 3), empty when nothing stands on the desk."""
    got = neighbour_clusters(scene, desk, **kw)
    return np.vstack(got) if got else np.zeros((0, 3))


def measure(
    cands: list[dict],
    points,
    desk: Desk,
    neighbours=None,
    obj: dict | None = None,
    end_margin_m: float = END_MARGIN_M,
) -> list[dict]:
    """Read every candidate against the object's points, the desk and the neighbours, in place:
    between, width_m, hold_m, straddles (the object between the pads, no finger through it),
    clear (and nothing of the gripper's body in it), desk_clear_m + desk_part, neighbour_hits +
    neighbour_between + free, and with `obj` (mask_to_points' result, a long object): reach_m
    (how far in from its end the pads reach) and on_body (reach_m >= end_margin_m, or half its
    length when it is shorter than twice that). clear, free and desk_clear_m hold for the wrist
    rolled EITHER way about the fingers (the jaw is an axis; the gripper's base is not
    symmetric). Returns cands; usable(c) is the verdict."""
    if not cands:
        return cands
    T = np.stack([c["T"] for c in cands])
    chk = yg.check_grasps(T, points)
    clear = object_clear(T, points)
    free = neighbours_free(T, neighbours)
    la = long_axis_of(obj)
    hold, reach = _pad_hold(T, points, long_axis=la) if la else (_pad_hold(T, points), None)
    need = None if la is None else min(end_margin_m, la[2] / 2.0 - 0.005)
    nb = None
    if neighbours is not None and len(neighbours):
        nb = yg.scene_hits(T, neighbours)
    for i, c in enumerate(cands):
        clear_m, part = desk_clearance(c["grip"], c["fingers"], c["jaw"], desk)
        c.update(
            between=int(chk["between"][i]),
            width_m=float(chk["width"][i]),
            hold_m=float(hold[i]),
            straddles=bool(chk["straddles"][i]),
            clear=bool(clear[i]),
            desk_clear_m=clear_m,
            desk_part=part,
            neighbour_hits=0 if nb is None else int(nb["hits"][i]),
            neighbour_between=0 if nb is None else int(nb["between"][i]),
            free=bool(free[i]),
            reach_m=None if reach is None else float(reach[i]),
            on_body=True if reach is None else bool(reach[i] >= need - 1e-9),
        )
    return cands


def usable(c: dict, clear_m: float = DESK_CLEAR_M) -> bool:
    """A measured candidate that may go to the arm planner: it straddles the object and cuts
    nothing, no neighbour is in the gripper, the pads are on the object's body, and the real
    gripper is clear_m off the desk."""
    return bool(c["clear"] and c["free"] and c["on_body"] and c["desk_clear_m"] >= clear_m - 1e-6)


def candidate(grip, fingers, jaw, *, kind: str, label: str, score: float, source: str, **meta):
    """One candidate from a grip point, a fingers direction and a jaw axis (torso_link)."""
    f = _unit(fingers)
    j = np.asarray(jaw, dtype=np.float64)
    j = _unit(j - (j @ f) * f)
    grip = np.asarray(grip, dtype=np.float64).reshape(3)
    return {
        "T": yg.wrist_to_grasp(grip, f, j),
        "grip": grip,
        "fingers": f,
        "jaw": j,
        "score": float(score),
        "source": source,
        "kind": kind,
        "label": label,
        "retreat_m": 0.0,
        **meta,
    }


def _describe(fingers, jaw, desk: Desk) -> tuple[str, str]:
    """(kind, words) for a proposed grasp from its axes against the desk."""
    f, j = _unit(fingers), _unit(jaw)
    down = float(-f @ desk.n)
    yaw = math.degrees(math.atan2(float(f @ desk.e), float(f @ desk.a)))
    if down > 0.7:
        return "top_down", "from above"
    if down < -0.7:
        return "from_below", "from below"
    jaws = "jaws vertical" if abs(float(j @ desk.n)) > 0.7 else "jaws level"
    return "side", f"level, fingers {yaw:+.0f} deg from square to the edge, {jaws}"


def diversify(cands: list[dict], pos_m: float = 0.015, ang_deg: float = 15.0) -> list[dict]:
    """The candidates best first, without near-repeats: one is dropped when a better one has its
    grip point within pos_m and both its fingers and its jaw axis within ang_deg (GraspGenX's box
    branch sweeps a face every centimetre and every 10 degrees)."""
    c0 = math.cos(math.radians(ang_deg))
    kept: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        same = any(
            np.linalg.norm(c["grip"] - k["grip"]) < pos_m
            and float(c["fingers"] @ k["fingers"]) > c0
            and abs(float(c["jaw"] @ k["jaw"])) > c0
            for k in kept
        )
        if not same:
            kept.append(c)
    return kept


def screen(
    grasps,
    scores,
    tags,
    points,
    desk: Desk,
    neighbours=None,
    *,
    threshold: float = 0.7,
    short_m: float = SHORT_M,
    clear_m: float = DESK_CLEAR_M,
    min_hold_m: float = MIN_HOLD_M,
    max_retreat_m: float = 0.03,
    max_candidates: int = 40,
    obj: dict | None = None,
    end_margin_m: float = END_MARGIN_M,
) -> tuple[list[dict], dict]:
    """GraspGenX's proposals (grasps (K, 4, 4) in torso_link, scores, tags) -> candidates, best
    score first, and the funnel {proposals, scored, straddle, free, off_desk, kept}:

      scored     score >= threshold (the demos' 0.7)
      straddle   the object between the two pads, nothing of the open gripper through it
                 (yam_graspgenx.check_grasps "clear")
      free       no neighbour inside the gripper or between the pads (scene_hits on the points
                 standing on the desk)
      off_desk   the REAL gripper at least clear_m from the desk solid, after pulling the pose
                 back along its fingers by up to max_retreat_m: the smallest retreat that leaves
                 short_m, else the one that leaves most — while the object still reaches
                 min_hold_m into the pads, still straddles and, with `obj` (a long object), the
                 pads still reach end_margin_m in from its end
      kept       after diversify() and the cap

    A proposal with a jaw under the desk's top is refused here whatever its score: GraspGenX's
    own scene filter passes those (a camera sees only the top of a desk). A pose that was pulled
    back keeps the score GraspGenX gave the pose it proposed; the label says by how much it
    moved (retreat_m)."""
    grasps = np.asarray(grasps, dtype=np.float64).reshape(-1, 4, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    tags = list(tags) if tags is not None and len(tags) == len(scores) else ["?"] * len(scores)
    funnel = {"proposals": len(scores), "scored": 0, "straddle": 0, "free": 0, "off_desk": 0}
    keep = np.flatnonzero(scores >= threshold)
    funnel["scored"] = len(keep)
    if len(keep):
        keep = keep[object_clear(grasps[keep], points)]
    funnel["straddle"] = len(keep)
    if len(keep):
        keep = keep[neighbours_free(grasps[keep], neighbours)]
    funnel["free"] = len(keep)
    steps = np.arange(0.0, max_retreat_m + 1e-9, 0.002)
    la = long_axis_of(obj)
    need = None if la is None else min(end_margin_m, la[2] / 2.0 - 0.005)

    def holds(Tb) -> bool:
        if la is None:
            return bool(_pad_hold(Tb, points)[0] >= min_hold_m)
        hold, reach = _pad_hold(Tb, points, long_axis=la)
        return bool(hold[0] >= min_hold_m and reach[0] >= need - 1e-9)

    out = []
    for i in keep[np.argsort(-scores[keep])]:
        grip, fingers, jaw = yg.grasp_to_wrist(grasps[i])
        best = None
        for back in steps:
            d, _part = desk_clearance(grip - back * fingers, fingers, jaw, desk)
            if d < clear_m:
                continue
            Tb = yg.retreated(grasps[i], back)
            if not holds(Tb) or (back > 0 and not object_clear(Tb, points)[0]):
                break  # further back holds even less
            if back > 0 and not neighbours_free(Tb, neighbours)[0]:
                continue  # pulled back into a neighbour: not this far
            if best is None or d > best[1]:
                best = (float(back), d)
            if d >= short_m:
                break
        if best is None:
            continue
        kind, words = _describe(fingers, jaw, desk)
        moved = f", pulled back {best[0] * 1000:.0f} mm" if best[0] > 0 else ""
        c = candidate(
            grip - best[0] * fingers,
            fingers,
            jaw,
            kind=kind,
            label=f"GraspGenX #{int(i)} ({tags[int(i)]}): {words}{moved}",
            score=float(scores[i]),
            source="graspgenx",
            index=int(i),
            tag=str(tags[int(i)]),
        )
        c["retreat_m"] = best[0]
        out.append(c)
    out = [
        c for c in measure(out, points, desk, neighbours, obj, end_margin_m) if usable(c, clear_m)
    ]
    funnel["off_desk"] = len(out)
    out = diversify(out)[: max(1, int(max_candidates))]
    funnel["kept"] = len(out)
    return out, funnel


# ──────────── GraspGenX: the file protocol and the server ────────────


def graspgenx_settings(env=None) -> dict:
    """Where GraspGenX is, from the environment (each with a default: the Mac's location first,
    then the Thor's staged location under $CAPRA_HOME, default /home/unitree/capra):

      CAPRA_GGX_SERVER   tcp://host:port of a running graspgenx_server.py (never port 5556: the
                         SONIC drive's). Set: the server is asked and no interpreter is started.
      CAPRA_GGX_PYTHON   the GraspGenX venv's python (runs ggx_propose.py).
                         Mac ~/.capra/venvs/graspgenx/bin/python,
                         Thor $CAPRA_HOME/.venv_graspgenx/bin/python
      CAPRA_GGX_ASSETS   the directory that holds x_grippers/<gripper>/ (GraspGenX's assets_dir).
                         ~/.capra/weights/graspgenx/custom_grippers on the Mac and, as
                         scripts/g1/install_grasp_thor.sh leaves it, on the Thor; else
                         $CAPRA_HOME/graspgenx/weights/custom_grippers
      CAPRA_GGX_GRIPPER  the gripper's name there (default yam_finray)
      CAPRA_GGX_TIMEOUT  seconds to wait for one answer (default 300)

    Returns {server, python (a path that exists, or None), assets, gripper, timeout_s}. Raises
    GraspGenXUnavailable for a timeout that is not a number."""
    env = os.environ if env is None else env
    home = Path(env.get("HOME", str(Path.home())))
    capra_home = Path(env.get("CAPRA_HOME") or "/home/unitree/capra")

    def first(name, *defaults):
        if env.get(name):
            return Path(env[name]).expanduser()
        return next((p for p in defaults if p.exists()), None)

    python = first(
        "CAPRA_GGX_PYTHON",
        home / ".capra/venvs/graspgenx/bin/python",
        capra_home / ".venv_graspgenx/bin/python",
    )
    assets = first(
        "CAPRA_GGX_ASSETS",
        home / ".capra/weights/graspgenx/custom_grippers",
        capra_home / "graspgenx/weights/custom_grippers",
    )
    timeout = env.get("CAPRA_GGX_TIMEOUT") or 300.0
    try:
        timeout = float(timeout)
        if not (math.isfinite(timeout) and timeout > 0):
            raise ValueError
    except ValueError:
        raise GraspGenXUnavailable(
            f"CAPRA_GGX_TIMEOUT={timeout!r} is not a number of seconds above 0"
        ) from None
    return {
        "server": env.get("CAPRA_GGX_SERVER") or None,
        "python": python,
        "assets": assets,
        "gripper": env.get("CAPRA_GGX_GRIPPER") or yg.NAME,
        "timeout_s": timeout,
    }


def _ask_server(addr: str, points: np.ndarray, timeout_s: float, num_grasps: int):
    """One infer_object over GraspGenX's wire (msgpack on ZMQ REQ/REP, arrays as msgpack_numpy
    writes them), with the gripper as its 12 numbers: no file of ours is needed on the server.
    The server keeps no seed: two calls differ by a few proposals."""
    try:
        import msgpack
        import zmq
    except ImportError as exc:
        raise GraspGenXUnavailable(f"CAPRA_GGX_SERVER is set but {exc.name} is not installed here")

    def enc(o):
        if isinstance(o, np.ndarray):
            o = np.ascontiguousarray(o)
            return {
                b"nd": True,
                b"type": o.dtype.str,
                b"kind": b"",
                b"shape": list(o.shape),
                b"data": o.tobytes(),
            }
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)

    def dec(d):
        if b"nd" in d:
            a = np.frombuffer(d[b"data"], dtype=np.dtype(d[b"type"]))
            return a.reshape(d[b"shape"]).copy() if d[b"nd"] is True else a[0]
        return d

    sweep = {
        k: (np.asarray(v, np.float32) if isinstance(v, (list, tuple, np.ndarray)) else v)
        for k, v in yg.sweep_volume_params().items()
    }
    req = {
        "action": "infer_object",
        "point_cloud": np.asarray(points, np.float32),
        "sweep_volume_params": sweep,
        "planner": "graspmoe",
        "num_grasps": int(num_grasps),
        "moe_z_offsets_cm": [-2.0, 0.0],
        "moe_obb_density": "dense-topandside",
    }
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
    sock.setsockopt(zmq.SNDTIMEO, int(timeout_s * 1000))
    try:
        sock.connect(addr)
        sock.send(msgpack.packb(req, default=enc, use_bin_type=True))
        rep = msgpack.unpackb(sock.recv(), raw=False, object_hook=dec)
    except zmq.ZMQError as exc:
        raise GraspGenXUnavailable(f"the GraspGenX server at {addr} did not answer ({exc})")
    finally:
        sock.close(0)
    if isinstance(rep, dict) and "error" in rep:
        raise GraspGenXUnavailable(f"the GraspGenX server at {addr} refused: {rep['error']}")
    return (
        np.asarray(rep["grasps"], np.float32).reshape(-1, 4, 4),
        np.asarray(rep["confidences"], np.float32).reshape(-1),
        [str(t) for t in rep.get("branch_tags", [])],
    )


def _checked(grasps, scores, tags, who: str):
    """An answer as (grasps (K, 4, 4) float32, scores (K,) float32, tags [K str]), or
    GraspGenXUnavailable saying what is wrong with it: a worker or a server that exits well and
    answers nonsense is as unusable as one that does not answer."""
    try:
        grasps = np.asarray(grasps, dtype=np.float32).reshape(-1, 4, 4)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        tags = [str(t) for t in np.asarray(tags).reshape(-1)]
    except (TypeError, ValueError) as exc:
        raise GraspGenXUnavailable(f"{who} answered arrays of the wrong shape ({exc})") from exc
    if len(grasps) != len(scores):
        raise GraspGenXUnavailable(f"{who} answered {len(grasps)} grasps and {len(scores)} scores")
    if not (np.isfinite(grasps).all() and np.isfinite(scores).all()):
        raise GraspGenXUnavailable(f"{who} answered poses or scores that are not finite")
    if len(tags) != len(scores):
        tags = ["?"] * len(scores)
    return grasps, scores, tags


def propose_graspgenx(
    points,
    work_dir,
    *,
    settings: dict | None = None,
    planner: str = "graspmoe",
    num_grasps: int = 200,
    seed: int = 0,
    max_points: int = 6000,
) -> dict:
    """Every proposal GraspGenX makes for one object's points (N, 3, torso_link, metres), with
    their scores, unsorted and unfiltered: {grasps (K, 4, 4), scores (K,), tags (K,), meta}.

    THE FILE PROTOCOL (capra.grasp_proposals/1), when no server is set. Written into work_dir:
      ggx_request.json  {"protocol", "cloud": <.npz with `points` (N, 3) float32>, "gripper":
                        "yam_finray", "assets_dir", "planner", "num_grasps", "seed",
                        "max_points", "out": <.npz>}
      ggx_cloud.npz     points
    then  <CAPRA_GGX_PYTHON> ggx_propose.py --request ggx_request.json  writes
      ggx_grasps.npz    grasps (K, 4, 4) float32: the pose of the gripper's base frame G in the
                        cloud's frame (+Z approach, +X closing; yam_graspgenx's docstring),
                        scores (K,) float32 in 0..1, tags (K,) "diff" | "obb", and `reply`, a JSON
                        string {"protocol", "gripper", "device", "seconds", "n_points", ...}
    and exits 0; anything else is GraspGenXUnavailable with the worker's last lines. Any program
    that reads that request and writes that file can stand in for GraspGenX (settings["worker"]
    names another one; the tests use that).

    Raises GraspGenXUnavailable when there is no interpreter, the worker fails or times out, or
    the server does not answer."""
    s = graspgenx_settings() if settings is None else settings
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    t0 = time.time()
    if s["server"]:
        try:
            answer = _ask_server(s["server"], points, s["timeout_s"], num_grasps)
        except (KeyError, TypeError, ValueError) as exc:
            raise GraspGenXUnavailable(
                f"the GraspGenX server at {s['server']} answered something unreadable ({exc!r})"
            ) from exc
        grasps, scores, tags = _checked(*answer, f"the GraspGenX server at {s['server']}")
        meta = {"mode": "server", "server": s["server"], "seconds": time.time() - t0}
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        with open(work / "ggx_grasps.npz", "wb") as f:  # what it answered, as the worker writes it
            reply = json.dumps({"protocol": PROTOCOL, "gripper": "sweep volume", **meta})
            np.savez(f, grasps=grasps, scores=scores, tags=np.asarray(tags), reply=reply)
        return {"grasps": grasps, "scores": scores, "tags": tags, "meta": meta}
    if s["python"] is None or not Path(s["python"]).exists():
        raise GraspGenXUnavailable(
            "no GraspGenX interpreter: set CAPRA_GGX_PYTHON (or CAPRA_GGX_SERVER) — looked for "
            "~/.capra/venvs/graspgenx/bin/python and $CAPRA_HOME/.venv_graspgenx/bin/python"
        )
    if s["assets"] is None:
        raise GraspGenXUnavailable(
            "no GraspGenX assets directory: set CAPRA_GGX_ASSETS to the directory that holds "
            "x_grippers/ (yam_graspgenx.py --out <it> writes the gripper there)"
        )
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cloud, out, request = work / "ggx_cloud.npz", work / "ggx_grasps.npz", work / "ggx_request.json"
    np.savez_compressed(cloud, points=points)
    out.unlink(missing_ok=True)
    request.write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "cloud": str(cloud.resolve()),
                "gripper": s["gripper"],
                "assets_dir": str(Path(s["assets"]).expanduser()),
                "planner": planner,
                "num_grasps": int(num_grasps),
                "seed": int(seed),
                "max_points": int(max_points),
                "out": str(out.resolve()),
            },
            indent=1,
        )
    )
    worker = s.get("worker") or HERE / "ggx_propose.py"
    cmd = [str(s["python"]), str(worker), "--request", str(request)]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=s["timeout_s"])
    except subprocess.TimeoutExpired:
        raise GraspGenXUnavailable(f"GraspGenX did not answer in {s['timeout_s']:.0f} s ({cmd[0]})")
    except OSError as exc:
        raise GraspGenXUnavailable(f"cannot start {cmd[0]}: {exc}")
    if run.returncode != 0 or not out.exists():
        tail = " | ".join((run.stderr or run.stdout).strip().splitlines()[-3:])
        raise GraspGenXUnavailable(f"ggx_propose.py exited {run.returncode}: {tail[:400]}")
    try:
        with np.load(out, allow_pickle=False) as d:
            reply = json.loads(str(d["reply"])) if "reply" in d.files else {}
            answer = (d["grasps"], d["scores"], d["tags"] if "tags" in d.files else [])
    except (OSError, KeyError, ValueError) as exc:
        raise GraspGenXUnavailable(f"ggx_propose.py wrote an unreadable answer ({exc!r})") from exc
    if not isinstance(reply, dict):
        raise GraspGenXUnavailable(f"ggx_propose.py's reply is not an object: {str(reply)[:80]}")
    grasps, scores, tags = _checked(*answer, "ggx_propose.py")
    meta = {"mode": "subprocess", "python": str(s["python"]), "seconds": time.time() - t0}
    return {"grasps": grasps, "scores": scores, "tags": tags, "meta": {**meta, **reply}}


# ──────────── the geometric fallback ────────────


def classify(obj: dict) -> dict:
    """What kind of thing this is for the fallback generator, from mask_to_points' result:
    {tall (it stands at least TALL_M high), round (length / width under ROUND_ELONGATION),
    length_m, width_m, height_m}."""
    L, W, H = (float(v) for v in obj["extents"])
    if obj.get("height_m") is not None:
        H = float(obj["height_m"])
    return {
        "tall": H >= TALL_M,
        "round": float(obj["elongation"]) < ROUND_ELONGATION,
        "length_m": L,
        "width_m": W,
        "height_m": H,
    }


def upright_base(obj: dict) -> np.ndarray:
    """Where an upright object's axis meets the desk: the middle of its outline's footprint when
    there is one (by_plane), else of its depth points. The depth points are the surface the
    camera saw, so their middle sits toward the camera from the axis (5-12 mm on a
    paper cup); the outline's is within a few millimetres of it for a thing that tapers."""
    fit = obj.get("by_plane") or {}
    return np.asarray(fit.get("base_centre", obj["base_centre"]), dtype=np.float64)


def overhang(obj: dict, desk: Desk) -> dict:
    """How the object's near end lies against the desk's edge, as stand_plan4.py read it:
    {over_m (how far the near end, at desk level, is past the edge: negative when it is on the
    desk), E0 (where the object's centre line, at desk level, crosses the edge; None when the long
    axis runs along the edge), square (cos of the angle between the long axis and `a`)}."""
    H = classify(obj)["height_m"]
    ax = _unit(obj["axes"][0])  # the long axis, pointing back at the robot
    near_d = np.asarray(obj["near_end"], dtype=np.float64) - desk.n * H
    over = -float(desk.depth(near_d))
    den = float((-ax) @ desk.a)
    E0 = near_d + (-ax) * (over / den) if den > 0.5 else None
    return {"over_m": over, "E0": E0, "square": den}


def edge_pinches(obj: dict, desk: Desk, *, short_m: float = SHORT_M, yaws_deg=EDGE_YAWS_DEG):
    """Pinches of the end that hangs over the desk's edge: the jaws vertical (one above the
    object, one below it in front of the desk's face), the fingers level and turned yaw degrees
    about the vertical toward the robot's left (0: square to the edge, into the desk; 90: along
    the edge, from the right arm's own side). stand_plan4.py's frame_for() for the yaws it
    played (up to 30): the pads' middle line through the middle of the overhanging part at half
    the object's height, the middle of the REAL finger end short_m before the desk's face. Past
    30 degrees it is the finger end's nearer corner that stays short_m from the face, and the
    finger end goes no more than 15 mm past the object (turned along the edge it would never
    reach the face, and the object would sit at the pads' root). Also offered: the object's own
    direction, when it is within 40 degrees of square to the edge. Returns (candidates, why
    none)."""
    info = classify(obj)
    oh = overhang(obj, desk)
    H, over, E0 = info["height_m"], oh["over_m"], oh["E0"]
    if E0 is None:
        return [], "its long axis runs along the desk's edge: no end hangs over it"
    if over < MIN_OVERHANG_M:
        where = f"{over * 100:.1f} cm past" if over > 0 else f"{-over * 100:.1f} cm in from"
        need = f"a pinch needs {MIN_OVERHANG_M * 100:.0f} cm over it"
        return [], f"its near end is {where} the desk's edge ({need})"
    if H > PAD_GAP_M - 2 * JAW_SPARE_M:
        return [], f"it is {H * 1000:.0f} mm thick: the jaws open {PAD_GAP_M * 1000:.0f} mm"
    n, a, e = desk.n, desk.a, desk.e
    ax = _unit(obj["axes"][0])
    own = math.degrees(math.atan2(float(-ax @ e), float(-ax @ a)))
    yaws = [float(y) for y in yaws_deg]
    if abs(own) <= 40.0 and all(abs(own - y) > 4.0 for y in yaws):
        yaws.append(round(own, 1))
    sh = _unit(obj["axes"][1])
    out = []
    for yaw in yaws:
        c_, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        f = c_ * a + s_ * e
        cov = E0 - a * (over / 2) + n * (H / 2)  # the middle of the overhanging part
        # the REAL finger end short_m before the desk's face: its middle up to 30 degrees (as
        # the robot played it), its nearer CORNER past that (the finger is
        # 20 mm wide, and turned it brings a corner 10 mm * sin(yaw) nearer the face) — and never
        # more than 15 mm past the object: fingers turned along the edge never reach the face,
        # and the object must stay in the pads, not at their root
        corner = 0.0 if abs(yaw) <= 30.0 else yg.FINGER_WIDTH / 2 * abs(s_)
        across = (abs(float(f @ ax)) * over + abs(float(f @ sh)) * info["width_m"]) / 2
        reach = min((over / 2 - short_m - corner) / max(c_, 1e-6), across + 0.015)
        out.append(
            candidate(
                cov + f * reach - f * (TIP_REAL_M - GRIP_M),
                f,
                n,
                kind="edge_pinch",
                label=f"edge pinch, jaws vertical, fingers {yaw:+.0f} deg",
                # a prior, not a model's score: the robot played this pinch
                # at 20, 30 and 35 degrees; further round nobody has
                score=0.90 if abs(yaw) <= 30.0 else 0.80,
                source="geometric",
                yaw_deg=yaw,
                expect_width_m=H,
            )
        )
    return out, ""


def top_down_pinches(
    obj: dict,
    desk: Desk,
    *,
    tip_clear_m: float = TIP_CLEAR_M,
    short_m: float = SHORT_M,
    stations=(0.0, 0.2, 0.35, -0.2),
):
    """Pinches from above across the object's width: the fingers down the desk's normal, the jaws
    along the short axis, at `stations` along the long axis (fractions of the length from the
    middle, positive toward the robot). Over the desk the finger ends stop tip_clear_m above its
    top; over a part that hangs past the edge by the finger's half width and short_m, the grip
    point goes to half the object's height. Returns (candidates, why none)."""
    info = classify(obj)
    L, W, H = info["length_m"], info["width_m"], info["height_m"]
    if W > PAD_GAP_M - 2 * JAW_SPARE_M:
        return [], f"it is {W * 1000:.0f} mm wide: the jaws open {PAD_GAP_M * 1000:.0f} mm"
    if H - tip_clear_m < MIN_HOLD_M:
        least = f"{MIN_HOLD_M * 1000:.0f} mm"
        return [], f"it is {H * 1000:.0f} mm high: the pads would hold less than {least} of it"
    n = desk.n
    ax, sh = _unit(obj["axes"][0]), _unit(obj["axes"][1])
    top = np.asarray(obj["top_centre"], dtype=np.float64)
    out = []
    for s in stations:
        p_top = top + ax * (s * L)
        base = p_top - n * H
        depth = float(desk.depth(base))
        if depth >= -0.002:
            grip = base + n * (tip_clear_m + TIP_REAL_M - GRIP_M)
            where = "over the desk"
        elif depth <= -(yg.FINGER_WIDTH / 2 + short_m):
            grip = base + n * (H / 2)
            where = "past the edge"
        else:
            continue  # the fingers would come down on the desk's edge
        out.append(
            candidate(
                grip,
                -n,
                sh,
                kind="top_down",
                label=f"top-down across the width, {s * L * 100:+.0f} cm along it ({where})",
                score=0.75,
                source="geometric",
                station=float(s),
                expect_width_m=W,
            )
        )
    return out, "" if out else "no station clears the desk's edge"


#: tilted front pinches (on a recorded look, the one family that kept the wrist off its limits
#: from where the robot stood, and the one that reached the bar's middle): the fingers this far from
#: straight down, turned this far about the support's normal from square to its edge, at these
#: stations along the object (fractions of its length from the middle, positive toward the robot)
TILT_DEG = (20.0, 30.0, 40.0, 50.0, 60.0, 70.0)
TILT_YAWS_DEG = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0)
TILT_STATIONS = (0.25, 0.15, 0.0, -0.1)
#: kept above DESK_CLEAR_M: the poster re-checks the grasp pose on the live joints, and a waist
#: 0.004 rad off the look's took a 7 mm plan under 6 mm
TILT_SPARE_M = 0.004


def _turned(v, k, deg: float) -> np.ndarray:
    """v turned deg degrees about the unit axis k (right hand)."""
    t = math.radians(deg)
    v, k = np.asarray(v, dtype=np.float64), np.asarray(k, dtype=np.float64)
    return v * math.cos(t) + np.cross(k, v) * math.sin(t) + k * float(k @ v) * (1 - math.cos(t))


def tilted_front_pinches(
    obj: dict,
    desk: Desk,
    *,
    tilts=TILT_DEG,
    yaws=TILT_YAWS_DEG,
    stations=TILT_STATIONS,
    clear_m: float = DESK_CLEAR_M + TILT_SPARE_M,
    max_back_m: float = 0.09,
):
    """Pinches across a flat object's width from in front and above: the fingers tilted `tilts`
    degrees from straight down toward the support's far side (turned `yaws` about its normal),
    the jaws level across the width, the grip point at half the object's height at each station,
    then pulled back along the fingers until the real gripper keeps clear_m off the support.
    Between the top-down pinch (the wrist far from where SONIC holds it when the object is well in
    on the support) and the edge pinch (only for an end over the edge). Returns (candidates, why
    none)."""
    info = classify(obj)
    L, W, H = info["length_m"], info["width_m"], info["height_m"]
    if W > PAD_GAP_M - 2 * JAW_SPARE_M:
        return [], f"it is {W * 1000:.0f} mm wide: the jaws open {PAD_GAP_M * 1000:.0f} mm"
    ax, sh = _unit(obj["axes"][0]), _unit(obj["axes"][1])
    n, a = desk.n, desk.a
    top = np.asarray(obj["top_centre"], dtype=np.float64)
    out = []
    for s in stations:
        mid = top + ax * (s * L) - n * (H / 2)
        for tilt in tilts:
            t = math.radians(tilt)
            for yaw in yaws:
                f = _unit(-n * math.cos(t) + _turned(a, n, yaw) * math.sin(t))
                j = sh - float(sh @ f) * f
                if np.linalg.norm(j) < 1e-6:
                    continue
                j = _unit(j)
                grip = None
                for back in np.arange(0.0, max_back_m + 1e-9, 0.002):
                    d, _part = desk_clearance(mid - f * back, f, j, desk)
                    if d >= clear_m:
                        grip = mid - f * back
                        break
                if grip is None:
                    continue
                label = (
                    f"tilted front pinch across the width, {tilt:.0f} deg from vertical, yaw "
                    f"{yaw:+.0f} deg, {s * L * 100:+.0f} cm along"
                )
                out.append(
                    candidate(
                        grip,
                        f,
                        j,
                        kind="tilted",
                        label=label,
                        score=0.8,
                        source="geometric",
                        station=float(s),
                        tilt_deg=float(tilt),
                        yaw_deg=float(yaw),
                        expect_width_m=W,
                    )  # fmt: skip
                )
    return out, "" if out else "no tilt keeps the gripper off the desk"


#: the side pinches' heights as fractions of the object's height: mid height, and higher — at a
#: counter, a mid-height pinch of a 10 cm can left the real finger envelope 10 mm above
#: the counter in the plan and 2 mm on the live joints; 0.7 buys ~2 cm of desk room
SIDE_PINCH_HEIGHTS = (0.5, 0.7)


def side_pinches(
    obj: dict,
    desk: Desk,
    *,
    diameter_m: float | None = None,
    thetas_deg=SIDE_THETAS_DEG,
    heights=SIDE_PINCH_HEIGHTS,
    view=None,
):
    """Pinches of an upright object from the side at mid height: the fingers level, pointing at
    its axis from theta degrees about the vertical (0: square to the edge, into the desk; +90:
    along the edge toward the robot's left), the jaws level, closing across it. `diameter_m` is
    what the jaws must pass (silhouette_width; default the larger in-plane extent). `view` (a
    torso direction from the camera to the object) ranks the directions: the jaws closing ACROSS
    the line of sight meet the sides the camera measured. A round object gets every theta; one
    that is longer than wide only the two directions along its length. Returns (candidates, why
    none)."""
    info = classify(obj)
    H = info["height_m"]
    D = (
        float(diameter_m)
        if diameter_m
        else (info["length_m"] if info["round"] else info["width_m"])
    )
    spare = (PAD_GAP_M - D) / 2
    if spare < JAW_SPARE_M:
        return [], f"it is {D * 1000:.0f} mm across: the jaws open {PAD_GAP_M * 1000:.0f} mm"
    n, a, e = desk.n, desk.a, desk.e
    base = upright_base(obj)
    if info["round"]:
        thetas = [float(t) for t in thetas_deg]
    else:
        ax = _unit(obj["axes"][0])
        t0 = math.degrees(math.atan2(float(-ax @ e), float(-ax @ a)))
        thetas = [t0, t0 + 180.0]
    v = None
    if view is not None:
        v = np.asarray(view, dtype=np.float64) - float(np.asarray(view) @ n) * n
        v = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-6 else None
    out = []
    for hf in heights:
        for th in thetas:
            f = math.cos(math.radians(th)) * a + math.sin(math.radians(th)) * e
            score = 0.80 if v is None else 0.85 - 0.15 * float(np.linalg.norm(np.cross(f, v)))
            out.append(
                candidate(
                    base + n * (hf * H),
                    f,
                    np.cross(n, f),
                    kind="side_pinch",
                    label=f"side pinch at {hf * H * 100:.0f} cm, fingers {th:+.0f} deg",
                    score=score,
                    source="geometric",
                    theta_deg=float(th),
                    expect_width_m=D,
                    jaw_spare_m=spare,
                )
            )
    return out, ""


def geometric_candidates(
    obj: dict, desk: Desk, *, short_m: float = SHORT_M, diameter_m: float | None = None, view=None
) -> tuple[list[dict], list[str]]:
    """The candidates that need no model, for two shapes and their kin:

      a flat object      pinches of the end that hangs over the desk's edge (edge_pinches),
                         top-down pinches across its width (top_down_pinches), and tilted
                         front pinches across its width (tilted_front_pinches)
      an upright object  side pinches at mid height (side_pinches): from every direction when it
                         is round, along its length when it is not; top-down across its width too
                         when it is narrow enough

    Returns (candidates, notes): the notes say what was not offered and why. Nothing here knows
    the arm: grasp_stages.py decides what is reachable."""
    info = classify(obj)
    cands, notes = [], []
    if info["tall"]:
        got, why = side_pinches(obj, desk, diameter_m=diameter_m, view=view)
        cands += got
        if why:
            notes.append(f"no side pinch: {why}")
        if not info["round"]:
            got, why = top_down_pinches(obj, desk, short_m=short_m)
            cands += got
    else:
        got, why = edge_pinches(obj, desk, short_m=short_m)
        cands += got
        if why:
            notes.append(f"no edge pinch: {why}")
        got, why = top_down_pinches(obj, desk, short_m=short_m)
        cands += got
        if why:
            notes.append(f"no top-down pinch: {why}")
        got, why = tilted_front_pinches(obj, desk)
        cands += got
        if why:
            notes.append(f"no tilted front pinch: {why}")
    return cands, notes


# ──────────── the stages' geometry ────────────


def _jaws_vertical(cand: dict, desk: Desk) -> bool:
    return abs(float(cand["jaw"] @ desk.n)) > math.cos(math.radians(25.0))


def approach_offsets(cand: dict, desk: Desk, side: str = "right") -> dict:
    """Where the PRE-GRASP sits against the grasp, as displacements of the grip point (torso):
    {"back": [(words, d)], "sideways": [(words, d)]}, each in the order to try.

    back      along the grasp's own approach: 10, 8, 6 cm against the fingers. The object then
              enters through the gripper's mouth.
    sideways  for when backing off puts the arm in the body or the desk. Every displacement is
              square to the jaw axis, so the object passes between the open pads. With the jaws
              vertical (a pinch at the desk's edge) they are the measured ones: 10 cm toward
              the arm's own side along the edge and 7 cm back from the desk, and its three
              variants; then the same on the other side. Otherwise along the gripper's open side
              (fingers x jaw), whichever way does not come up from under the desk. None goes
              deeper along the fingers than the grasp."""
    f, j = cand["fingers"], cand["jaw"]
    n, a = desk.n, desk.a
    own = -desk.e if side == "right" else desk.e
    back = [(f"{b * 100:.0f} cm back along the fingers", -f * b) for b in (0.10, 0.08, 0.06)]
    combos = ((0.10, 0.07), (0.10, 0.05), (0.12, 0.06), (0.08, 0.04))
    sideways = []
    if _jaws_vertical(cand, desk):
        for lat, word in ((own, side), (-own, "left" if side == "right" else "right")):
            for s, b in combos:
                words = f"{s * 100:.0f} cm to the {word} along the edge, {b * 100:.0f} cm back"
                sideways.append((words + " from the desk", lat * s - a * b))
    else:
        z = np.cross(f, j)
        for zd in sorted((z, -z), key=lambda v: -float(v @ (own + n))):
            if float(zd @ n) < -0.3:
                continue
            word = "up" if float(zd @ n) > 0.7 else ("down" if float(zd @ n) < -0.7 else "sideways")
            for s, b in combos:
                words = f"{s * 100:.0f} cm {word} out of the open jaws, {b * 100:.0f} cm back"
                sideways.append((words + " along the fingers", zd * s - f * b))
    # never deeper along the fingers than the grasp itself: the gripper's base would sweep
    # through the object on the way in
    sideways = [(w, d) for w, d in sideways if float(d @ f) <= 1e-9]
    return {"back": back, "sideways": sideways}


def lift_offsets(cand: dict, desk: Desk, side: str = "right") -> list:
    """Where the LIFT ends against the grasp, as displacements of the grip point: [(words, d)] in
    the order to try. A pinch at the desk's edge lifts as the robot's first grasps did (5 cm up and 8 cm
    toward the arm's own side along the edge, then 4 and 8); anything else straight up first."""
    n = desk.n
    own = -desk.e if side == "right" else desk.e
    edge = [(0.05, 0.08, 0.0), (0.04, 0.08, 0.0), (0.06, 0.04, 0.0), (0.06, 0.0, 0.0)]
    other = [(0.06, 0.0, 0.0), (0.05, 0.04, 0.0), (0.08, 0.0, 0.0), (0.04, 0.0, 0.0)]
    # last: away from the counter, then up — for a thing
    # standing on the arm's own side, where every lift above goes
    retreat = [(0.06, 0.0, 0.08), (0.05, 0.0, 0.05)]
    out = []
    for dz, r, back in (edge if _jaws_vertical(cand, desk) else other) + retreat:
        words = f"{dz * 100:.0f} cm up"
        words += f", {r * 100:.0f} cm to the {side}" if r else ""
        words += f", {back * 100:.0f} cm back from the counter" if back else ""
        out.append((words, n * dz + own * r - desk.a * back))
    return out


def apply_corrections(
    desired_scene: dict, desk: Desk, corrections: dict | None
) -> tuple[dict, dict]:
    """The two corrections (grasp_corrections.json), applied to where the
    grip point should END each stage. `desired_scene` = {stage: grip point in the torso frame of
    the LOOK}, stages "PRE-GRASP", "GRASP", "LIFT". Returns (desired, commanded):

      desired    where the grip point should read in the torso frame WHILE the arm is out:
                 desired_scene + a * toward_desk + e * left (the torso shift: SONIC lets the waist
                 yaw 2-4 degrees while the right arm reaches, so desk-fixed things sit 16-26 mm
                 further to the robot's left in the torso frame)
      commanded  what to ask the arm for: desired - the hand offset of that stage (the hand lands
                 a few centimetres from its command; position only)

    A stage a correction does not name is left as it is; `corrections` None, or either part
    missing or {"enabled": false}, applies nothing of it."""
    corrections = corrections or {}
    shift = corrections.get("torso_shift") or {}
    hand = corrections.get("hand_offsets") or {}
    by_shift = shift.get("by_stage", {}) if shift.get("enabled", True) else {}
    by_hand = hand.get("by_stage", {}) if hand.get("enabled", True) else {}
    w0 = (
        np.asarray(hand.get("default", (0.0, 0.0, 0.0)), dtype=np.float64)
        if hand.get("enabled", True)
        else np.zeros(3)
    )
    desired, commanded = {}, {}
    for k, p in desired_scene.items():
        p = np.asarray(p, dtype=np.float64)
        if k in by_shift:
            p = p + desk.a * float(by_shift[k][0]) + desk.e * float(by_shift[k][1])
        desired[k] = p
        commanded[k] = p - np.asarray(by_hand.get(k, w0), dtype=np.float64)
    return desired, commanded


def sweep_hits(wrist_poses, points) -> np.ndarray:
    """Per wrist pose ((K, 4, 4): wrist_yaw_link in the points' frame), how many of the object's
    points lie inside the open REAL gripper's fingers, carriers, base or motor (the exact boxes:
    no margin). For a gripper on its way in: any hit is the gripper pushing the object."""
    T = yg.wrist_pose_to_grasp(np.asarray(wrist_poses, dtype=np.float64).reshape(-1, 4, 4))
    c = yg.check_grasps(T, points, margin_m=0.0)
    return c["in_fingers"] + c["in_body"]


#: a cloud belongs to its object when at least this share of its points lies within
#: OBJECT_FIT_M of the object's primitive (measured: 100 % within 5 mm on the recorded looks)
OBJECT_FIT_SHARE = 0.5
OBJECT_FIT_M = 0.02


def primitive_distance(held: dict, points, wrist=None) -> np.ndarray:
    """How far each of `points` (N, 3) lies outside a held_primitive (0 inside), in metres.
    `wrist` = (R, p) is the wrist the primitive is seen from; None when it was made with the
    identity (the primitive is then in the points' own frame)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if wrist is not None:
        pts = (pts - np.asarray(wrist[1], dtype=np.float64)) @ np.asarray(
            wrist[0], dtype=np.float64
        )
    loc = (pts - np.asarray(held["pos"], dtype=np.float64)) @ np.asarray(
        held["R"], dtype=np.float64
    )
    if held["type"] == "cylinder":
        out = np.stack(
            [
                np.linalg.norm(loc[:, :2], axis=1) - float(held["radius"]),
                np.abs(loc[:, 2]) - float(held["half_height"]),
            ],
            axis=1,
        )
    else:
        out = np.abs(loc) - np.asarray(held["half"], dtype=np.float64)
    return np.linalg.norm(np.maximum(out, 0.0), axis=1)


def object_fault(obj, points=None) -> str | None:
    """Why `obj` (mask_to_points' result or its summary, as a plan file carries it) cannot stand
    for the held object, or None: its numbers must be the shapes held_primitive reads (a scalar
    would broadcast into a centre metres away and every clearance would pass), finite, its axes
    a frame; and with `points` (its cloud), the cloud must lie where the object's primitive is —
    the two are the same thing, or the plan was put together from two."""
    if not isinstance(obj, dict):
        return "it is not an object"
    try:
        axes = np.asarray(obj["axes"], dtype=np.float64)
        extents = np.asarray(obj["extents"], dtype=np.float64)
        centre = np.asarray(obj["base_centre"], dtype=np.float64)
        fit = (obj.get("by_plane") or {}).get("base_centre")
        fit = centre if fit is None else np.asarray(fit, dtype=np.float64)
        height = float(obj.get("height_m", extents.reshape(-1)[-1]))
        elongation = float(obj["elongation"])
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return f"a number of it is missing or unreadable ({exc!r})"
    if axes.shape != (3, 3) or extents.shape != (3,) or centre.shape != (3,) or fit.shape != (3,):
        return "its axes, extents or base_centre do not have the shapes (3, 3), (3,), (3,)"
    nums = np.concatenate([axes.ravel(), extents, centre, fit, [height, elongation]])
    if not np.isfinite(nums).all():
        return "a number of it is not finite"
    if np.abs(axes @ axes.T - np.eye(3)).max() > 0.02:
        return "its axes are not three unit vectors at right angles"
    if extents.min() <= 0 or height <= 0 or extents.max() > 1.0 or height > 1.0:
        return "its extents are not sizes between 0 and 1 m"
    if points is not None:
        held = held_primitive(obj, wrist=(np.eye(3), np.zeros(3)))
        share = float((primitive_distance(held, points) <= OBJECT_FIT_M).mean())
        if share < OBJECT_FIT_SHARE:
            return (
                f"only {share * 100:.0f} % of its cloud lies within {OBJECT_FIT_M * 1000:.0f} mm "
                "of where it says the object is"
            )
    return None


def held_primitive(obj: dict, cand: dict | None = None, jaw=None, wrist=None) -> dict:
    """The object as the gripper carries it after the close: one primitive in the WRIST frame,
    where it sat at the grasp pose. {"type": "box", "half": (3,), "pos": (3,), "R": (3, 3)} with
    R's columns the object's long, short and up axes in the wrist frame; a round upright object
    is {"type": "cylinder", "radius", "half_height", "pos", "R"} with its axis along R's third
    column. For the clearance of the lift and the carry (grasp_stages.py).

    The wrist it is seen from: `wrist` = (R, p), the wrist's pose AS THE ARM HOLDS IT (the solved
    pose, where the hand is expected to be): the solver's pose is up to its tolerance (4 mm, 6
    degrees) off the candidate's ideal one and has ONE roll about the fingers. Without it, the
    candidate's ideal pose, with `jaw` as the wrist's y when given: the candidate's jaw is an
    axis, and with the other sign an object held off the wrist's axis sits on the other side of
    it (a bar: 28 mm)."""
    info = classify(obj)
    if wrist is not None:
        Rw, pw = np.asarray(wrist[0], dtype=np.float64), np.asarray(wrist[1], dtype=np.float64)
    else:
        Rw, pw = wrist_frame(cand["grip"], cand["fingers"], cand["jaw"] if jaw is None else jaw)
    A = np.asarray(obj["axes"], dtype=np.float64)
    A = np.stack([_unit(A[0]), _unit(A[1]), _unit(A[2])], axis=1)  # columns in torso
    if np.linalg.det(A) < 0:
        A[:, 1] = -A[:, 1]
    base = upright_base(obj) if info["tall"] else np.asarray(obj["base_centre"], dtype=np.float64)
    centre = base + A[:, 2] * (info["height_m"] / 2)
    out = {"pos": Rw.T @ (centre - pw), "R": Rw.T @ A}
    if info["tall"] and info["round"]:
        out.update(
            type="cylinder",
            radius=max(info["length_m"], info["width_m"]) / 2,
            half_height=info["height_m"] / 2,
        )
    else:
        out.update(
            type="box",
            half=np.array([info["length_m"], info["width_m"], info["height_m"]]) / 2,
        )
    return out
