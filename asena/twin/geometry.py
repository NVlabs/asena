"""Lidar geometry the agent may trust: registration, standing, the floor fit, the column map, rays.

Each rule here was learned on recorded bags (refs/sensors.md):
  - the SLAM pose applies to the FLU wire points as-is, THEN the (x, -y, -z) flip levels the map;
  - fuse only standing windows (speed < 0.05 m/s, yaw rate < 0.05 rad/s);
  - SLAM tilt is off by ~4° (p95 5°): a per-window floor fit on the 1–4 m ring replaces it;
  - use returns within 10 m and beyond 0.55 m; count obstacles from 0.3 m above the floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

F = np.diag([1.0, -1.0, -1.0])  # RAW SLAM map (z down, y right) -> levelled FLU map
STILL_SPEED = 0.05  # m/s
STILL_YAWRATE = 0.05  # rad/s
R_MIN, R_MAX = 0.55, 10.0
OBSTACLE_Z = 0.3


def quat_to_R(q_xyzw) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def register(points_body: np.ndarray, pos, quat_xyzw) -> tuple[np.ndarray, np.ndarray, float]:
    """FLU wire points + SLAM pose -> (points in the levelled map, robot xyz in the map, yaw rad).
    The one ordering that holds on this robot: rotate/translate first, flip second."""
    R = quat_to_R(quat_xyzw)
    P = np.asarray(points_body, float).reshape(-1, 3)
    M = ((R @ P.T).T + np.asarray(pos, float)) @ F.T
    rob = F @ np.asarray(pos, float)
    fwd = F @ R[:, 0]
    return M, rob, math.atan2(fwd[1], fwd[0])


def to_map_xy(x_flu: float, y_flu: float) -> tuple[float, float]:
    """A levelled-FLU point -> the MAP frame goto()/state() speak (raw SLAM: y to the right).
    Everything in asena.twin is FLU; a goal you send is (x, -y). Heading likewise flips sign."""
    return float(x_flu), -float(y_flu)


def is_standing(speed_mps: float, yawrate_rps: float) -> bool:
    return abs(speed_mps) < STILL_SPEED and abs(yawrate_rps) < STILL_YAWRATE


@dataclass
class FloorFit:
    ok: bool
    R_level: np.ndarray  # rotates the input frame so the floor normal is +z
    z_floor: float  # floor height in the LEVELLED input frame (subtract it)
    tilt_deg: float
    n_points: int
    reason: str = ""


def floor_fit(
    points_rel: np.ndarray,
    r_min: float = 1.0,
    r_max: float = 4.0,
    band_m: float = 0.12,
    max_tilt_deg: float = 6.0,
) -> FloorFit:
    """Fit the floor plane on the ring r_min..r_max around the sensor (points RELATIVE to the
    sensor,
    any z-up-ish frame). Returns the rotation that levels the cloud and the floor height to
    subtract.
    Refuses (ok=False) when the ring is thin or the tilt is implausible — then keep the last good
    fit."""
    P = np.asarray(points_rel, float).reshape(-1, 3)
    rr = np.hypot(P[:, 0], P[:, 1])
    ring = P[(rr > r_min) & (rr < r_max)]
    if len(ring) < 300:
        return FloorFit(False, np.eye(3), 0.0, 0.0, len(ring), "ring too thin")
    zc = np.percentile(ring[:, 2], 3)
    fl = ring[np.abs(ring[:, 2] - zc) < band_m]
    if len(fl) < 150:
        return FloorFit(False, np.eye(3), 0.0, 0.0, len(fl), "no floor band")
    c = fl.mean(0)
    _, _, vt = np.linalg.svd(fl[::3] - c, full_matrices=False)
    n = vt[2]
    n = n if n[2] > 0 else -n
    tilt = math.degrees(math.acos(min(1.0, abs(float(n[2])))))
    if tilt > max_tilt_deg:
        return FloorFit(False, np.eye(3), 0.0, tilt, len(fl), f"tilt {tilt:.1f} deg implausible")
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    sn = float(np.linalg.norm(v))
    cth = float(n @ z)
    R = np.eye(3)
    if sn > 1e-6:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K * ((1 - cth) / (sn * sn))
    lev = ring @ R.T
    zf = float(np.percentile(lev[:, 2], 3))
    return FloorFit(True, R, zf, tilt, len(fl))


def level_points(points_rel: np.ndarray, fit: FloorFit) -> np.ndarray:
    """Apply a floor fit: sensor-relative points -> levelled, floor at z = 0."""
    out = np.asarray(points_rel, float).reshape(-1, 3) @ fit.R_level.T
    out[:, 2] -= fit.z_floor
    return out


@dataclass
class ColumnMap:
    """A 2.5D map: per cell the number of returns above OBSTACLE_Z and the highest/lowest return."""

    origin_xy: tuple[float, float]
    res: float
    count: np.ndarray  # (nx, ny) int32, returns above OBSTACLE_Z
    zmax: np.ndarray  # (nx, ny) float32, -inf where empty
    zmin: np.ndarray  # (nx, ny) float32, +inf where empty
    floor_hits: np.ndarray  # (nx, ny) int32, returns below OBSTACLE_Z (seen floor)

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(math.floor((x - self.origin_xy[0]) / self.res)),
            int(math.floor((y - self.origin_xy[1]) / self.res)),
        )

    def xy(self, i: int, j: int) -> tuple[float, float]:
        return (self.origin_xy[0] + (i + 0.5) * self.res, self.origin_xy[1] + (j + 0.5) * self.res)

    def occupied(self, min_count: int = 2) -> np.ndarray:
        return self.count >= min_count


def column_map(
    points_levelled: np.ndarray,
    robot_xy=(0.0, 0.0),
    res: float = 0.05,
    r_min: float = R_MIN,
    r_max: float = R_MAX,
    z_max: float = 2.3,
    bounds: tuple[float, float, float, float] | None = None,
) -> ColumnMap:
    """Points (levelled, floor z = 0) -> column map over `bounds` (x0, y0, x1, y1; default: the
    points' extent). Returns within r_min..r_max of robot_xy only; heights above z_max ignored."""
    P = np.asarray(points_levelled, float).reshape(-1, 3)
    rr = np.hypot(P[:, 0] - robot_xy[0], P[:, 1] - robot_xy[1])
    P = P[(rr > r_min) & (rr < r_max) & (P[:, 2] > -0.3) & (P[:, 2] < z_max)]
    if bounds is None:
        if len(P) == 0:
            bounds = (robot_xy[0] - 1, robot_xy[1] - 1, robot_xy[0] + 1, robot_xy[1] + 1)
        else:
            bounds = (
                float(P[:, 0].min()),
                float(P[:, 1].min()),
                float(P[:, 0].max()) + res,
                float(P[:, 1].max()) + res,
            )
    x0, y0, x1, y1 = bounds
    nx = max(1, int(math.ceil((x1 - x0) / res)))
    ny = max(1, int(math.ceil((y1 - y0) / res)))
    count = np.zeros((nx, ny), np.int32)
    floor_hits = np.zeros((nx, ny), np.int32)
    zmax = np.full((nx, ny), -np.inf, np.float32)
    zmin = np.full((nx, ny), np.inf, np.float32)
    if len(P):
        ix = np.floor((P[:, 0] - x0) / res).astype(int)
        iy = np.floor((P[:, 1] - y0) / res).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix, iy, z = ix[ok], iy[ok], P[ok, 2]
        high = z > OBSTACLE_Z
        np.add.at(count, (ix[high], iy[high]), 1)
        np.add.at(floor_hits, (ix[~high], iy[~high]), 1)
        np.maximum.at(zmax, (ix, iy), z.astype(np.float32))
        np.minimum.at(zmin, (ix, iy), z.astype(np.float32))
    return ColumnMap((x0, y0), res, count, zmax, zmin, floor_hits)


def box_corners(box: dict) -> np.ndarray:
    """The 8 corners of a yawed box {cx, cy, yaw_deg, length, width, z_bot, z_top}; length runs
    along yaw."""
    c, s = math.cos(math.radians(box["yaw_deg"])), math.sin(math.radians(box["yaw_deg"]))
    hl, hw = box["length"] / 2.0, box["width"] / 2.0
    out = []
    for dz in (box["z_bot"], box["z_top"]):
        for dl, dw in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)):
            out.append([box["cx"] + dl * c - dw * s, box["cy"] + dl * s + dw * c, dz])
    return np.array(out)


def ray_hit_boxes(
    origin, direction, boxes: list[dict], t_max: float = 30.0
) -> tuple[int | None, float, np.ndarray | None]:
    """First box a ray hits: (index into boxes, distance, point) or (None, inf, None).
    Boxes are the agent's primitives: {cx, cy, yaw_deg, length, width, z_bot, z_top}."""
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    d = d / (np.linalg.norm(d) or 1.0)
    best = (None, math.inf, None)
    for i, b in enumerate(boxes):
        yaw = math.radians(b["yaw_deg"])
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # box -> world
        ob = R.T @ (o - np.array([b["cx"], b["cy"], 0.0]))
        db = R.T @ d
        lo = np.array([-b["length"] / 2, -b["width"] / 2, b["z_bot"]])
        hi = np.array([b["length"] / 2, b["width"] / 2, b["z_top"]])
        t0, t1 = 0.0, t_max
        hit = True
        for k in range(3):
            if abs(db[k]) < 1e-12:
                if ob[k] < lo[k] or ob[k] > hi[k]:
                    hit = False
                    break
                continue
            ta, tb = (lo[k] - ob[k]) / db[k], (hi[k] - ob[k]) / db[k]
            if ta > tb:
                ta, tb = tb, ta
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1:
                hit = False
                break
        if hit and t0 < best[1]:
            best = (i, float(t0), o + d * t0)
    return best


def points_behind_region(
    points_body: np.ndarray, view, bbox_px: tuple[float, float, float, float], r_max: float = R_MAX
) -> dict:
    """The lidar points that project inside a pixel box (u0, v0, u1, v1) of a View, with the numbers
    the camera cannot give: range, height, extent. Points are in the same (levelled body) frame as
    the view's camera. Empty -> n = 0."""
    P = np.asarray(points_body, float).reshape(-1, 3)
    u, v, front = view.project(P)
    u0, v0, u1, v1 = bbox_px
    sel = front & (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
    rr = np.linalg.norm(P - view.camera.position, axis=1)
    sel &= rr < r_max
    Q = P[sel]
    if len(Q) == 0:
        return {"n": 0}
    return {
        "n": int(len(Q)),
        "range_m": {
            "min": round(float(rr[sel].min()), 2),
            "median": round(float(np.median(rr[sel])), 2),
        },
        "height_m": {"min": round(float(Q[:, 2].min()), 2), "max": round(float(Q[:, 2].max()), 2)},
        "extent_m": {"x": round(float(np.ptp(Q[:, 0])), 2), "y": round(float(np.ptp(Q[:, 1])), 2)},
        "centroid": [round(float(c), 3) for c in Q.mean(0)],
        "points": Q,
    }


def coverage(
    cmap: ColumnMap,
    poses: list[tuple[float, float, float]],
    hfov_deg: float = 360.0,
    r_max: float = 8.0,
) -> np.ndarray:
    """How many standing poses saw each floor cell: within r_max and inside the horizontal field of
    view (yaw, hfov) — line of sight is NOT checked, so this is an upper bound on what was seen."""
    nx, ny = cmap.count.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    cx = cmap.origin_xy[0] + (ii + 0.5) * cmap.res
    cy = cmap.origin_xy[1] + (jj + 0.5) * cmap.res
    seen = np.zeros((nx, ny), np.int32)
    for x, y, yaw in poses:
        dx, dy = cx - x, cy - y
        rr = np.hypot(dx, dy)
        ang = np.degrees(np.arctan2(dy, dx)) - math.degrees(yaw)
        ang = (ang + 180.0) % 360.0 - 180.0
        seen += ((rr < r_max) & (np.abs(ang) <= hfov_deg / 2.0)).astype(np.int32)
    return seen
