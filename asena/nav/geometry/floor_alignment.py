"""Stationary, per-session floor calibration for the live FLU LiDAR wire.

No actuator commands, I/O, persistence, or changes to the raw cloud. The caller
owns capture freshness and stillness. This module requires distinct sweeps and
checks independent floor fits, including a final sweep withheld from the solve.
The result is a mount extrinsic for ``lidar_to_body``; geometry elsewhere keeps
using that one transform and its original obstacle thresholds.

A visible, approximately horizontal floor at the standing G1's expected height
is required. A plane alone cannot determine yaw or distinguish a sufficiently
broad raised platform from the supporting floor. No heading is learned here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from asena.nav.map.lidar_obstacles import (
    _IMU_PITCH_SIGN,
    LidarExtrinsic,
    lidar_to_body,
    rot_rpy,
)

MIN_SWEEPS = 5
MAX_SWEEPS = 20
HEIGHT_MIN_M, HEIGHT_MAX_M = 1.03, 1.43
MAX_TILT_DEG = 25.0
INLIER_M = 0.035
MAX_RMS_M = 0.025
MIN_INLIERS = 180
MIN_INLIER_RATIO = 0.45
MAX_NORMAL_SPREAD_DEG = 0.75
MAX_HEIGHT_SPREAD_M = 0.03


def floor_visibility(values: dict, rpy: list | None = None) -> tuple[float, float, float]:
    """Conservative all-bearing vertical cone after mount/body levelling.

    Livox specifies native elevations -7..+52 degrees. This rig is inverted,
    so its FLU wire covers -52..+7 before calibration. A total axis tilt of
    theta can move either edge by theta depending on bearing. Their common
    intersection is narrowed by theta at each end, plus a one-degree margin.
    Source: https://www.livoxtech.com/jp/mid-360/specs

    Returns ``(sensor_height, lower_deg, upper_deg)``. Lower >= upper means no
    common visibility cone; callers must not infer free space from absent
    returns in that case. This is visibility only, never point filtering.
    """
    extr = LidarExtrinsic(**values)
    rotation = extr.rotation()
    if rpy is not None and len(rpy) >= 2:
        rotation = rot_rpy(float(rpy[0]), _IMU_PITCH_SIGN * float(rpy[1])) @ rotation
    if not np.isfinite(rotation).all() or not math.isfinite(extr.tz):
        raise ValueError("visibility needs a finite calibration and body attitude")
    # atan2 is stable at zero tilt when body and mount rotations cancel.
    tilt = math.degrees(math.atan2(float(np.linalg.norm(rotation[:2, 2])),
                                  float(rotation[2, 2])))
    return float(extr.tz), -52.0 + tilt + 1.0, 7.0 - tilt - 1.0


def floor_elevation_bounds(sensor_up_world, bearing_rad) -> tuple[np.ndarray, np.ndarray]:
    """Actual sensor-cone elevation bounds at each world bearing, in degrees.

    ``sensor_up_world`` is the raw FLU sensor's +z axis after mount, body
    levelling, and world-heading rotation. For a world ray at bearing beta and
    elevation e, its sensor-frame elevation obeys

        sin(e_sensor) = a*cos(e) + b*sin(e) = c*sin(e + phi),
        a = nx*cos(beta) + ny*sin(beta), b = nz, phi = atan2(a, b).

    Inverting each native cone edge gives per-bearing bounds. The inverted
    Mid360's native -52..+7 degree range is shrunk by one degree at each edge.
    NaN bounds mean no validated interval: invalid axes, upside-down frames,
    unresolvable extreme tilts, and intervals beyond vertical fail closed.
    """
    bearings = np.asarray(bearing_rad, dtype=np.float64)
    invalid = np.full(bearings.shape, np.nan)
    axis = np.asarray(sensor_up_world, dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        return invalid.copy(), invalid.copy()
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9 or axis[2] <= 0:
        return invalid.copy(), invalid.copy()
    nx, ny, nz = axis / norm
    a = nx * np.cos(bearings) + ny * np.sin(bearings)
    amplitude = np.hypot(a, nz)
    phi = np.arctan2(a, nz)
    lower_sine = math.sin(math.radians(-51.0)) / amplitude
    upper_sine = math.sin(math.radians(6.0)) / amplitude
    valid = (np.isfinite(bearings) & (np.abs(lower_sine) <= 1.0)
             & (np.abs(upper_sine) <= 1.0))
    lower = np.degrees(np.arcsin(np.clip(lower_sine, -1.0, 1.0)) - phi)
    upper = np.degrees(np.arcsin(np.clip(upper_sine, -1.0, 1.0)) - phi)
    valid &= (lower > -90.0) & (upper < 90.0) & (lower < upper)
    return np.where(valid, lower, np.nan), np.where(valid, upper, np.nan)


@dataclass
class _Floor:
    normal: np.ndarray
    height: float
    candidates: np.ndarray
    inliers: np.ndarray
    rms: float
    span: float
    cells: int


def _normal_angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


def _fit_sweep(points: np.ndarray, seed: int) -> _Floor:
    """Constrained RANSAC, SVD refinement, then independent support gates."""
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError("LiDAR points must be an N by 3 or N by 4 array")
    xyz = xyz[:, :3]
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    xyz = xyz[(rho >= 1.0) & (rho <= 6.0) & (xyz[:, 2] < -0.2)
              & (xyz[:, 2] > -4.0)]
    if len(xyz) < MIN_INLIERS:
        raise ValueError("too few finite returns below the sensor")
    # Spatial sampling stops a dense wall/table or repeated beam from voting
    # thousands of times while the broad, sparsely sampled floor loses.
    _, indices = np.unique(np.floor(xyz / 0.08).astype(np.int64),
                           axis=0, return_index=True)
    xyz = xyz[indices]
    rng = np.random.default_rng(seed)
    if len(xyz) > 6000:
        xyz = xyz[rng.choice(len(xyz), 6000, replace=False)]
    if len(xyz) < MIN_INLIERS:
        raise ValueError("too few independent spatial returns to fit the floor")
    best = None
    best_count = 0
    cos_limit = math.cos(math.radians(MAX_TILT_DEG))
    for _ in range(256):
        p0, p1, p2 = xyz[rng.choice(len(xyz), 3, replace=False)]
        normal = np.cross(p1 - p0, p2 - p0)
        length = float(np.linalg.norm(normal))
        if length < 1e-6:
            continue
        normal /= length
        if normal[2] < 0:
            normal = -normal
        height = -float(normal @ p0)
        if normal[2] < cos_limit or not HEIGHT_MIN_M <= height <= HEIGHT_MAX_M:
            continue
        inliers = np.abs(xyz @ normal + height) <= INLIER_M
        count = int(inliers.sum())
        if count > best_count:
            best, best_count = inliers, count
    if best is None or best_count < MIN_INLIERS:
        raise ValueError("no floor at the expected height within the allowed tilt")
    # The random triples select consensus only. All accepted points determine
    # the final normal; three refits remove dependence on the initial triple.
    for _ in range(3):
        q = xyz[best]
        centre = q.mean(axis=0)
        _, _, vt = np.linalg.svd(q - centre, full_matrices=False)
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
        height = -float(normal @ centre)
        best = np.abs(xyz @ normal + height) <= INLIER_M
        if int(best.sum()) < MIN_INLIERS:
            raise ValueError("floor lost support during refinement")
    inliers = xyz[best]
    residual = inliers @ normal + height
    rms = float(np.sqrt(np.mean(residual ** 2)))
    if normal[2] < cos_limit or not HEIGHT_MIN_M <= height <= HEIGHT_MAX_M:
        raise ValueError("refined floor height or tilt is outside the standing range")
    if len(inliers) / len(xyz) < MIN_INLIER_RATIO:
        raise ValueError("floor support is too weak relative to clutter")
    if rms > MAX_RMS_M:
        raise ValueError("floor is too uneven for a single alignment plane")
    # A line or a tabletop patch can have tiny residuals and a wildly
    # underconstrained normal. Require a two-dimensional, broad footprint.
    centred_xy = inliers[:, :2] - inliers[:, :2].mean(axis=0)
    eig = np.linalg.eigvalsh(centred_xy.T @ centred_xy / len(inliers))
    span = float(math.sqrt(max(0.0, eig[0])))
    cells = len(np.unique(np.floor(inliers[:, :2] / 0.3).astype(np.int64), axis=0))
    bearings = np.arctan2(inliers[:, 1], inliers[:, 0])
    sectors = len(np.unique(np.floor((bearings + np.pi) / (np.pi / 4)).astype(int)))
    if span < 0.55 or cells < 35 or sectors < 3:
        raise ValueError("floor does not span enough directions and area")
    # A fit to the top of an object is not the floor if substantial observed
    # structure sits beneath it, even when its height looked plausible.
    if float(np.mean(xyz @ normal + height < -0.08)) > 0.04:
        raise ValueError("observed returns below the proposed floor make it ambiguous")
    return _Floor(normal, height, xyz, inliers, rms, span, cells)


def _mount_angles(normal: np.ndarray, rpy: list | None) -> tuple[float, float]:
    """Solve Ry(pitch) Rx(roll) normal = body_up, holding mount yaw at zero.

    Exact rotation algebra matters under combined body roll and pitch. Simply
    subtracting Euler angles mixes the axes and leaves the floor tilted.
    """
    level = (rot_rpy(float(rpy[0]), _IMU_PITCH_SIGN * float(rpy[1]))
             if rpy is not None else np.eye(3))
    body_up = level.T @ np.array([0.0, 0.0, 1.0])
    yz = math.hypot(float(normal[1]), float(normal[2]))
    if yz < abs(float(body_up[1])):
        raise ValueError("body attitude is incompatible with a zero-yaw mount")
    roll = math.atan2(float(normal[1]), float(normal[2])) - math.asin(body_up[1] / yz)
    after_roll_z = normal[1] * math.sin(roll) + normal[2] * math.cos(roll)
    pitch = math.atan2(float(body_up[0]), float(body_up[2])) - math.atan2(
        float(normal[0]), float(after_roll_z))
    if abs(roll) > math.radians(MAX_TILT_DEG) or abs(pitch) > math.radians(MAX_TILT_DEG):
        raise ValueError("solved mount tilt exceeds the calibration limit")
    return roll, pitch


def fit_floor_alignment(samples: list[tuple[dict, np.ndarray]]) -> dict:
    """Return JSON-safe ``status, message, fit`` and, on success, ``values``.

    ``values`` contains every ``LidarExtrinsic`` field. Input points must be
    raw sensor-origin FLU. At least five distinct ``meta['t']`` sweeps are
    required. Optional ``rpy`` is the fused BODY attitude in the convention
    already used by ``lidar_to_body``; it must be present on all or none.
    The last fifth (at least one sweep) is withheld when choosing the mount.
    Failed captures return no values and must not overwrite a previous solve.
    """
    diagnostics = {"n_sweeps": len(samples)}
    try:
        if not MIN_SWEEPS <= len(samples) <= MAX_SWEEPS:
            raise ValueError(f"capture {MIN_SWEEPS} to {MAX_SWEEPS} distinct LiDAR sweeps")
        timestamps = []
        attitudes = []
        for meta, _ in samples:
            if meta.get("frame") != "flu":
                raise ValueError("floor alignment requires raw FLU LiDAR sweeps")
            stamp = float(meta.get("t", float("nan")))
            if not math.isfinite(stamp):
                raise ValueError("each sweep needs a finite source timestamp")
            timestamps.append(stamp)
            rpy = meta.get("rpy")
            if rpy is not None and len(rpy) > 0:
                if len(rpy) < 2 or not np.isfinite(np.asarray(rpy[:2], float)).all():
                    raise ValueError("body attitude must contain finite roll and pitch")
                attitudes.append([float(rpy[0]), float(rpy[1])])
            else:
                attitudes.append(None)
        if len(set(timestamps)) != len(timestamps) or np.any(np.diff(timestamps) <= 0):
            raise ValueError("LiDAR sweeps must have distinct increasing timestamps")
        has_attitude = [rpy is not None for rpy in attitudes]
        if any(has_attitude) and not all(has_attitude):
            raise ValueError("body attitude availability changed during the capture")
        floors = [_fit_sweep(points, seed=i) for i, (_, points) in enumerate(samples)]
        angles = [_mount_angles(floor.normal, rpy) for floor, rpy in zip(floors, attitudes)]
        holdout = max(1, len(samples) // 5)
        train = len(samples) - holdout
        roll, pitch = np.median(np.asarray(angles[:train]), axis=0)
        height = float(np.median([floor.height for floor in floors[:train]]))
        extr = LidarExtrinsic(roll_deg=math.degrees(roll), pitch_deg=math.degrees(pitch),
                              yaw_deg=0.0, tx=0.0, ty=0.0, tz=height, flip_y=False)
        mount_up = extr.rotation().T @ np.array([0.0, 0.0, 1.0])
        spread = max(_normal_angle(rot_rpy(r, p).T @ np.array([0., 0., 1.]), mount_up)
                     for r, p in angles)
        height_spread = max(abs(floor.height - height) for floor in floors)
        diagnostics.update({
            "training_sweeps": train, "validation_sweeps": holdout,
            "body_attitude_used": all(has_attitude),
            "normal_spread_deg": round(spread, 4),
            "height_spread_m": round(height_spread, 5),
            "height_m": round(height, 5),
            "rms_mm": round(max(floor.rms for floor in floors) * 1000, 3),
            "n_inliers": sum(len(floor.inliers) for floor in floors),
            "min_inlier_ratio": round(min(len(f.inliers) / len(f.candidates)
                                          for f in floors), 4),
            "min_span_m": round(min(f.span for f in floors), 4),
            "min_cells": min(f.cells for f in floors),
        })
        if spread > MAX_NORMAL_SPREAD_DEG or height_spread > MAX_HEIGHT_SPREAD_M:
            raise ValueError("floor or sensor posture changed during capture; hold still and retry")
        # Use a broader band than RANSAC when measuring the held-out floor.
        # Otherwise a noisy cloud can appear perfect after its worst residuals
        # have been selected away by the fit's own tight inlier threshold.
        validation_rms = []
        validation_p95 = []
        for i in range(train, len(samples)):
            floor = floors[i]
            distances = floor.candidates @ floor.normal + floor.height
            validation = floor.candidates[np.abs(distances) <= 0.08]
            residual = lidar_to_body(validation, extr, attitudes[i])[:, 2]
            validation_rms.append(float(np.sqrt(np.mean(residual ** 2))))
            validation_p95.append(float(np.percentile(np.abs(residual), 95)))
        diagnostics.update({
            "validation_rms_mm": round(max(validation_rms) * 1000, 3),
            "validation_p95_mm": round(max(validation_p95) * 1000, 3),
        })
        if max(validation_rms) > MAX_RMS_M or max(validation_p95) > 0.05:
            raise ValueError("alignment did not level the independent validation sweep")
        diagnostics["ok"] = True
        return {"status": "ok", "message": "Floor alignment verified on independent sweeps",
                "values": asdict(extr), "fit": diagnostics}
    except (ValueError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        diagnostics["ok"] = False
        return {"status": "error", "message": str(exc), "fit": diagnostics}
