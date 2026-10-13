"""Mid-360 cloud -> body-frame obstacle points.

The one implementation of "where are the obstacles" — imported by both the
deck's BEV/overlay and the nav facade's trajectory check, so the
picture an operator approves is computed by the same code that vetoes motion.
Keeping a second copy in the viewer is how frame bugs survive: two of them
shipped before this module existed (a levelling/translation ordering that dragged the scene
0.16 m sideways under body lean, and a left-handed publisher read as FLU), and
both were invisible in a screenshot.

Pure numpy, no ZMQ/web/ROS. Frame out is reference FLU — +x forward, +y left,
+z up, origin on the floor beneath the sensor — matching capra.nav.trajectory's
Pose2D so the output drops straight into check_trajectory.

THE SENSOR LOOKS DOWN. The Mid-360 is mounted UPSIDE DOWN on this G1 (rolled
180 deg about x), so in body terms it covers roughly -51 deg to +7 deg: the
floor and everything standing on it, and almost nothing overhead. The publisher
(stream/stream_server.py --lidar, the lidar unit) rolls the cloud back into FLU; consumers see proper
+z-up.

Measured with the roll corrected: mount height h = 1.265 m from a
floor-plane fit with 14 mm residual, floor first visible at ~1.0 m. The visible
band at range rho runs from the floor up to h + rho*tan(7.2 deg) -- about 1.5 m
at 2 m, 1.8 m at 4 m. So chairs, tables, boxes, curbs and people are all seen.

WHAT THIS DELIBERATELY DOES NOT DO
  * No ground-plane estimation, even though the ground IS visible now. A fixed
    band is enough while the floor is flat, and SysNav's 25th-percentile grid
    can be added later if ramps or sills start mattering.
  * No occlusion model. A direction the beam never reached is simply absent,
    which reads as free. That is fail-OPEN and is why callers must apply their
    own coverage/staleness gates rather than trusting a bare `clear`.

THE BLIND SPOT IS OVERHEAD, and it is physics rather than a parameter: nothing
above h + rho*tan(7.2 deg) is sampled. That matters only for obstacles with
clear floor beneath them -- a low door lintel, a shelf edge, a beam -- because
anything standing on the ground is caught by its lower half. `band_hi` cannot
recover what was never sampled.

CORRECTED FROM AN EARLIER READING. Until the roll was found this module claimed
the opposite: that the floor was invisible and only walls and tall furniture
could be vetoed. That came from reading the raw elevation histogram
(-7.2 .. +51.1 deg) as matching the datasheet's -7/+52 with z up; under a 180 deg
roll the same numbers read -51 .. +7. Overlaying the cloud on the panorama is
what settled it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from capra.nav.geometry import frames
from capra.nav.map.footprint import SELF_RADIUS_M

__all__ = ["LidarExtrinsic", "ObstacleParams", "ObstacleCloud",
           "lidar_to_body", "obstacle_cloud", "obstacle_cloud_from_body",
           "band_mask", "self_mask", "rot_rpy",
           "fit_ground_plane", "GroundFit"]


#: Sign applied to imu.rpy[1] when gravity-levelling. Determined ON HARDWARE,
#: not from a datasheet: with the body at roll +3.32 / pitch +5.33 deg, the
#: floor residual cancelled for roll at +1 (3.796 -> 0.441 deg) and for pitch
#: only at -1. So `rt/odommodestate` does NOT use the same handedness for the
#: two, which no amount of reasoning about conventions was going to settle.
#:
#: PROVISIONAL. It was measured at a single pose, on a robot that was sagging
#: with control cut, so it separates "sign" from "mount offset" only for roll.
#: Confirm with the robot STANDING (body rpy ~ 0 makes levelling a no-op, so
#: the floor fit then reads the mount extrinsic directly) and at a second,
#: deliberately different lean.
_IMU_PITCH_SIGN = -1.0


def rot_rpy(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    """Rz(yaw) @ Ry(pitch) @ Rx(roll), radians. Fixed-axis xyz, URDF convention.

    One builder for the whole module: the mount rotation and the gravity
    levelling are the same construction with different inputs, and having the
    matrix literals written twice in one file is how the two drift apart.
    """
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                              math.sin(pitch), math.cos(yaw), math.sin(yaw))
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


@dataclass(frozen=True)
class LidarExtrinsic:
    """Mount pose of the lidar in the body frame.

    Defaults are the G1's FACTORY Mid-360 as declared by the robot model
    (`mid360_joint` in GR00T-WholeBodyControl/gear_sonic/data/robots/g1/*.urdf:
    xyz 0.0002835 0.00003 0.40618 above torso_link, rpy 0 0.0401 0). Inherited,
    not measured -- SysNav's configs carry no mount at all (their extrinsic
    fields are the Livox driver's internal lidar->output transform and the
    lidar<->IMU offset inside the housing), because their aftermarket unit sits
    on their own mast and their ground estimator never needs a height.

    ``tz`` is the sensor's height above the FLOOR, which the URDF alone does not
    give (its root is the pelvis, not the ground). MEASURED at
    1.265 m by fitting the floor plane, 14 mm residual -- see
    sensor_tests/test_lidar_extrinsic.py. That lands within 25 mm of the
    independent URDF estimate (0.4602 m above the model root + standing pelvis
    height), so two unrelated routes agree.
    """

    roll_deg: float = 0.0
    pitch_deg: float = 2.30
    yaw_deg: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 1.265
    #: rt/utlidar/cloud_livox_mid360 publishes +y to the RIGHT. A mirror is not
    #: a rotation, so no angle above can undo it. Corrected at the source in
    #: stream/stream_server.py (the lidar unit), hence False here.
    flip_y: bool = False

    def rotation(self) -> np.ndarray:
        return rot_rpy(math.radians(self.roll_deg), math.radians(self.pitch_deg),
                       math.radians(self.yaw_deg))


@dataclass(frozen=True)
class ObstacleParams:
    """What counts as an obstacle, and what gets thrown away first."""

    #: Floor of the obstacle band: 0.30 m, not 0.10.
    #:
    #: 0.10 m was set from the plane fit's 14 mm residual, which measures how
    #: FLAT the floor is, not how well the extrinsic tracks it in motion. Those
    #: are different numbers: the fit was taken standing still, and a walking G1
    #: pitches and rolls by degrees between lidar sweeps. At 3 m a 2 deg
    #: residual lean lifts floor returns 0.10 m, so the floor itself crossed the
    #: threshold and the far field filled with phantom obstacles — which is
    #: fail-CLOSED, so it shows up as a robot that refuses to move rather than
    #: as an error anyone would notice.
    #:
    #: 0.30 m buys ~5.7 deg of levelling error at 3 m. What it gives up is real
    #: and worth stating: curbs, sills, cables and low thresholds below 0.30 m
    #: are now invisible to the checker. That is an acceptable trade only
    #: because this band exists to stop the robot walking into TABLES AND WALLS,
    #: and a humanoid steps over most of what sits under 0.30 m. Ground-plane
    #: estimation (SysNav's 25th-percentile grid) is the actual fix and would
    #: let this come back down; see WHAT THIS DELIBERATELY DOES NOT DO above.
    band_lo: float = 0.30
    #: RANGE-PROPORTIONAL FLOOR SLOPE — SysNav's `disRatioZ`, and the fix for
    #: "the floor ahead looks like obstacles". A pitch/levelling error of
    #: theta lifts floor returns by r*tan(theta): proportional to RANGE, in
    #: ONE direction (down-tilt ahead lifts the floor ahead; behind, it sinks
    #: and is harmlessly ignored). A FLAT band floor can only answer that by
    #: being high everywhere — 0.30 m buys 5.7 deg at 3 m and pays for it at
    #: every range — and it still loses the moment the residual tilt exceeds
    #: what it bought, which is exactly the observed failure: the calibration
    #: has pitch dialled in, and the LEFTOVER error walled off the far floor
    #: on whichever side the residual points.
    #:
    #: A sloped floor has the same shape as the error. 0.04 tolerates ~2.3 deg
    #: of residual tilt at any range, ON TOP of the calibration.
    #:
    #: THE PRICE, in numbers, so nobody reads this as free: the blind zone
    #: under the cut is band_lo + 0.04*r — 0.32 m at 0.5 m, 0.44 m at 3.5 m. A
    #: real ~40 cm object (a toolbox, a crouched cat) is invisible at range
    #: and re-enters the band as the robot approaches: at the guard's stopping
    #: envelope (~1.5 m at 0.9 m/s with the 0.8 s emergency threshold) the cut
    #: is 0.36 m, so anything taller than 36 cm is still seen WITH stopping
    #: room. That number is what makes the trade acceptable; if walk speed
    #: ever rises materially, this slope must be revisited with it.
    band_lo_slope: float = 0.04
    #: The sensor's own reach at max_range: h + 3.5*tan(7.2 deg) = 1.71 m.
    #: Comfortably above the G1's 1.32 m, so nothing that can hit the robot is
    #: excluded, and deliberately no higher -- a larger ceiling would describe
    #: headroom the FOV cannot sample. Note the reach is LOWER close in
    #: (~1.39 m at 1 m), which no single constant can express; that residual is
    #: the overhead blind spot, not a tuning error.
    band_hi: float = 1.70
    max_range: float = 3.5         # SysNav adjacentRange
    #: Cylinder about the SENSOR axis, applied in the lidar frame because
    #: self-hits are fixed there. Measured standing: a blob at 0.10 m on the
    #: right-rear, everything else >= 0.63 m. 0.50 m is deliberately generous —
    #: arms swing forward while walking and the near corridor is FOV-blind
    #: anyway, so this costs range we do not have, not safety we do.
    #: WARNING, measured: 0.50 does NOT filter the whole robot. Every
    #: planner dry run — cluttered, open, veering, short, long — reports the same
    #: 0.658 m clearance at waypoint 1, and it grows with the waypoint step, so
    #: the nearest obstacle is the ORIGIN: the G1's own structure at 0.63-0.66 m,
    #: exactly where a survey of the near field put it ("everything else >= 0.63 m").
    #:
    #: Harmless while agent_radius is 0.35. It becomes a permanent, total stop
    #: the moment agent_radius passes ~0.66 (it must grow for the
    #: G1) — every chunk would block in an empty room, reading as clutter rather
    #: than as self-collision. Raise this to ~0.70 BEFORE raising agent_radius.
    self_radius: float = SELF_RADIUS_M
    #: 3D voxel, then project. Voxelising in 2D would collapse a chair leg to a
    #: single point and defeat min_pts below — the exact obstacle the threshold
    #: exists for.
    voxel_m: float = 0.05
    #: Speckle rejection, after voxelisation (SysNav's pointPerPathThre = 2).
    min_pts: int = 2


@dataclass(frozen=True)
class ObstacleCloud:
    """Obstacle points plus the counts a caller needs to fail closed."""

    xy: np.ndarray                 # (M,2) reference-FLU ground points
    #: (M,) height of each surviving voxel above the floor. Free with the xy —
    #: _voxel_filter already keeps 3D points and we were discarding the z at
    #: the last step. The CHECKER does not use it (anything inside the band is
    #: equally an obstacle), but a display that colours by height distinguishes
    #: a 0.4 m box from a 1.7 m wall, which the operator very much cares about.
    z: np.ndarray = None           # type: ignore[assignment]
    n_raw: int = 0
    n_self: int = 0                # dropped as the robot's own body
    n_in_band: int = 0             # before voxelisation
    n_voxels: int = 0
    #: Which frame ``xy`` is in. BODY as produced here — the sweep is levelled
    #: and lifted about the CURRENT pose. A consumer that checks a trajectory
    #: must first move it to the frame those waypoints are in; see
    #: capra.nav.geometry.frames and nav_facade._cloud_to_anchor.
    frame: str = frames.BODY
    #: Facade-owned floor transform generation, used to discard work computed
    #: before calibration changed. Pure geometry callers leave this at zero.
    calibration_revision: int = 0

    @property
    def is_empty(self) -> bool:
        return len(self.xy) == 0

    def framed(self) -> frames.Framed:
        """``xy`` as a frame-tagged array, for callers that enforce."""
        return frames.Framed(self.xy, self.frame)

    def to_dict(self) -> dict:
        return {"n_obstacles": int(len(self.xy)), "n_raw": self.n_raw,
                "n_self": self.n_self, "n_in_band": self.n_in_band,
                "n_voxels": self.n_voxels}


def lidar_to_body(pts: np.ndarray, extr: LidarExtrinsic,
                  rpy: list | None = None, level: bool = True) -> np.ndarray:
    """(N,>=3) lidar-frame points -> (N,3) floor-referenced body FLU.

    ORDER IS LOad-BEARING. Both rotations act about the SENSOR, and only then is
    the cloud lifted to the floor:

        flip -> mount rotation -> level by body rpy -> + (0,0,tz)

    Translating before levelling rotates the height offset itself and drags the
    whole scene sideways by ``tz*sin(lean)`` — 0.16 m at the 7.4 deg body pitch
    seen on this robot, ~0.32 m at 15 deg, i.e. agent_radius-sized.

    ``rpy`` is the BODY's fused attitude (rt/odommodestate), not the Livox IMU's:
    that one returns raw gyro+accel, and a single-sample accel tilt swings tens
    of degrees per stride on a walking humanoid.
    """
    xyz = np.asarray(pts, dtype=np.float64)[:, :3].copy()
    if extr.flip_y:
        xyz[:, 1] = -xyz[:, 1]
    xyz = xyz @ extr.rotation().T
    if level and rpy is not None and len(rpy) >= 2:
        # POSITIVE rpy. `xyz @ R.T` applies R to each row, and body->world is
        # R(+roll, +pitch): the IMU reports how the body is oriented relative to
        # gravity, so rotating BY that angle takes body vectors into the world.
        # The negated version did the opposite and ADDED the lean -- measured on
        # the real robot at roll +3.38 / pitch +5.39 deg, levelling moved the
        # floor residual by +3.33 / +5.25 instead of cancelling it. Caught by
        # fit_ground_plane, which is the point of having a ground truth.
        xyz = xyz @ rot_rpy(float(rpy[0]),
                            _IMU_PITCH_SIGN * float(rpy[1])).T
    xyz += np.array([extr.tx, extr.ty, extr.tz])
    return xyz


def _plane_from_low_cells(pts: np.ndarray, cell: float, trim: float,
                          min_cells: int):
    """One low sample per cell, then a trimmed plane fit. (a, b, c) or None."""
    if len(pts) < 50:
        return None
    ij = np.floor(pts[:, :2] / cell).astype(np.int64)
    key = ((ij[:, 0] - ij[:, 0].min()) * (np.ptp(ij[:, 1]) + 1)
           + (ij[:, 1] - ij[:, 1].min()))
    order = np.argsort(key)
    key, sub = key[order], pts[order]
    edges = np.flatnonzero(np.diff(key)) + 1
    lows = np.array([g[np.argmin(g[:, 2])] for g in np.split(sub, edges)
                     if len(g) >= 3])
    if len(lows) < min_cells:
        return None
    keep = np.ones(len(lows), bool)
    a = b = c = 0.0
    for _ in range(4):
        q = lows[keep]
        if len(q) < 8:
            break
        A = np.column_stack([q[:, 0], q[:, 1], np.ones(len(q))])
        (a, b, c), *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
        res = lows[:, 2] - (a * lows[:, 0] + b * lows[:, 1] + c)
        rms = float(np.sqrt(np.mean(res[keep] ** 2)))
        new = np.abs(res) <= max(trim, 2.5 * rms)
        if new.sum() < 8 or (new == keep).all():
            break
        keep = new
    return float(a), float(b), float(c)


@dataclass(frozen=True)
class GroundFit:
    """Residual between the current extrinsic and the floor the sensor sees."""

    d_roll_deg: float = 0.0     # ADD these to the extrinsic to level the floor
    d_pitch_deg: float = 0.0
    height: float = 0.0         # sensor height implied by the fitted plane
    d_tz: float = 0.0           # ADD to tz to put the floor at z = 0
    rms_mm: float = 0.0
    n_inliers: int = 0
    ok: bool = False            # rms small enough and enough support to trust

    def to_dict(self) -> dict:
        return {"d_roll_deg": round(self.d_roll_deg, 3),
                "d_pitch_deg": round(self.d_pitch_deg, 3),
                "height": round(self.height, 4), "d_tz": round(self.d_tz, 4),
                "rms_mm": round(self.rms_mm, 1), "n_inliers": self.n_inliers,
                "ok": self.ok}


def fit_ground_plane(body_xyz: np.ndarray, *, band: float = 0.25,
                     min_range: float = 1.2, max_range: float = 6.0,
                     cell: float = 0.25, trim: float = 0.03,
                     min_cells: int = 40) -> GroundFit:
    """Fit the floor in ALREADY-body-frame points and report the residual.

    Returns the correction to ADD to the extrinsic, so a perfectly calibrated
    rig gives zeros. That framing matters: it makes "am I level?" a number you
    watch go to zero rather than an absolute you have to interpret.

    Robust in the way this scene demands. The floor is the LOWEST surface, not
    the average low one -- beyond a couple of metres a lab floor carries chair
    feet, cable, boxes and robot bases, and those drag a plain least-squares fit
    upward. So we take one low sample per `cell` (SysNav's quantileZ trick) and
    fit those, then trim on residual.

    ``band`` keeps only points within +/-band of the current floor estimate:
    with the extrinsic roughly right the floor is near z=0, and admitting
    everything below the band ceiling would pull walls and furniture in.
    """
    xyz = np.asarray(body_xyz, dtype=np.float64)
    if len(xyz) == 0:
        return GroundFit()
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    in_rng = (rho >= min_range) & (rho <= max_range)

    # TWO PASSES, because the band that isolates the floor presupposes the floor
    # is already near z=0 -- which is exactly what is in doubt. A 5 deg residual
    # puts the floor 0.44 m off level at 5 m, so a +/-0.25 m band clips one side
    # of it and fits a wedge. Pass 1 opens the band wide enough to hold a tilted
    # floor (measured on the real robot: 5.3 deg residual, 58 mm rms with a
    # single tight pass); pass 2 re-selects about the plane pass 1 found.
    coarse = max(band, max_range * math.sin(math.radians(12.0)))
    cand = xyz[in_rng & (np.abs(xyz[:, 2]) <= coarse)]
    if len(cand) >= 50:
        c0 = _plane_from_low_cells(cand, cell, trim, min_cells)
        if c0 is not None:
            a0, b0, cc0 = c0
            resid = xyz[:, 2] - (a0 * xyz[:, 0] + b0 * xyz[:, 1] + cc0)
            cand = xyz[in_rng & (np.abs(resid) <= band)]
    else:
        cand = xyz[in_rng & (np.abs(xyz[:, 2]) <= coarse)]
    if len(cand) < 50:
        return GroundFit()

    ij = np.floor(cand[:, :2] / cell).astype(np.int64)
    # np.ptp(), not ndarray.ptp() — the method was removed in NumPy 2.
    key = ((ij[:, 0] - ij[:, 0].min()) * (np.ptp(ij[:, 1]) + 1)
           + (ij[:, 1] - ij[:, 1].min()))
    order = np.argsort(key)
    key, sub = key[order], cand[order]
    edges = np.flatnonzero(np.diff(key)) + 1
    lows = np.array([g[np.argmin(g[:, 2])] for g in np.split(sub, edges)
                     if len(g) >= 3])
    if len(lows) < min_cells:
        return GroundFit()

    keep = np.ones(len(lows), bool)
    a = b = c = 0.0
    rms = float("nan")
    for _ in range(4):
        q = lows[keep]
        if len(q) < 8:
            break
        A = np.column_stack([q[:, 0], q[:, 1], np.ones(len(q))])
        (a, b, c), *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
        res = lows[:, 2] - (a * lows[:, 0] + b * lows[:, 1] + c)
        rms = float(np.sqrt(np.mean(res[keep] ** 2)))
        new = np.abs(res) <= max(trim, 2.5 * rms)
        if new.sum() < 8 or (new == keep).all():
            keep = new
            break
        keep = new

    # Plane z = a x + b y + c. Its normal tilt IS the residual mis-level, and
    # c is how far the floor sits from z = 0.
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    d_roll = math.atan2(n[1], n[2])
    d_pitch = -math.atan2(n[0], math.hypot(n[1], n[2]))
    ok = bool(rms == rms and rms < 0.03 and keep.sum() >= min_cells)
    return GroundFit(d_roll_deg=math.degrees(d_roll),
                     d_pitch_deg=math.degrees(d_pitch),
                     height=float(-c), d_tz=float(-c), rms_mm=float(rms * 1000.0),
                     n_inliers=int(keep.sum()), ok=ok)


def band_mask(body_xyz: np.ndarray, params: ObstacleParams) -> np.ndarray:
    """Per-point "is this an obstacle" over floor-referenced body points.

    Exported so the deck can colour a cloud with the SAME predicate the
    checker uses, instead of re-typing `band_lo <= z <= band_hi` in display
    code and letting the two drift.
    """
    xyz = np.asarray(body_xyz, dtype=np.float64)
    if len(xyz) == 0:
        return np.zeros(0, dtype=bool)
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    # The floor of the band RISES with range (band_lo_slope): a levelling
    # error lifts floor returns by r*tan(theta), so the cut has to have the
    # error's own shape or it fails far first. The CEILING stays flat — no
    # calibration error puts the ceiling in doubt, and raising it would only
    # re-admit overhead structure. getattr: LIDAR_CAL round-trips these params
    # through a dict the deck can edit live, and an old dict without the new
    # key must mean "no slope", not AttributeError.
    lo = params.band_lo + getattr(params, "band_lo_slope", 0.0) * rho
    return ((xyz[:, 2] >= lo) & (xyz[:, 2] <= params.band_hi)
            & (rho <= params.max_range))


def self_mask(pts_lidar: np.ndarray, params: ObstacleParams) -> np.ndarray:
    """Per-point "is this the robot's own body" in the LIDAR frame."""
    xyz = np.asarray(pts_lidar, dtype=np.float64)
    if len(xyz) == 0:
        return np.zeros(0, dtype=bool)
    return np.hypot(xyz[:, 0], xyz[:, 1]) < params.self_radius


def _voxel_filter(xyz: np.ndarray, voxel: float, min_pts: int) -> np.ndarray:
    """3D voxelise; keep voxels with >= min_pts; return one point per voxel."""
    if len(xyz) == 0 or voxel <= 0:
        return xyz
    # Flatten (i,j,k) to ONE int64 key and use a single np.unique. Two
    # np.unique(axis=0) calls are two full lexsorts of an (M,3) array: measured
    # 14.2 ms vs 2.4 ms for the flat key at ~33k in-band points, identical
    # output. The grid is ~140x140x38 cells at 0.05 m over a 3.5 m range, so
    # the packed key cannot come close to overflowing int64.
    ijk = np.floor(xyz / voxel).astype(np.int64)
    ijk -= ijk.min(axis=0)
    span = ijk.max(axis=0) + 1
    key = (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]
    _, first, inv, counts = np.unique(key, return_index=True,
                                      return_inverse=True, return_counts=True)
    keep = counts >= max(1, int(min_pts))
    if not keep.any():
        return xyz[:0]
    return xyz[first[keep]]


def obstacle_cloud(pts_lidar: np.ndarray, extr: LidarExtrinsic,
                   params: ObstacleParams, rpy: list | None = None,
                   level: bool = True) -> ObstacleCloud:
    """Raw lidar sweep -> obstacle ground points for check_trajectory.

    Self-filter runs in the LIDAR frame (self-hits are fixed there), the band
    test in the floor-referenced body frame, and voxelisation in 3D before the
    projection to xy.
    """
    raw = np.asarray(pts_lidar, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] == 0:
        return ObstacleCloud(xy=np.empty((0, 2)), z=np.empty(0))
    n_raw = int(len(raw))

    near = np.hypot(raw[:, 0], raw[:, 1]) < params.self_radius
    n_self = int(near.sum())
    kept = raw[~near]
    if len(kept) == 0:
        return ObstacleCloud(xy=np.empty((0, 2)), z=np.empty(0),
                             n_raw=n_raw, n_self=n_self)

    body = lidar_to_body(kept, extr, rpy, level)
    return obstacle_cloud_from_body(body, params, n_raw=n_raw, n_self=n_self)


def obstacle_cloud_from_body(body: np.ndarray, params: ObstacleParams, *,
                             n_raw: int = 0, n_self: int = 0) -> ObstacleCloud:
    """Band + voxel stage, for a caller that already has body-frame points.

    The deck needs the transformed cloud anyway (it draws every return,
    in-band or not), so without this entry point it transforms ~110k points for
    the picture and `obstacle_cloud` transforms the same points again for the
    counts — 10x the cost of the pre-lidar display path, for one answer.
    """
    in_band = band_mask(body, params)
    vox = _voxel_filter(body[in_band], params.voxel_m, params.min_pts)
    return ObstacleCloud(xy=vox[:, :2].copy(), z=vox[:, 2].copy(),
                         n_raw=n_raw or int(len(body)),
                         n_self=n_self, n_in_band=int(in_band.sum()),
                         n_voxels=int(len(vox)))
