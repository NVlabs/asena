#!/usr/bin/env python3
"""`lidar_to_body` rotation + height, and the self-hit cylinder. READ-ONLY.

The extrinsic looks like a hardware session ("tape-measure h, put a box at +x").
Most of it is not: a stationary capture of the cloud we already receive answers mount
height, mount roll/pitch, and the near-field self-hit envelope. Nothing here
transmits, arms, or moves the robot. What genuinely needs a session is the
WALKING self-hit envelope (arms swing forward) and the coast distance.

WHY A PLANE FIT. The first estimate of h came from the 90th percentile of far
floor returns: a one-number guess with no tilt estimate and no residual, and a
whole minimum-visible-obstacle table can be built on it. Fitting a plane
to the same returns gives h AND the two
tilt angles AND a residual that says whether to believe either. The grazing
geometry helps rather than hurts: at ~7 deg incidence, range noise projects into
z by sin(7 deg) ~= 0.12, so a 2 cm range error is 2.4 mm of z, and the 5-10 m
baseline makes the angular fit well-conditioned.

WHY BODY ATTITUDE IS READ TOO. The floor plane measures the sensor's tilt
relative to GRAVITY, which is (mount tilt) + (however the robot happens to be
standing). Subtracting the body's own rpy is what turns it into a mount
extrinsic. Skip that and you bake today's stance into a constant.

SIGN CONVENTIONS ARE VERIFIED, NOT ASSERTED. The script derives a correction
rotation, applies it to the cloud, and re-measures. A sign error shows up as a
DOUBLED residual tilt in the output rather than as a plausible-looking number.

    <gr00t venv>/bin/python test_lidar_extrinsic.py [--seconds 20] [--clear-space]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

SDK_CANDIDATES = (
    "~/asena/unitree_sdk2_python",
    "~/asena/asena/backends/gear_sonic/GR00T-WholeBodyControl/external_dependencies/unitree_sdk2_python",
    "~/GR00T-WholeBodyControl/external_dependencies/unitree_sdk2_python",
)
CLOUD_TOPIC = "rt/utlidar/cloud_livox_mid360"
ODOM_TOPIC = "rt/odommodestate"

FLOOR_Z = -0.70        # this low = floor-ward
FIT_MIN_RANGE = 5.0    # floor is only visible far out on a level mount
FIT_MIN_PTS = 150      # below this the fit is reported but not trusted
#: Hand-assumed mount height, used ONLY for the "how far do I need to see"
#: and blind-spot hints when no floor is visible. Matches the value recorded
#: in asena.nav.lidar_obstacles.LidarExtrinsic.tz — keep them together.
H_ASSUMED = 1.24


def to_xyz(msg, roll180: bool = True) -> np.ndarray:
    """PointCloud2 -> (N,3) float32, rolled into FLU. Reads the field layout.

    The Mid-360 is mounted UPSIDE DOWN on this G1, so rt/utlidar's cloud is
    rolled 180 deg about x: both y and z are negated relative to body FLU. Same
    correction stream/stream_server.py applies. Without it this script analyses
    a cloud whose floor is above the sensor, which is how an earlier version
    concluded "no floor visible anywhere" from data that is mostly floor.
    """
    off = {f.name: (f.offset, f.datatype) for f in msg.fields}
    step = int(msg.point_step)
    buf = bytes(bytearray(msg.data))
    n = len(buf) // step if step else 0
    if n == 0:
        return np.zeros((0, 3), np.float32)
    arr = np.frombuffer(buf[: n * step], dtype=np.uint8).reshape(n, step)
    out = np.empty((n, 3), np.float32)
    for i, name in enumerate(("x", "y", "z")):
        o, dt = off[name]
        if dt != 7:                       # 7 = FLOAT32 in the PointField enum
            raise ValueError(f"{name} is datatype {dt}, expected FLOAT32")
        out[:, i] = arr[:, o : o + 4].copy().view(np.float32).ravel()
    if roll180:
        out[:, 1] = -out[:, 1]
        out[:, 2] = -out[:, 2]
    return out


def fit_plane(pts: np.ndarray, iters: int = 4, trim: float = 0.04):
    """Robust z = a*x + b*y + c. Refits after trimming |residual| > trim.

    Returns (a, b, c, inlier_mask, rms). Plain least squares would be dragged by
    the odd wall base or table leg that survives the z < FLOOR_Z gate, and those
    sit far from the plane, so trimming on the residual removes them cleanly.
    """
    keep = np.ones(len(pts), bool)
    a = b = c = 0.0
    rms = float("nan")
    for _ in range(iters):
        p = pts[keep]
        if len(p) < 10:
            break
        A = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
        (a, b, c), *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
        res = pts[:, 2] - (a * pts[:, 0] + b * pts[:, 1] + c)
        rms = float(np.sqrt(np.mean(res[keep] ** 2)))
        new = np.abs(res) <= max(trim, 2.5 * rms)
        if new.sum() < 10 or (new == keep).all():
            keep = new
            break
        keep = new
    return float(a), float(b), float(c), keep, rms


def floor_envelope(pts: np.ndarray, cell: float = 0.5, q: float = 10.0,
                   min_n: int = 5) -> np.ndarray:
    """Cell-wise LOW quantile of z — the floor, not the stuff standing on it.

    Fitting every low return assumes the low population IS the floor. On a real
    lab floor beyond 6 m it is floor plus chair legs, table bases and boxes, and
    those are a large enough minority that residual trimming keeps them (measured:
    210 mm rms, 88% "inliers"). Taking one low-quantile sample per 0.5 m cell
    throws away everything standing up and leaves the surface underneath.

    This is SysNav's `quantileZ` trick (terrainAnalysis.cpp:461-472) used for the
    opposite purpose — they estimate ground to measure obstacles above it, we
    estimate ground to calibrate against it.
    """
    if len(pts) == 0:
        return pts
    ij = np.floor(pts[:, :2] / cell).astype(np.int64)
    _, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
    out = []
    for k in np.flatnonzero(cnt >= min_n):
        m = inv == k
        sub = pts[m]
        out.append([sub[:, 0].mean(), sub[:, 1].mean(),
                    float(np.percentile(sub[:, 2], q))])
    return np.asarray(out, dtype=np.float64) if out else np.zeros((0, 3))


def tilt_from_plane(a: float, b: float):
    """Floor-plane slope -> (roll, pitch) in radians that LEVEL the cloud.

    Applying Ry(pitch) @ Rx(roll) to the points should flatten the floor. The
    caller verifies this numerically rather than trusting the derivation.
    """
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    roll = math.atan2(n[1], n[2])
    pitch = -math.atan2(n[0], math.hypot(n[1], n[2]))
    return roll, pitch


def rot_xy(roll: float, pitch: float) -> np.ndarray:
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return ry @ rx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0,
                    help="longer than the geometry probe: the floor is thin out "
                         "there and the fit wants a few hundred points")
    ap.add_argument("--clear-space", action="store_true",
                    help="assert nothing but the robot is within 1.5 m, so the "
                         "near cluster can be reported as the self-hit envelope")
    ap.add_argument("--marker-bearing", type=float, default=None,
                    help="degrees CCW from +x where a person/box is standing; "
                         "checks the axis convention")
    args = ap.parse_args()

    for c in SDK_CANDIDATES:
        p = Path(c).expanduser()
        if (p / "unitree_sdk2py").is_dir():
            sys.path.insert(0, str(p))
            break
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

    dp = DomainParticipant(0)
    rd = DataReader(dp, Topic(dp, CLOUD_TOPIC, PointCloud2_))

    # Same DDS stack as the cloud on purpose. unitree_sdk2py's ChannelFactory
    # spins up its own cyclonedds and the two do not coexist in one process
    # (stream_server.py:114-134 records that collision).
    odom_rd = None
    try:
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        odom_rd = DataReader(dp, Topic(dp, ODOM_TOPIC, SportModeState_))
    except Exception as e:                                  # noqa: BLE001
        print(f"  (no body attitude: {e})")

    chunks, rpys, t0 = [], [], time.time()
    while time.time() - t0 < args.seconds:
        for s in rd.take(N=10):
            try:
                chunks.append(to_xyz(s))
            except Exception as e:                          # noqa: BLE001
                print(f"  decode failed: {e}")
                return 2
        if odom_rd is not None:
            for s in odom_rd.take(N=10):
                imu = getattr(s, "imu_state", None)
                if imu is not None and len(imu.rpy) >= 2:
                    rpys.append([float(imu.rpy[0]), float(imu.rpy[1])])
        time.sleep(0.02)
    if not chunks:
        print("  no cloud data")
        return 1

    pts = np.concatenate(chunks)
    pts = pts[np.isfinite(pts).all(1)]
    rng = np.linalg.norm(pts, axis=1)
    pts, rng = pts[rng > 0.05], rng[rng > 0.05]
    rho = np.hypot(pts[:, 0], pts[:, 1])
    print(f"  {len(chunks)} sweeps, {len(pts)} points, {len(rpys)} odom samples\n")

    # --- A. body attitude -----------------------------------------------------
    body_roll = body_pitch = 0.0
    if rpys:
        arr = np.asarray(rpys)
        body_roll, body_pitch = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        print(f"  body attitude (rt/odommodestate, median of {len(arr)}): "
              f"roll {math.degrees(body_roll):+.2f} deg  "
              f"pitch {math.degrees(body_pitch):+.2f} deg")
        if max(abs(body_roll), abs(body_pitch)) > math.radians(3.0):
            print("  NOTE: the robot is not standing level. The mount numbers below")
            print("        subtract this, but a large lean makes them less reliable —")
            print("        re-run with the robot square on flat floor.")
    else:
        print("  body attitude UNAVAILABLE — mount tilt below is sensor-vs-gravity,")
        print("  i.e. it still contains however the robot is standing right now.")

    # --- B0. is there a floor AT ALL? -----------------------------------------
    #
    # This gate exists because three separate estimators (a z-percentile, a
    # trimmed plane fit, a cell-envelope fit) each returned a confident and
    # DIFFERENT mount height on this robot -- 0.73, 0.84, 1.15 m -- by fitting a
    # population that contains no floor.
    #
    # The discriminator: a floor at height h pins the minimum z at -h for every
    # range beyond h/tan(7 deg). The lower FOV edge instead makes min-z fall as
    # -tan(7 deg)*rho forever. So if min-z tracks the cone across the bands,
    # every return at the bottom of the beam is something the beam happened to
    # hit, and h is NOT observable from this data at any range sampled.
    # Compare in ELEVATION, not z. min-z within a band is attained at the band's
    # far edge, so checking it against the cone at the band's median range is
    # off by the band width — an earlier version did exactly that and let a
    # pure-cone profile through as "floor-like" at long range. Elevation removes
    # the range dependence entirely: the FOV edge is a CONSTANT -7.2 deg at
    # every range, whereas a floor at fixed height h subtends atan(-h/rho),
    # which rises toward 0 as rho grows.
    edge = math.tan(math.radians(7.0))
    # Out to 25 m on purpose: at the recorded h ~ 1.24 m the floor first
    # returns at h/tan(7 deg) = 10.1 m and only rises off the FOV edge past
    # ~11.8 m. A ladder ending at 10 m can therefore NEVER clear this gate
    # legitimately — it could only be escaped by a sparse capture, i.e. the
    # case where the fit is least trustworthy.
    bands = [(1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0), (6.0, 10.0),
             (10.0, 15.0), (15.0, 25.0)]
    print("\n  floor reality check (min elevation per range band):")
    elevs: list[float] = []
    for lo, hi in bands:
        m = (rho >= lo) & (rho < hi)
        if m.sum() < 50:
            print(f"    {lo:4.1f}-{hi:4.1f} m : too few returns")
            continue
        e = float(np.degrees(np.arctan2(pts[m][:, 2],
                                        np.maximum(rho[m], 1e-6))).min())
        elevs.append(e)
        print(f"    {lo:4.1f}-{hi:4.1f} m : min elevation {e:+.1f} deg")
    # Test the FARTHEST band, not the spread. A near band can read well above
    # the edge simply because nothing is close enough to reach the bottom of the
    # beam, which inflates the spread and hides a pure-cone profile (measured:
    # -4.1 deg at 1-2 m against -7.0 everywhere beyond). The invariant that
    # survives that: if a floor is visible, the far band must have RISEN off the
    # edge, because beyond the horizon the floor is the lowest thing there is.
    flat = (len(elevs) >= 3 and elevs[-1] < -6.0
            and elevs[-1] <= min(elevs) + 0.7)
    floor_ok = not flat
    if flat:
        print(f"    farthest band still pinned at {elevs[-1]:+.1f} deg (min "
              f"{min(elevs):+.1f}) — the cone, not a floor")
        print("\n  VERDICT: NO FLOOR VISIBLE ANYWHERE SAMPLED. min-z follows the")
        print("  FOV edge at every range instead of flattening, so the lowest")
        print("  returns are just the bottom of the beam. Mount height is NOT")
        print("  measurable from this data — any h printed from it is an artefact")
        print(f"  of the z-threshold. Lower bound: h > {edge * 10:.2f} m (nothing")
        print("  flattened out to 10 m).")
        print("  -> measure h with a tape, or re-run where there is a clear")
        print(f"     sightline past ~{H_ASSUMED / edge:.0f} m of open floor.")
        print("  -> and note the blind spot is WORSE than a small h implies:")
        for r in (1.0, 2.0, 3.0):
            print(f"       at {r:.0f} m, nothing shorter than "
                  f"~{H_ASSUMED - edge * r:.2f} m is visible "
                  f"(assuming h ~ {H_ASSUMED})")
        print("\n  (sections C/D below need no floor and still run)")

    if floor_ok:
        # --- B. floor plane (needs a visible floor) --------------------------------
        cand = pts[(rho >= FIT_MIN_RANGE) & (pts[:, 2] < FLOOR_Z)]
        print(f"\n  floor candidates (rho >= {FIT_MIN_RANGE} m, z < {FLOOR_Z}): {len(cand)}")
        if len(cand) < 20:
            print("\n  VERDICT: not enough floor to fit. The mount is level, so the")
            print("  floor only appears past ~8x mount height — you need a room with a")
            print("  clear 8-12 m sightline. Move the robot and re-run; do NOT fall back")
            print("  to the inferred height, it is the number the blind-spot table rests on.")
            return 1

        # TWO PASSES, because the first candidate cut is knowingly wrong. Selecting
        # "low and beyond 5 m" also catches wall bases, clutter and anything on a
        # floor that is not actually visible yet: on a level mount nothing closer
        # than h/tan(7 deg) CAN be floor, and h is what we are trying to find. So
        # fit once for a provisional h, then re-cut at the horizon that h implies
        # and refit. Measured on the real robot, the one-pass version returned
        # 210 mm rms and a confident-looking height.
        a, b, c, keep, rms = fit_plane(cand)
        h = abs(c) / math.hypot(a, b, 1.0)
        horizon = 0.9 * h / math.tan(math.radians(7.0))
        cand2 = cand[np.hypot(cand[:, 0], cand[:, 1]) >= horizon]
        if len(cand2) >= 50:
            env = floor_envelope(cand2)
            print(f"  refit beyond the {horizon:.1f} m floor horizon implied by "
                  f"h={h:.2f}: {len(cand2)} candidates -> {len(env)} floor cells")
            if len(env) >= 20:
                a, b, c, keep, rms = fit_plane(env, trim=0.03)
                cand = env
            else:
                print(f"  only {len(env)} cells survived — too sparse for the "
                      "envelope, keeping the raw fit")
                a, b, c, keep, rms = fit_plane(cand2)
                cand = cand2
            h = abs(c) / math.hypot(a, b, 1.0)
        else:
            print(f"  only {len(cand2)} candidates beyond the {horizon:.1f} m floor "
                  "horizon — keeping the first-pass fit, which is CONTAMINATED by "
                  "returns that cannot be floor.")

        roll, pitch = tilt_from_plane(a, b)
        print(f"  plane fit: {keep.sum()}/{len(cand)} inliers, rms {rms*1000:.0f} mm")
        # A real floor fits to a few mm. Anything else means the plane is not a
        # floor, and every number below it inherits the error — including the
        # blind-spot table, which is the safety claim.
        if rms > 0.05:
            print(f"  *** rms {rms*1000:.0f} mm IS NOT A FLOOR. Expect <20 mm. The fit")
            print("      has locked onto clutter, a slope, or a wall base. Move the")
            print("      robot somewhere with a clear 8-12 m sightline and re-run;")
            print("      do NOT record the numbers below.")
        print(f"  mount height h = {h:.3f} m")
        print(f"  sensor tilt vs gravity: roll {math.degrees(roll):+.2f} deg  "
              f"pitch {math.degrees(pitch):+.2f} deg")

        # Verify the sign convention instead of asserting it: level the cloud with
        # the derived rotation and refit. A flipped sign doubles the tilt.
        lev = cand[keep] @ rot_xy(roll, pitch).T
        a2, b2, _, _, rms2 = fit_plane(lev)
        r2, p2 = tilt_from_plane(a2, b2)
        print(f"  after levelling: roll {math.degrees(r2):+.2f} deg  "
              f"pitch {math.degrees(p2):+.2f} deg  rms {rms2*1000:.0f} mm", end="")
        if max(abs(r2), abs(p2)) < math.radians(0.3):
            print("   <- convention verified")
        else:
            print("\n  WARNING: residual tilt did not collapse. Do not use these angles;")
            print("  the rotation convention here disagrees with the data.")

        mount_roll, mount_pitch = roll - body_roll, pitch - body_pitch
        if rpys:
            print(f"  MOUNT rotation (body lean removed): roll "
                  f"{math.degrees(mount_roll):+.2f} deg  "
                  f"pitch {math.degrees(mount_pitch):+.2f} deg")
        if len(cand) < FIT_MIN_PTS:
            print(f"  CAUTION: only {len(cand)} candidates (< {FIT_MIN_PTS}) — treat the")
            print("  angles as indicative and re-run for longer in a bigger space.")

        # the blind-spot table, recomputed on a measured h rather than an inferred one.
        print(f"\n  minimum visible obstacle height, at h = {h:.2f} m:")
        for r in (1.0, 1.5, 2.0, 3.0, 4.0):
            y = h - math.tan(math.radians(7.0) + max(0.0, -mount_pitch)) * r
            print(f"    {r:4.1f} m   {max(0.0, y):.2f} m"
                  + ("   (all heights visible)" if y <= 0 else ""))

        # --- C. self-hit envelope -------------------------------------------------

    # The near field is NOT self-hits. The Mid-360 looks up to +52 deg, so
    # within ~1.5 m horizontally most returns are CEILING: at rho 1.2 m a
    # ceiling 1.6 m above the sensor sits at 53 deg, right at the FOV edge. The
    # first version of this section reported a p50 of 1.2 m in every bearing
    # bin and called it the robot. Split by elevation before believing anything.
    nm = rho < 1.5
    near, nrho = pts[nm], rho[nm]
    print(f"\n  near field (rho < 1.5 m): {len(near)} points")
    if len(near):
        nelev = np.degrees(np.arctan2(near[:, 2], np.maximum(nrho, 1e-6)))
        up, body = nelev > 15.0, np.abs(nelev) <= 15.0
        down = nelev < -15.0
        print(f"    by elevation: {up.sum()} up (>15 deg, ceiling), "
              f"{body.sum()} level (+/-15 deg), {down.sum()} down (<-15 deg)")
        sel = body | down          # self-hits can only live here
        print("    self-hit candidates (elev <= +15 deg), by bearing:")
        print("    bearing      n      p01    p05    p50   (deg CCW from +x)")
        bear = np.degrees(np.arctan2(near[:, 1], near[:, 0]))
        for lo in range(-180, 180, 45):
            m = (bear >= lo) & (bear < lo + 45) & sel
            if not m.any():
                print(f"    {lo:+4d}..{lo+45:+4d}      0        -      -      -")
                continue
            q = nrho[m]
            print(f"    {lo:+4d}..{lo+45:+4d} {m.sum():6d}   "
                  f"{np.percentile(q,1):6.2f} {np.percentile(q,5):6.2f} "
                  f"{np.percentile(q,50):6.2f}")
        if args.clear_space and sel.any():
            # p95 of the SELF-HIT population, not p99.5 of everything: with the
            # ceiling excluded, the tail here is the body, and the environment
            # (which --clear-space asserts is empty) no longer dominates.
            r95 = float(np.percentile(nrho[sel], 95))
            print(f"\n    -> self-hit cylinder radius ~ {r95:.2f} m (p95, STANDING)")
            print("       Arms swing forward to x ~ 0.3-0.5 m while walking, so")
            print("       this is a lower bound — re-measure armed before")
            print("       trusting the near corridor.")
        else:
            print("\n    -> pass --clear-space (nothing but the robot within 1.5 m)")
            print("       to have the self-hit radius reported.")

    # --- D. axis convention ---------------------------------------------------
    if args.marker_bearing is not None:
        band = (rho > 0.8) & (rho < 3.0)
        if band.sum() >= 20:
            bear = np.degrees(np.arctan2(pts[band][:, 1], pts[band][:, 0]))
            hist, edges = np.histogram(bear, bins=72, range=(-180, 180))
            peak = 0.5 * (edges[hist.argmax()] + edges[hist.argmax() + 1])
            err = (peak - args.marker_bearing + 180.0) % 360.0 - 180.0
            print(f"\n  densest 0.8-3.0 m bearing: {peak:+.0f} deg, "
                  f"marker at {args.marker_bearing:+.0f} -> error {err:+.0f} deg")
            print("  (only meaningful if the marker really is the dominant return"
                  " in that band)")

    # --- E. paste-ready -------------------------------------------------------
    print("\n  --- for lidar_to_body ---")
    print(f"  t_lb  = [?, ?, {h:+.3f}]   # z measured; x/y still need a tape")
    print(f"  R_lb  = Ry({math.degrees(mount_pitch):+.2f} deg) "
          f"@ Rx({math.degrees(mount_roll):+.2f} deg)   # yaw NOT measured here")
    print("  yaw: unobservable from a floor plane. Either --marker-bearing with a")
    print("  known target, or walk 1 m and compare cloud shift to odometry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
