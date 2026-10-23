<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# G1 lidar runbook

This runbook brings up the lidar lane of the G1 (a Livox Mid-360) on the Thor, records a session, and
calibrates the lidar mount. The planner that uses the lidar is in `docs/G1_PLANNER.md`. Only §3
moves the robot, and a person does it.

## 0. The lidar lane

One supervisor unit owns the lidar and publishes the FLU cloud as `lidar` on `:5561` (`docs/WIRE.md`).
`slamlane`, the default, runs `backends/g1_real/slam/slam_lane.sh`: `livox_ros_driver2`,
`arise_slam_mid360` and `ros_zmq_bridge.py`, which adds `slam_pose`, `slam_scan` and `slam_map`.
`lidar` runs `backends/g1_real/stream/stream_server.py --lidar`, the pure-Python Livox client, without
SLAM. Starting one unit stops the other.

**WARNING:** Never start SONIC or `drive_server.py` from a shell that sources `/opt/ros/jazzy`. The
ROS `libddsc.so.0` wins over RPATH (`backends/g1_real/SONIC_NATIVE.md`, "THE ONE GOTCHA").

## 1. Bring up the lane

`just groot-up` does these steps after a reboot. To do them by hand:

1. Reboot the lidar, to clear its error state after power-up:
   `just thor 'cd $ASENA_ROOT/backends/g1_real && venv/bin/python livox/mid360.py reboot'`
2. Start the lane: `uv run python scripts/g1/stack_ctl.py start slamlane`.
3. Check: `uv run python scripts/g1/wire_check.py` prints `[wire] lidar: flowing`, and the same
   command with `--topic slam_pose --seconds 30` prints `[wire] slam_pose: flowing`.

`just groot-slam-pose` shows the SLAM pose beside the drive odometry. `just groot-slam-reset`
restarts the lane with an empty map. If the lidar check of step 3 prints `SILENT`, claim the lidar: a
power cycle resets its target `host:port` (runtime keys, not flash) to the factory target
`192.168.123.161`. `just groot-up` reclaims once by itself.

1. Run `uv run python scripts/g1/stack_ctl.py stop slamlane`, then `just groot-lidar-probe`. The lidar
   (`192.168.123.120`) must answer, and no process may hold the Livox host ports (UDP 56101 to 56501).
2. Run `just thor 'cd $ASENA_ROOT/backends/g1_real && venv/bin/python livox/mid360.py claim --assume-crc --force'`.
   `--assume-crc` replaces the beacon, which is silent while the lidar points elsewhere. No configure
   command goes out before a read-only query gets an ACK. `--force` takes the stream from another
   host. The claim counts points for 5 s, and exits 3 if none arrive.
3. Do bring-up steps 2 and 3 again.

## 2. Rates

Expect frames at about 10 Hz with about 10k points (at most 20 000 on `slamlane`, 12 000 on `lidar`),
and about 96k valid points/s: indoors, about 52 % of the beams return nothing. The median indoor
range is 2.19 m (p95 10.7 m). The lidar IMU (`imu`, `lidar` unit only) runs at about 200 Hz.

## 3. The mount

The Mid-360 sits on the head, inverted, dome down. Both publishers roll the cloud 180° about x into
FLU. Measure or align the mount only with the robot standing under SONIC, feet loaded: on a rope, or
crouched, the robot has another height and attitude.

**WARNING:** These steps move the robot. A person does them (`docs/DEPLOYMENT_G1_THOR.md` §5). The
first time, support or spot the robot. The SONIC keyboard key `O` enters damping, and the robot
collapses: support the robot before you press `O`.

1. Start SONIC in a terminal on the Thor that you keep open (`just groot-sonic-cmd` prints the line).
   Wait for `Init Done`. Make sure that the `drive_motion` unit runs (`just groot-up` starts it).
2. On the deck (`just groot-deck-open`), press **1 · ARM**. When **2 · LOAD** reads **LOADED ✓**,
   press **3 · START**. SONIC balance-stands the robot.

## 4. Known-good values (this robot)

| quantity | value | use in the code |
|---|---|---|
| sensor height above the floor (standing) | 1.2412 m | `NavFacade.SENSOR_H` (terrain map) |
| mount roll / pitch against the body | +1.51° / −6.33° | reference only: ALIGN FLOOR fits them |
| vertical FOV, body frame (p1 / p99) | −52.4° to +12.9° | `FOV_MIN_DEG` / `FOV_MAX_DEG`, `LocalTerrainMap` |
| native FOV of the inverted sensor, FLU | −52° to +7° | `floor_alignment.py`, less 1° per edge |
| default extrinsic, before ALIGN FLOOR | roll 0°, pitch +2.30° (URDF), height 1.265 m | `LidarExtrinsic` |

## 5. Record a session

1. Press **● REC** on the rail of the deck. `scripts/g1/flight_recorder.py` writes every wire, the
   lidar lanes included (`/lidar/points`, `/slam/pose`, `/slam/scan`, `/slam/map`, `/nav/plan`), to
   `bags/deck-YYYYMMDD-HHMMSS.mcap` on the deck's machine (`$ASENA_ROOT/bags/` on the Thor).
2. Press **● REC** again to stop. The stop needs the gate token.
3. Run `just groot-bags-pull`. Replay a bag at `/bags/` on the deck, or read it with
   `asena.nav.offline.flightbag` (the `bags` extra).

## 6. The live extrinsic check

`just groot-lidar-extrinsic` runs `backends/g1_real/sensor_tests/test_lidar_extrinsic.py` (read-only,
20 s). It fits the floor in the Unitree DDS cloud `rt/utlidar/cloud_livox_mid360`, not `:5561`. It
subtracts the body attitude (`rt/odommodestate`), corrects and measures again, so a sign error shows
as a doubled residual. It prints the mount height, roll and pitch, not the yaw. With nothing but the
robot within 1.5 m, `just groot-lidar-extrinsic 20 --clear-space` adds the standing self-hit radius.
If it prints `no cloud data`, use ALIGN FLOOR (§7).

## 7. Align the floor for a navigation session

ALIGN FLOOR fits the mount roll, pitch and height (yaw stays 0) from fresh sweeps. It is software
only: no neck motion, no saved calibration, and no alignment at start-up.

**WARNING:** Do not use KILL for the calibration. Do not unload SONIC for the calibration.

1. Stand the robot in its navigation stance (§3) on a broad floor that is about horizontal. A plane
   cannot tell the floor from a broad raised platform, so choose the place.
2. Press **HALT**. It ends the jobs and the walk, turns ARM off and releases a held arm pose. SONIC
   keeps the robot standing.
3. Press **ALIGN FLOOR** on the rail of the deck. Give the gate token if the deck asks for it.
4. Stay still for about 3 s. Wait for **Floor aligned** with the roll, pitch, height and floor RMS: a
   sent request is not an acceptance. **Alignment refused** gives the reason, and the last accepted
   values (or the defaults) stay in use.
5. **CAUTION:** Check the accepted values. Then turn ARM on again, as a separate action.
6. Align again after a restart of the facade, the robot or the lidar stream, and after you move the
   neck by hand. Never reuse values from an earlier session.

**CAUTION:** ALIGN FLOOR is checked offline only, with synthetic clouds and mocked servers. Before you
rely on it, validate it on your robot: the normal standing pose, several neck angles, a cluttered
visible floor, a capture refused while the robot moves, and a restart that clears the accepted values.

Over HTTP, `POST /api/floorfit` with `{"values": {"apply": 1}, "token": "<gate token>"}` starts a fit.
`GET /api/floorfit` reads `alignment.state` (`uncalibrated`, `collecting`, `fitting`, `aligned` or
`failed`), `.message`, `.values` and `.fit`. The fit itself, with no I/O, is
`asena.nav.geometry.floor_alignment.fit_floor_alignment(samples)`: 5 to 20 raw FLU sweeps, each
`(metadata, points)`, with increasing `t`.

| stage | the facade refuses unless |
|---|---|
| capture (6 s at most) | fresh (0.5 s), finite drive odometry; ARM off; no job or walk; speed ≤ 0.035 m/s, yaw rate ≤ 0.05 rad/s; pose change ≤ 4 cm and ≤ 1.5°; 8 or more sweeps of ≥ 1000 returns, ≥ 0.12 s apart, over ≥ 1.5 s, after a 0.3 s settle |
| each sweep (RANSAC, then SVD) | returns at 1 m to 6 m below the sensor; height 1.03 m to 1.43 m; tilt ≤ 25°; ≥ 180 inliers and ≥ 45 % of candidates; RMS ≤ 25 mm; a spread of ≥ 0.55 m on the narrow axis, ≥ 35 cells of 0.3 m, ≥ 3 of 8 sectors; ≤ 4 % of returns 8 cm or more below the plane |
| all sweeps; held-out last fifth | normal spread ≤ 0.75°, height spread ≤ 3 cm; residual RMS ≤ 25 mm, p95 ≤ 50 mm |

The values correct the facade's obstacle cloud (checks, terrain map) and the deck's lidar view, not
the raw `:5561` cloud or the SLAM poses and map. A new calibration clears the terrain map beyond
1.5 m and denies a pending card. A facade restart drops the calibration. So does a new lidar source,
stream epoch or a stream gap over 3 s, and then the facade halts an active job or walk. An alignment
cannot add rays that the sensor never sent: at an extreme neck angle, navigation can still refuse a
direction. The free disk under the robot stays at about 0.72 m, (1.2412 m − 0.30 m) / tan 52.4°.
