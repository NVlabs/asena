# G1 lidar runbook: the lane as it runs, the mount facts, the floor alignment

> This document describes the lidar lane on the robot (a Unitree G1 EDU) and its Thor: the unit that
> owns the lidar (a Livox Mid-360) today, the facts about the lidar mount that the constants of the
> planner rest on, and the floor alignment for each session.
> Design rationale: `docs/G1_PLANNER.md`.
>
> Nothing in this document moves the robot. The one step that moves the robot is to make it stand up.
> A person does this step on the deck, and this document marks it as such.

---

## 0. The lidar lane today

At any time, ONE supervisor unit (`backends/g1_real/stack_supervisor.py`) owns the lidar:

- `slamlane`: `backends/g1_real/slam/slam_lane.sh`. It runs `livox_ros_driver2`, `arise_slam_mid360`
  and the ROS→ZMQ bridge (`ros_zmq_bridge.py`). The bridge republishes byte-compatible point frames
  on `:5561`, and adds `slam_pose` and `slam_map` (`docs/WIRE.md`). `just groot-up` starts this unit.
  The terrain map of the facade, the BEV of the deck and the guard all read `:5561`.
- `lidar`: the plain stream unit (`stream/stream_server.py --lidar`), the pure-Python Livox client. It
  publishes raw points on `:5561`, with no SLAM. The two units exclude each other.

```bash
uv run python scripts/g1/stack_ctl.py status                 # which one is up
uv run python scripts/g1/stack_ctl.py stop lidar; uv run python scripts/g1/stack_ctl.py start slamlane
just groot-slam-pose          # is arise_slam publishing a pose
just groot-slam-reset         # restart the lane with a fresh map
```

The REC control of the deck records a session (`scripts/g1/flight_recorder.py`, one mcap bag per
session). `just groot-bags-pull` brings the bags to the Mac.

**The one rule:** a shell that sources `/opt/ros/jazzy` must never start SONIC or `drive_server.py`.
The `libddsc.so.0` of ROS Jazzy is a different build from the unitree one, and it wins over RPATH
(`backends/g1_real/SONIC_NATIVE.md`, "THE ONE GOTCHA"). Keep separate processes in separate
environments. `stack_supervisor.dds_env()` strips the ROS library directory at the point of use.

---

## 1. The lidar has exactly one owner

The lidar unicasts its point stream to **one** `host:port`. Its host configuration lives in **runtime
keys, not in flash**. So on every power cycle, the host configuration reverts to the factory target
(`192.168.123.161`, the Unitree PC). `slam_lane.sh` refuses to start while another process holds the
point port. So the failure is loud, and two processes do not split the packets in silence. To claim
the lidar again by hand:

```bash
just thor 'cd $ASENA_ROOT/backends/g1_real && python3 livox/mid360.py claim --assume-crc --force'
```

`--assume-crc` is necessary for this reason: the beacon that normally calibrates the CRC is an
info-push to `state_info_host`. The beacon is silent if the lidar points to another host. That is
exactly the case where you must talk to the lidar.

The claim command still checks the CRC before any write. A read-only query must get an ACK first. The
device drops frames with a wrong CRC, without a message. So an ACK *is* byte-exact proof.

---

## 2. Rates

Expect **about 10 Hz clouds, 200 Hz IMU, about 10k points per sweep**. Indoors, about 52% of the beams
of the lidar return nothing. So the useful rate is about 96k pts/s, not the 200k that the spec sheet
implies.

---

## 3. The mount (measured)

The sensor sits on the head, inverted, with the dome down. It is 1.24 m above the floor with the robot
standing and its feet loaded. The numbers below come from one measurement, with the robot standing
under SONIC. They are the constants of the planner (`asena/nav/map/terrain_map.py`,
`asena/nav/map/footprint.py`). They are not values to apply again after the neck moves. If the
mount changes, measure it again in each session with §7.

**The measurement needs the robot standing, with its feet loaded.** A robot on a rope, or a crouched
robot, gives a different height, and a body attitude that is not the navigation stance.

**WARNING:** These steps move the robot. A person does them.

To make the robot stand up:

1. Start SONIC in a tmux pane (`backends/g1_real/SONIC_NATIVE.md`). The keyboard `O` is the e-stop.
2. Make sure that the `drive_motion` unit from `just groot-up` runs.
3. Run `just groot-deck`.
4. Press **`1 · ARM`**.
5. Press **`3 · START`**.

### Two traps, both found on this robot

**The accelerometer sign.** At rest, the accelerometer measures the *specific force*. This is the
normal force that holds the sensor up. So the mean reading points along **+up**, not along gravity.

If you negate the reading, the whole frame inverts. Then the mount reads as "upright" while it is
physically dome-down. The FOV flips, the floor becomes a ceiling, and a wall fits as the ground. No
error occurs. For this reason, the floor fit (§7) derives gravity first.

**A wall gives a good fit.** On this robot, a wall fit gave 88.7° from vertical, 43% inliers, and a
plausible height. The fit must check horizontality against the IMU before it trusts a plane.

---

## 4. Known-good values (this robot)

| quantity | value | conditions |
|---|---|---|
| sensor height above floor | **1.2412 m** | standing, SONIC, feet loaded |
| mount roll / pitch vs body | **+1.51° / −6.33°** | pose-independent |
| vertical FOV (body frame) | **−52.4° to +12.9°** | p1/p99 |
| floor normal vs IMU up | **0.48°** | cross-check |
| valid return rate | about 96k pts/s | 52% of beams return nothing |
| return range | median 2.19 m, p95 10.7 m | indoor lab |

---

## 5. Still open

- **`self_radius`** has no measurement yet. The near-field returns split into two groups. The first
  group is the sensor housing, from 0.05 m to 0.20 m. This group is unambiguous. The second group is
  a band from 0.5 m to 1.45 m that you cannot separate from the environment. The rope rig, the stand,
  and people near the robot also land in this band. The measurement needs a **clear-space capture**:
  nothing within about 1.5 m, for 20 s, with the robot standing. The current value of 0.50 m is
  probably low. About 0.70 m is the provisional guess.

---

## 6. The live extrinsic check

`backends/g1_real/sensor_tests/test_lidar_extrinsic.py` (`just groot-lidar-extrinsic`) measures the
mount live on the robot. Its inputs are the DDS cloud that Unitree republishes, and the body attitude
in lowstate. The test applies its correction and then *measures again*. So a sign error shows as a
doubled residual, not as a plausible number. `tests/test_lidar_overlay.py` imports this test.

The lidar extrinsic that the facade applies at runtime lives in `asena/nav/map/lidar_obstacles.py`.
The floor fit below corrects it in each session.

---

## 7. Align the floor for a navigation session

**Status: implemented and tested offline. Validate it on your robot before you rely on it.**

This is the current manual software alignment procedure. The historical mount measurements above are
references. They are not values to restore after the neck moves. This procedure has no neck motor
command, no saved mount calibration, and no automatic alignment at start-up.

**WARNING:** Do not use KILL for the calibration. Do not unload SONIC for the calibration.

1. Start the navigation stack. Leave the robot standing in its normal navigation stance, with its
   feet loaded. A broad floor that is approximately horizontal must be visible around the robot. The
   controls that make the robot stand are motion actions of a person, as in §3.
2. Press **HALT**. This turns ARM off for navigation and ends the active jobs. Keep SONIC in balance
   and the robot standing.
3. Press **ALIGN FLOOR**. The control is in three places:
   - The GEOMETRY section of the deck (`/`).
   - The left rail of the `/agent` page of the deck.
   - The floor section of `/align`.
4. Stay still for about 2 to 3 seconds. **Collecting fresh scans** and **Fitting the floor** are
   progress states. Wait for **Floor aligned**. This state reports the accepted mount roll, pitch and
   height. A sent request is not an acceptance.
5. Repeat the alignment after every restart of the facade or the robot. Repeat it after every
   restart of the lidar stream. Repeat it after every manual adjustment of the neck. Do this before
   you use the corrected geometry for navigation. Measure a changed mount again. Do not restore it
   from an older session.

The button uses the existing operator gate token if a token is necessary. The button starts a worker
on the facade, so HALT remains available while the fit runs. The HTTP equivalent is
`POST /api/floorfit` with this JSON body:

```json
{"values": {"apply": 1}, "token": "<existing gate token>"}
```

Read `GET /api/floorfit` for `alignment.state`, `alignment.message`, the accepted `alignment.values`,
and the `alignment.fit` diagnostics. The states are `uncalibrated`, `collecting`, `fitting`,
`aligned`, and `failed`. A poll, and the legacy `POST` with `{"values":{"apply":0}}`, only read the
status. After a refusal, the last valid calibration stays in use, if one exists, and the deck says
so. If no valid calibration exists, the defaults remain active.

Three events invalidate the session calibration: a facade restart, a changed source or stream epoch,
and a stream gap over 3 seconds. Then the status returns to `uncalibrated`, and the viewer follows
it. Inspect the result first. Then turn ARM on for navigation again, as a separate action.

The reusable entry point, with no I/O, is
`asena.nav.geometry.floor_alignment.fit_floor_alignment(samples)`. Each sample is
`(metadata, points)` from a sweep in the sensor-origin FLU frame. The function needs at least five
distinct timestamps, and they must increase. The live worker collects at least eight fresh sweeps
that span 1.5 seconds, after the robot settles.

The worker checks these conditions during the capture, and again before it applies the result:

- Fresh and finite drive odometry.
- ARM off, with no job.
- The measured speed and posture.

RANSAC rejects the clutter. SVD refines each candidate plane.

These checks reject thin, ambiguous or inconsistent fits:

- Standing-height bounds of 1.03 m to 1.43 m.
- A 25° tilt limit.
- Broad spatial support.
- Agreement between the sweeps.
- Checks on held-out sweeps.

A floor plane cannot establish the heading. It also cannot reliably distinguish the floor that
supports the robot from a broad raised platform. So the operator must choose a suitable place for
the robot to stand.

The accepted values correct the obstacle checks of the live facade, the local terrain map, the
pixel-goal geometry, and the lidar viewer. A change of the correction retires the old local geometry
and the old cards. Every displayed sweep uses its own body attitude. An accepted calibration requires
levelling. The raw `/raw` point clouds, the SLAM poses, and the SLAM global map keep their original
frames. A correction of the whole map needs a separate, coherent alignment of the map frame.

The tilt also changes what the sensor can see. The free-space inference checks the actual rotated
sensor cone at each bearing separately. This check includes the calibrated mount and body attitude,
and a 1° uncertainty margin. The native FLU elevation range of the inverted sensor is −52° to +7°. The
software alignment cannot recover rays that the sensor never observed. So at an extreme neck angle,
navigation can still refuse a direction that the sensor observed poorly.

The existing near-field assumption for the standing clearance stays fixed at about 0.723 m. The
inputs are the original sensor height (1.2412 m), the lower edge of the obstacle band (0.30 m), and
the downward FOV edge (−52.4°). This keeps the previous navigation assumption. It is not a new
measurement of ground that the robot physically inspected. A new calibration of the mount, or a
larger blind zone, does not enlarge this clearance radius.

The offline regression command, with no robot connection:

```bash
ASENA_VIEWER_TAPS=0 uv run --extra dev --extra web --extra viz --with httpx \
  python -m pytest tests/test_floor_alignment.py tests/test_lidar_floor_facade.py \
  tests/test_lidar_alignment_app.py tests/test_lidar_obstacles.py tests/test_terrain_map.py
```

These tests use synthetic clouds and mocked servers. They do not establish the real sensor accuracy.
The first hardware session must still test these items:

- The normal standing pose.
- Several different neck angles.
- A cluttered visible floor.
- A refused capture while the robot moves.
- A check that a restart clears the accepted calibration.
