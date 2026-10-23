<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The wire protocol: ports, topics and messages

This document is the normative reference for the wire between the units on the Thor. **Change a
format in this document first. Then change the writer and the parser.** Paths are relative to
`backends/g1_real/` unless they start with `asena/`, `scripts/` or `backends/`. "`a` or `b`" names
two units that exclude each other.

## 1. Ports

| Port | Owner | Socket | Bind | What |
|---|---|---|---|---|
| 3128 | the Codex harness (`scripts/coding_agent/api_proxy.py`) | HTTP CONNECT proxy | 127.0.0.1 | the jailed agent's only route to its model API |
| 5556 / 5562 / 5573 | `drive` or `drive_motion` (`sonic/drive_server.py`) | PUB / REP / PUB | 0.0.0.0 | SONIC command frames (SONIC subscribes) / the drive API / the body wire (§7) |
| 5557 | SONIC (a person starts it) | PUB | set by SONIC | SONIC state. The drive subscribes on 127.0.0.1 |
| 5560 | `lidar` (`stream/stream_server.py --lidar`) | REP | 0.0.0.0 | stream control (§5) |
| 5561 | `lidar` or `slamlane` (`slam/ros_zmq_bridge.py`) | PUB | 0.0.0.0 | the lidar wire (§4) |
| 5564 | `stack_supervisor.py` (not a unit) | REP | 0.0.0.0 | unit control (§10) |
| 5565 / 5566 / 5568 | `facade` (`backends/g1_mujoco/nav_facade.py`) | PUB / REP / ROUTER | 0.0.0.0 | plan frames / the probe, `PROBE_OK` only / the nav write port, `NAV_WRITE` only (§9) |
| `ipc:///tmp/asena-g1-nav.sock` | `facade` | REP | IPC | the agent socket, every verb. `--socket-tcp` adds a port on 127.0.0.1 (off by default) |
| 5570 / 5571 | `theta` or `insta` (`stream/stream_server.py`) | REP / PUB | 0.0.0.0 | stream control / the camera wire (§5) |
| 5575 / 5576, 5577 / 5578 | right: `grippers` or `grippers_motion`; left: `grippers_left` or `grippers_left_motion` (`grippers/gripper_server.py <side>`) | REP / PUB | 127.0.0.1 | the gripper services (§8) |
| 5580 / 5581 | `device` (`asena/device/server.py`) | HTTP / PUB | 0.0.0.0 | the agent's tools, `/mcp`, `/raw/*` / `/operator/events` (§10) |
| 5583 / 5584 / 5585 | `oak` or `oak_stereo` (`stream/head_oak_server.py`), on demand: `just groot-oak-up [stereo]` | PUB / REP / PUB | 0.0.0.0 | head camera colour / control / depth (§6). 5585: `oak_stereo` only |
| 5586 | `just groot-headcalib-web` (`head_calib/calib_web.py`) | HTTP | 0.0.0.0 | the head calibration page. The recipe stops the `oak` units first |
| 5656 / 5662 / 5673 | `drive_twin` | PUB / REP / PUB | 0.0.0.0 | the twin's SONIC command frames / drive API / body wire (§10) |
| 5657 | SONIC in `sim` mode (a person starts it) | PUB | set by SONIC | SONIC-in-sim state |
| `ipc:///tmp/asena-simloop.sock` | `sim_loop` (`sonic/sim_loop.py`) | REP | IPC | the twin world control (§10) |
| 8092 | `deck` (`asena/web/g1_real_viewer.py`) | HTTP | 0.0.0.0 | the deck (§10) |
| 8095 | `stt` (`scripts/g1/stt_service.py`) | HTTP | 0.0.0.0 | speech to text (§10) |

A socket bound on 0.0.0.0 is open to the robot network. Use only a trusted robot network.

## 2. Framing

| Socket | Frames |
|---|---|
| PUB (the default) | three parts `[topic, meta, payload]`: ASCII topic, JSON meta, raw payload bytes (`b""` if none) |
| PUB :5576, :5578 | two parts `[topic, json]` |
| PUB :5581 | one part: a JSON object |
| PUB :5556, :5656 | one part (`sonic/sonic_wire.py`): the topic `command` or `planner`, a JSON header padded with NUL bytes to 1280 bytes, the fields packed little-endian. The units run `--wire legacy`; `--wire thor` (`sonic/thor_wire.py`) is for the other SONIC build |
| PUB :5557, :5657 | one part: the topic `g1_debug`, then a msgpack map |
| REP | one JSON object each way. A request is `{action, params}`. :5560, :5570, :5584 and :5564 read top-level fields; the sim loop reads both. Every reply has `status` |
| ROUTER :5568 | `[identity, b"", json]`. A REQ client adds the empty frame. A DEALER client sends `[b"", json]` |
| SUB | a filter matches a prefix (`slam_pose` also matches `slam_pose_fast`): compare the whole topic frame |

## 3. The gate token

The token is `~/.asena/gate_token` on the Thor. `just groot-up` makes it if it is absent. A caller
sends it as `params.token`. Every boundary compares it in constant time. The facade, the drive and
the gripper service remove it before dispatch. Escalation needs it. Stops, denials, reads and speech never do.
Without `--auth-token-file` (at the device server: without the file) the gate is off. With the flag,
the facade, the drive and the gripper service refuse to start on a missing or empty file. A refusal
is `{"status":"error","error":"auth","message":…}`, with the text in `reason` at the gripper service
and as HTTP 403 at the device server.

| Boundary | Needs the token | Open |
|---|---|---|
| facade, every socket (`TOKEN_REQUIRED`) | `nav_set_goal`, `nav_tick`, `nav_leg`, `nav_campaign_go`, `reset_map`, `lidar_floor_align` | every other verb that the socket serves |
| facade probe :5566 (`PROBE_OK`; it refuses other verbs by name) | none | `nav_upper_body`, `nav_gripper`, `nav_upper_body_pose`, `set_lane`, `nav_plan_goal`, `get_state`, `nav_state`, `lidar_floor_status`, `pixel_proposal`, `pixel_proposal_respond`, `nudge`, `nav_campaign`, `pano`, `listen_result`, `slam_grid_raw` |
| facade nav port :5568 (`NAV_WRITE`; it refuses other verbs by name) | the six `TOKEN_REQUIRED` verbs | `nav_abandon`, `nav_state`, `nav_halt` |
| facade agent socket (IPC) | the six `TOKEN_REQUIRED` verbs | every other verb (no allowlist). Its client, the device server, sends no token and no GO |
| drive :5562 (`DRIVE_TOKEN_REQUIRED`) | `arm`, `move_delta`, `move_forward`, `turn_by`, `set_velocity`, `follow_path`, `set_gait`, `set_tunables`, `sonic_load`, `sonic_start`, `upper_body_traj`, `upper_body_release`, `gripper` | `ping`, `get_state`, `stop`, `halt`, `estop`, `kill`, `disarm`, `sonic_stop`, `sonic_unload`, `sonic_status`, `get_tunables`, `gripper_release`, `say`, `announce`, `set_announce`, `voice_cfg`, `listen`, `listen_result` |
| gripper REP :5575, :5577 | `home`, `calibrate`, `open`, `close`, `reset` | `get_state`, `ping`, `stop`, `halt`, `kill`, `release` |
| device HTTP :5580 | `POST /phase`; `POST /operator/note` (its harness kinds are open from loopback); `GET /raw/*` from the network (`?token=` or the `X-Asena-Token` header) | `GET /tools`, `POST /tool/{name}`, `/mcp`, `GET /raw/*` from loopback |

## 4. :5561, the lidar wire

| Topic | Writer | Meta | Payload |
|---|---|---|---|
| `lidar` | both | `{t, n, fmt:"f32x4", window_s, frame:"flu", src?:"slam_lane", lidar_imu?:{gyro, accel}}`, 10 Hz | float32 (N,4) x, y, z, intensity in **FLU** (the raw sensor frame rolled 180° about x). N ≤ 12000 (`lidar`) or ≤ 20000 (`slamlane`) |
| `imu` | `lidar` | `{t, n, fmt:"f32x7", cols:"t_s,gx,gy,gz,ax,ay,az", frame:"raw_sensor"}` | float32 (N,7), rows at about 200 Hz, in the **raw** sensor frame (not flipped). `t_s` is the device clock |
| `status` | `lidar` | `{t, uptime_s, subsystems, log}`, every 2 s | empty |
| `slam_pose` | `slamlane` | `{t, frame, child, position, quat_xyzw}` in the **RAW map frame**, from `laser_odometry` (about 10 Hz). Use it for the pose | empty |
| `slam_pose_fast` | `slamlane` | the same shape, from `state_estimation` (about 50 Hz). For diagnostics only | empty |
| `slam_scan` | `slamlane` | `{t, n, fmt:"f32x3", frame:"slam_raw", z_normalized}` | float32 (N,3) registered scan in the RAW map frame, decimated to about 1500 points (always < 3000) |
| `slam_map` | `slamlane` | `{t, res, half, n, floor_z, planes:4, pose:[x, y], path:[[x, y], …]}` in the RAW map frame, `path` ≤ 600 points, at most every 2 s | four uint8 (n,n) planes, concatenated: hit counts (the obstacle band), seen counts (any return), the top of the structure above the floor in dm, its underside in dm (0 = no data). Defaults: res 0.10 m, half 40 m, n 800. Index the planes by size |
| `slam_health` | `slamlane` | `{t, verdict, up_s, lidar_age_s, registered_age_s, pose_age_s, relaunches, pid}`, every 5 s | empty |

**Frame rule:** convert RAW map frame data to FLU only with `asena.nav.slam_frame`:
`(x, y, z) → (x, −y, −z)`, yaw → −yaw. Never inline this conversion. The wire carries the canonical
z-down RAW map frame: `z_normalized: true` says that the bridge flipped a SLAM start that came up
z-up.

## 5. :5571, the camera wire; :5560 and :5570, the stream control

| Message | Meta or request | Payload or reply |
|---|---|---|
| `rgb360` (PUB) | `{seq, t, w, h, format:"jpeg", projection:"equirectangular"}`. `insta` adds `camera:"insta360_x5"` and `lon_offset_deg`. `theta` adds `cam_err` and `cam_batt` while its health poll is fresh | equirect JPEG: Insta360 X5 2880×1440 at 6 Hz, or Ricoh Theta X 2K (1920×960) at up to 10 Hz |
| `status` (PUB) | `{t, uptime_s, subsystems, log}`, every 2 s | empty |
| any request (REP) | top-level fields, for example `{action:"ping", t_client}` | `{status:"ok", t_server, t_client}`, for RTT and clock offset |
| `theta_mode`, `theta_status` (REP) | `{action:"theta_mode", mode:"2K"\|"4K", lease_s (default 15)}`, `{action:"theta_status"}` | the reply above plus `{mode, expires_in_s}` |
| `state` (PUB) | no unit publishes it on :5561 or :5571: `stream_server.py` sends it only with `--iface`, and no unit passes it. The lowstate is on :5573 | — |

## 6. :5583, :5584, :5585, the head camera

| Message (port) | Meta or request | Payload or reply |
|---|---|---|
| `oak_rgb` (:5583) | `{seq, run, t, t_cap, t_pub, w, h, format:"jpeg", socket:"CAM_A", geometry, device_id, K, dist, model, fps, quality, dev_seq, depth, frame_geometry}` | the device's MJPEG of the **raw (distorted)** CAM_A frame, 1280×800, 10 Hz |
| `oak_status` (:5583) | `{t, run, state:"starting"\|"up"\|"down", device_id, usb_speed, chip_temp_c, fps_rgb, fps_depth, mbps, drops, reconnects, err}`, every 2 s. `reconnects` counts reopen cycles (backoff 2, 4, 8, 10 s). `err` is the last failure. The topic is never `status`: the deck keys frames by topic name across merged PUBs | empty |
| `oak_depth` (:5585) | `{seq, run, t, t_cap, t_pub, w, h, fmt:"u16", units:"mm", invalid:0, aligned_to:"CAM_A", geometry, K, dist, baseline_m, fx_mono, stereo, dt_rgb_ms}` | uint16 little-endian, h×w row-major, depth in mm, 0 = invalid. 1280×800 by default (2.05 MB). Depth has its own port, so a catch-all SUB never pulls these frames. A depth SUB sets RCVHWM 4 |
| `ping` (:5584) | `{action:"ping", t_client}` | `{status, t_server, t_client}` |
| `get_info` (:5584) | `{action:"get_info"}`. The REP is read-only: other requests get `{status:"error", error, t_server}` | `{status, t_server, device_id, depthai, usb_speed, socket, K, dist, model, w, h, sensor_resolution, geometry, frame_geometry, fps, quality, stereo, depth:{w, h, K, dist, geometry}\|null, baseline_m, fx_mono, ports:{rgb, rep, depth}, run, t_start, state, err, counters:{rgb, depth, drops, bytes, reconnects}}` |

| Field | Meaning |
|---|---|
| `run`, `seq` | `(run, seq)` names a frame. `seq` counts frames. `run` is 8 random hex characters per process start. A depth frame has the `seq` of the colour frame of the same exposure (a Sync node, 50 ms) |
| `t`, `t_cap`, `t_pub` | `t` = `t_cap`: the device timestamp on the Thor's `time.time()`, the clock of the body wire: `time.time() − (Clock.now() − getTimestamp())` (`head_calib/cam_a.py`). `t_pub` is the send time |
| `K`, `dist`, `model` | `K` is 3×3 from the EEPROM at 1280×800. `dist` is every `depthai` coefficient: 14 for `"CameraModel.Perspective"`, in the OpenCV order k1 k2 p1 p2 k3 k4 k5 k6 s1–s4 τx τy |
| `geometry`, `frame_geometry` | `"raw"` or `"pinhole"`. `"pinhole"`: `depthai` undistorted the frame, and the head calibration does not apply. `frame_geometry` is the frame's own `{K, dist, model, width, height}`, or null |
| `depth`, `dev_seq` | `depth` is true only if an `oak_depth` frame with the same `(run, seq)` went out first. Depth goes out for every `stereo.depth_every`-th seq. Gaps in `dev_seq` (the device counter) count as `drops` |
| depth `geometry`, `K`, `dist` | from the depth frame's own transformation. Consumers refuse `"unknown"` (null `K` and `dist`). They map a raw pixel to a ray, and the ray to a depth pixel, with these values (`asena/sensors/oak_geometry.py` `to_depth_pixel`), and never assume pixel identity |
| `stereo`, `baseline_m`, `fx_mono`, `dt_rgb_ms` | `{mono:[W, H], preset, confidence, lr_check:true, subpixel, extended, align:"imagealign"\|"stereo", depth_every}` (`oak_stereo`: mono 1280×800, subpixel, `imagealign`, `depth_every` 2). `baseline_m` (CAM_C to CAM_B) and `fx_mono` (CAM_C at the mono size) feed the stereo noise model. `dt_rgb_ms` = depth `t_cap` − colour `t_cap` |

## 7. :5562 and :5573, the drive

`drive` refuses every motion. `drive_motion` permits motion after a person arms it. Every request is
a heartbeat: a running job aborts after 3 s without one. The drive refuses a motion at the battery
floor, without `--allow-motion`, disarmed, before `sonic_start`, after a SONIC internal reset, with
stale odometry, or while another motion job runs.

| Verb or topic | Request → reply, rules (limits of the `real` profile) |
|---|---|
| `move_delta` | `{dx, dy, dtheta_deg?}` in the body frame: ≤ 2.0 m, ≤ 180°. A present `dtheta_deg` also holds the final yaw within 4° |
| `follow_path` | `{waypoints:[[x, y] or [x, y, yaw_deg], …], anchor?, tag?}`: 1..16 waypoints, ≤ 6.0 m with the entry. It splices over a running path |
| `set_velocity` | `{vx, vy, vyaw, duration_s}`: ≤ 2.0 s |
| `upper_body_traj` | `{rows, hold?, tag?, keep_s?, over?}` → `{status:"ok", spliced, accepted:{rows, duration_s, hold, keep_s}}` (§7.1) |
| `upper_body_release` | `{over?}` → `{status:"ok", released:true, keep_ended}`. It clears `UB_HOLD` and ends a KEEPING job (`keep_ended:"released"`). The jaws stay. With `over` and no KEEPING job of that tag: `{status:"ok", released:false, keep_ended:false, reason:"no keep of that tag"}`, and nothing changes |
| `gripper` | `{side (default "right"), verb:"home"\|"calibrate"\|"open"\|"close"\|"reset", width_mm?, hold_nm?, expect_width_mm?, confirm_clear?, w_stroke_mm?}` → at once `{status:"ok", side, queued:verb, epoch, message}` (§7.2) |
| `gripper_release` | `{side}` → `{status:"ok", side, sent:"release", seq}`. Every release goes here. `release` is not a `gripper` verb |
| `state` (:5573) | `{t, t_pub, mode_machine, q, dq, quat_wxyz, rpy, gyro, order, odom_position?, odom_yaw?}`, 20 Hz, empty payload. `q` and `dq` have 29 entries in the Unitree motor order, which is the MuJoCo hinge order |
| `sonic` (:5573) | `{t_pub, seq, …}`, empty payload: the decoded SONIC `g1_debug` policy state, once per new sample. The field names depend on the SONIC build |

### 7.1 Arm jobs and the keep window

| Item | Rule |
|---|---|
| `rows` | 2..64 entries `[t_s, 17 joint targets]` in SONIC's upper-body order. `t_s` rises from ≥ 0 and ends ≤ 8.0 s. Each target is within ±π rad. Row 0 is within 0.3 rad (`UB_START_TOL`) of the kept or held pose. The robot stands still |
| `hold` | true parks the final pose (`UB_HOLD`) for later walking frames, only at a natural end (the tail, an expiry, a splice), never after a cancel or a release |
| `tag` | `"upper_body"` for a stage-less card; `"stage:<chain_id>:<k>:<name>"` for a chain stage, with `chain_id` = the slot `t` in Python's shortest round-trip repr (`NavFacade._stage_tag`). The drive compares tags whole |
| `keep_s` | default 0. After the rows, the drive keeps the reached pose for `keep_s`, clamped to `UB_KEEP_MAX_S` (30 s; `set_tunables` takes 0..30) |
| `over` | the tag of the KEEPING job that this motion splices over. The splice ends that job (`keep_ended:"superseded"`) and starts from its pose, with no gap. A refused splice does not end the keep |
| phases | `playing` (the rows plus `UB_TAIL_S` 0.4 s) → `keeping` (`keep_s`) → `ended`. `job_active` stays true while keeping. `get_state.job` = `{type:"upper_body", tag, phase, hold, elapsed_s, keep_s, keep_left_s (null unless keeping), recover}` |
| the way home | When an arm job ends without a held pose (also by a lost heartbeat or the battery floor), and after `stop`, `halt` or `upper_body_release`, the drive streams the arms home slowly (`recover: true`), unless the arms are home, SONIC is stopped or the odometry is stale. `kill` never does |

| Refusal (`message`) | Cause |
|---|---|
| `the kept pose is gone (its keep ended): not played from relaxed arms` | `over` is set and no job keeps |
| `the drive keeps '<tag>', not '<over>': not played over another pose` | a job with another tag keeps |
| `row 0 must start at the kept pose (D.DD rad off); kept: […]` (or `held`) | row 0 is too far |
| `a motion job is already active (stop it first)` | a job that is not a keeping arm job runs |

| End | `last_result` | Gripper tier |
|---|---|---|
| the natural end of an arm job | `{status:"done", tag, elapsed_s, held, final_pose, keep_s, kept_s, keep_ended: null, "expired", "superseded" or "released", note}` | none |
| `stop` | `{status:"stopped"}` | `halt`, sent first |
| `halt`, `estop`, the remote X | `{status:"halt", source}`. The drive also disarms | `halt` |
| `kill`, the remote Select | `{status:"kill", source}` | `halt`, then `kill` |
| no request for 3 s, or stale odometry | `{status:"aborted", reason}` | none |
| the battery floor (≤ 20 % SoC) | `{status:"stopped", reason:"battery floor"}` | `halt` |
| a SONIC planner reset | `{status:"aborted", reason}` | none |
| `disarm`, `sonic_stop`, `sonic_unload`, a shutdown | the job ends | none |

### 7.2 The gripper gateway

| Item | Rule |
|---|---|
| forwarding | the drive sends the service exactly `GRIPPER_PARAMS` (the five optional parameters of `gripper`), its own `epoch` and the service's `instance` |
| refusals | `{status:"error", message}`: no gripper on that side (`--grippers`), an unknown verb, the battery floor, no `--allow-motion`, disarmed, a job that is not an arm job, or no fresh telemetry |
| the outcome | the telemetry (`state`, `reason`, `width_mm`, `hold_nm`). `last_command` `{action, epoch, status:"ok"\|"refused"\|"error", reason, t}` says only if the service took the request |
| `get_state.grippers.<side>` | the service snapshot (§8) plus `age_s`, `stale` (age > 1 s), `last_command` and `last_fire` `{action, seq, t_sent, t_ack\|null}` (the last stop tier or release). With no telemetry, `state` is `"UNKNOWN"`. `grippers` is `{}` on a drive without `--grippers` (for example `drive_twin`) |

## 8. :5575 to :5578, the gripper service

One process per side, at 200 Hz. Without `--allow-motion` it never enables the motor. Replies are
`{status:"ok", state, …}`, `{status:"refused", reason, state}` or `{status:"error", reason}`.
`get_state` adds `snapshot`.

| Verb or topic | Rule |
|---|---|
| `stop`, `halt` / `kill` | a motion freezes (zero torque, damped) and a hold keeps holding / the motor goes limp |
| `release` | the jaws open to the stroke − 1 mm |
| `home`, `calibrate`, `open`, `close` | need no FAULT, no motion in progress, the current `instance` and an `epoch` newer than the last stop. `open` and `close` need a homed gripper. The service refuses `home`, `calibrate` and `close` while HOLDING |
| `calibrate` | needs `confirm_clear: true` (exactly true): the sweep moves both jaws end to end. `w_stroke_mm` (50..120, measured by callipers) is optional; without it the stored stroke stays |
| `open` | `width_mm` from the calibrated closed-at-hold width + 1 mm to the stroke − 1 mm (the default). While HOLDING, the service refuses a smaller width |
| `close` | `hold_nm` 0.05..0.5 (default 0.5), `expect_width_mm?`. HOLDING means that the jaws stopped above the calibrated empty width + 4 mm; `expect_width_mm` never decides it |
| `reset` | clears a latched FAULT only |
| `gripper` (PUB) | the 50 Hz snapshot `{side, state, reason, enabled, homed, frozen, allow_motion, width_mm, held_width_mm, expect_mm, force_est_n, hold_nm, tau_cmd, tau_fb, vel, theta, t_mos, t_rotor, feedback_age_s, p_m, fault, calibration, sn, instance, t_wall}`. `width_mm` is null until known. A consumer that merges both sides keys it as `gripper:<side>` |
| `event` (PUB) | at once on each change: `{t, side, event, …}`, `t` on the service's monotonic clock. `state` events carry `from`, `to` and `reason` |

## 9. :5565, :5566, :5568, the facade

Every motion is a card: a proposal record that waits for a person's GO on the deck. Nothing approves
a card automatically. A request with `params._link` set is a heartbeat of the operator link: the
facade halts a running campaign (`nav_campaign_go`) after `--ext-deadman-s` (5 s on the Thor)
without one.

| Message | Request | Reply and rules |
|---|---|---|
| `plan` (:5565 PUB) | — | meta `{kind:"decision"\|"live", t, grid_n, grid_res, grid_half, …}`; payload: concatenated uint8 (n,n) planes (the occupancy state, the height in cm, then the memory age in ds if present). A live frame (10 Hz) carries `guard` and `planes`, and no trajectory |
| `pixel_proposal` (probe) | `{}` | `{status:"ok", proposal, lane}` |
| `pixel_proposal_respond` (probe) | `{decision:"deny"\|"clear", expect_state?, reason?, denied_by?}` | `{status:"ok", proposal}`. A different `expect_state` gets `{status:"error", error:"state_changed", proposal}` |
| `nav_upper_body` (probe) | `{rows, hold?, summary?, preview?}`, or a chain `{stages, hold?, summary?}` (§9.2) | `{result:"proposed", route:{status:"upper_body", reason}}`, `{result:"pending", reason}` while a card waits, or `{status:"error", message}` |
| `nav_gripper` (probe, the `coding_agent` lane only) | `{side? ("right"), action:"open"\|"close"\|"release", width_mm?, hold_nm?, expect_width_mm?, summary?}` | as `nav_upper_body`, with `route.status` `"gripper"`. It refuses early: another lane; a bad side, action or number; no drive; no gripper on that side; no fresh telemetry; a latched FAULT; not homed (`open`, `close`); `already holding — release first` |
| `nudge` (probe) | `{sideways_m}`: ±0.12..0.30 m, `+` = the robot's LEFT, with no `turn_deg` and no `forward_m` | `{result:"proposed", sideways_m, route:{status:"sidestep", reason}}`, `{result:"pending"}`, or `{result:"reselect", reason}`: not alone or out of range; the terrain map is absent, stale or locked; the strip beside the robot is blocked in the map |
| `nav_leg` (nav port, token): the GO | `{x:0, y:0, turn_deg:0, execute:true, stamp:true, approved_by, stage_k?, t_stage?}` on an arm, gripper or sidestep card | a card with `stage_pending` needs `stage_k == stage.k` and `t_stage == record.t_stage`, else `the card changed before GO: …`. Other cards take the plain GO; given fields must match. \|(x, y)\| > 0.05 m or \|turn_deg\| > 0.5° gets `the pending proposal is an upper-body motion \| a gripper motion \| a sidestep; DISMISS it before walking somewhere` |

### 9.1 The proposal record

| Field | Values |
|---|---|
| `src` | `"nudge"`, `"campaign"`, `"upper_body"`, `"gripper"`, `"sidestep"` |
| `t`, `state` | the slot: epoch s at the proposal. A chain keeps its slot for every stage. `"proposed"` → `"approved"` → `"done_arrived"` or `"done_stopped"`; or `"denied"` |
| `x`, `y`, `range_m`, `turn_deg`, `route` | the target (0 on arm and gripper cards); `{status, reason, waypoints, length_m, min_clearance_m?}` |
| `approved_by`, `t_resp`, `t_done`, `outcome` | the GO and the result |
| `denied_by`, `deny_reason` | `nav_halt`, `drive`, `keep_expired`, `stage_timeout`, `floor_alignment`, or the caller's value (the deck: `agent_deck_human`) |
| `rows`, `hold`, `preview` | arm cards. `preview` is optional (below) |
| `gripper` | gripper cards: `{side, action, width_mm, hold_nm, expect_width_mm}`. GO runs it as a one-stage chain. The outcome is the telemetry line (`HOLDING …`, `EMPTY …`, `… READY at …`). FROZEN, FAULT and OFF end in `done_stopped` |
| `sideways_m`, `leg_target` | sidestep cards: the signed step (`range_m` = \|dy\|), and the endpoint in the AGENT frame, y negated. `route.min_clearance_m` is the strip's clearance. GO sends `move_delta {dx:0.0, dy, dtheta_deg:0.0}` |

The `preview` block (`_valid_preview`) has exactly these keys: `kind` (`"grasp"`), `v` (1), `side`,
`w` and `h` (the frame size, 1..8192), `calib_id` and `text` (≤ 120 characters each), `target_px`,
`grip_px`, `tip_px`, `wrist_px` (each `[u, v]` or null), `jaw_open`, `jaw_closed`, `approach` (each
a polyline of ≤ 16 `[u, v]` points), `width_mm` (null or ≥ 0), `waist_moved_deg` (0..360) and `cam`
`{t, waist:[yaw, roll, pitch] rad, quat:[w, x, y, z] or null}`, the camera pose of the marks. Every
number is finite. Every pixel lies in [−w, 2w] × [−h, 2h]. The JSON is ≤ 4096 bytes. A bad block
gets `preview refused: <why>` (in a chain, `preview refused at stage <k>: <why>`) and no card. The
block stays through approved, done and denied.

### 9.2 The stage chain

`nav_upper_body {stages}` puts 2..6 stages on one slot, only while the device server's lane beacon
says `coding_agent` (`set_lane`, every 30 s, valid for 90 s). The facade cuts `name` to 24
characters. Consecutive arm stages must join within 0.3 rad (the device server holds 0.02 rad). The
chain's `hold` applies only to a last stage that is an arm stage. The record is an arm card: `rows`,
`hold` and `preview` mirror the current stage. A stage-less record has none of the record fields
below.

| Item | Shape and rule |
|---|---|
| an arm stage | `{kind:"arm", name, rows, summary?, preview?, side?}` |
| a gripper stage | `{kind:"gripper", name?, side:"right"\|"left", action:"open"\|"close"\|"release", width_mm? (open), hold_nm?, expect_width_mm? (close)}`. `name` defaults to the action |
| `stages` | `[{k, name, kind, side?, action?, width_mm?, hold_nm?, state:"pending"\|"done", t_resp, outcome}]`, never rows or a preview |
| `stage` | `{k, n, name, kind, side?, action?, width_mm?, hold_nm?}` |
| `stage_pending` | true from the flip to stage k ≥ 2 until its GO |
| `keep_s` | the keep that the facade asks of the drive for each arm stage but the last (30 s) |
| `t_stage` | the time of the last flip |
| `t_keep_until` | epoch s on the facade's clock, only while an arm stage's keep runs. The deck's countdown reads the drive's `keep_left_s` |
| `route.reason` | starts with `<NAME> k/n · `. A card under a keep adds `arm held at the <name> pose: GO before it relaxes` and the gripper state |
| the end | `done_arrived` (`outcome` `chain n/n done — …`); `done_stopped` (a stage did not finish, or the gripper service refused it); or `denied`. `keep_expired`: the keep ended before the next GO, and no drive stop follows. `stage_timeout`: a card under no keep got no GO in 120 s (`LEG_GO_WAIT_S`) |

## 10. Other endpoints

| Endpoint | Messages |
|---|---|
| :5564 supervisor | `{action, unit, force?, lines?}`. `ping`, `status` → `{status, units:{<name>:{running, about, pid, external, adopted, guarded, exit}}, host}`. `start`, `stop`, `restart` → the result and `units`. `tail` → `{status, lines, note?}` (40 lines by default). It refuses an unknown unit, and a stop or restart of the guarded `device` while a card is approved, unless `force` |
| :5580 device | `GET /tools` → `{tools, toolset, now, phase}`. `POST /tool/{name}` `{params}` → `{status, text, n_images}`. `/mcp`: streamable-HTTP MCP. `GET /raw/{grid, pano, scan, pose, body, oak, oak_depth, oak_calib}`: raw sensor data. `POST /phase` `{params:{token, phase:"idle"\|"reflection"}}`. `POST /operator/note` `{params:{token, kind, …}}` |
| :5581 device events | one JSON object per event: `{v:1, src, seq, t, kind, …}` |
| :8092 deck | relays with allowlists. `/api/drive`: `ping`, `get_state`, `stop`, `halt`, `kill`, `estop`, `arm`, `disarm`, `sonic_load`, `sonic_unload`, `sonic_status`, `sonic_start`, `sonic_stop`, `gripper_release` (never `gripper`). `/api/probe`: `pixel_proposal`, `pixel_proposal_respond`, `get_state`. `/api/nav`: `nav_leg`, `nav_campaign_go`, `nav_halt`. `/api/stack`: the supervisor verbs, `force` false. `/api/probe` and `/api/nav` set `_link` |
| :8095 STT | `POST /transcribe` with raw 16 kHz mono s16le PCM → `{text}`. `GET /health` → `{ok, model, device}` |
| :5662, :5673 twin drive | the formats of :5562 and :5573. It refuses to arm or move while a SONIC on a non-loopback interface subscribes to :5656 (`sonic/twin_guard.py`) |
| sim loop IPC | `{action, …}`: `ping`, `get_state`, `drop`, `key`, `list_bodies`, `get_body`, `reset_body`, `scene_set`, `scene_get`, `scene_move`, `scene_remove`, `scene_clear`, `scene_reset`, `render` |
| the recorder (`scripts/g1/flight_recorder.py`) | bag channels: :5573 → `/robot/lowstate`, `/robot/sonic`; :5581 → `/operator/events`; the drive `get_state` → `/drive/state` (2 Hz); the proposal record → `/nav/proposal` (polled every 2 s, written on change) |
