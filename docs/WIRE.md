# The wire protocol: ports, topics and messages

This document is the reference for the wire protocol of the robot (a Unitree G1 EDU). It lists the
ports, the ZMQ topics and the message fields. **Change a format in this document first. Then change
the writer and the parser.** Some tests compare this document with the code
(`tests/test_head_oak_units.py`, `tests/test_refs_grasp.py`).

All PUB messages are multipart: `[topic: bytes, meta: json, payload: bytes]`. The one exception is
the gripper telemetry on :5576/:5578: it is two-part `[topic, json]` with no payload part.

## The ports

| Port | Socket | Owner |
|---|---|---|
| 3128 | HTTP CONNECT proxy, the jailed agent's only route to its model API | `scripts/coding_agent/api_proxy.py` |
| 5556 | SONIC command PUB: SONIC subscribes to it | the drive |
| 5557 | SONIC state PUB | SONIC (a person starts it) |
| 5560 / 5561 | lidar REP / lidar PUB | the `lidar` unit, or the bridge of the `slamlane` unit |
| 5562 | drive REP | the drive (`drive` or `drive_motion`) |
| 5564 | supervisor REP | `stack_supervisor.py` |
| 5565 | facade plan PUB | the `facade` unit |
| 5566 | facade probe REP (`PROBE_OK`) | the `facade` unit |
| 5568 | facade nav ROUTER (`NAV_WRITE`) | the `facade` unit |
| `ipc:///tmp/capra-g1-nav.sock` | facade agent socket (full dispatch) | the `facade` unit |
| 5570 / 5571 | camera REP / camera PUB | the `theta` or `insta` unit |
| 5573 | body PUB | the drive |
| 5575 / 5576 | right gripper REP / PUB | `gripper_server.py right` |
| 5577 / 5578 | left gripper REP / PUB | `gripper_server.py left` |
| 5580 | device server HTTP and `/mcp` | the `device` unit |
| 5581 | device events PUB (`/operator/events`) | the `device` unit |
| 5583 / 5584 / 5585 | head camera PUB / REP / depth PUB | the `oak` or `oak_stereo` unit |
| 5586 | head calibration web page | `backends/g1_real/head_calib/calib_web.py` |
| 5656 / 5657 | the twin's SONIC command PUB / SONIC-in-sim state PUB | the twin drive / SONIC in `sim` mode |
| 5662 / 5673 | the twin drive REP / body PUB | the `drive_twin` unit |
| 8092 | the deck (HTTP) | the `deck` unit |
| 8095 | speech to text (HTTP) | the `stt` unit |

The gripper sockets and the API proxy bind 127.0.0.1. The facade agent socket is an IPC socket. The
other sockets of this repo bind every interface of the Thor, so the robot network must be a trusted
network.

## :5561, the lidar wire (owner: stream_server --lidar OR the SLAM-lane bridge)

| topic | meta | payload |
|---|---|---|
| `lidar` | `{t, n, fmt:"f32x4", window_s, frame:"flu", src?, lidar_imu?}` | float32 (N,4) x,y,z,intensity in the **FLU** frame (the raw frame rolled 180° about x) |
| `imu` | `{t, n, fmt:"f32x7", cols, frame:"raw_sensor"}` | float32 (N,7) t_s,gx,gy,gz,ax,ay,az at about 200 Hz, **RAW frame, deliberately not flipped**. SLAM consumes the lidar and the IMU in one consistent sensor frame |
| `status` | the unit heartbeat json | empty |

The SLAM-lane bridge adds these topics. They are absent if `stream_server` owns the sensor:

| topic | meta | payload |
|---|---|---|
| `slam_pose` | odometry json `{t, frame, child, position, quat_xyzw}` in the **RAW map frame**. Source: /laser_odometry, 10 Hz, mm-stable. Not state_estimation: it oscillates ±40 cm | empty |
| `slam_pose_fast` | the same shape, source state_estimation (about 50 Hz), for diagnostics only | empty |
| `slam_scan` | `{t, n, fmt:"f32x3", frame:"slam_raw"}` | float32 (N,3) registered scan, decimated to ≤1500 points, in the **RAW map frame** |
| `slam_map` | `{t, res, half, n, floor_z, planes:4, pose:[x,y] RAW, path:[[x,y]...] RAW}` | **4 concatenated uint8 (n,n) planes**: hit counts (the obstacle band), seen counts (any return), the height of the top of the structure above the floor in **decimeters**, and the height of its underside in decimeters (0 = no data). Readers index the planes by size, so a reader of the first two or three planes still works |

**Frame rule:** convert anything in the RAW map frame to FLU with `capra.nav.slam_frame`. The
conversion is `(x,-y,-z)` with the yaw negated. Never inline this conversion.

## :5571, the camera wire (owner: the `theta` or `insta` unit, stream_server --theta | --insta)

| topic | meta | payload |
|---|---|---|
| `rgb360` | `{t, w, h, ...}` | equirect JPEG (Insta360 X5 2880×1440, or Ricoh Theta X 2K), ≤10 Hz |
| `state` | lowstate json (rpy/quat/gyro/accel/mode) | empty |
| `status` | the unit heartbeat | empty |

## :5583, the head camera wire (owner: head_oak_server.py, the `oak` / `oak_stereo` units)

The operator starts these units on demand with `just groot-oak-up [stereo]`. The recipes
`groot-up` and `groot-mode` never start them. The socket binds on 0.0.0.0, like:5571, so the
deck on the Mac, the recorder and `wire_check` can reach it.

| topic | meta | payload |
|---|---|---|
| `oak_rgb` | `{seq, run, t, t_cap, t_pub, w, h, format:"jpeg", socket:"CAM_A", geometry, device_id, K, dist, model, fps, quality, dev_seq, depth, frame_geometry}` | the head camera's MJPEG of the **raw (distorted)** CAM_A frame at its native 1280x800, 10 Hz |
| `oak_status` | `{t, run, state, device_id, usb_speed, chip_temp_c, fps_rgb, fps_depth, mbps, drops, reconnects, err}`, every 2 s | empty |

- **`(run, seq)` names a frame.** `seq` is the unit's frame counter. `run` is a random 8-hex
  id per process start, so a pinned seq can never name a different frame after a restart.
- The `oak_rgb` payload is the raw (distorted) frame. The head calibration
  (`backends/g1_real/head_calib/`) is solved in this image. No process on the Thor decodes the frame.
- `t` = `t_cap`: the head camera's device timestamp mapped onto the Thor's `time.time()`. The
  formula is `time.time() - (Clock.now() - getTimestamp())` (head_calib/cam_a.py). This is the
  clock of the samples on the body wire (:5573). `t_pub` is the send time.
- `K` is 3x3 from the EEPROM at 1280x800. `dist` is **every** coefficient that `depthai`
  returns. For `model` Perspective there are 14, in the OpenCV order k1 k2 p1 p2 k3 k4 k5 k6
  s1-s4 tauX tauY. `model` is the enum string of `depthai` (`"CameraModel.Perspective"`). The
  fake source says `"Perspective"`.
- `geometry` is `"raw"` or `"pinhole"`. It is `"pinhole"` if the frame's own coefficients are
  all zero but the lens coefficients are not. In that case `depthai` undistorted the frame, and
  the calibration no longer applies. `frame_geometry` is what the frame's ImgTransformation
  says: `{K, dist, model, width, height}` or null. The fake source is a pinhole scene with zero
  dist.
- `depth` is true if and only if the unit publishes an `oak_depth` frame with this
  `(run, seq)` on:5585. The unit sends that depth frame before this frame. `dev_seq` is the
  head camera's own counter. Its gaps are `drops`.
- `oak_status.state` is `"starting"` | `"up"` | `"down"`. `err` is the last failure.
  `reconnects` counts the close-and-reopen cycles (backoff 2/4/8/10 s). The topic is **never**
  `status`. The deck's StreamTap keys frames by topic name across merged PUBs, and:5561 and
:5571 already publish `status`.

## :5585, the head camera depth (owner: the `oak_stereo` unit only)

| topic | meta | payload |
|---|---|---|
| `oak_depth` | `{seq, run, t, t_cap, t_pub, w, h, fmt:"u16", units:"mm", invalid:0, aligned_to:"CAM_A", geometry, K, dist, baseline_m, fx_mono, stereo, dt_rgb_ms}` | uint16 little-endian, h x w row-major, depth in mm, 0 = invalid |

- `seq` is the `oak_rgb` seq of the same exposure. A Sync node pairs them within 50 ms. The
  unit publishes depth for every `stereo.depth_every`-th seq.
- `geometry`, `K` and `dist` come from the aligned frame's own `getTransformation()`.
  `geometry` is `"raw"`, `"pinhole"`, or `"unknown"`. It is `"unknown"` (K and dist null) if
  the frame says nothing. Consumers map a raw pixel to a ray, and the ray to a depth pixel,
  with THIS K and dist (`oak_geometry.to_depth_pixel`). Consumers never assume pixel identity.
  Consumers refuse `"unknown"`.
- `stereo` = `{mono:[640,400], preset:"DEFAULT", lr_check:true, subpixel, extended, align:"imagealign"|"stereo", depth_every}`.
  `baseline_m` (EEPROM, CAM_C to CAM_B) and `fx_mono` (CAM_C at mono size) feed the stereo
  noise model. `dt_rgb_ms` = this `t_cap` minus the `t_cap` of the rgb frame.
- Depth has its own port, so the deck's catch-all StreamTap never pulls 2 MB frames. The
  device server's tap sets RCVHWM 4 on its SUB. A 1280x800 frame is
  2.05 MB. At 5 Hz the unit publishes 82 Mbps. The USB link carries the head camera's 10 Hz,
  164 Mbps.

## :5584, the head camera REP (read-only)

- `{action:"ping", t_client}` → `{status, t_server, t_client}`
- `{action:"get_info"}` → `{status, t_server, device_id, depthai, usb_speed, socket, K, dist, model, w, h, sensor_resolution, geometry, frame_geometry, fps, quality, stereo, depth:{w, h, K, dist, geometry}|null, baseline_m, fx_mono, ports:{rgb, rep, depth}, run, t_start, state, err, counters:{rgb, depth, drops, bytes, reconnects}}`
- Any other request → `{status:"error", error, t_server}`. No verb changes state.

## :5576 / :5578, the gripper telemetry (owner: gripper_server.py right / left)

The frames are two-part `[topic, json]`, bound on 127.0.0.1:

| topic | json |
|---|---|
| `gripper` | the 50 Hz snapshot `{side, state, reason, enabled, homed, frozen, allow_motion, width_mm, held_width_mm, expect_mm, force_est_n, hold_nm, tau_cmd, tau_fb, vel, theta, t_mos, t_rotor, feedback_age_s, p_m, fault, calibration, sn, instance, t_wall}` (`width_mm` is null until known) |
| `event` | at once on every change: `{t, side, event, ...}`. `t` is on the service's monotonic clock. `state` events carry `from`, `to` and `reason` |

- A consumer that merges both sides keys the topic as `gripper:<side>` (the device server's
  tap).
- REP:5575 (right) /:5577 (left). Tokenless verbs: `get_state`, `ping`, `stop`, `halt`,
  `kill`, `release`. Token-gated verbs (`~/.capra/gate_token`): `home`, `calibrate`, `open`,
  `close`, `reset`. The drive's `--grippers` link is the gateway of this REP.
- **The drive's gateway (:5562).** The verb `gripper` (token-gated) takes
  `{side, verb: home | calibrate | open | close | reset, width_mm? (open), hold_nm? (0.05..0.5) and expect_width_mm? (close), confirm_clear: true and w_stroke_mm? (calibrate)}`.
  It replies `{status:"ok", side, queued: verb, epoch, message}` at once. The drive forwards
  exactly `GRIPPER_PARAMS` (`width_mm`, `hold_nm`, `expect_width_mm`, `confirm_clear`,
  `w_stroke_mm`) plus its own `epoch` and `instance`. The checks of the gripper service come
  back as `last_command` `refused`:
  - The service refuses `calibrate` without `confirm_clear: true` (exactly true). The sweep
    runs both jaws end to end, so the caller must state that nothing is between or around the
    jaws. `calibrate` takes an optional `w_stroke_mm`: the fully-open
    width measured by callipers, 50..120 mm. If it is absent, the stored stroke stands. The
    stored stroke is the prior until a person measures one.
  - The service refuses `home` and `calibrate` while HOLDING.
  - For `open`, `width_mm` must lie between the calibrated closed-at-hold width + 1 mm and
    the stroke − 1 mm. The stroke − 1 mm is its default.

  The OUTCOME is the telemetry: `state`, `reason`, `width_mm` and `hold_nm` in
  `get_state.grippers.<side>`. `last_command` `{action, epoch, status: ok | refused | error, reason, t}`
  only says whether the service accepted the request. The drive refuses with
  `{status:"error", message}` for these causes:
  - An unknown verb or side.
  - `_guard_gripper`: the battery floor, no `--allow-motion`, ARM off, or an active non-arm job.
  - Stale telemetry.
  - A restart of the service (`instance`).

  `gripper_release` (tokenless) `{side}` → `{status:"ok", side, sent:"release", seq}`. EVERY
  release goes here: chain B's stage, the deck's RELEASE R, and the coding agent's `release`.
  `release` is not a `gripper` verb. `expect_width_mm` never judges HOLDING. The service calls
  the state HOLDING if the jaws stop above the calibrated empty width + 4 mm.
- `get_state.grippers.<side>` = the snapshot above plus `age_s`, `stale` (> 1 s),
  `last_command` and `last_fire`. `last_fire` is `{action, seq, t_sent, t_ack | null}`: the
  link's last stop-tier or release fire, and the service's acknowledgement. The
  block is `{}` on a drive that serves no gripper, for example the twin's `drive_twin`.

## :5562, the drive REP: the KEEP window of an arm job

- `upper_body_traj` (token-gated) gains two fields: `keep_s: float` (0 = none) and
  `over: str`. The drive clamps `keep_s` to `UB_KEEP_MAX_S`: 30.0, profile-overridable,
  and a `TUNE_LIMITS` entry 0..30. A tuner can only lower it. `over` is the tag of the kept job that this motion splices
  over. The reply is `{status:"ok", spliced: bool, accepted: {rows, duration_s, hold, keep_s}}`.
  The refusals:
  - `'the kept pose is gone (its keep ended): not played from relaxed arms'`: the request
    carries `over`, but no KEEPING job of that tag exists. The drive checks this before the
    guard and again under the drive lock.
  - `'row 0 must start at the kept pose (D.DD rad off); kept: [...]'`. A refused splice does
    not end the keep.
  - `'a motion job is already active (stop it first)'`.
  - The row texts as before.

  The drive accepts a splice only over an `UpperBodyJob` in phase `keeping` whose kept pose
  matches row 0 within `UB_START_TOL` 0.3 rad. The result of the superseded job becomes
  `last_result` (`keep_ended:"superseded"`). The drive seeds the new job from it, so the stream
  has no gap.
- Job phases: `playing` → `keeping` → `ended`. `playing` lasts for the rows plus `UB_TAIL_S`
  0.4 s. `keeping` sends the same IDLE frames for `keep_s`, or until
  `el > UB_TIMEOUT_S + UB_KEEP_MAX_S`. These frames have `movement` 0, `facing` = the job's
  yaw, and the upper body = the kept pose.
  `get_state.job` for an arm job is `{type:"upper_body", tag, phase, hold, elapsed_s, keep_s, keep_left_s: float | null}`.
  `job_active` stays true during the `keeping` phase.
- `last_result` by end cause:
  - A natural end → `{status:"done", tag, elapsed_s, held, final_pose, keep_s, kept_s, keep_ended: null | "expired" | "superseded" | "released", note}`.
  - A deck STOP → `{status:"stopped"}`. The gripper `halt` fires first.
  - A halt, an e-stop or the remote X → `{status:"halt", source}`.
  - A kill or the remote Select → `{status:"kill", source}`, plus the gripper `kill`.
  - A lost client heartbeat (3 s) or stale odometry → `{status:"aborted", reason}`.
  - The battery floor → `{status:"stopped", reason:"battery floor"}`.
  - A SONIC planner reset, ARM off, `sonic_stop`, `sonic_unload` and a shutdown end the job
    with NO gripper verb.

  `hold` parks `UB_HOLD` only at a natural end (an expiry or a supersede), never after a
  cancel.
- `upper_body_release` (token-gated, like `upper_body_traj`) takes `{over?: str}` and replies
  `{status:"ok", released: true, keep_ended: bool}`. It clears `UB_HOLD` and ends a KEEPING
  job (`last_result.keep_ended:"released"`). Then the drive streams the arms home slowly (the
  recovery motion that also follows a stop), unless the arms are already home, SONIC is
  stopped or the odometry is stale. The jaws stay untouched. With `over`, the drive ends only a KEEPING job with that tag.
  If no KEEPING job has that tag, the reply is
  `{status:"ok", released: false, keep_ended: false, reason:"no keep of that tag"}` and the
  drive touches nothing. Without `over`, the release of the operator and of the agent stays
  unconditional.
- Tags: a stage-less arm card sends `tag "upper_body"`. A chain's arm stage sends
  `"stage:<chain_id>:<k>:<name>"`. `chain_id` is the card's slot `t` as the record prints it:
  Python's shortest round-trip repr, the digits that the deck's JSON shows. One helper builds
  the tag: `NavFacade._stage_tag`. The drive compares tags whole and parses nothing.

## Facade proposal record: the optional `preview` block

`nav_upper_body` accepts an optional `preview` and stores it on the proposal record as
`preview`. Records without one are byte-identical to before. The facade validates the block
(`nav_facade._valid_preview`). The block has exactly these keys:

- `kind` ("grasp")
- `v` (1)
- `side`, `w`, `h`, `calib_id`
- `text` (≤ 120 chars)
- `target_px`, `grip_px`, `tip_px`, `wrist_px` (each `[u, v]` or null)
- `jaw_open`, `jaw_closed`
- `approach` (polylines: a flat list of ≤ 16 `[u, v]` points each)
- `width_mm` (or null)
- `waist_moved_deg`
- `cam` (`{t, waist: [yaw, roll, pitch] rad, quat: [w, x, y, z] or null}`): the camera pose
  that the marks belong to. The deck draws the marks only over a live frame whose pose matches
  it. The deck takes that pose from the viewer's body tap.

Every number must be finite. Pixels must lie within [−w, 2w]×[−h, 2h]. The JSON must be
≤ 4096 bytes. The facade refuses a bad block as `preview refused: <why>`, and proposes
nothing. The block survives approved / done / denied. The `/agent` page of the deck draws it over
a `/frame/oak` snapshot on grasp cards (canvas only, text through fillText).

## Facade proposal record: the stage chain, the gripper card and the sidestep

`nav_upper_body(stages=[...])` (PROBE_OK) puts 2..6 stages on ONE slot `t`. The facade serves it
only while the device server's lane beacon says `coding_agent` (`set_lane`, every 30 s, valid for
90 s). The record is the record of an arm card: `src "upper_body"`, and `rows`/`hold`/`preview`
mirror the CURRENT stage. A stage-less record stays byte-identical. The record gains these
fields:

- `stages: [{k, name, kind: "arm" | "gripper", side?, action?, width_mm?, hold_nm?, state: "pending" | "done", t_resp, outcome}]`.
  This list is light: it never holds a stage's rows or preview.
- `stage: {k, n, name, kind, …}`.
- `stage_pending`: true from the flip to stage k ≥ 2 until its GO. The device server's
  NO-ANSWER clock treats it like `leg_pending`. `nav_campaign_go` never sees it.
- `keep_s`: the request.
- `t_stage`: the time of the flip.
- `t_keep_until`: on the facade's clock, epoch s. It is present only while the keep of an arm
  stage runs. It is the deck's flag that a keep is in play. The deck's countdown reads the
  drive's `keep_left_s`.

`route.reason` reads `'REACH 1/3 · upper body: N rows over T s, largest joint move D° — <summary>'`.
After a flip it reads
`'CLOSE 2/3 · close at 0.50 Nm (expect ~36 mm) · arm held at the reach pose: GO before it relaxes · gripper right READY 84 mm'`.

The stage shape in the wire protocol: an arm stage is `{kind:"arm", name, rows, summary?, preview?}`.
A gripper stage is
`{kind:"gripper", name, side: "right" | "left", action: open | close | release, width_mm? (open), hold_nm?, expect_width_mm? (close)}`.
Consecutive arm stages must join within 0.3 rad here. The device server holds 0.02.

`denied_by` gains two values. `"keep_expired"`: the window of the kept arm ran out, or its
keep ended, before the next GO. NO drive stop follows. The `deny_reason` is
`"keep window expired (N s) — the arm relaxed to SONIC's idle; the chain ended at CLOSE 2/3; gripper right …"`.
`"stage_timeout"`: a keep-less stage card, after `LEG_GO_WAIT_S`.

Terminal outcomes:

- `done_arrived` with `'chain n/n done — …'`.
- `done_stopped` with `'<NAME> k/n did not finish (…); the chain ended; …'` or
  `'<NAME> k/n: the gripper service refused (…)'`.
- `denied` by `agent_deck_human` / `nav_halt` / `drive` / `keep_expired` / `stage_timeout`.

The drive tags of the stages are above (:5562).

`nav_leg` GO (NAV_WRITE, token) on these cards sends
`{x: 0, y: 0, turn_deg: 0, execute: true, stamp: true, approved_by, stage_k?, t_stage?}`. A GO
for a card with `stage_pending` MUST name the stage: `stage_k == stage.k` and
`t_stage == record.t_stage`. Otherwise the facade refuses with
`'the card changed before GO: this GO was for stage K of N, the card shows stage K′ — look at the card and GO again'`.
A first card, a stage-less arm card, a gripper card or a sidestep card takes the plain GO. A
GO with x/y > 0.05 m or |turn| > 0.5° on such a card gets
`'the pending proposal is an upper-body motion | a gripper motion | a sidestep; DISMISS it before walking somewhere'`.

`nav_gripper` (PROBE_OK, served only in the `coding_agent` lane) takes
`{side: "right" | "left", action, width_mm?, hold_nm?, expect_width_mm?, summary?}`. It returns
`{result:"proposed", route:{status:"gripper", reason}}`, `{result:"pending"}` or
`{status:"error", message}`. The error causes:

- `gripper cards are served in the coding-agent lane only (lane beacon: …)`.
- `side must be right or left`, `action must be open, close or release`.
- No gripper of that side on the drive (`--grippers`).
- The gripper service does not answer.
- A latched FAULT.
- `not homed`.
- `already holding — release first`.

The record: `src "gripper"`, x/y/range/turn 0, `gripper: {side, action, width_mm, hold_nm, expect_width_mm}`,
and `route.reason` `'GRIPPER right · CLOSE at 0.50 Nm (expect ~36 mm) — from 84 mm READY; HOLDING if the jaws stop above the empty width + 4 mm · <summary>'`.
The outcomes: `'HOLDING right 36 mm at 0.50 Nm (…)'`, `'EMPTY right — …'`,
`'right READY at 91 mm (released: jaws open)'`. FROZEN / FAULT / OFF end in `done_stopped`,
never `done_arrived`.

`nudge` gains `sideways_m`: ± 0.12..0.30 m, `+` = the robot's LEFT, used alone. It returns
`{result:"proposed", sideways_m, route:{status:"sidestep", reason}}` or
`{result:"reselect", reason}`. The reselect reasons:

- `'sideways_m is used alone — turn or step first, then sidestep'`
- `'sideways_m must be 0.12..0.30 m (…)'`
- `'no terrain map — the sidestep needs the map'`
- `'the strip to your LEFT is blocked in the map: …'`

The record: `src "sidestep"`, `sideways_m` (signed), `range_m` = |dy|, `leg_target`,
`route.min_clearance_m` and `route.reason`. `leg_target` is the endpoint of the strafe in the
AGENT frame, y negated. The deck shows it as the amber dot. `route.reason` reads
`'SIDESTEP 0.20 m to your LEFT — heading held (±4°) · strip beside you clear 0.31 m in the map (3 cells unseen — the lidar is blind inside 0.55 m: look at the floor by the left foot)'`.

GO sends `move_delta {dx: 0.0, dy, dtheta_deg: 0.0}` to the drive. The outcomes:
`'stepped 0.19 m left (asked 0.20); heading held within 1.3°; 0.03 m from the target'` or
`'sidestep did not finish (stall)…'`.

`get_state` gains `grippers: {side: <the drive's block>}`. It is `{}` if the drive serves no
gripper. Every card waits for a person's GO: nothing approves a card automatically.

The deck's viewer relays `gripper_release`, never `gripper`, on `/api/drive`. It relays the
facade's `get_state` on `/api/probe`. The recorder writes `/nav/proposal`
once per stage flip (a static `t_keep_until`, no per-poll churn). `/drive/state` (2 Hz)
carries `job.phase`, `keep_left_s` and `grippers`.

## Other endpoints

- `:5560/:5570`: the stream server's REP (lidar and camera control).
- `:5562`: the drive REP (`get_state`, the moves, the stop tiers). The gripper gateway and the keep
  window are above.
- `:5573`: the drive's body **PUB**. `[b"state", meta, b""]` at about 20 Hz carries `q`/`dq`,
  `quat_wxyz`, `rpy`, `gyro`, `odom_position` and `mode_machine`. `q`/`dq` have 29 entries, in the
  Unitree motor order. That order equals the MuJoCo hinge order. `[b"sonic", meta, b""]` carries the
  decoded per-tick `g1_debug` policy state. Its field names depend on the SONIC build. The recorder
  writes them as `/robot/lowstate` and `/robot/sonic`.
- `:5564`: the supervisor REP (`start/stop/restart/status/tail {name}`).
- `:5580` / `:5581`: the device server's HTTP and MCP, and its events PUB. `/tools`, `/tool/{name}`
  and `/mcp` carry no token: every tool only reads or proposes. `/raw/*` is open on loopback, and a
  caller from the network needs the token (`?token=` or the `X-Capra-Token` header).
- `:5565`: the facade plan PUB (`plan` decisions and live frames).
- `:5566`: the facade probe **REP**. It refuses every verb that is not in `PROBE_OK`:
  `nav_upper_body`, `nav_gripper`, `nav_upper_body_pose`, `set_lane`, `nav_plan_goal`, `get_state`,
  `nav_state`, `lidar_floor_status`, `pixel_proposal`, `pixel_proposal_respond`, `nudge`,
  `nav_campaign`, `pano`, `listen_result`, `slam_grid_raw`. These verbs read or propose. None of them
  moves the robot.
- `:5568`: the facade nav **ROUTER**. It refuses every verb that is not in `NAV_WRITE`:
  `nav_set_goal`, `nav_tick`, `nav_abandon`, `nav_state`, `nav_leg`, `nav_campaign_go`, `nav_halt`,
  `reset_map`, `lidar_floor_align`.
- `ipc:///tmp/capra-g1-nav.sock`: the facade agent socket (full dispatch, no allowlist). This is
  why the token boundary exists. `--socket-tcp` adds a loopback TCP port. It is off by default.
- `:5662`: the twin drive REP. It speaks the drive's protocol, and it never moves a SONIC that
  listens on a real interface (`backends/g1_real/sonic/twin_guard.py`).

### Capability token

Escalation requires authentication. De-escalation is always open. The real stack passes
`--auth-token-file` with `~/.capra/gate_token`. `just groot-up` generates and prints this token.
With the token file set, the facade requires `params.token` on EVERY socket for the
`TOKEN_REQUIRED` verbs: `nav_set_goal`, `nav_tick`, `nav_leg`, `nav_campaign_go`, `reset_map`,
`lidar_floor_align`.

The drive REP requires the token for these verbs (`DRIVE_TOKEN_REQUIRED`): `arm`, `move_delta`,
`move_forward`, `turn_by`, `set_velocity`, `follow_path`, `set_gait`, `set_tunables`,
`sonic_load`, `sonic_start`, `upper_body_traj`, `upper_body_release` and `gripper`.

`gripper_release` is the one jaw verb that stays open. Every stop, read, speech and brake-ARMING
verb stays tokenless from any caller. The auth refusal is a structured error:
`{"status":"error","error":"auth","message":...}`. Without a token file, the gate is off (a test
run with no robot).
