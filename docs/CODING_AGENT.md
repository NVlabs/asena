<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The coding agent: design

This document describes the coding-agent mode: what the agent gets, how the jail contains it, how
its work reaches the bag, and what it can never reach. The operator's how-to is
`docs/CODING_AGENT_COOKBOOK.md`.

## 1. The approach

The coding agent is a Claude Code process (through the Claude Agent SDK) or a Codex process. It runs
on the Thor of a Unitree G1 EDU, and its commands run as a jailed user (§3). It gets raw information: the 360 panorama, the lidar scan and the
SLAM pose, the body state, the head camera and the state of the grippers. During the task it writes
and runs its own code against that information: to navigate, to build its own map and pick its
waypoints, and to compute a grasp from the robot model and its own measurements. It never moves the
robot by itself: it proposes each motion as a card, and a person approves each card on the deck.

## 2. Principles

**The platform gives deterministic, geometry-level building blocks and checks. The agent composes
the plan. Every motion goes through a primitive that the operator gates.**

- The platform gives the raw sensors in one map frame, the exact robot model with MuJoCo as a
  library in the sandbox, the measured facts in `refs/`, the primitives (look, walk, move the arms
  and the jaws, speak, listen, halt) and two pre-built skills: grasping and the saved arm motions.
  Validators check each proposed trajectory in the same model before SONIC runs it: the joint
  limits, the speed caps, self-collision and the torso lean.
- The agent builds its map from the scan, its twin (boxes around its body model, or a scene in the
  physics twin), its plans (simulated in the twin) and its own skills. The platform gives no map and
  no other behaviour: the measured postures in `refs/` are examples, not a menu.
- The twin is exact only within the accuracy of the map, which has a blind sphere and wedges and
  holds no people. So the validators and the operator's approval stay the safety chain.

## 3. The jail: jail the process, not the script

The agent works natively: it writes scripts in its scratch directory, runs them, and reads its
figures back with its multimodal Read tool. So the boundary is the operating system, not the tool
list. `scripts/g1/thor_agent_jail.sh` builds the jail as root and runs hostile checks in its step 9.
`just groot-agent-jail-probe` runs the hostile probe again at any time.

| Layer | What it enforces |
|---|---|
| The UNIX user `asena-agent` (group `asena`) | Runs every command of the agent. No password, no other group, no cron or `at`, no linger, no ssh login |
| `sudo -n` and the seccomp exec wrapper | The one sudoers rule lets `unitree` start only `/usr/local/libexec/asena/agent-exec` (from `scripts/g1/jail/asena_agent_exec.c`) as `asena-agent`. It denies AF_CAN and AF_PACKET sockets, io_uring, bpf and new namespaces |
| The per-user egress firewall (nftables) | `asena-agent` reaches only the device server (127.0.0.1:5580) and the model-API proxy (127.0.0.1:3128) |
| The model-API proxy (`scripts/coding_agent/api_proxy.py`) | Runs as `unitree`. Tunnels HTTPS only to an allow list of model-API hosts |
| The gate token (`~/.asena/gate_token`, mode 600) | Unreadable by `asena-agent`. Every GO verb needs it at the facade and at the drive. So the agent can **propose, but it can never run a proposal, turn ARM on, reset the map or remove a brake.** HALT stays open to it |
| rlimits | At most 1024 processes and 4096 open files. No memory bound: that needs a cgroup |
| UNIX ownership | Keeps the platform tree read-only |

The harness adds a gate of its own:

- **Claude:** the harness and the `claude` CLI run as `unitree`, and only the agent's Bash commands
  run as `asena-agent`. The harness gates every tool call (the SDK's `can_use_tool` callback and a
  `PreToolUse` hook): writes only to the workspace and the task's scratch, reads only in `refs/`, the
  platform source, the workspace and the scratch (never `~/.asena` or `~/.ssh`), no WebFetch or
  WebSearch. In the reflection, it refuses `goto`, `walk`, `nudge`, `upper_body` and `gripper`.
- **Codex:** the whole `codex app-server` runs as `asena-agent` through the wrapper. The jail is its
  sandbox, and the proxy is its only road to the model API. In the reflection, the device server's
  phase refuses every motion tool. A change of the phase needs the gate token.

The agent runs on the Thor, where the sensors, the GPU and the facade's full-authority socket are.
The design accepts three limits:

- Scratch code can stay uncommitted, so what ran is not always reproducible. The artifact stream
  (§4) and the commit of the workspace after each task reduce this.
- The agent's skills are code that no person reviewed. The platform code stays read-only, and every
  motion still needs a GO.
- The harness's records (`task_start`, `tool_call`, `artifact` and others) reach the device server
  tokenless from loopback, so code in the jail can forge them: a forged `task_start` can redirect a
  verdict. The person's records (`task_verdict`, `human_note`) need the gate token.

## 4. From the scratch directory to the bag

1. **Location.** Each task has its own scratch directory, `/srv/asena_agent/scratch/<task_id>/`.
   The process starts in it, with `TMPDIR` inside it, so temporary files land there.
2. **Time-aligned artifacts.** After each command and each file write of the agent (on Claude, also
   each Read), the harness publishes an artifact record on `/operator/events`, which the recorder
   records. A file record holds the task id, the tool, the path, the size, the sha256 and, for a
   small image or text file (up to 512 KiB), the bytes. A command record holds the command. So a
   Read of an image records what the agent looked at, next to the robot's pose and scan at that
   instant. The deck's bag replay (`/bags/`) shows these rows.
3. **The transcript.** The harness writes it to `/srv/asena_agent/transcripts/<task_id>.md`.

The workspace (`/srv/asena_agent/workspace`: `notes.md`, `normal.md`, `skills/`) carries over
between tasks. After each task, the harness commits it into a git directory outside the tree, which
the agent cannot write. The day-zero workspace is `refs/workspace_template/`.

## 5. The exposed surface

### 5.1 The robot model (read-only)

`just install-g1` fetches the model assets. `refs/robot/` describes them and the gripper geometry.

- `backends/g1_mujoco/assets/menagerie/unitree_g1/g1_with_yam.xml`: the Menagerie G1 with the YAM
  grippers, built by `python -m asena.device.robot_model`. The validators use this model.
- `backends/g1_mujoco/assets/robots/g1/g1_puppet.xml`: the 27-DoF GR00T model (the joints of SONIC).
- `backends/g1_mujoco/g1_joints.py`: the Unitree motor order equals the MuJoCo hinge order.

With `mujoco`, the agent runs forward kinematics on the 20 Hz joint state (the arm span, the camera
height and pitch, the swept footprint through a gap). `refs/robot.md` holds the measured numbers.
**The model is for geometry, never for control. SONIC owns the joints.**

### 5.2 Information (read-only)

| Source | What | Rate | Read through |
|---|---|---|---|
| The 360 camera | An equirect JPEG (X5 2880×1440, or Theta 2K), the frame time and age | ≤10 Hz | `/raw/pano`, the `pano` tool |
| The lidar | The registered scan in the map frame (`slam_scan`), and the raw sweep | 10 Hz | `/raw/scan` |
| The pose | The SLAM pose in THE map frame (`refs/frames.md`). The odometry stays below the boundary | 10 Hz | `/raw/pose`, `state` |
| The body | q/dq (29), the IMU (quat, rpy, gyro), the odometry, the SONIC fields | 20 Hz | `/raw/body` |
| The drive | ARM, the job, the last result, the gait, the walk speed, the battery | on demand | `state` |
| The occupancy grid | The hits, seen and height planes of the facade's map | on demand | `/raw/grid` |
| The head camera | The raw 1280×800 CAM_A frame with its K/dist, capture time and sequence. The stereo depth aligned to it. The installed torso calibration | 10 Hz colour, depth every second frame, on demand | `/raw/oak`, `/raw/oak_depth`, `/raw/oak_calib`, the `head_look` and `point_to_3d` tools |
| The refs | Safety, frames, brief, robot, sensors, attendant protocol | frozen | `refs/` |

The frame rule: expose the one map frame only. Raw-vs-FLU and SLAM-vs-odometry stay below.

### 5.3 Tools and APIs

The device server serves 17 tools (toolset `raw`), plus the nine `twin_*` tools when its unit has
the twin flags (`raw+twin`, 26 tools). A head-camera, gripper or grasp tool is absent where its wire
is not configured. A tool whose unit is down refuses and says why. A motion tool proposes a card and
returns after the card ends, and only the operator's GO runs a proposal. The docstrings in
`asena/device/tools.py` are the reference (`asena/device/server.py` builds the list).

| Kind | Tool | What it does |
|---|---|---|
| Primitive: sense | `state` | The map pose, ARM, the job, the battery, the last result, the jaws |
| | `pano`, `observe` | The raw panorama. One look: the pose, the nearest obstacles per 30° sector, levelled views, a top-down of the scan |
| | `head_look`, `point_to_3d` | A head-camera frame with rulers, pinned with the joints. A pixel or box of a pinned frame as a torso-frame point with its 1-sigma |
| Primitive: act | `goto(x, y, arrival_m, timeout_s)`, `walk(waypoints)` | A walk, one card per leg of up to 2 m. `goto` lets the route planner pick the line; `walk` takes the agent's line |
| | `nudge(turn_deg, forward_m)` | A turn, then a short step. `nudge(sideways_m=…)`: a sidestep of 0.12 m to 0.30 m, heading held |
| | `upper_body(trajectory \| motion \| stages, hold)` | An arm trajectory, a saved motion, or a chain of up to 6 arm and jaw stages, one card per stage |
| | `gripper(side, action, width_mm)` | One jaw motion: open, close (then HOLDING or EMPTY), release |
| Primitive: talk and stop | `say`, `listen(seconds)`, `halt`, `escalate(reason)` | Speak. Record 2 s to 15 s and transcribe (the `stt` unit). The composite stop, tokenless. Ask a person for help |
| Pre-built skill: grasping | `grasp_look(name)`, `grasp_plan(look, point_uv, name, side="auto", edge="")`, `grasp_post(plan, mode="chain"\|"reach")` | SAM 2.1 segments the object, GraspGenX proposes grasps, a planner solves the arm path on the robot model, and the grasp becomes a chain of cards. The device server runs the planner as the robot's user, out of the jail's reach |
| Pre-built skill: saved motions | `upper_body(motion="<name>")` | A motion from `refs/robot/motions/` or the workspace's `motions/`, anchored to the live joints and validated again |
| Twin | `twin_scene`, `twin_scene_get`, `twin_move`, `twin_remove`, `twin_reset`, `twin_body`, `twin_upper_body`, `twin_nudge`, `twin_view` | Edit and read the twin's scene, rehearse an arm motion or a small move without a card, render a view |

The agent's own code uses the device HTTP API on loopback (`/raw/*`, `/tool/{name}`, `/tools`), the
same tools over MCP (`/mcp`), the client `asena.device.client.Robot`, and numpy, scipy, PIL and
mujoco. The lens model of the head camera is numpy (`asena.sensors.oak_geometry`).

### 5.4 Never reachable

The egress firewall, UNIX ownership and the exec wrapper keep these items out of reach, and the
hostile checks prove it (`just groot-agent-jail-probe`):

- The drive socket :5562 and all its verbs: `move_delta`, `follow_path`, `turn_by`, `set_velocity`,
  `set_gait`, `set_tunables`, `arm`, `sonic_*`.
- The nav-write verbs of the facade and `reset_map`, the token file, the upper-body wire of SONIC.
- The gripper CAN buses (`can_right`, `can_left`), and the platform source tree for writes.

Only the device server reads the head camera's PUB sockets (:5583, :5585): the agent gets frames
through `/raw/oak*`. The camera's USB node is world-writable while `just groot-udev` keeps MODE 0666,
and the probe reports it as KNOWN until a 0660 rule with the operator group replaces it.

### 5.5 Sensor properties

`refs/sensors.md` gives the agent the measured properties of every sensor: the lidar's blind zones
and rates, the panorama's mount and crop, the head camera's calibration and refusals, the microphone.
