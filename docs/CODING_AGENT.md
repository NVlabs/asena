# The coding agent: design

This document describes the design of the coding-agent mode: what the agent gets, what it builds, how
the jail contains it, and what it can never reach. How to run it is in
`docs/CODING_AGENT_COOKBOOK.md`.

## 1. The approach

The coding agent is a Claude Code process (through the Claude Agent SDK) or a Codex process. It runs
on the Thor of the robot (a Unitree G1 EDU) as a jailed UNIX user. It gets raw information: the 360
panorama, the lidar scan and the SLAM pose, the body state, the head camera, and the grippers' state.
It writes its own code against that information, online, on the deployed robot. It answers questions
such as these:

1. Can it do a navigation task with code that it writes itself?
2. Can it build its own map from the scan and pick its next waypoints?
3. Can it see an object, compute a grasp from the robot model and its own measurements, and ask for
   the motion?

The agent never moves the robot by itself. It proposes. A person approves every motion on the deck.

## 2. Principles

**The platform provides deterministic, geometry-level building blocks and deterministic checks. The
agent composes the plan and the twin. Execution goes through primitives that the operator gates.**

- The platform provides:
  - Raw sensors in one map frame.
  - The exact robot model, and MuJoCo as a library in the agent's sandbox.
  - The measured facts in `refs/`.
  - A few execution primitives: propose a walk, propose an upper-body trajectory, move a gripper,
    halt, speak, listen.
  - Validators that check each proposed trajectory in the same model before SONIC runs it. They
    check the joint limits, the speed caps, self-collision and the torso lean.
- The agent builds:
  - Its map, from the scan.
  - Its twin: boxes around its own body model, or a scene in the physics twin.
  - Its plans, simulated in the twin. The simulation shows whether a tucked body clears a door,
    where the camera ends up, and what the arm sweeps through.
- The platform does not provide canned behaviours, a handed-over map, or a fixed gesture menu. The
  measured postures and saved motions are examples in the refs, not a menu.
- The limit of simulation: the kinematics and the collision checks in the twin are exact within the
  accuracy of the map. The map has a blind sphere and wedges, and it holds no people. So the
  validators of the platform and the approval of the operator remain the safety chain, whatever the
  simulation says.

## 3. The jail: jail the process, not the script

The agent works natively. It writes scripts in a scratch directory, runs them with Bash, saves
figures, reads them with its multimodal Read tool, and iterates. An agent that can look at its own
map render finds a frame error in one round.

The boundary is the operating system, not the tool list:

- The agent's Bash runs as its own UNIX user, `asena-agent`, through `sudo -n` and a seccomp exec
  wrapper (`scripts/g1/jail/asena_agent_exec.c`). The wrapper denies raw CAN and packet sockets,
  io_uring and namespaces.
- A per-user egress firewall allows only the device server (`127.0.0.1:5580`) and the model-API proxy
  (`127.0.0.1:3128`). The proxy (`scripts/coding_agent/api_proxy.py`) allows only the model API hosts.
- The agent cannot read `~/.asena/gate_token`. So, with full Bash, it can **propose, but it can never
  run a proposal, turn ARM on, reset the map or remove a brake.** Every GO verb needs the token at the
  facade and at the drive. HALT stays open to the agent.
- rlimits cap the jailed user's processes (1024) and open files (4096). The jail sets no memory
  bound. A memory bound needs a cgroup.
- The agent harness gates every tool call (the SDK's `can_use_tool` callback and a `PreToolUse`
  hook). Writes go only to the workspace and the task's scratch. Reads go only to `refs/`, the
  platform source, the workspace and the scratch. UNIX ownership keeps the platform tree read-only.
- The agent runs on the Thor, not on the Mac. The sensors and the GPU are on the Thor, and the
  facade's full-authority socket is local to the Thor.

`scripts/g1/thor_agent_jail.sh` builds the jail (one time, as root). Its step 9 runs the hostile
checks against the jailed user. `just groot-agent-jail-probe` runs them again at any time.

The design gives up two things, and states them. First, the reproducibility of what ran: scratch
code can stay uncommitted. The artifact stream (§4) and the per-task commit of the workspace mitigate
this. Second, the agent's skills are code that a person did not review. UNIX ownership keeps the
platform code read-only, and every motion still needs a GO.

## 4. From the scratch directory to the bag

The agent's code and figures go into the bag:

1. **Location.** The system prompt names a scratch directory per task
   (`/srv/asena_agent/scratch/<task_id>/`). The process starts with `cwd` and `TMPDIR` set to it, so
   `tempfile` and matplotlib land there.
2. **Time-aligned artifacts.** After every Write, Edit, Read or Bash, a hook publishes an artifact
   record on the `/operator/events` stream. The recorder records this stream. A file record holds
   the task id, the tool, the path, the size and the sha256 of the file, and, for a small image or
   text file, the bytes. A Bash record holds the command. A Read of an image records what the agent
   looked at, next to the pose and the scan of the robot at that instant. The bag replay of the deck
   (`/bags/`) shows these rows.
3. **The transcript.** The agent harness writes the transcript to
   `/srv/asena_agent/transcripts/<task_id>.md`.

The workspace (`/srv/asena_agent/workspace`: the notes, `normal.md`, the skills) carries over
between tasks. Its own git commits it after each task. The day-zero workspace is
`refs/workspace_template/`.

## 5. The exposed surface

### 5.1 The robot model (read-only, `refs/robot/`)

- The Menagerie G1 MJCF with the YAM grippers (`g1_with_yam.xml`, built by
  `asena/device/robot_model.py`).
- The 27-DoF GR00T `g1_puppet.xml`: the joint set of SONIC.
- `backends/g1_mujoco/g1_joints.py`: the Unitree motor order equals the MuJoCo hinge order, so the
  live joint vector maps by name.

With `mujoco` in its sandbox, the agent can run forward kinematics on the 20 Hz joint state. It
gets the current arm span, the camera height and pitch, and the swept footprint through a gap. `refs/robot.md`
holds the measured numbers. **The model is for geometry, never for control. SONIC owns the joints.**

### 5.2 Information (read-only)

| Source | What | Rate | Read through |
|---|---|---|---|
| The 360 camera | An equirect JPEG (X5 2880×1440, or Theta 2K), the frame time and age | ≤10 Hz | `/raw/pano`, the `pano` tool |
| The lidar | The registered scan in the map frame (`slam_scan`), and the raw sweep | 10 Hz | `/raw/scan` |
| The pose | The SLAM pose in THE map frame (`refs/frames.md`). The odometry stays below the boundary | 10 Hz | `/raw/pose`, `state` |
| The body | q/dq (29), the IMU (quat, rpy, gyro), the odometry, the SONIC fields | 20 Hz | `/raw/body` |
| The drive | armed, job, last result, gait, walk speed, battery | on demand | `state` |
| The occupancy grid | The hits, seen and height planes of the facade's map | on demand | `/raw/grid` |
| The head camera | The raw 1280×800 CAM_A frame with its K/dist, capture time and sequence. The stereo depth aligned to it. The installed torso calibration | 10 Hz colour, depth every second frame, on demand | `/raw/oak`, `/raw/oak_depth`, `/raw/oak_calib`, the `head_look` and `point_to_3d` tools |
| The refs | safety, frames, brief, robot, sensors, attendant protocol | frozen | `refs/` |

The frame rule: expose the one map frame only. Raw-vs-FLU and SLAM-vs-odometry stay under the
boundary.

### 5.3 Tools and APIs

The device server serves 17 tools (toolset `raw`):

```
state observe pano head_look point_to_3d goto walk nudge upper_body gripper
grasp_look grasp_plan grasp_post halt say listen escalate
```

Most of them are primitives. `observe` bundles the pose, the scan and views of the panorama into
one call. `goto` and `walk` send the same walk proposal: with `goto`, the route planner chooses the
line. The three grasp tools are a pre-built skill: two pretrained models (SAM 2.1 and GraspGenX)
and a planner on the robot model, which end in a chain of cards.

The nine `twin_*` tools join them if the unit carries the twin flags (toolset `raw+twin`, 26 tools).
The head, gripper and grasp tools are in the list only where their wires exist in the configuration.
They refuse while their units are down. `asena/device/server.py` (`build_toolbox`, `tool_names`)
builds the list.

- `goto(x, y, arrival_m, timeout_s)` and `walk(waypoints)` propose a walk: one card per leg of up
  to 2 m.
- `nudge(turn_deg, forward_m)` proposes a turn, then a short step. `nudge(sideways_m=…)` proposes a
  sidestep of 0.12 m to 0.30 m, with the heading held.
- `upper_body(trajectory | motion | stages, hold)` proposes an arm trajectory, a saved motion, or a
  chain of arm and jaw stages, one card per stage. `gripper(side, action, width_mm)` proposes one
  jaw motion.
- `grasp_look(name)`, `grasp_plan(look, point_uv, name, side="auto", edge="")` and
  `grasp_post(plan, mode="chain"|"reach")` run the grasp lane: SAM, then GraspGenX, then the chain on
  the robot model, then the cards. The device server runs the planner as the robot's user. The
  agent's jail cannot reach its venvs or weights.
- `halt` is tokenless. `say` speaks. `listen(seconds)` records and transcribes (through the `stt`
  unit). `escalate` asks a person for help.

The operator's GO runs a proposal. The agent never issues GO. There is no automatic approval.

The APIs for the agent's own code:

- The device HTTP API on loopback: `/raw/*`, `/tool/{name}`, `/tools`.
- The same tools over MCP (`/mcp`).
- `asena.device.client.Robot`.
- `numpy`, `matplotlib` and `mujoco` in the sandbox. There is no OpenCV on the Thor: the lens model
  of the head camera is numpy (`asena.sensors.oak_geometry`).

### 5.4 Never reachable

The agent can never reach these items:

- The drive socket :5562 and all its verbs: `move_delta`, `follow_path`, `turn_by`, `set_velocity`,
  `set_gait`, `set_tunables`, `arm`, `sonic_*`.
- The nav-write verbs of the facade and `reset_map`.
- The token file.
- The upper-body wire of SONIC.
- The platform source tree, for writes.
- The gripper CAN buses (`can_right`, `can_left`).

The per-user egress firewall, UNIX ownership and the exec wrapper enforce this. The hostile-script
tests prove it (`just groot-agent-jail-probe`).

Only the device server reads the head camera's PUB sockets (:5583/:5585). The agent gets frames
through `/raw/oak*`. The USB node of the head camera is world-writable while `just groot-udev` keeps
MODE 0666 for it. The probe reports it as KNOWN until a 0660 rule with the operator group replaces it.

### 5.5 Sensor properties

`refs/sensors.md` gives the agent the measured properties of every sensor. It covers the lidar's
blind zones and rates, the panorama's mount and crop, the head camera's calibration and refusals,
and the microphone.
