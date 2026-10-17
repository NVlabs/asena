<div align="center">

# ASENA: Self-evolving Agents for Embodied Navigation

**ASENA brings coding agents into the physical world.**

[![Project Page](https://img.shields.io/badge/Project-Page-76b900)](https://research.nvidia.com/labs/gear/asena/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.39207-b31b1b.svg)](https://arxiv.org/abs/2609.39207)

[An-Chieh Cheng](https://anjiecheng.me/)<sup>1</sup>,
[Isabella Liu](https://www.liuisabella.com/)<sup>1</sup>,
[Edmund Bu](https://www.linkedin.com/in/edmund-bu)<sup>2</sup>,
[Johan Bjorck](https://research.nvidia.com/person/johan-bjorck)<sup>1</sup>,
[Hongxu Yin](https://hongxu-yin.github.io/)<sup>1</sup>,
[Zhengyi Luo](https://www.zhengyiluo.com/)<sup>1</sup>,
[Jan Kautz](https://jankautz.com/)<sup>1</sup>,
[Linxi "Jim" Fan](https://jimfan.me/)<sup>1</sup>,
[Yuke Zhu](https://yukezhu.me/)<sup>1,3</sup>,
[Sifei Liu](https://sifeiliu.net/)<sup>1</sup>

<sup>1</sup>NVIDIA &nbsp;&nbsp; <sup>2</sup>University of California, San Diego &nbsp;&nbsp; <sup>3</sup>The University of Texas at Austin

<img src="docs/media/asena_teaser.gif" alt="ASENA on a Unitree G1: the coding agent finds a Pringles can in the pantry, grasps it, carries it back and hands it over" width="90%">

<sub>A fetch task on the real robot, sped up. The full film is on the <a href="https://research.nvidia.com/labs/gear/asena/">project page</a>.</sub>

</div>

## Overview

ASENA connects general-purpose coding agents to robot sensing, code execution, supervised control
and persistent experience. The agent writes and runs its own programs against raw sensor data,
inspects the outcome, repairs failures, and keeps reusable notes and skills between tasks. Its model
weights stay fixed.

This repository contains the real-robot system of ASENA on a Unitree G1 humanoid:

- **A coding agent on the robot.** Claude Code (through the Claude Agent SDK) or Codex runs on the
  robot's Jetson AGX Thor. Its commands run as a separate UNIX user, under a seccomp wrapper and a
  per-user firewall.
- **Raw sensors, primitives and two pre-built skills.** The agent reads the 360° panorama, the
  lidar scan and the SLAM pose, the body state and the head camera. It acts through primitives
  (look, walk, move the arms and the grippers, speak, listen, halt) and two pre-built skills:
  grasping, and a library of saved arm motions. Everything else it writes itself.
- **A person approves every motion.** Each motion is a card on a web page, the deck. Only a person's
  GO, with a gate token that the agent cannot read, makes the robot move.
- **Grasping.** SAM 2.1 segments the object, GraspGenX proposes grasps, and the robot model checks
  them. A grasp becomes a chain of arm and gripper cards.
- **A physics twin.** A MuJoCo copy of the robot, with its own SONIC controller, runs beside the real
  robot. The agent can rehearse a motion in it before it proposes the motion.
- **Persistent experience.** The agent's workspace (its notes and skills) carries over between
  tasks. Its own git commits it after each task.

ASENA-VLN and the simulation experiments of the paper are not part of this release.

## Safety

> [!WARNING]
> A humanoid robot falls when its controller stops. No software in this repository is an emergency
> stop. The robot's own wireless remote is the emergency stop. A session needs two people: the
> **attendant** at the robot with the remote, and the **operator** at the deck. Read the safety model
> in [`docs/DEPLOYMENT_G1_THOR.md`](docs/DEPLOYMENT_G1_THOR.md) §1 before you power the robot on.

- A person starts SONIC. Nothing in the stack can start it or end its process. KILL only sends it a
  stop command.
- Motion needs the motion-permitted drive unit, ARM on at the deck, and a person's GO on each card.
- HALT is one press and is never locked. On the remote, X is HALT and Select is KILL.
- KILL cuts the controller, and the robot falls. Support the robot before you use it.
- At 20 % battery, the drive refuses all motion until a fresh pack reads 30 %.
- The in-flight guard is off. Nothing automatic stops the robot for a person who steps in its path.
- Never run `just groot-up` or restart the drive while the grippers hold something.
- Never commit a key, a token or a wifi passphrase. They live on the Thor, mode 600.

## How it works

```
 the operator's computer            the Thor (on the robot)
 ───────────────────────            ─────────────────────────────────────────────────────────────
 browser ── deck :8092 ───────────▶ deck        task card, cards with GO / DENY, HALT, KILL, REC
                                      │
                                      ▼ START TASK
                                    agent harness (Claude Agent SDK, or Codex) ── the agent's Bash
                                      │                                           runs as a jailed
                                      ▼ MCP / HTTP                                user
                                    device server :5580   primitives, pre-built skills, twin tools
                                      │ proposals only
                                      ▼
                                    facade                terrain map, planner, cards, token gate
                                      │ after a person's GO
                                      ▼
                                    drive :5562  ───────▶ SONIC (a person starts it) ──▶ the robot
                                      ▲
 sensors ─────────────────────────────┘ lidar + SLAM, the 360 camera, the head camera, the grippers
```

- **The device server** serves the agent's tools (table below). A motion tool proposes a card and
  returns after the card ends, with the outcome.
- **The facade** turns a motion request into a plan on the lidar terrain map, checks it, and raises
  the card on the deck. Only a person's GO, with the gate token, makes it move.
- **The drive** is the only path to motion. It speaks to SONIC, reads the remote, and enforces the
  stop tiers and the battery floor.
- **The agent jail.** The agent's commands run as a separate UNIX user under a seccomp wrapper and a
  per-user firewall. The firewall lets it reach only two loopback ports: the device server and a
  proxy to its model API.

The agent's tools:

| Kind | Tools |
|---|---|
| Primitives: sense | `state`, `pano`, `observe`, `head_look`, `point_to_3d` |
| Primitives: act | `goto`, `walk`, `nudge`, `upper_body`, `gripper` |
| Primitives: talk and stop | `say`, `listen`, `halt`, `escalate` |
| Pre-built skills | Grasping: `grasp_look` → `grasp_plan` → `grasp_post` (SAM 2.1 segments the object, GraspGenX proposes grasps, a planner solves the arm path on the robot model, and the grasp goes on the deck as a chain of cards). The saved arm motions that `upper_body` replays by name (`refs/robot/motions/`) |
| Twin tools | Nine `twin_*` tools that act on the physics twin. They refuse while the twin is down |

`pano` returns the raw panorama; `observe` bundles the pose, the nearest obstacles from the scan and
levelled views from the panorama into one call. `goto` and `walk` send the same walk proposal: with
`goto`, the platform's route planner chooses the line; with `walk`, the agent gives its own
waypoints.

The agent's own skills are code that it writes and keeps in its workspace (`skills/`). The workspace
carries over between tasks.

[`docs/CODING_AGENT.md`](docs/CODING_AGENT.md) describes the design, and
[`docs/WIRE.md`](docs/WIRE.md) maps every port and message.

## Hardware

- A Unitree G1 EDU humanoid with a Jetson AGX Thor (Ubuntu 24.04, JetPack R38)
- A Livox Mid-360 lidar on the mast
- An Insta360 X5 (or a Ricoh Theta X) 360 camera on the mast
- An OAK-D-W stereo camera on the head
- Two YAM linear-rail grippers on CAN, through CANable dongles
- The Unitree wireless remote
- An operator's computer (a Mac or a Linux machine) on the robot's wired switch

## Installation

### The operator's computer

You need [uv](https://docs.astral.sh/uv/), [just](https://github.com/casey/just), rsync and ssh.

```bash
git clone <repository-url> asena && cd asena
just fly-sync          # the uv venv (Python 3.12) with every extra: dev, web, viz, bags, mcp
just install-g1        # the robot model assets: GR00T's g1 and MuJoCo Menagerie's unitree_g1
just test              # the unit suite; no robot needed
```

The recipes reach the Thor through an ssh alias (`thor` by default) and these variables:

```bash
export ASENA_THOR_HOST=thor            # the ssh alias of the Thor
export ASENA_THOR_IP=192.168.123.166   # its address on the robot LAN
export ASENA_HOME=/home/unitree/asena  # its workspace root
```

### The Thor (one time)

[`docs/DEPLOYMENT_G1_THOR.md`](docs/DEPLOYMENT_G1_THOR.md) §2 and §3 give each step and its check:

1. The mirror of this repo and the venvs: `just groot-sync-all`, `just groot-env`,
   `just groot-venv-deps`.
2. SONIC, built natively: [`backends/g1_real/SONIC_NATIVE.md`](backends/g1_real/SONIC_NATIVE.md).
3. The SLAM lane: `livox_ros_driver2` and `arise_slam_mid360` in a colcon workspace.
4. The head camera calibration: [`backends/g1_real/head_calib/README.md`](backends/g1_real/head_calib/README.md).
5. The grippers: [`backends/g1_real/grippers/README.md`](backends/g1_real/grippers/README.md).
6. The grasp lane (SAM and GraspGenX): [`docs/GRASP_PERCEPTION.md`](docs/GRASP_PERCEPTION.md) §2.
7. The agent jail: `scripts/g1/thor_agent_jail.sh`, run once as root. It runs the hostile checks
   itself. `just groot-agent-jail-probe` runs them again at any time.
8. The readiness check: `just groot-preflight` must report `READY`.

## Quick start

At every session, after the robot powers on:

```bash
just groot-preflight   # read-only; it must report READY
just groot-up          # the platform, then the device server with the agent's tools
just groot-sonic-cmd   # prints the SONIC launch line; run it yourself in a terminal on the Thor
```

1. Wait for SONIC's `Init Done`.
2. Open the deck at `http://<thor-ip>:8092/` (`just groot-deck-open`). Press **1 · ARM**. Press
   **3 · START** once **2 · LOAD** reads **LOADED ✓**. SONIC balance-stands the robot.
3. Reset the map with `just groot-slam-reset`, and walk the robot a short distance to refill it.
   Then press **ALIGN FLOOR** on the deck while the robot stands still on a clear floor.
4. Type a task and press **START TASK**. The agent reads its references, looks around and proposes
   cards. Hold **GO** on a card to let it run, or **DENY** it with a reason. When the agent declares
   the task done, give the verdict.

[`docs/DEPLOYMENT_G1_THOR.md`](docs/DEPLOYMENT_G1_THOR.md) §5 has the full bring-up, including the
360 camera's streaming mode. [`docs/CODING_AGENT_COOKBOOK.md`](docs/CODING_AGENT_COOKBOOK.md) covers
the deck, the Codex runtime, the twin and a fetch task with the grippers.

## Repository structure

| Path | What |
|---|---|
| `asena/device/` | The device server: the agent's tools, the head camera, the grasp lane, the twin tools |
| `asena/web/` | The deck (`g1_real_viewer.py`, `static/g1_agent_deck.html`) and the bag replay at `/bags/` |
| `asena/nav/` | The terrain map, the planners, the frames, the bag reader |
| `asena/sensors/`, `asena/twin/`, `asena/eval/` | The head camera geometry and calibration, the camera and lidar geometry, the offline bag scoring |
| `backends/g1_real/` | What runs on the Thor: the supervisor, the drive (`sonic/`), the sensor streams, the SLAM lane, the grippers, the head calibration, the grasp tools |
| `backends/g1_mujoco/` | The facade (`nav_facade.py`), the joint map, and the robot model assets |
| `scripts/` | The installers, the tools on the Thor, the agent harness, the bag tools ([`scripts/README.md`](scripts/README.md)) |
| `refs/` | What the coding agent reads at the start of every task: the safety facts, the robot, the sensors, the frames, the grasp and contact procedures |
| `just/`, `justfile` | The recipes. `just --list` shows them all |
| `docs/` | The documents below |
| `tests/` | The unit suite ([`docs/TESTING.md`](docs/TESTING.md)) |

## Documentation

| Document | Contents |
|---|---|
| [`docs/DEPLOYMENT_G1_THOR.md`](docs/DEPLOYMENT_G1_THOR.md) | The safety model, the one-time setup, the bring-up, the network, the ports, the troubleshooting |
| [`docs/CODING_AGENT_COOKBOOK.md`](docs/CODING_AGENT_COOKBOOK.md) | How to run a task: the deck, the Codex runtime, the twin, a fetch task |
| [`docs/CODING_AGENT.md`](docs/CODING_AGENT.md) | The design of the coding agent and its jail |
| [`docs/WIRE.md`](docs/WIRE.md) | The normative map of the ports and the messages |
| [`docs/GRASP_PERCEPTION.md`](docs/GRASP_PERCEPTION.md) | The grasp lane (SAM and GraspGenX) |
| [`docs/G1_PLANNER.md`](docs/G1_PLANNER.md) | The local planner |
| [`docs/G1_PERCEPTION_RUNBOOK.md`](docs/G1_PERCEPTION_RUNBOOK.md) | The lidar lane and the floor alignment |
| [`docs/TESTING.md`](docs/TESTING.md) | The test suite |
| [`backends/g1_real/SONIC_NATIVE.md`](backends/g1_real/SONIC_NATIVE.md) | SONIC, built and run natively on the Thor |

## Known limitations

- The deck releases only the right gripper without a card (RELEASE R). The left one opens without a
  card only with `just groot-gripper release left`.
- The gripper services are not part of `just groot-up`. Start them by hand for a grasp session.
- A person who stands still long enough enters the SLAM map as a wall. `just groot-slam-reset` clears
  the map.
- The renders in `refs/robot/poses/` show an earlier pair of hands. The arm poses in them are
  current.
- The Thor's runtime venv has no installer. `docs/DEPLOYMENT_G1_THOR.md` §2.2 lists what it needs.
- Some measured values are provisional: the keep window of a chain, the sidestep bounds, the
  settle thresholds of the jaws and the grip point.

## Citation

If you find ASENA useful in your research, please cite:

```bibtex
@article{cheng2026asena,
  title   = {{ASENA}: Self-evolving Agents for Embodied Navigation},
  author  = {An-Chieh Cheng and Isabella Liu and Edmund Bu and Johan Bjorck and
             Hongxu Yin and Zhengyi Luo and Jan Kautz and Linxi {``Jim''} Fan and
             Yuke Zhu and Sifei Liu},
  year    = {2026},
  journal = {arXiv preprint arXiv:2609.39207},
  url     = {https://arxiv.org/abs/2609.39207}
}
```

## License

The license of this code is not yet set. Third-party components keep their own licenses.

## Acknowledgements

ASENA builds on these projects:

- [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl): SONIC, the whole-body
  controller that keeps the G1 balanced and makes it walk
- [GraspGenX](https://github.com/NVlabs/GraspGenX): the grasp candidates
- [SAM 2](https://github.com/facebookresearch/sam2), through
  [Ultralytics](https://github.com/ultralytics/ultralytics): the segmentation of the grasp lane
- [MuJoCo](https://github.com/google-deepmind/mujoco) and
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): the robot model and the
  physics twin
- [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) and
  [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python): the robot's DDS
  interface
- [Livox-SDK2](https://github.com/Livox-SDK/Livox-SDK2),
  [livox_ros_driver2](https://github.com/Livox-SDK/livox_ros_driver2) and `arise_slam_mid360`: the
  lidar and the SLAM lane
- [DepthAI](https://github.com/luxonis/depthai-core): the OAK-D-W head camera
- [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2): speech to text
- [Piper](https://github.com/rhasspy/piper): text to speech
- [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) and
  [Codex](https://github.com/openai/codex): the agent runtimes
- [Rerun](https://github.com/rerun-io/rerun): the live 3D view
