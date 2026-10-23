<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Set up and bring up the robot (Unitree G1 with a Jetson AGX Thor)

This document covers the one-time setup of the Thor, the bring-up and the shutdown at every session,
and the common problems. To run a task, read `docs/CODING_AGENT_COOKBOOK.md`. The recipes are in
`just/g1-real.just`. If this text and a recipe disagree, the recipe is correct.

**WARNING:** Read §1 before you do anything else. A humanoid robot falls when its controller stops.
No part of this software is an emergency stop.

## 0. What runs where

The Mac runs the `just` recipes and the browser. On the Thor, the supervisor
(`backends/g1_real/stack_supervisor.py`, port 5564) starts every program except SONIC as a **unit**,
from an allowlist of fixed command lines. The units are `deck` (the operator's web page, port 8092),
`device` (the coding agent's tools), `facade` (the map, the planner and the guard), `drive` or
`drive_motion`, `slamlane` or `lidar`, `insta` or `theta` (the 360 camera), `oak` or `oak_stereo`
(the head camera, on demand), `stt` (speech to text), the gripper units `grippers`,
`grippers_motion`, `grippers_left` and `grippers_left_motion` (only the `_motion` units move the
jaws), and the twin `sim_loop` and `drive_twin` (on demand). The two units of an "or" pair exclude
each other. The supervisor refuses to stop `device` while a card is approved. Control a unit from
the STACK tab of the deck, or from the Mac:
`uv run python scripts/g1/stack_ctl.py status|start|stop|restart|tail <unit…>`.

## 1. Safety model: the rules that are not optional

SONIC's 50 Hz policy balances the robot.

**WARNING:** If SONIC stops its commands, **the robot falls**.

- **A person starts SONIC, in a terminal that this person owns.** Nothing in the stack starts SONIC
  or ends its process: the drive (`--keep-external-sonic`) refuses `sonic_load`, and KILL and UNLOAD
  only send SONIC its stop command. **WARNING:** The SONIC keyboard key **`O`** enters damping, and
  the robot collapses. Support the robot, or have it hang, before you press `O`.
- **The drive is the only path to motion.** It starts with ARM off. Motion needs the `drive_motion`
  unit (`--allow-motion`) and **ARM** on the deck. The `drive` unit refuses all motion.
- **Every motion is a card that a person approves.** A person holds GO on the card (250 ms). There
  is no automatic approval. Arm and jaw cards also need a fresh lane beacon from the device server
  (sent every 30 s).
- **HALT and KILL are never locked or delayed.** HALT cancels every job, keeps the robot standing and
  sets ARM off. After HALT or STOP, the drive moves the arms home slowly if they are out. KILL (on
  the deck, two taps within 3 s) cuts the whole-body controller. **WARNING:** After KILL the robot
  WILL fall.
- **The stop paths** are HALT and KILL on the deck, **X** (HALT) and **Select** (KILL) on the remote
  (the drive reads it, independent of SONIC), SONIC's own `O`, the 3 s heartbeat deadman of the
  drive, SONIC's 1 s planner-staleness fallback to balance-stand, and the physical power.
  **WARNING:** A `kill` of an OS process is *not* a stop.
- **The grippers follow the stops through the drive.** HALT and STOP freeze the jaws, and a hold
  keeps holding. KILL makes the jaws limp, and they drop what they hold. RELEASE R on the deck opens
  the right gripper at any time, with no token and no card. **WARNING:** With the drive down or
  restarting, nothing on the deck or the remote reaches the jaws. Never run `groot-up` or relaunch
  `drive_motion` while the jaws hold an object. The fallback over ssh is
  `just groot-gripper kill <side>` (limp) or `just groot-gripper release <side>`.
- **The power chain (ARM, LOAD, START) locks itself while the robot is up.** Click the lock to unlock
  it for 10 s. **WARNING:** UNLOAD (a press on **2 · LOADED ✓**) sends SONIC the same stop command
  as KILL: control stops, and the robot falls.
- **The battery floor is in the drive, and no token can bypass it.** At or below 20 % state of
  charge, the drive stops the job. It refuses every motion until a fresh pack reads 30 %.
- **The Thor stops itself if it loses you.** If the link beat of the deck is silent for 5 s during a
  walk, the facade stops the drive, ends the walk and denies the card.
- **The in-flight guard is never on.** Nothing automatic reacts to a person who moves. **WARNING:**
  The lidar is fail-open below about 0.5 m at 2 m. A `clear` verdict means *no wall*. It does not
  mean *the floor ahead is safe*.
- **Nothing here fences the robot.** **WARNING:** Clear the area. Keep a spotter. Keep the SONIC
  terminal in reach. Make the first motions of a session slow and short.

A session needs two people: the **operator** at the deck and the **attendant** at the robot with the
remote. Their rules are in `refs/attendant_protocol.md`.

## 2. Prerequisites

### 2.1 Hardware

| Item | Notes |
|---|---|
| Unitree G1 EDU with a Jetson AGX Thor (Ubuntu 24.04, JetPack R38) | The Thor is on the internal switch of the robot, at `192.168.123.166` by default (`ASENA_THOR_IP`) |
| Livox Mid-360 lidar | Inside the head shell, mounted **inverted** (dome down), at `192.168.123.120`. The host address in `backends/g1_real/slam/MID360_config_g1.json` must be the Thor's |
| Insta360 X5 (unit `insta`) or Ricoh Theta X (unit `theta`) | The 360 camera, on top of the head. The `insta` unit expects the X5 to **face backwards** (`--insta-lon-deg 180`). The X5 must be in the **Webcam** USB mode each time it wakes |
| OAK-D-W head camera | On demand only (`just groot-oak-up`) |
| Two YAM grippers with CANable dongles | One dongle per side, named by its USB serial (§3.5) |
| Unitree wireless remote | The independent emergency stop (X and Select) |
| An Ethernet cable from the Mac to the switch of the robot, and wifi for the Thor | The Mac gets a `192.168.123.x` address. The setup goes through the cable, and without wifi the deck is reachable only through it. The robot LAN has no internet: the coding agent reaches its model API over the wifi |
| Gantry or a spotter | For the first stand-up and for each first motion |

### 2.2 Software on the Thor

`ASENA_HOME` (default `/home/unitree/asena`) holds everything. The variable in brackets overrides each
default. On the Mac, `ASENA_THOR_HOST` and `ASENA_THOR_IP` name the Thor (§2.4).

| What | Default path (variable) | How to get it |
|---|---|---|
| Ubuntu 24.04 (JetPack R38), CUDA 13, TensorRT 10, ROS 2 Jazzy, gcc 13, cmake, OpenCV, onnxruntime | system | JetPack and apt. The versions are in `backends/g1_real/SONIC_NATIVE.md` |
| This repo, as a mirror | `$ASENA_HOME/asena` (`ASENA_ROOT`) | `just groot-sync-all` (rsync, never with `--delete`) |
| The SONIC deploy tree and its weights (this repo does not ship the weights) | `$ASENA_HOME/g1_deploy` (`ASENA_SONIC_DEPLOY`) | §3.2 |
| The camera and lidar venv (pyzmq, msgpack, numpy, pillow, depthai) | `$ASENA_ROOT/backends/g1_real/venv` | `just groot-env` |
| The runtime venv: the facade, the deck, the device server, `stt`, SAM | `$ASENA_HOME/.venv` (`ASENA_PY` names its `bin/python`) | **No installer.** Make a Python 3.12 venv. Install a CUDA build of torch for JetPack R38. Run `just groot-venv-deps`. Install `transformers`, `mujoco`, `claude-agent-sdk` and `openai-codex` |
| The DDS venv (`unitree_sdk2py`, `cyclonedds` 0.10.2): the drive, the gripper services, the twin drive, the supervisor | `$ASENA_HOME/.venv_dds` (`ASENA_DDS_PY` names its `bin/python`) | Make a Python 3.12 venv. Run `pip install -e <unitree_sdk2_python>` with `CYCLONEDDS_HOME=/usr/local`. The drive looks for that checkout at `ASENA_UNITREE_SDK`, then at `~/asena/unitree_sdk2_python` and other known paths. Check: `just groot-drive-env` |
| The SLAM workspace: `livox_ros_driver2`, `arise_slam_mid360` | `$ASENA_HOME/SysNav` (`SYSNAV_ROOT`) | §3.3 |
| Text to speech for `say` (piper), optional | `$ASENA_HOME/piper-venv`, `$ASENA_HOME/piper/` (`ASENA_PIPER_BIN`, `ASENA_PIPER_MODEL`) | Without it, `say` uses the robot's own speech |
| The coding agent's model access | `/home/unitree/.local/bin/claude` (`ASENA_CLAUDE_CLI`) | Install the `claude` CLI (Claude Code) and log in, or set up the Codex runtime (`docs/CODING_AGENT_COOKBOOK.md` §4b). START TASK on the deck runs it. The jailed agent reaches the model API only through the proxy on `127.0.0.1:3128` |
| The agent jail | the user `asena-agent`, the group `asena`, `/srv/asena_agent` | §3.7 |
| The grasp lane (SAM, GraspGenX) | `~/.asena/weights/`, `~/.asena/src/GraspGenX`, `$ASENA_HOME/.venv_graspgenx` | §3.6 |

### 2.3 Accounts and keys

The model account of the coding agent is in §2.2, the SONIC weights in §3.2, the gate token in §5.

**CAUTION:** Never put a key, a wifi passphrase or the gate token (§5) into the repository. Keys stay
on the Thor (mode 600).

### 2.4 The Mac

Install uv, just and rsync (macOS: `brew install uv just rsync`). In a clone of this repo, run
`just fly-sync` (the uv venv with the extras dev, web, viz, bags and mcp) and `just install-g1` (the
robot model assets, which `just groot-sync-all` ships). If your Thor differs from the defaults,
export `ASENA_THOR_HOST` (the ssh alias, default `thor`), `ASENA_THOR_IP` (default
`192.168.123.166`) and `ASENA_HOME` (default `/home/unitree/asena`).

Add the alias to `~/.ssh/config` (`Host thor`, `HostName 192.168.123.166`, `User unitree`) with key
authentication: many recipes run ssh in BatchMode, so a password prompt reads as "the robot is down".
Check: `just thor hostname` prints the Thor's hostname, and `just thor-status` gives a short report.
`just thor '<cmd>'` runs a command on the Thor and **refuses** every command that can move the robot
(a deny list of SONIC and `rt/lowcmd` writers). A person starts everything that can cause motion by
hand.

## 3. Set up the Thor (one time)

Do the steps in this order. Skip a step if its check passes.

### 3.1 The mirror and the venvs

Make the runtime venv and the DDS venv (§2.2). Then run `just groot-sync-all`, `just groot-env` and
`just groot-venv-deps`. A Ricoh Theta X also needs `just groot-theta-apt`, `just groot-theta-build`
and `just groot-theta-perms`.

### 3.2 SONIC, native

Follow `backends/g1_real/SONIC_NATIVE.md`. In short: put your own deploy tree at
`$ASENA_SONIC_DEPLOY`, copy the ONNX pair of your policy into it
(`ASENA_SONIC_SRC=<Thor directory> just groot-sonic-mirror`), run `just groot-fix-rosdds` (required)
and `just groot-build-native` (it builds `target/release/g1_deploy_onnx_ref`), and check that
`just groot-dds-resolve` shows unitree's libddsc.

### 3.3 The SLAM lane

Build `livox_ros_driver2` and `arise_slam_mid360` in a colcon workspace at `$ASENA_HOME/SysNav`.
Install glog, gflags, PCL, image_transport and cv_bridge from apt. Build Ceres with
`-DUSE_CUDA=OFF`. Install Sophus, GTSAM and Livox-SDK2 to `/usr/local`. At each start, the lane
copies `backends/g1_real/slam/MID360_config_g1.json` over the config of the driver: set the lidar
network only in that file. Check: `just groot-up` prints `[wire] lidar: flowing` and
`[wire] slam_pose: flowing`.

### 3.4 The head camera calibration

Run `just groot-udev` one time, so that non-root users can open the OAK over USB. Then follow
`backends/g1_real/head_calib/README.md`. Without `~/.asena/head_oak_calib.json`, `point_to_3d` and
the drawn jaws refuse, and `head_look` still shows the picture.

### 3.5 The grippers

Follow `backends/g1_real/grippers/README.md`. On the Mac, run
`export ASENA_GRIPPER_SERIAL_RIGHT=<serial> ASENA_GRIPPER_SERIAL_LEFT=<serial>` with the serials of
the dongles. Run `just groot-grippers-install` one time (the CAN driver, and the udev names
`can_right` and `can_left`). Check with `just groot-grippers` (read-only).

### 3.6 The grasp lane

Follow `docs/GRASP_PERCEPTION.md` §2: `just groot-grasp-sync`, then `just groot-grasp-install`, then
`just groot-grasp-check`.

### 3.7 The agent jail and the agent runtime

Follow `docs/CODING_AGENT_COOKBOOK.md` §1. A person runs the jail script as root, from its path on
the Thor: `ssh -t <thor> 'sudo ASENA_PY=<venv>/bin/python bash <repo>/scripts/g1/thor_agent_jail.sh'`.
It refuses a jail that leaks. `just groot-agent-jail-probe` runs its hostile checks again later.

### 3.8 Preflight

Run `just groot-preflight` (`scripts/groot_preflight.sh`, read-only) at the start of every session.
It checks the LAN, SONIC and its DDS filter, the mirror, the venvs, the ports, the 360 camera and the
disk. It must report `READY`. `NOT READY` comes with the reason.

## 4. Network

| Item | Facts and commands |
|---|---|
| The robot LAN | The Mac on `192.168.123.0/24` opens the deck at `http://<thor-ip>:8092`. This works with no wifi. The deck binds every interface, so the Thor's wifi address serves it too |
| The wifi of the Thor | It carries the coding agent's traffic to its model API. Lock the band of the NetworkManager profile (`802-11-wireless.band bg`). Without the lock, the Realtek rtl8852ce driver can roam between the radios of one access point until the access point rejects it. The change needs an interactive `sudo` on the Thor. `just groot-network` prints the command when it is needed, and never runs it |
| The wifi keeper | Run `ASENA_WIFI_PROFILE=<connection name> just groot-wifi-install` one time. It makes the profile retry forever, lets the robot's user control NetworkManager and reload the wifi driver, and adds a one-minute cron that reconnects (log: `/tmp/wifi_keeper.log`). Without it, the Thor can drop off the wifi after four failed associations. `ASENA_WIFI_PROFILE=<connection name> just groot-wifi-up` reconnects by hand |
| The report | `just groot-network` prints the wifi facts (SSID, address, roam count), the deck URLs that this Mac can open, and the round trip from the Thor to the model API |

## 5. The bring-up at every session

After a power cycle, no unit runs.

1. Power the robot on. Wait until `ping <thor-ip>` answers.
2. Put the X5 into Webcam mode: hold Mode until the screen says Webcam. The X5 leaves that mode when
   it sleeps or its battery dies, and the stack cannot set it. **CAUTION:** A camera unit that shows
   "started" but does not publish makes the stack unusable, and the stack still looks healthy.
   `groot-up` checks the frames and prints `*** CAMERA NOT PUBLISHING` in that case.
3. Run `just groot-preflight`. It must report `READY`.
4. Run `just groot-up`. It starts the supervisor, the SLAM lane, the facade, `drive_motion`, the 360
   camera, `stt`, the deck and the device unit (`just groot-mode coding_agent`), and checks that the
   lidar, the SLAM pose and the camera frames flow. It prints the gate token (`~/.asena/gate_token`,
   mode 600). The deck asks for the token the first time an action needs it. `just groot-up none`
   stops before the device unit.
5. Start SONIC yourself, in a terminal on the Thor that you keep open. `just groot-sonic-cmd` prints
   the launch line. Wait for **`Init Done`** (about 40 s; the first TensorRT build takes minutes).
   `just groot-preflight` then shows `5557 bound (SONIC state)`.
6. **WARNING:** The first time, have the robot supported or spotted. On the deck
   (`just groot-deck-open`), press **1 · ARM**. **2 · LOAD** reads **LOADED ✓** once SONIC's state
   reaches the drive (the drive never loads SONIC). Press **3 · START**. SONIC balance-stands the
   robot.
7. Reset the map: `just groot-slam-reset`. The map is wrong after people handle the robot. The first
   short walk refills it.
8. Align the floor: press **HALT** (ARM goes off; the robot keeps standing still), press
   **ALIGN FLOOR**, wait for **Floor aligned**, and press **1 · ARM** again. Align again after each
   restart of the facade or of the SLAM lane (`docs/G1_PERCEPTION_RUNBOOK.md` §7).
9. Check the header of the deck: `mode coding_agent`, `lane coding_agent`,
   `drive ARMED · motion permitted`, and the battery. For a grasp session, also start the head
   camera and the gripper service (`docs/CODING_AGENT_COOKBOOK.md` §2).

## 6. Operate

`docs/CODING_AGENT_COOKBOOK.md` tells you how to run a task: START TASK, the cards, the notes to the
agent and the verdict.

## 7. Recordings and replay

Press **REC** on the deck before a task. The deck records every wire and the agent's events
(`/operator/events`) into an MCAP bag on the Thor (`$ASENA_ROOT/bags/deck-YYYYMMDD-HHMMSS.mcap`).
REC does not start the head camera (`/camera/oak`, `/camera/oak_depth`): run `just groot-oak-up` or
`just groot-oak-up stereo` first. A REC stop needs the gate token. A restart of the deck, also by
`groot-up`, ends the recording. `just groot-bags-pull` copies new bags to `./bags/` on the Mac,
`just groot-tag <name>` tags the code version that ran (a local git tag), and `just groot-rerun`
shows a live 3D view. The deck replays bags at `/bags/`. Offline, `scripts/eval/bag_eval.py` scores
a bag and `asena/nav/offline/flightbag.py` reads it.

## 8. Shutdown

1. Finish the task, or press HALT. HALT sets ARM off. Stop REC on the deck (with the gate token).
2. **WARNING:** Have the robot supported or on its stand before you stop SONIC. Then stop SONIC in its
   terminal with `O` (damping) or Ctrl-C. With `O`, the robot collapses if nothing supports it.
3. To stop the device unit, run `just groot-mode none`.
4. Power the robot off. The Thor goes off with it. `just groot-up` starts everything again.

## 9. Problems and corrections

| Symptom | Cause | Correction |
|---|---|---|
| `[up] *** CAMERA NOT PUBLISHING`, or every look fails with "no rgb360 frame yet" | The X5 is not in Webcam mode (USB id `2e1a:0005`). `070a:4027` is its file-transfer mode | Wake it and hold Mode until the screen says Webcam. The `insta` unit polls USB every 10 s |
| The lidar stream is silent after the bring-up | The lidar is in its error state after power-up. `groot-up` reboots it and retries once | Power-cycle the lidar |
| `SLAM POSE SILENT after 30 s` | arise_slam does not register. The bridge relaunches it within about a minute | Wait, or run `just groot-slam-reset`. Its log is `~/.asena/logs/arise_slam.log` on the Thor |
| SONIC crashes with `free(): invalid pointer` in `dds_create_writer` | The CycloneDDS of ROS shadows that of unitree: a fresh clone, a checkout or a stash removed the filter | `just groot-fix-rosdds` |
| `No such file or directory` for the SONIC binary | The deploy tree must build `g1_deploy_onnx_ref` | Check the branch and the build (`backends/g1_real/SONIC_NATIVE.md`) |
| A card fails with `not armed`, `SONIC not started` or `a motion job is already active` | ARM is off, SONIC is not started, or a job runs | Press ARM, then START. Wait for the job to end |
| A motion fails with `battery floor` | The pack is at or below 20 % | Swap the pack. Motion returns at 30 % |
| The MODE pill shows `platform` | The device unit does not run | `just groot-mode coding_agent` |
| The MODE pill shows `MIXED` | A device server answers that the supervisor did not start, or it serves another toolset | Stop that server in the terminal that started it, then `just groot-mode coding_agent` |
| `just thor …` hangs | The Ethernet cable is not connected | Connect it. The deck over the wifi still works |
| A walk to a remembered spot fails, and the spot "is a wall" | People stood still long enough to enter the SLAM map as walls | `just groot-map-health`, then `just groot-slam-reset` |
| After a code change and `just groot-sync-all`, the old code still serves | A running unit keeps its code: `start` adopts it, and `groot-up` restarts only the facade, `drive_motion` and the deck | `uv run python scripts/g1/stack_ctl.py restart <unit>`, then `just groot-drift` (it shows whether the robot runs this checkout) |
| `just groot-bags-pull` fails on `--info=progress2` | The rsync of macOS does not support the flag | Put the Homebrew rsync first on `PATH`, or run `rsync -a <thor>:$ASENA_ROOT/bags/<file> bags/` |
| You need the log of a unit | The logs are on the Thor in `/tmp/asena-stack/<unit>.log`. A reboot deletes them | `just thor 'tail -n 40 /tmp/asena-stack/facade.log'`, or the STACK tab of the deck |

For problems during a task, see `docs/CODING_AGENT_COOKBOOK.md` §7.

## 10. Known limitations

- The drive logs HALT and KILL, but no line for `arm`, `disarm`, `stop` or a job result.
- At a chunk start, the drive sleeps 0.5 s in its request handler, so a stop can wait up to 0.5 s.
- A small step of the drive lands within ±10 cm (the "arrived" tolerance is 0.10 m).
- `hold=True` does not keep an arm pose while the robot stands still: the drive goes silent, and
  SONIC relaxes the arms to its idle pose within about a second. The frames of each later motion
  carry the held pose. Only the keep window of a chain keeps a pose, for a bounded time
  (`refs/robot.md`).
- The SLAM map does not clear the cells that a beam passes through. A person who stood still stays a
  wall until the lidar sees the floor there again, or until a map reset.

## 11. Reference

The ports that you use are the deck 8092, the supervisor 5564, the drive 5562, SONIC's state 5557
(the only proof that SONIC is up), the device server 5580, `stt` 8095 and the API proxy 3128.
`docs/WIRE.md` maps every port and message. The gripper sockets and the API proxy bind `127.0.0.1`.
The other sockets of this repo bind every interface of the Thor: use only a trusted robot network.
`just --list` lists every recipe. Also read `docs/CODING_AGENT.md` (the agent and its jail),
`docs/G1_PLANNER.md` (the planner), `backends/g1_real/README.md` (the files on the Thor) and
`docs/TESTING.md` (the tests).
