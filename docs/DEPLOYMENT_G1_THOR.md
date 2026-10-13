# Set up and bring up the robot (Unitree G1 with a Jetson AGX Thor)

This document tells you how to set up the Thor one time, how to start the stack at every session,
and how to stop it. It also lists the safety model, the network, the ports and the common problems.
How to run a task with the coding agent is in `docs/CODING_AGENT_COOKBOOK.md`.

The hardware:

- The robot: a **Unitree G1 EDU**.
- **The Thor**: a Jetson AGX Thor on the back of the robot (Ubuntu 24.04, JetPack R38).
- **The lidar**: a Livox Mid-360 on the mast, mounted inverted.
- **The 360 camera**: an Insta360 X5 (unit `insta`) or a Ricoh Theta X (unit `theta`).
- **The head camera**: an OAK-D-W on the head (units `oak` and `oak_stereo`).
- **The grippers**: two YAM linear-rail grippers on CAN.
- **The remote**: the Unitree wireless remote. It is the independent emergency stop.
- **The Mac**: the operator's computer, on the wired switch of the robot.

The source of each `just` recipe below is `just/g1-real.just`. If this text and a recipe disagree,
the recipe is correct.

**WARNING:** Read §1 (the safety model) before you do anything else. A humanoid robot falls when its
controller stops. No part of this software is an emergency stop.

---

## 0. What runs where

```
 the Mac                               the Thor (on the robot)
 ───────                               ───────────────────────────────────────────────────────
 this repo, uv venv, just              $CAPRA_ROOT          the mirror of this repo (rsync)
 ssh $CAPRA_THOR_HOST                  $CAPRA_SONIC_DEPLOY  SONIC deploy tree (native build)
 just groot-* recipes                  supervisor :5564     starts and stops every unit below
 browser -> deck :8092                 deck :8092           the web page, served FROM the robot
                                       device :5580         the coding agent's tools (HTTP + MCP)
   robot LAN 192.168.123.0/24          facade :5565-5568    terrain map, planner, guard, safety ladder
   Thor = $CAPRA_THOR_IP               drive_motion :5562   odometry-closed servo -> SONIC frames :5556
   (default 192.168.123.166)           SONIC                a person starts it; state :5557
   lidar = 192.168.123.120             slamlane :5561       Mid-360 driver + arise_slam + ZMQ bridge
                                       insta / theta :5571  the 360 camera stream
                                       oak / oak_stereo     the head camera :5583-5585 (on demand)
                                       stt :8095            speech to text (the listen tool)
                                       grippers :5575-5578  the right and left gripper services
                                       sim_loop, drive_twin the physics twin (on demand)
```

Every program except SONIC is a **unit** of the supervisor (`backends/g1_real/stack_supervisor.py`).
The supervisor holds an allowlist of fixed command lines. The STACK tab of the deck and
`scripts/g1/stack_ctl.py` start and stop these units. SONIC is not a unit, by design (§1).

The coding agent runs as a jailed user on the Thor. A person starts each task on the deck. The
agent proposes every motion as a card, and a person approves each card on the deck.

---

## 1. Safety model: the rules that are not optional

SONIC's 50 Hz policy balances the robot.

**WARNING:** If SONIC stops its commands, **the robot falls**.

Every rule below exists so that a person, not a program, decides when motion is possible.

- **A person starts SONIC, in a terminal that this person owns.** Nothing in the stack can start
  SONIC or end its process. Every drive launch passes `--keep-external-sonic`: such a drive refuses
  `sonic_load`, and it never ends a running SONIC. KILL and UNLOAD only send SONIC its stop command.

  **WARNING:** The SONIC keyboard key **`O`** enters damping, and the robot collapses. Support the
  robot, or have it hang, before you press `O`.

- **The drive is the only path to motion.** It starts with ARM off. Motion needs two things:
  `--allow-motion` at launch (the `drive_motion` unit), and **ARM** on the deck. The `drive` unit,
  without the flag, serves telemetry and refuses all motion.

- **Every motion is a card that a person approves.** The coding agent only proposes. A person holds
  GO on the card (about 250 ms) on the deck. There is no automatic approval.

- **The facade refuses arm and jaw cards unless the device server's lane beacon is fresh.** The
  device unit sends the beacon every 30 s.

- **HALT and KILL are never locked or delayed.** HALT cancels everything, keeps the robot standing and
  sets ARM off. KILL needs two taps within 3 s, and it cuts the whole-body controller.

  **WARNING:** After KILL the robot WILL fall.

  On the remote, **X = HALT** and **Select = KILL**. The drive reads the remote itself, on the rising
  edge, independent of SONIC.

- **The stop paths** are:
  - HALT and KILL on the deck
  - X and Select on the remote
  - SONIC's own `O`
  - The heartbeat deadman of the drive
  - SONIC's 1 s planner-staleness fallback to balance-stand
  - The physical power

  **WARNING:** A `kill` of an OS process is *not* a stop.

- **The grippers follow the stops through the drive.** HALT and STOP freeze the jaws where they are,
  and a hold keeps holding. KILL makes the jaws limp, and they drop what they hold. RELEASE R on the
  deck opens the right gripper at any time, with no token and no card.

  **WARNING:** With the drive down or restarting, nothing on the deck or the remote reaches the jaws.
  Never run `groot-up` or relaunch `drive_motion` while the jaws hold an object. The fallback is
  `just groot-gripper kill <side>` (limp) or `just groot-gripper release <side>` over ssh.

- **The power chain locks itself while the robot is up.** Without the lock, a stray click sets ARM
  off while the robot stands. Click the lock to unlock the chain for 10 s.

- **The battery floor is on the drive side, and no token can bypass it.** At or below 20 % state of
  charge, the drive stops the job. It refuses every motion until a fresh pack reads 30 %.

- **The Thor stops itself if it loses you.** The facade runs an external deadman of 5 s on the link
  beat of the deck. If the Mac or the network drops out for 5 s, the facade ends the walk, stops the
  drive and denies the card. For the same reason, `groot-up` *restarts* the deck and does not adopt a
  deck that already runs.

- **The in-flight guard is never on.** Nothing automatic reacts to a person who moves.

  **WARNING:** The lidar is fail-open below about 0.5 m at 2 m. A `clear` verdict means *no wall*. It
  does not mean *the floor ahead is safe*.

- **Nothing here fences the robot.**

  **WARNING:** Clear the area. Keep a spotter. Keep the SONIC terminal in reach. Make the first motions
  of a session slow and short.

A session needs two people: the **operator** at the deck, and the **attendant** at the robot with the
remote. Their rules are in `refs/attendant_protocol.md`.

---

## 2. Prerequisites

### 2.1 Hardware

| Item | Notes |
|---|---|
| Unitree G1 EDU with a Jetson AGX Thor | The Thor is on the internal switch of the robot. The default address is `192.168.123.166` (`CAPRA_THOR_IP`). |
| Livox Mid-360 | Mounted **inverted** on the mast, dome down. Lidar address `192.168.123.120`. Config: `backends/g1_real/slam/MID360_config_g1.json`. The host address in that file must be the Thor's. |
| Insta360 X5 or Ricoh Theta X | Clamped to the mast. The `insta` unit expects the X5 to **face backwards** (`--insta-lon-deg 180`). The X5 must be in the **Webcam** USB mode each time it wakes. |
| OAK-D-W head camera | On the head. It runs on demand only (`just groot-oak-up`). |
| Two YAM grippers with CANable dongles | One dongle per side, named by its USB serial (§3.5). |
| Unitree wireless remote | The independent emergency stop (X and Select). |
| Ethernet cable from the Mac to the switch of the robot | The Mac gets a `192.168.123.x` address. Installation goes through this cable. If the wifi is out, you reach the deck through this cable. |
| Wifi for the Thor | The Thor reaches the model API of the coding agent over the wifi. The robot LAN has no internet. |
| Gantry or a spotter | For the first stand-up and for each first motion. |

### 2.2 Software on the Thor

One directory holds everything: `CAPRA_HOME` (default `/home/unitree/capra`). Each path below is the
default. An environment variable overrides each one.

| What | Default path (variable) | How it gets there |
|---|---|---|
| Ubuntu 24.04 (JetPack R38), CUDA 13, TensorRT 10, ROS 2 Jazzy, gcc 13, cmake, OpenCV, onnxruntime | system | JetPack and apt. The list is in `backends/g1_real/SONIC_NATIVE.md`. |
| This repo, as a mirror | `$CAPRA_HOME/Capra` (`CAPRA_ROOT`) | `just groot-sync-all` from the Mac. It uses rsync, never with `--delete`. |
| SONIC deploy tree, native build, and its weights | `$CAPRA_HOME/g1_deploy` (`CAPRA_SONIC_DEPLOY`) | §3.2 and `backends/g1_real/SONIC_NATIVE.md` |
| Camera and lidar venv (Python 3.12, pyzmq, msgpack, numpy, pillow, depthai) | `$CAPRA_ROOT/backends/g1_real/venv` | `just groot-env` |
| The runtime venv: Python 3.12 with a CUDA build of torch for the Thor, transformers (for `stt`), mujoco, claude-agent-sdk, and openai-codex for the Codex runtime | `$CAPRA_HOME/.venv` (`CAPRA_PY`) | **The repo has no installer for this venv.** Make it with Python 3.12, install torch for JetPack R38, then run `just groot-venv-deps` for the pure-Python dependencies. The facade, the deck, the device server, `stt` and the grasp lane run from it. |
| The DDS venv: `unitree_sdk2py` with `cyclonedds` 0.10.2 | `$CAPRA_HOME/.venv_dds` (`CAPRA_DDS_PY`) | Make a Python 3.12 venv, then `pip install -e <unitree_sdk2_python>` with `CYCLONEDDS_HOME=/usr/local`. The drive, the gripper services, the twin drive and the supervisor run under it. |
| The SLAM workspace: `livox_ros_driver2` and `arise_slam_mid360` (colcon) | `$CAPRA_HOME/SysNav` (`SYSNAV_ROOT`) | §3.3 |
| Neural text to speech for `say` (piper) | `$CAPRA_HOME/piper-venv`, `$CAPRA_HOME/piper/` (`CAPRA_PIPER_BIN`, `CAPRA_PIPER_MODEL`) | Optional. Without it, `say` uses the robot's own speech. |
| The `claude` CLI, logged in | `/home/unitree/.local/bin/claude` (`CAPRA_CLAUDE_CLI`) | The Claude Code installer. The deck's START TASK runs it. |
| The agent jail | the users `capra-agent` and others, `/srv/capra_agent` | §3.7 |
| The grasp lane (SAM and GraspGenX) | `~/.capra/venvs/`, `~/.capra/weights/` | §3.6 |
| The lidar mount numbers (height 1.24 m, roll +1.5°, pitch −6.3°, inverted) | the constants in `capra/nav/map/lidar_obstacles.py` | `docs/G1_PERCEPTION_RUNBOOK.md` §3 and §4. ALIGN FLOOR on the deck corrects the floor fit at each session. |

### 2.3 Accounts and keys

- **An account for the coding agent's model.** Log in the `claude` CLI on the Thor, or set up the
  Codex runtime (`docs/CODING_AGENT_COOKBOOK.md`). The jailed agent reaches the model API only through
  the proxy on `127.0.0.1:3128`.
- **The SONIC policy weights.** This repo does not ship them. `just groot-sonic-mirror` copies them
  into the deploy tree from a directory that you name with `CAPRA_SONIC_SRC`.

**CAUTION:** Never put a key, a wifi passphrase or the gate token into the repository. Keys stay on the
Thor (mode 600).

### 2.4 The Mac

```bash
git clone <this repo> Capra && cd Capra
just fly-sync                          # uv sync --extra dev --extra web --extra viz --extra bags --extra mcp
brew install just rsync                # macOS; `just` runs every recipe below
```

Set the environment variables if your Thor differs from the defaults:

```bash
export CAPRA_THOR_HOST=thor            # the ssh alias of the Thor
export CAPRA_THOR_IP=192.168.123.166   # its address on the robot LAN
export CAPRA_HOME=/home/unitree/capra  # its workspace root
```

`~/.ssh/config` needs the alias that every recipe uses, with key authentication. The recipes run in
BatchMode, so a password prompt reads as "the robot is down":

```
Host thor
    HostName 192.168.123.166
    User unitree
```

Check from the Mac: `just thor hostname` prints the Thor's hostname. `just thor '<cmd>'` runs a
command on the Thor. It **refuses** every command that can move the robot, with a deny list of SONIC
and `rt/lowcmd` writers. A person starts everything that can cause motion by hand.

---

## 3. Set up the Thor (one time)

Do the steps in this order. Skip a step if its check passes.

### 3.1 The mirror and the venvs

```bash
just groot-sync-all            # backends/g1_real, capra, backends/g1_mujoco, scripts, refs, the robot model
just groot-env                 # the camera and lidar venv
just groot-venv-deps           # the pure-Python dependencies of the runtime venv
```

After a code change, run `just groot-sync-all` again, then restart the units that carry that code:
`uv run python scripts/g1/stack_ctl.py restart <unit>`. `just groot-drift` tells you whether the robot
runs this checkout, and whether the processes restarted after the files landed.

### 3.2 SONIC, native

Follow `backends/g1_real/SONIC_NATIVE.md` from start to end. The short version:

```bash
# on the Thor: your own checkout of the deploy tree, at $CAPRA_SONIC_DEPLOY
# from the Mac:
CAPRA_SONIC_SRC=<dir with the policy's exported/ files> just groot-sonic-mirror
just groot-fix-rosdds          # the ROS CycloneDDS shadows unitree's; this filter is required
just groot-build-native        # builds target/release/g1_deploy_onnx_ref
just groot-dds-resolve         # must show unitree's libddsc under the sourced environment
```

### 3.3 The SLAM lane

Build `livox_ros_driver2` and `arise_slam_mid360` into a colcon workspace at `$CAPRA_HOME/SysNav`:

- Install glog, gflags, PCL, image_transport and cv_bridge from apt.
- Build Ceres with `-DUSE_CUDA=OFF`. Install Sophus, GTSAM and Livox-SDK2 to `/usr/local`.

At every start, the lane writes the lidar network config of this repo over the copy of the driver. So
the lidar address must be correct only in `backends/g1_real/slam/MID360_config_g1.json`.

Check: `just groot-up` (§5) prints `[wire] lidar: flowing` and `[wire] slam_pose: flowing`. To check
the loop closure, run `just groot-slam-pose`.

### 3.4 The head camera calibration

Follow `backends/g1_real/head_calib/README.md`. The device server reads
`~/.capra/head_oak_calib.json`. Without it, `point_to_3d` and the drawn jaws refuse, and `head_look`
still shows the picture.

### 3.5 The grippers

Follow `backends/g1_real/grippers/README.md`. In short:

1. Set the dongle serials on the Mac:
   `export CAPRA_GRIPPER_SERIAL_RIGHT=<serial> CAPRA_GRIPPER_SERIAL_LEFT=<serial>`. The installer
   runs under sudo and reads only these two variables.
2. Run `just groot-grippers-install` one time. It builds the CAN driver for the Thor's kernel and
   installs the udev rules that name the dongles `can_right` and `can_left`.
3. Check with `just groot-grippers`. This probe is read-only.

### 3.6 The grasp lane

Follow `docs/GRASP_PERCEPTION.md` §2. In short: `just groot-grasp-sync`, then
`just groot-grasp-install`, then `just groot-grasp-check`.

### 3.7 The agent jail and the agent runtime

Follow `docs/CODING_AGENT_COOKBOOK.md` §1. In short:

```bash
ssh -t <thor> 'sudo CAPRA_PY=<venv>/bin/python bash <repo>/scripts/g1/thor_agent_jail.sh'
just groot-agent-jail-probe bash
```

The jail script makes the jailed users, the seccomp exec wrapper, the per-user egress firewall and the
agent's workspace under `/srv/capra_agent`. `docs/CODING_AGENT.md` §3 explains the jail.

### 3.8 Preflight

```bash
just groot-preflight
```

The preflight script (`scripts/groot_preflight.sh`) is read-only. It checks these items:

- The robot LAN and ssh
- The SONIC binary and its assets
- The ROS-CycloneDDS filter
- The mirror and the venv imports
- The bound ports and their owners, and the live processes
- The 360 camera and the disk

It reports `READY` or
`NOT READY` with the reason. Run it at the start of every session.

---

## 4. Network

- **The robot LAN.** The Mac on `192.168.123.0/24` reaches the Thor at `$CAPRA_THOR_IP`. The deck is
  `http://<thor-ip>:8092`. This works with no wifi.
- **The wifi on the Thor** carries the traffic of the coding agent to its model API.
  **Lock the band** of the NetworkManager profile (`802-11-wireless.band bg`). Without the lock, the
  Realtek rtl8852ce driver can roam between the radios of an access point until the access point
  rejects it. A change to a wifi profile needs an interactive `sudo` on the Thor. The tools print the
  command and do not run it.
- **The wifi keeper.** Run `CAPRA_WIFI_PROFILE=<connection name> just groot-wifi-install` one time.
  It makes the profile retry forever, adds a polkit rule for the robot's user, and adds a one-minute
  cron that reconnects. `just groot-wifi-up` reconnects by hand. Without the keeper, the Thor can drop
  off the wifi after four failed associations.
- `just groot-network` prints the wifi facts (SSID, address, roam count), which deck URL this Mac can
  open, and the round trip from the Thor to the model API.
- `just groot-deck-open` waits until the deck answers, then opens a browser.

---

## 5. The bring-up at every session

The Thor reboots with the robot. After a power cycle, no unit runs. The bring-up is one command plus
three actions by a person.

1. **Power the robot on.** Wait until `ping <thor-ip>` answers.
2. **Put the X5 into Webcam mode.** Hold Mode until the screen says Webcam. The X5 leaves that mode
   when it sleeps or when its battery dies. The stack cannot do this for you.

   **CAUTION:** If the camera unit shows "started" but does not publish, the stack is not usable, but
   it looks healthy. `groot-up` checks for frames and prints `*** CAMERA NOT PUBLISHING` in that case.

3. Run `just groot-preflight`. It must report `READY`.
4. **Run `just groot-up`.** It does these steps in this order:
   - The gate token (`~/.capra/gate_token`, made once, mode 600)
   - The lidar reboot. This clears the error state after power-up
   - The supervisor
   - The SLAM lane. Then it checks that the lidar stream and the SLAM pose *flow*
   - The facade and `drive_motion`, restarted so that they carry the synced code
   - The camera unit, picked by USB id, and `stt`
   - The camera frame check
   - The read-only gripper probe
   - The deck (restarted)
   - The device unit: the coding agent's tools (`just groot-mode coding_agent`)
   - The network report

   It ends with the deck URL. `just groot-up none` stops before the device unit.
5. **Start SONIC yourself**, in a terminal on the Thor that you keep open. `just groot-sonic-cmd`
   prints the exact launch line. Wait for **`Init Done`**. This takes about 40 s. The first TensorRT build
   takes minutes. `just groot-preflight` now shows `5557 bound (SONIC state)`.
6. **WARNING:** The first time, have the robot supported or spotted.

   **On the deck:** press **1 · ARM**. **2 · LOAD** reads **LOADED ✓** once SONIC's state reaches the
   drive: the drive never loads SONIC itself. Then press **3 · START**. SONIC balance-stands the
   robot.
7. **Reset the map** when the robot stands: `just groot-slam-reset`. The map from the time when people
   handled the robot is wrong. Then walk the robot a short distance to refill the map.
8. **Align the floor**: press ALIGN FLOOR on the deck while the robot stands still on a clear floor.
9. Check the header of the deck: the MODE pill shows `coding_agent`, the battery, the LINK time.

For a grasp session, also start the head camera and the gripper service:
`docs/CODING_AGENT_COOKBOOK.md` §2.

---

## 6. Operate

`docs/CODING_AGENT_COOKBOOK.md` tells you how to run a task: START TASK on the deck, the cards, the
notes to the agent, the verdict at the end. The rules of the people at the robot are in
`refs/attendant_protocol.md`.

---

## 7. Recordings and replay

Press **REC** on the deck before a task. The deck records the session as an MCAP **bag** on the Thor
(`$CAPRA_ROOT/bags/deck-YYYYMMDD-HHMMSS.mcap`). The bag holds the camera frames, the lidar, the poses,
the proposals and cards, the agent's events (`/operator/events`) and the drive state.

The bag also holds the head camera while it publishes: `/camera/oak` (the original JPEG and its
metadata) and `/camera/oak_depth` (lossless uint16 depth with its colour frame). REC does not start the
head camera. Start `just groot-oak-up` (or `just groot-oak-up stereo`) first.

```bash
just groot-bags-pull                 # rsync new bags to ./bags/ on the Mac
just groot-tag <name>                # name the code version that ran
just groot-rerun                     # 3D view in Rerun (live)
```

The deck replays bags at `/bags/`: the frames, the map, the agent's rows and an evaluation. For
offline analysis, `scripts/eval/bag_eval.py` scores a bag and `capra/nav/offline/flightbag.py` reads it.

---

## 8. Shutdown

1. Finish the task, or press HALT. HALT sets ARM off.
2. **WARNING:** Have the robot supported or on its stand before you stop SONIC. Then stop SONIC in its
   terminal with `O` (damping) or with Ctrl-C. With `O`, the robot collapses if nothing supports it.
3. If you want the device unit off, run `just groot-mode none`.
4. Power the robot off. The Thor goes off with it. `just groot-up` starts everything again.

---

## 9. Problems and corrections

| Symptom | Cause and correction |
|---|---|
| `[up] *** CAMERA NOT PUBLISHING`, or every look fails with "no rgb360 frame" | The X5 is not in Webcam mode (USB id `2e1a:0005`). Wake it and hold Mode until the screen says Webcam. The `insta` unit polls USB every 10 s. |
| The lidar stream is silent after the bring-up | The lidar is in its error state after power-up. `groot-up` reboots it and retries once. If the stream stays silent, power-cycle the lidar. |
| `SLAM POSE SILENT after 30 s` | arise_slam does not register. The bridge relaunches it within about a minute. `just groot-slam-reset` restarts the lane. |
| SONIC crashes with `free(): invalid pointer` in `dds_create_writer` | The CycloneDDS of ROS shadows that of unitree. The deploy tree lost the filter (a fresh clone, a checkout or a stash). Run `just groot-fix-rosdds`. |
| `No such file or directory` for the SONIC binary | The deploy tree builds `g1_deploy_onnx_ref`. Check the branch and the build (`backends/g1_real/SONIC_NATIVE.md`). |
| The deck refuses GO: "not armed", "SONIC not started" or "a job is active" | Press ARM, then START. Wait for the job to end. |
| The MODE pill shows `platform` | The device unit does not run. Run `just groot-mode coding_agent`. |
| The MODE pill shows `MIXED` | A device server answers that the supervisor did not start, or it serves another toolset. Stop it where it was launched, then run `just groot-mode coding_agent`. |
| `listen` fails with "stt sidecar" | The `stt` unit does not run. Start it from the STACK tab or with `stack_ctl.py start stt`. |
| `just thor …` hangs | The Ethernet cable is not connected. The deck over the wifi still works. |
| Everything vanished after a reboot | Expected: the units die with the Thor. Run `just groot-up`, put the X5 into Webcam mode, start SONIC, then ARM and START. |
| A walk to a remembered spot fails, and the spot "is a wall" | People stood still long enough to enter the SLAM map as walls. Run `just groot-map-health`, then `just groot-slam-reset`. |
| `groot-up` says that a unit started, but the old code still serves | After a manual sync, run `uv run python scripts/g1/stack_ctl.py restart <unit>`. `just groot-drift` checks the result. |
| `just groot-bags-pull` fails on the macOS rsync (`--info=progress2`) | Use a plain `rsync -a <thor>:$CAPRA_ROOT/bags/<file> bags/`. |

The unit logs are on the Thor under `/tmp/capra-stack/<unit>.log`. A reboot deletes them. Example:
`just thor 'tail -n 40 /tmp/capra-stack/facade.log'`. The STACK tab of the deck shows the state of
each unit, and lets you start, stop and restart a unit and read its log.

---

## 10. Known limitations

- The drive logs nothing for `arm`, `disarm`, `stop` or job results. It logs only HALT and KILL.
- The drive's planner start sleeps 0.5 s inside the request handler. A concurrent stop can wait up to
  0.5 s at a chunk start.
- The small steps of the drive land within ±10 cm (the "arrived" tolerance is 0.10 m).
- SONIC relaxes the arms to its idle pose within about a second when no frames stream. A pose that
  must stay needs `hold=True` or the keep window of a chain (`refs/robot.md`).
- The SLAM global map does not clear cells that a beam passes through. A person who stood still can
  stay in the map as a wall until the next map reset.
- A supervised stop waits the unit's full stop grace even when the process ended earlier.

---

## 11. Reference

### Ports on the Thor

| Port | Owner | Purpose |
|---|---|---|
| 3128 | the API proxy | The jailed agent's only route to its model API |
| 5556 | the drive (PUB) | The planner frames to which SONIC subscribes |
| 5557 | SONIC (PUB) | The state of SONIC. The only port that proves that SONIC is up |
| 5560 / 5561 | `lidar` or `slamlane` (REP / PUB) | The lidar frames, `slam_pose`, `slam_map` |
| 5562 | the drive (REP) | The drive API (`arm`, `start`, `move_delta`, `follow_path`, `halt`) |
| 5564 | the supervisor (REP) | Start, stop and status of the units |
| 5565 / 5566 / 5568 | the facade | The plan PUB, the read-only probe REP, the nav ROUTER (write verbs, token-gated). The device server uses the facade's IPC socket. |
| 5570 / 5571 | the 360 camera unit (REP / PUB) | `rgb360` equirect JPEG |
| 5573 | the drive (PUB) | The body stream: 29 joints, the IMU and the odometry at 20 Hz |
| 5575 / 5576 | the right gripper service (REP / PUB) | Commands through the drive, and the telemetry |
| 5577 / 5578 | the left gripper service (REP / PUB) | Commands through the drive, and the telemetry |
| 5580 / 5581 | the device server | HTTP with the MCP mount at `/mcp`, and the `/operator/events` PUB |
| 5583 / 5584 / 5585 | the head camera unit | Colour PUB, REP, depth PUB (`oak_stereo` only) |
| 5586 | the head calibration web page | Only while `just groot-headcalib-web` runs |
| 5656 / 5657 / 5662 / 5673 | the twin | The sim SONIC's planner and state ports, the twin drive REP, the twin body PUB |
| 8092 | the deck | The deck web page |
| 8095 | `stt` | Speech to text for `listen` |

`docs/WIRE.md` is the normative map of these ports and their messages.

### Units

The units, with the pairs where only one of the two runs:

- `theta`, `insta`: the 360 camera (one of the two)
- `oak`, `oak_stereo`: the head camera (one of the two, on demand)
- `lidar`, `slamlane`: one of the two
- `facade`
- `drive`, `drive_motion`: one of the two
- `stt`
- `deck`
- `device`: the coding agent's tools. The only guarded unit: the supervisor refuses to stop it while
  a card is approved and runs
- `grippers`, `grippers_motion`, `grippers_left`, `grippers_left_motion`
- `sim_loop`, `drive_twin`: the twin (on demand)

Control: `uv run python scripts/g1/stack_ctl.py status|start|stop|restart|tail <unit…>`.

### Common recipes

| Recipe | What it does |
|---|---|
| `just groot-preflight` | The read-only readiness check |
| `just groot-up [none]` | The whole bring-up. It ends with the device unit |
| `just groot-mode coding_agent \| none` | Start or stop the device unit |
| `just groot-network` | The wifi, the deck URL, the model API round trip |
| `just groot-deck-open` | Open the deck when it answers |
| `just groot-slam-reset` | A new map, and everything built on it, from scratch |
| `just groot-map-health` | Show whether people turn into walls in the map |
| `just groot-bags-pull`, `just groot-rerun` | The recordings, and the live 3D view |
| `just groot-sync-all`, `just groot-drift` | Code to the robot, and the proof that it runs |
| `just groot-fix-rosdds`, `just groot-build-native`, `just groot-dds-resolve` | SONIC |
| `just thor '<cmd>'`, `just thor-status` | A look at the Thor |

### Where to read next

- `docs/CODING_AGENT_COOKBOOK.md`: run a task with the coding agent.
- `docs/CODING_AGENT.md`: the design of the coding-agent mode and its jail.
- `docs/WIRE.md`: the normative port and topic map. Change a format there first.
- `docs/G1_PERCEPTION_RUNBOOK.md`: the lidar lane, the mount numbers, the floor alignment.
- `docs/G1_PLANNER.md`: the local planner.
- `docs/GRASP_PERCEPTION.md`: the grasp lane.
- `backends/g1_real/SONIC_NATIVE.md`: SONIC on the Thor.
- `backends/g1_real/README.md`: the layout of what runs on the Thor.
- `docs/TESTING.md`: the test suite.
