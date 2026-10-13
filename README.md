# Capra: a coding agent that operates a Unitree G1 humanoid

Capra is a platform on which a coding agent operates a real humanoid robot. The agent (Claude Code, or
Codex) runs jailed on the robot's computer, a Jetson AGX Thor. It reads the raw sensors and writes its
own code against a small set of tools: look, walk, move the arms and the grippers, grasp, speak,
listen. It cannot move the robot by itself. Every motion is a **card** that a person approves on a
web page (the deck). SONIC, the whole-body controller of the GR00T-WholeBodyControl project, keeps the
robot balanced and makes it walk.

**WARNING:** A humanoid robot falls when its controller stops. No software in this repository is an
emergency stop. The robot's own wireless remote is the emergency stop. A session needs two people:
the **attendant** at the robot with the remote, and the **operator** at the deck. Read
`docs/DEPLOYMENT_G1_THOR.md` §1 (the safety model) before you power the robot on.

## How it works

```
 the Mac (operator)                 the Thor (on the robot)
 ──────────────────                 ─────────────────────────────────────────────────────────────
 browser ── deck :8092 ───────────▶ deck        task card, cards with GO / DENY, HALT, KILL, REC
                                      │
                                      ▼ START TASK
                                    agent harness (Claude Agent SDK, or Codex) ── the agent's Bash
                                      │                                           runs as a jailed
                                      ▼ MCP / HTTP                                user
                                    device server :5580   17 tools (26 with the twin)
                                      │ proposals only
                                      ▼
                                    facade                terrain map, planner, cards, token gate
                                      │ after a person's GO
                                      ▼
                                    drive :5562  ───────▶ SONIC (a person starts it) ──▶ the robot
                                      ▲
 sensors ─────────────────────────────┘ lidar + SLAM, the 360 camera, the head camera, the grippers
```

- **The device server** serves the agent's 17 tools. To look: `state`, `observe`, `pano`,
  `head_look`, `point_to_3d`. To move: `goto`, `walk`, `nudge`, `upper_body`, `gripper`. To grasp:
  `grasp_look`, `grasp_plan`, `grasp_post`. To talk and stop: `say`, `listen`, `halt`, `escalate`.
  Nine `twin_*` tools join them when the physics twin runs. A motion tool returns after the card
  ends, with the outcome.
- **The facade** turns a motion request into a plan on the lidar terrain map, checks it, and raises
  the card on the deck. Only a person's GO, with the gate token, makes it move.
- **The drive** is the only path to motion. It speaks to SONIC, reads the remote, and enforces the
  stop tiers and the battery floor.
- **The agent jail**: the agent's commands run as a separate UNIX user under a seccomp wrapper and a
  per-user firewall. The firewall lets it reach only two loopback ports: the device server and a
  proxy to its model API.
- **The physics twin**: a MuJoCo copy of the robot with its own SONIC runs beside the real robot on
  the Thor. The agent can rehearse a motion in it before it proposes the motion.

## Hardware

- A Unitree G1 EDU humanoid with a Jetson AGX Thor (Ubuntu 24.04, JetPack R38)
- A Livox Mid-360 lidar on the mast
- An Insta360 X5 (or a Ricoh Theta X) 360 camera on the mast
- An OAK-D-W stereo camera on the head
- Two YAM linear-rail grippers on CAN, through CANable dongles
- The Unitree wireless remote
- A Mac (or another computer) on the robot's wired switch

## Install

On the Mac:

```bash
git clone <this repo> Capra && cd Capra
just fly-sync          # the uv venv with every extra (dev, web, viz, bags, mcp)
just install-g1        # the robot model assets (GR00T's g1 and Menagerie's unitree_g1)
just test              # the unit suite, no robot needed
```

The Thor needs a one-time setup: the venvs, SONIC built natively, the SLAM workspace, the gripper
driver, the head camera calibration, the grasp models and the agent jail. Follow
`docs/DEPLOYMENT_G1_THOR.md` §2 and §3.

## Bring-up

```bash
just groot-preflight   # the read-only readiness check
just groot-up          # the platform, then the device server
```

Then start SONIC on the Thor in a terminal of your own (`just groot-sonic-cmd` prints the line). Open
the deck at `http://<thor-ip>:8092/` and press ARM. Press START once LOAD reads LOADED ✓. `docs/DEPLOYMENT_G1_THOR.md` §5
has every step.

## Run a task

Type the task on the deck and press START TASK. The agent reads its references, looks, and proposes
cards. Hold GO on a card to let it move, or DENY it with a reason. When the agent declares the task
done, give the verdict. `docs/CODING_AGENT_COOKBOOK.md` has the details, including a fetch task with
the grippers.

## Safety rules

- A person starts SONIC. Nothing in the stack can start it, or end its process. KILL only sends
  it a stop command.
- Motion needs the motion-permitted drive unit, ARM on at the deck, and a person's GO on each card.
- HALT is one press and is never locked. On the remote, X is HALT and Select is KILL.
- KILL cuts the controller, and the robot falls. Support the robot before you use it.
- At 20 % battery, the drive refuses all motion until a fresh pack reads 30 %.
- The in-flight guard is off. Nothing automatic stops the robot for a person who steps in its path.
- Never run `just groot-up` or restart the drive while the grippers hold something.
- Never commit a key, a token or a wifi passphrase. They live on the Thor, mode 600.

## Layout

| Path | What |
|---|---|
| `capra/device/` | The device server: the agent's tools, the head camera, the grasp lane, the twin tools |
| `capra/web/` | The deck (`g1_real_viewer.py`, `static/g1_agent_deck.html`) and the bag replay at `/bags/` |
| `capra/nav/` | The terrain map, the planners, the frames, the bag reader |
| `capra/sensors/`, `capra/twin/`, `capra/eval/` | The head camera geometry and calibration, the camera and lidar geometry, the offline bag scoring |
| `backends/g1_real/` | What runs on the Thor: the supervisor, the drive (`sonic/`), the sensor streams, the SLAM lane, the grippers, the head calibration, the grasp tools |
| `backends/g1_mujoco/` | The facade (`nav_facade.py`), the joint map, and the robot model assets |
| `scripts/` | The installers, the tools on the Thor, the agent harness, the bag tools (`scripts/README.md`) |
| `refs/` | What the coding agent reads at the start of every task: the safety facts, the robot, the sensors, the frames, the grasp and contact procedures |
| `just/`, `justfile` | The recipes. `just --list` shows them all |
| `docs/` | The documents listed below |
| `tests/` | The unit suite (`docs/TESTING.md`) |

## Documents

- `docs/DEPLOYMENT_G1_THOR.md`: the safety model, the one-time setup, the bring-up, the network, the
  ports, the troubleshooting.
- `docs/CODING_AGENT_COOKBOOK.md`: run a task, the deck, the Codex runtime, the twin, a fetch task.
- `docs/CODING_AGENT.md`: the design of the coding-agent mode and its jail.
- `docs/WIRE.md`: the normative map of the ports and the messages.
- `docs/GRASP_PERCEPTION.md`: the grasp lane (SAM and GraspGenX).
- `docs/G1_PLANNER.md`: the local planner.
- `docs/G1_PERCEPTION_RUNBOOK.md`: the lidar lane and the floor alignment.
- `docs/TESTING.md`: the test suite.
- `backends/g1_real/SONIC_NATIVE.md`: SONIC built and run natively on the Thor.

## Terms

- **the robot**: the Unitree G1 EDU.
- **the Thor**: the Jetson AGX Thor on the robot's back.
- **the Mac**: the operator's computer, which holds this repo and runs `just`.
- **the deck**: the web page that the Thor serves on port 8092.
- **the operator**: the person at the deck. **The attendant**: the person at the robot with the
  remote.
- **a unit**: one program in the supervisor's allowlist (`backends/g1_real/stack_supervisor.py`).
- **the drive**: the SONIC drive server (unit `drive_motion`), the only path to motion.
- **the facade**: the navigation and motion authority (`backends/g1_mujoco/nav_facade.py`).
- **the device server**: unit `device`, the coding agent's tools.
- **a card**: a motion proposal on the deck that waits for GO or DENY.
- **ARM**: the deck control that permits motion.
- **the jaws**: the opening of a gripper, in mm. The jaws rest at 26 mm.
- **the twin**: the MuJoCo physics twin on the Thor.
- **the battery floor**: 20 % state of charge, at which the drive refuses motion until 30 %.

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
