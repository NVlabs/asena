# Coding agent: the operator's cookbook

This document tells you how to run the coding agent on the robot (a Unitree G1 EDU). The coding agent
(after this: the agent) runs jailed on the Thor. The raw sensors go in, and cards come out. A person
at the deck approves every motion. The design is in `docs/CODING_AGENT.md`. The one-time setup of the
Thor and the bring-up are in `docs/DEPLOYMENT_G1_THOR.md`.

These safety rules never change:

- A person starts SONIC in a terminal of their own.
- Motion needs the motion-permitted drive unit AND ARM on at the deck AND a GO for each card.
- HALT is one press. HALT is never locked.
- There is no automatic approval: every card waits for a person's GO.
- The agent's Bash runs as the jailed user.

## 0. What runs where

| Piece | Where | How |
|---|---|---|
| The supervisor (the unit launch authority) | the Thor, tmux `stacksup`, :5564 | `just groot-svc-stack`. `groot-up` starts it |
| The lidar, the SLAM lane, the 360 camera unit, the facade (probe :5566, IPC main socket), the drive (:5562), `stt` (:8095), the `deck` unit (:8092) | units on the Thor | `just groot-up` |
| The device server, toolset **`raw`** (:5580 HTTP and MCP, :5581 events PUB) | the Thor, unit `device` | `just groot-up` (its last step), or `just groot-mode coding_agent` |
| The agent harness (the Agent SDK plus the `claude` CLI), as the operator's user `unitree` | the Thor, a detached process | START TASK on the deck, or `run_agent.py --detach …` (§4) |
| The agent's Bash | the Thor, as the user `capra-agent` (the jail) | the agent harness runs each command through `sudo -n` |
| The workspace, the scratch and the transcripts | the Thor, `/srv/capra_agent/` | a shared root, setgid `capra` |
| The deck | the `deck` unit on the robot | `http://<thor-ip>:8092/` (the same page is at `/agent`) |
| The head camera units `oak` / `oak_stereo`, on demand, not in `groot-up` | units on the Thor, :5583 colour, :5585 depth, :5584 REP | `just groot-oak-up color\|stereo` (the mode is a positional word, §7), or the deck's STACK tab. Stop: `just groot-oak-stop` |
| The head camera calibration | the Thor, `~/.capra/head_oak_calib.json` | `just groot-headcalib-install <left> <right>` with both arms. `--one-arm` records it as not cross-checked. Revoke: `just groot-headcalib-revoke` |
| The Mac | the operator's computer, on the robot LAN | the `just …` recipes, this repo |

## 1. One-time setup per Thor (repeat after a reimage)

1. Run `just groot-sync-all`. It syncs the code, the refs, the scripts (with `scripts/coding_agent`)
   and the robot model with the YAM grippers.
2. Make sure that the runtime venv (`CAPRA_PY`, default `$CAPRA_HOME/.venv`) has `mujoco` and
   `claude-agent-sdk`:
   `just thor '$CAPRA_HOME/.venv/bin/python -m pip install mujoco claude-agent-sdk'`.
3. Make sure that the `claude` CLI is at `~/.local/bin/claude` (`CAPRA_CLAUDE_CLI`) and that it has a
   login. Check with `just thor '~/.local/bin/claude --version'`.
4. A person runs the jail script as root. The script is idempotent. It prints PASS or FAIL for its
   hostile checks, and it refuses to approve a jail that leaks:

   ```
   ssh -t <thor> 'sudo CAPRA_PY=<venv>/bin/python bash <repo>/scripts/g1/thor_agent_jail.sh'
   ```

   Run the script from its path on the Thor, with `ssh -t`. With the script on stdin, sudo has no
   terminal to ask on. `just groot-agent-jail-probe bash` runs the hostile probe again later.

   The probe also reads the usbfs node of the head camera. While `just groot-udev` keeps MODE 0666 for
   the vendor id 03e7, that node prints as `KNOWN OPEN, not failed`. `OAK_0666_PENDING` in the probe
   holds that exception. Any other writable road to the head camera prints OPEN and fails.

## 2. Every session: start the platform

1. Start the robot and the Thor:
   1. Power the robot on.
   2. Put the 360 camera (an Insta360 X5) in **webcam mode**: hold Mode until the screen says
      Webcam. The camera goes to sleep by itself.
   3. Check that the Thor is up: `just thor-status`.
2. Sync the changes since the last session: `just groot-sync-all`. The sync is fast after the
   first run.
3. Start the platform: `just groot-up none`. The recipe takes the mode as a positional word, and it
   also strips a `mode=` prefix, so both spellings work (§7). The recipe does these things:
   - It reboots the lidar.
   - It starts the supervisor.
   - It starts the SLAM lane, and checks that the lidar data and the SLAM pose flow.
   - It starts the facade.
   - It starts the **motion-permitted drive unit, with ARM off**.
   - It starts the 360 camera unit, `stt` and the `deck` unit.
   - It prints the gate token one time. The deck asks for the token the first time you press ARM
     or send a GO.

   **Note:** `*** CAMERA NOT PUBLISHING` means that the 360 camera went to sleep. Wake it. The
   360 camera unit polls USB again every 10 s.
4. Start the operator mode: `just groot-mode coding_agent`. Expect
   `device serves raw+twin 26 tools`, then `mode: coding_agent`. The 26 tools are the 17 tools of
   the toolset `raw` plus the 9 twin verbs. The unit passes the twin flags. `raw 17 tools` means that
   the unit started without them. The device server beacons its mode to the facade every 30 s, and
   the MODE pill on the deck turns green. (`just groot-up` without `none` does steps 3 and 4 in one
   command.)

4b. For a grasp task, also do these sub-steps:

   1. Start the head camera unit: `just groot-oak-up stereo` (or `color`). The word is positional.
   2. Check that the deck's STACK tab shows the unit up.

   **Note:** Without an installed calibration, the agent's `point_to_3d` and every jaw drawing
   refuse. `head_look` still shows the picture. The card carries the grasp line but no head
   camera picture.

   3. Before you start the gripper service, run the read-only probe `just groot-grippers`.
      `groot-up` also runs it. The probe checks that no other software holds the dongles. A
      `yam_gripper_server` unit and timer must be inactive. The dongle serials must appear only in
      the Capra rule file `90-capra-grippers.rules`.

   **WARNING:** If the probe shows a `***`, do not power the grippers and do not start the service
   until you resolve the cause.

   4. Start the gripper service: `just groot-gripper-service motion`. It starts the
      `grippers_motion` unit, one process on the CAN bus of the right gripper
      (`just groot-gripper-service motion left` starts the left one). The drive is the gateway of
      the service (`--grippers right,left` on both drive units).

   **WARNING:** Make sure that the space between the jaws is clear before you home them. The jaws
   sweep to the open stop.

   5. Home the jaws one time per session: `just groot-gripper home`.

   **Note:** The gripper units are NOT in `groot-up`. You start them by hand. Step 4b of `groot-up`
   is only the read-only probe. The probe reports the gripper as busy while the service holds it.
   That is the lock, not a fault.

   Until the service runs with homed jaws, the agent's standalone `gripper` `open` and `close`
   refuse before any card. The refusal comes from the drive's snapshot: `not running` /
   `not answering`, `not homed — the person homes it each session`, a latched FAULT, or a close
   over a hold. The exception: a `release` is proposed even unhomed, because an open is always
   allowed. The preflight refuses a `release` only for a silent or absent service, or for a FAULT.

   The jaw stages of a chain get NO such preflight. The chain reaches its jaw stage, and the
   service refuses at that GO. The outcome of the stage says so, and the chain ends. The kept arm
   stays out until its keep window runs out. The gripper row of the deck reads `R: not on drive` /
   `R OFF not homed`.

   6. At the end of the session, run `just groot-gripper-service-stop`.

5. Open the deck's page on the Mac: `http://<thor-ip>:8092/` over the robot LAN. `just
   groot-deck-open` waits until the deck answers and opens it. The `deck` unit binds every
   interface, so the Thor's wifi address shows the same deck.
6. **Start the recording (a bag) before the task**: press REC on the rail of the deck. To stop the
   recording, you need the gate token. The recording carries every wire topic, plus the agent's
   task, words, tool calls, artifacts with inline images, verdict and reflection.

## 3. Motion or no motion

- For a perception-only task, leave **ARM off**. The drive refuses every GO.
- For a task with motion (the robot stands up and moves):

  **WARNING:** The first time, the robot must be on the rope.

  1. A person starts SONIC in a terminal of their own (`backends/g1_real/SONIC_NATIVE.md`).
  2. Walk the **power chain** on the rail of the deck. First press **1 · ARM**. The button
     **2 · LOAD** reads **LOADED ✓** once SONIC's state reaches the drive: the drive never loads
     SONIC itself. Then press **3 · START**. The robot stands under the balance controller. Each button asks for the gate
     token one time per browser session.
  3. Motion then happens only per card: the agent proposes a card, and you hold GO for about
     250 ms, until the button says "GO sent".
  4. DENY needs a reason. The reason is what the agent learns from.

  While the robot is up, the power chain locks itself. The lock protects a standing robot against
  a stray click that sets ARM off. The 🔒 button unlocks the chain for 10 s. HALT and KILL are
  never locked.

  The stop controls:
  - HALT stops everything and releases any held arm pose. On HALT, the jaws freeze and keep holding.
  - KILL (two taps) cuts control. The robot sits or sags. KILL makes the jaws limp, and they drop
    what they hold.
  - RELEASE R opens the right jaws: one tap, no token, never locked. It frees a pinched finger.

  **WARNING:** All of these controls reach the jaws THROUGH the drive. With the drive down or
  restarting, the remote's X and Select, HALT, KILL and RELEASE R do nothing to the jaws. A hold
  has no deadman. Never run `groot-up` or relaunch `drive_motion` while the jaws hold an object.
  Step 4 of `groot-up` restarts `drive_motion`, and so does the STACK tab.

  The fallback is `just groot-gripper kill` (limp) or `just groot-gripper release` over ssh. Both
  go straight to the service and need no token. Add `left` for the left gripper.
- The telemetry-only unit `drive` exists for dry runs. It refuses motion with ARM on or off. Start
  it with `uv run python scripts/g1/stack_ctl.py start drive`. Go back with `start drive_motion`.

## 4. Start a task

**From the deck.** With no task open, the task card shows a text box and **START TASK**.

1. Write the task in the words you use to brief a person.
2. Say whether you allow motion.
3. Pick the runtime (`claude`, the default, or `codex`, §4b).
4. Press START. The deck asks for the gate token one time.

The `deck` unit on the robot starts the agent harness detached and jailed, exactly as the command
below does.

While a task runs, the card shows a message box. **SEND** posts a note to the agent. The recording
keeps the note. The note interrupts the agent's current step, and the agent reads your words at its
next step. HALT remains the stop. A note is only words.

**From the Mac.** `just thor` refuses motion-capable command lines. This command line has none:

```
just thor 'cd $CAPRA_ROOT && PYTHONPATH=. \
  $CAPRA_HOME/.venv/bin/python scripts/coding_agent/run_agent.py --detach \
  --root /srv/capra_agent --jail-user capra-agent --jail-group capra \
  --python-bin $CAPRA_HOME/.venv/bin/python \
  --cli-path /home/unitree/.local/bin/claude \
  --task "…the task, in the words you would say to a person…"'
```

The defaults: the model `claude-fable-5-1`, effort max, up to 2000 turns, and a 900 s wait for your
verdict. The command prints the pid of the detached process. The log is
`/srv/capra_agent/run_agent.log`. The transcript is `/srv/capra_agent/transcripts/<task_id>.md`. The
agent's files are in `/srv/capra_agent/scratch/<task_id>/`. Run one task at a time: there is one
device server and one task card.

The agent reads the refs first. Then it looks. Then it proposes.

**Resume a stopped task.** Run the same command with `--resume <task id>` in place of `--task`. The
task text and the SDK session id are saved under `transcripts/`. The resumed task has the same
scratch, the same jail and the intact context. The agent is told that a tool call in flight can be
incomplete. The deck does not offer resume.

## 4b. The Codex runtime: the same task with a different model

One-time setup per Thor:

1. Install the SDK: `just thor '$CAPRA_HOME/.venv/bin/python -m pip install openai-codex'`. The SDK
   brings its own runtime (`openai-codex-cli-bin`). It needs no node.
2. Optional: put a newer Codex CLI in the venv. The CLI on PyPI can lag the release train. Download
   the npm platform package `@openai/codex` for `linux-arm64` on the Mac. Then rsync its
   `package/vendor/aarch64-unknown-linux-musl/` INTO the venv root: `bin/codex`,
   `bin/codex-code-mode-host`, `codex-path/rg`, `codex-resources/`, `codex-package.json`. The venv
   needs the whole layout. The bare release binary alone fails every tool call with
   "codex-code-mode-host is missing". An unset `--codex-bin` means `<venv>/bin/codex` when it is
   present, else the bundled one.
3. Run the jail script again as root. It opens the proxy port and creates
   `/srv/capra_agent/codex_home`.
4. Log the jailed user in one time (`scripts/coding_agent/codex_jail_login.sh` does these steps):
   1. Start the proxy as `unitree`: `systemd-run --user --unit capra-api-proxy <venv python> scripts/coding_agent/api_proxy.py`.
   2. Run `codex login --device-auth` as `capra-agent` with `CODEX_HOME=/srv/capra_agent/codex_home`
      and `HTTPS_PROXY=http://127.0.0.1:3128`.
   3. Open the printed URL on the Mac and enter the code. `auth.json` lands in the Codex home.
   4. Stop the proxy unit.

Start a task:

```
just thor 'cd $CAPRA_ROOT && PYTHONPATH=. \
  $CAPRA_HOME/.venv/bin/python scripts/coding_agent/run_agent_codex.py --detach \
  --root /srv/capra_agent --jail-user capra-agent --jail-group capra \
  --model gpt-6-astra --effort xhigh --api-proxy auto --task "…the task…"'
```

`--api-proxy auto` starts the allow-listed model-API proxy on 127.0.0.1:3128. The proxy is the only
road out for the jailed user. Without it, the jail drops every packet.

The deck's START TASK does the same when its runtime select says `codex`. If the SDK or the runtime
is missing, the deck refuses before the detach and shows the reason. If the agent harness dies in its
first seconds, the launch fails. One cause: an earlier agent harness, still in its reflection, holds
the proxy port.

The log is `/srv/capra_agent/run_agent_codex.log`. The transcript is `transcripts/<task>.md` as
before. The thread id is in `transcripts/<task>.codex_thread`, and `--resume <task>` reopens it.

A dry run on the Mac needs no jail and no robot. Its sandbox is the scratch. Run
`python scripts/coding_agent/run_agent_codex.py --root <dir> --device http://127.0.0.1:5580 --task "…"`
against a local `python -m capra.device.server --toolset raw`.

## 4c. The physics twin on the Thor: the agent's experiment room beside the robot

The twin is the upstream MuJoCo simulation loop plus the robot's OWN SONIC in `sim` mode. Both run on
the Thor's loopback, BESIDE the real world. The twin drive has ports of its own: REP :5662, planner
:5656, SONIC state :5657, body :5673. The real drive keeps 5562.

The scene is a pool of 8 fixed and 8 free boxes that the agent edits at run time. The scene starts as
a box task: a table and an upright carton, one step in front of the robot.

The agent's toolset gains the twin verbs: `twin_scene`, `twin_scene_get`, `twin_move`,
`twin_remove`, `twin_reset`, `twin_body`, `twin_upper_body`, `twin_nudge`, `twin_view`. Rehearsals
run without a card. The real proposal keeps its gate.

```bash
just groot-twin-install         # one time: the GR00T-WholeBodyControl checkout and the sim venv
just groot-twin-status          # checkout · venv · scene · units · sim state · twin drive
just groot-twin-up              # sim_loop + drive_twin; the real drive, deck and stack untouched
```

Then do these three steps yourself, in this order:

1. Start SONIC in `sim` mode on the TWIN's ports, in a terminal of your own. This is the robot launch
   line (`just groot-sonic-cmd`) with `sim` in place of `real`, PLUS the two port flags
   `--zmq-port 5656 --zmq-out-port 5657`.

   **CAUTION:** Without the two port flags, SONIC subscribes to the REAL drive's port 5556.

   Wait for `Init Done`. The simulated robot hangs from the virtual band until step 3.
2. Run `just groot-twin-arm`. It sets ARM on and starts the twin drive. This is your act, like ARM
   and then START on the deck. While a SONIC with a real interface sits on port 5656, the recipe
   refuses to run.
3. Run `just groot-twin-ctl drop`. It drops the band. The simulated robot lands and stands.

If you doubt the isolation, run the isolation proof. It uses subscribers only, three seconds per
interface:

```bash
just groot-twin-isolation       # sim-only topic silent on the wire, robot-only topic silent on loopback
```

The scene, from the Mac:

```bash
just groot-twin-ctl scene                        # every object, body and world frame, the robot, free slots
just groot-twin-set objects.json [--add]         # place objects from a JSON list
just groot-twin-ctl move crate --pos 0.5 0.4 1.3 # re-place (free objects fall from there)
just groot-twin-ctl remove crate · clear · scene-reset
just groot-twin-ctl body carton                  # pose from the physics
just groot-twin-scene --mass 2.0                 # a new world file (needs a sim_loop restart)
just groot-twin-view third                       # a rendered frame: third · front · side · top · head
```

Stop the twin with `just groot-twin-down`. The real world stays untouched.

**Note:** The log of the simulation loop shows one `[ChannelFactory] create domain error` at the
start. Upstream initialises the DDS factory twice in one process, and the first one took. It is
harmless. The twin drive reads its odometry from the simulation
(`drive_ctl.py status --drive tcp://<thor>:5662`).

## 4d. A fetch task (the agent's procedure: `refs/robot/grasp/README.md`)

Every stage of every try is a card. The jaws move only on a card or on your RELEASE. The agent can
plan a grasp with the grasp lane (`grasp_look`, `grasp_plan`, `grasp_post`, `docs/GRASP_PERCEPTION.md`)
or build the chains by hand. The cards below are the chains built by hand.

**Set-up.**

1. Do §2 with BOTH parts of step 4b. Start the head camera (`groot-oak-up stereo`) with the head
   camera calibration installed. Start the gripper service and home the jaws
   (`groot-gripper-service motion`, `groot-gripper home`). Without the calibration, the card carries
   the grasp line but no picture, and `point_to_3d` refuses.
2. Put a snack bag on a counter at 0.85 m to 0.95 m. A light box also works. The body of the bag
   must be at least 0.20 m in from the edge. The robot's toes end 0.14 m in front of its centre. Put
   nothing else on the counter.
3. Have a person ready to receive the bag. The person stands 2 m to 4 m away, where the robot can
   walk.
4. Park the robot 1 m to 2 m from the counter, with its front approximately toward the counter.
   Reset SLAM after the stand-up.
5. Open the homed jaws: `just groot-gripper open`. A close from fully open takes seconds and uses up
   the keep window.
6. Permit motion with ARM on (§3).
7. Stand where YOU see the jaws and the bag.

**The task text** (fill in the bag and the person):

```
On the counter ahead of you there is a bag of chips, near the middle. Walk up to it, pick it up
with your right gripper and bring it to me — I am standing behind you, to your left — then hand it
over. Before you reach, say what you see and where the jaws will close. After every card write
into your notes what you measured — where the grip landed, what the jaws read, whether the bag
moved — and change ONE thing between tries. You have 4 tries. Motion is allowed.
```

**The cards, in order.**

1. WALK legs to the standing spot: one card per leg of up to 2 m.
2. Perhaps a **SIDESTEP 0.20 m to the robot's LEFT**, with the heading held. The map's memory
   supplies the strip beside the robot, and the card counts the unseen cells. Look at the floor by
   that foot yourself.
3. Chain A, three cards on ONE slot:
   - **REACH 1/3**: the grasp line first, then the HEAD CAM pane with the planned jaws drawn over
     the live frame. GO when the picture agrees with the plan.
   - **CLOSE 2/3**: the card comes up as soon as the reach ends, and the drive KEEPS the arm where
     it stopped. The card counts down. The drive keeps a stage's final pose for the window that the
     facade asks for: `STAGE_KEEP_S`, 30 s, clamped to the drive's cap `UB_KEEP_MAX_S`, 30 s.
     There is one window per arm stage, from the end of its play. The GO on CLOSE and the GO on
     LIFT both fall inside this window, with the close itself in between.
   - **LIFT 3/3**: the card comes up when the jaws stop. The card shows
     `gripper right HOLDING 36 mm`, or EMPTY if the jaws closed on nothing. The chain goes on, and
     the agent reads the result.

   **CAUTION:** GO promptly, because nothing covers the bag. If the keep window runs out first, the
   card that waits turns to denied with
   `keep window expired (30 s) — the arm relaxed to SONIC's idle; the chain ended at CLOSE 2/3`.
   The arm relaxes. If the jaws are still open around the bag, the arm drags the bag.

   **CAUTION:** After a DENY, move the bag clear of the jaws before the window runs out. A DENY ends
   the chain but NOT the keep window. Only a stop tier, the next arm stage, the chain's own release
   or the end of the window ends the keep window. After a DENY, the arm stays out and still relaxes
   when the window runs out.

4. WALK legs with the bag. The gripper row of the status panel reads
   `R HOLDING 36 mm · 0.50 Nm cmd · 0.46 meas`. The cards read `carrying: right HOLDING 36 mm`. If
   the agent asked `hold=True`, the arm re-tucks to the lift pose at every leg.
5. Chain B, two cards:
   - **PRESENT 1/2**: the saved `present_right`. The right hand goes out in front at shoulder
     height, and the jaws hold the bag on a diagonal. The arm stays out while the RELEASE card
     waits. If you DENY the RELEASE card, the arm stays out until the window runs out.
   - **RELEASE 2/2 · open the right gripper**. GO only when the person holds the bag. After it, the
     keep window ends and the arm relaxes on its own.

**What you do.**

- GO when the HEAD CAM pane shows the jaws where the card says. If the pane does not draw the jaws,
  the caption says why. The reasons: the body moved since the card, there is no live frame, or the
  calibration changed.
- If the picture and the plan disagree, DENY with the reason. Example: "the jaws close on the
  seal, not on the body". That sentence is the agent's next measurement.
- Watch the countdown on CLOSE and LIFT.
- HALT if the jaws continue to close on a finger, or if the bag tears. The jaws FREEZE where they
  are. A hold keeps its grip and never gets tighter. The chain ends. **RELEASE R** then opens the
  jaws.
- Take the bag before you GO on RELEASE.
- Between tries, the agent reads its record and changes one thing. If two tries look alike, SEND it
  a note.

**RELEASE R.** RELEASE R is the button on the rail beside HALT: one tap, no token, never locked. It
opens the RIGHT jaws fully, and the jaws drop what they hold. RELEASE R is the deck's only way to
open the jaws without a card. `just groot-gripper release [left]` over ssh is the other way, and the
only one for the left gripper.

HALT and STOP freeze the jaws, and a hold keeps its grip. KILL makes the jaws limp.

**WARNING:** The deck's buttons and the remote reach the jaws through the drive. With the drive down
or restarting, nothing reaches the jaws, and a hold has no deadman. Never run `groot-up` or relaunch
`drive_motion` while the jaws hold an object. The fallback is `just groot-gripper kill`
(limp) or `just groot-gripper release` over ssh (§3).

**A task ending while holding.** The agent can declare the task done while the jaws are HOLDING.
The agent has the instruction to say so and to leave the object to you. While the agent harness
waits for the verdict, the agent is idle. During the reflection, every motion tool is refused, the
jaws included. Then only the deck's RELEASE R (or `just groot-gripper release`) opens the jaws.

1. Take the object first.
2. Then release.

**The record.** Press REC before the task. `/drive/state` (2 Hz) carries the phase and the keep time
of the arm job, and the gripper telemetry. `/nav/proposal` carries every stage card as it flips. The
per-stage plays of the chain land in the scratch: `upper_body_HHMMSS.json` under the agent's
`record_dir`, with one block per arm stage under `stages`.

**The first grasp session, in order.** Each step is a gate for the next:

1. The bring-up and the stop tiers on the gantry, with nothing in the jaws.

   **WARNING:** Never run `groot-up` or relaunch `drive_motion` while the jaws hold an object
   (§3).

   1. Run `just groot-sync-all`, then `just groot-drift`. Do not use `groot-sync` alone: it ships
      only `backends/g1_real/`. The facade's stage chain, the device verbs, the deck, the agent
      harness and the YAM model live in other trees.
   2. Run `groot-up none` and `groot-mode coding_agent` (§2).
   3. Start the gripper service, then run `home`.
   4. Run the jail self-test again. It is the jail script's step 9 (AF_CAN, the facade/drive/lidar
      ports and the right gripper service's port :5575 refused). The gripper-port line counts only if
      the operator reaches the port first. With the service down it prints SKIP (untested), never
      PASS. For this reason, run the self-test after `home`.
   5. Test the standalone gripper cards: open, close, release.
   6. Test HALT (the jaws freeze and keep a hold), STOP, RELEASE R and KILL (limp, on the gantry
      only).
   7. Check that `/drive/state` in the recording shows every transition.

2. The head camera calibration: compare the card's projected grip against the imaged jaws at five
   guided poses. Measure the pointing sigma.
3. The keep window: hold three reach poses while the robot stands, for 5, 10 and 15 s, under a real
   card wait. Measure the heading drift and the stance motion (≤ 5°). A shorter window needs only the
   drive's cap `UB_KEEP_MAX_S` (in the profile, or live with `TUNE_LIMITS`). A longer window also
   needs a higher facade request `STAGE_KEEP_S`. That request is a constant in `nav_facade.py`, so
   the facade needs a restart. The cap is the ceiling of the request. The landing of the grip point
   must be ≤ 1.5 cm.
4. The sidestep: sidestep 0.12, 0.20 and 0.30 m to the left and to the right, with the heading held.
   The limits: lateral error ≤ 0.10 m, yaw ≤ 4°, forward creep ≤ 5 cm. Set `SIDESTEP_MIN_M` and
   `SIDESTEP_MAX_M` from the result.
5. Chain A from a stand at counter height, without a walk. The target: 3 of 5 tries HOLDING after
   LIFT at 0.5 Nm. Compare the card's predicted error against the observed error. A slip during
   LIFT reaches the agent as the LOST line. Observe the CLOSE-to-LIFT budget inside the keep window.
6. The full fetch above, with REC on and a verdict recorded. Compare `hold=True` against
   `hold=False` on the carry. Play `present_right` one time, then set `played_on_robot: true` in its
   file.

## 5. During the task: what you do on the deck

- Watch the timeline: the agent's words, every tool call, the results, and the artifacts as they
  land.
- The right column shows the live panorama with the sensor freshness, the robot's state and the
  gallery. It also shows the twin (when the agent writes a JSON world model) and the agent's latest
  report.
- A card turns amber and shows the BEV and the safety plan under it. The BEV shows the corridor
  (yellow), the goal (green) and the end of the current leg (amber). Hold **GO** (about 250 ms), or
  type a reason and press **DENY**. A long walk shows one card per leg of up to 2 m after the first
  leg. A DENY on a leg ends the walk, with your reason in the agent's result. The agent gets your
  reason verbatim in its tool result, and it has the instruction to write the reason into its notes.
- Press **HALT** at any moment. STOP cancels only the current job. The jaws freeze too, and a hold
  keeps its grip. **RELEASE R** opens the right jaws without a card: one tap, no token.
- When the agent declares the task done, the task card asks for the verdict: completed, not
  completed or aborted, plus feedback in your words. The agent harness waits up to 15 minutes. Then
  the agent reflects, with the motion tools denied. It writes `workspace/notes.md`, `normal.md` and
  any `workspace/skills/*.py` that it wants to keep. The workspace gets a commit in its own git.
- To correct the agent's memory after the task, append a clearly attributed note to
  `/srv/capra_agent/workspace/notes.md`. The file is group-writable. Do not rewrite the agent's
  words.

## 6. Between tasks, and the end of the session

- For the next task, start a task again. The workspace carries over (the notes, normal and the
  skills). The scratch is per task.
- **Back up the agent's work to the Mac:** `just groot-pull-agent`. It copies
  `/srv/capra_agent/workspace`, a git bundle of the workspace's own history (`workspace.bundle`), the
  transcripts and the small scratch files into `data/coding_agent/` (git ignores it). It is one way,
  Thor to Mac, read-only on the robot, and safe during a task.

  **CAUTION:** Never rsync the workspace back. The live workspace belongs to the robot. Corrections
  go in as attributed notes on the Thor (§5).
- Stop the operator mode: `just groot-mode none`. It stops the device unit. The platform stays up.
- Stop units: `uv run python scripts/g1/stack_ctl.py stop <unit>`. `status` lists the units. The
  supervisor itself stays in tmux. A kill of the supervisor does not stop the stack.
- Stop REC on the deck before the power-off. This needs the gate token. Then power the robot down as
  usual (`docs/DEPLOYMENT_G1_THOR.md` §8).

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| A recipe given its parameter as `name=value` does the wrong thing. `groot-up` ends with `recipe groot-mode failed`. `groot-oak-up` exits 2 with `unknown mode mode=stereo`. `groot-agent-jail-probe` takes the wrapper road when you ask for bash. `groot-gripper-service` given `mode=motion` starts the TELEMETRY unit | `just` passes `mode=none`, `mode=stereo` or `road=bash` literally: it reads `name=value` after a recipe name as a positional value, not as the parameter. Four recipes strip a `mode=` / `road=` prefix (`groot-up`, `groot-oak-up`, `groot-agent-jail-probe`, `groot-gripper-service`), so both spellings work there. Every other recipe with a parameter still has the trap | Always pass the word alone: `just groot-up none`, `just groot-oak-up stereo`, `just groot-agent-jail-probe bash`, `just groot-gripper-service motion` |
| `sudo: a terminal is required` when you run the jail script over stdin | No pty | Run the script from its path on the Thor with `ssh -t … 'sudo bash <path>'` |
| The agent's lessons describe a robot that never stood up | The robot stayed parked in the gantry | Write an attributed note in `notes.md`. Measure again with the robot standing |
| The 360 camera is missing from USB | The camera left webcam mode (sleep or battery) | Hold Mode until Webcam. The unit self-heals |
| An upper-body hold relaxes a few seconds after the motion | The drive is silent between motions. SONIC's watchdog relaxes the arms | By design. The hold rides the frames of the next motion, and these frames re-tuck the arms at 2.5 rad/s from the measured joints. Without fresh lowstate, the re-tuck waits and the drive logs `re-grab DEFERRED`. An arm motion blocked for more than 0.5 s fails with that reason. Nothing streams a hold between motions, and no setting does, except a chain's keep window: the drive keeps a stage's final pose for a bounded window, and the card counts down. The keep window continues through the jaw stage, a DENY or a refusal. It ends when the next arm stage splices it: that stage plays on from the kept pose, with no relax. It also ends when the chain's last gripper stage completes, when a stop fires, or when the window runs out. Those three relax the arm |
| REC shows off after a deck restart | The recorder is a child of the `deck` unit. A restart of the deck ends the recording | Press REC again. Sync or restart the deck between tasks, not during a task |
| `listen` fails with "stt sidecar" | The `stt` unit does not run | Start it from the STACK tab or with `stack_ctl.py start stt` |
| `self-collision at t=0.00 s` for the pose that the robot is already in | The measured start pose touches in the approximate model (a held tuck) | The row-0 contacts are the baseline. Only new or deeper contacts refuse. Design from wrist targets with `solve_hands` (`refs/robot.md`) |

## 8. Still open

- A publish token for the agent harness, so that a forged `task_start` cannot redirect a verdict.
- The gripper units are not part of `groot-up`. You start them by hand (§2).
- The deck has RELEASE R only. The left gripper opens without a card only through
  `just groot-gripper release left`.
- The cap of the keep window, the bounds of the sidestep and the hand-off of `present_right` are
  provisional until a session measures them (§4d).
