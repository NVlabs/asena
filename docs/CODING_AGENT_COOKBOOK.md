<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Coding agent: the operator's cookbook

This document tells you how to run the coding agent (after this: the agent) on a Unitree G1 EDU. The
agent runs jailed on the Thor and proposes each motion as a card, which a person approves on the
deck. The design is in `docs/CODING_AGENT.md`. The Thor setup, the bring-up and the safety model
(§1) are in `docs/DEPLOYMENT_G1_THOR.md`. These rules always apply:

- A person starts SONIC, in a terminal of their own.
- Motion needs the `drive_motion` unit, ARM on at the deck and a GO on each card. There is no
  automatic approval. GO is a hold of about 250 ms, until the button says "GO sent".
- HALT is one press. HALT is never locked.
- At 20 % battery, the drive refuses all motion until a fresh pack reads 30 %. A jaw release stays
  available. Never override the battery floor.
- The jaws rest at 26 mm and open only inside a grasp. A width of 20 mm freezes the motor.
- Never return the arm to idle without consent.
- Never run `just groot-up` or restart `drive_motion` while the jaws hold an object (§3).

## 0. What runs where

The agent's tools are the unit `device` (:5580 HTTP and MCP, :5581 events). The harness runs
detached as `unitree`, and the agent's commands (on Codex, the whole runtime) as the jailed user
`asena-agent`. Its files are in `/srv/asena_agent/`. `docs/DEPLOYMENT_G1_THOR.md` §0 and §11 list
every unit and port.

## 1. One-time setup per Thor (repeat after a reimage)

1. Do `docs/DEPLOYMENT_G1_THOR.md` §3. Then install the agent runtime:
   `just thor '$ASENA_HOME/.venv/bin/python -m pip install mujoco claude-agent-sdk'`. Log the `claude`
   CLI in as `unitree`, and check that it runs: `just thor '~/.local/bin/claude --version'`.
2. A person builds the jail as root, with `ssh -t` (sudo needs a terminal) and the script's path on
   the Thor:
   `ssh -t <thor> 'sudo ASENA_PY=<venv>/bin/python bash <repo>/scripts/g1/thor_agent_jail.sh'`.
   The script is idempotent. It refuses while a jailed process runs: end the task first (or, as
   root, run `pkill -u asena-agent`). Its step 9 runs hostile checks as the jailed user and prints PASS, FAIL
   or SKIP for each. After a FAIL, it ends with `[jail] FAILED — do not run the agent`. While the
   gripper service is down, the check of its port prints SKIP (untested): run the script again
   after `just groot-gripper home`.
3. `just groot-agent-jail-probe` runs the hostile probe again at any time. Its line for the head
   camera's USB node, `KNOWN OPEN, not failed`, is expected while `just groot-udev` keeps MODE 0666
   for vendor id 03e7. Any other writable road to the head camera prints OPEN and fails.

## 2. Every session: start the platform

1. Do steps 1 to 3 of `docs/DEPLOYMENT_G1_THOR.md` §5: power on, the 360 camera in webcam mode,
   `just groot-preflight` reports `READY`.
2. Run `just groot-sync-all`, then `just groot-drift`. (`just groot-sync` alone ships only
   `backends/g1_real/`.)
3. Run `just groot-up none`. It starts the platform units, the deck last, with `drive_motion` and ARM
   off. It prints the gate token one time: the deck asks for it at your first ARM or GO.
   `*** CAMERA NOT PUBLISHING` means that the 360 camera is asleep. Wake it.
4. Run `just groot-mode coding_agent`. Expect `[mode] device serves raw+twin 26 tools` (the 17 tools
   of the toolset `raw` and the 9 twin verbs; `raw 17 tools` means that the twin flags are missing),
   then `coding_agent`. The MODE pill turns green. `just groot-up` alone does steps 3 and 4.

4b. For a grasp task, also start the head camera and the gripper service. `groot-up` starts neither.

   - **WARNING:** If the probe shows a `***` (for example a live `yam_gripper_server` unit or
     timer), do not power the grippers or start the service until you resolve the cause.
   - **WARNING:** Make sure that the space between the jaws is clear before you home them. The jaws
     sweep to the open stop.

   ```bash
   just groot-oak-up stereo                     # the head camera with depth
   just groot-grippers                          # read-only probe: nothing else may hold the dongles
   just groot-gripper-service motion            # `motion left` for the left gripper
   just groot-gripper home                      # one time per session; `home left` for the left one
   just groot-gripper open right --width-mm 26  # the rest width
   ```

   With the service up, the probe reports the gripper as busy: that is its lock, not a fault. If the
   log of the gripper unit says `calibration prior`, run `just groot-gripper calibrate right --yes`
   with empty jaws (they move end to end). Until then, HOLDING is not reliable.

5. Open the deck: `just groot-deck-open` opens `http://<thor-ip>:8092/` when it answers.
6. **Press REC on the deck before the task.** The bag holds every wire topic and the agent's task,
   words, tool calls, artifacts, verdict and reflection. A stop of REC needs the gate token.

## 3. Motion or no motion

**WARNING:** The first time, the robot must be on the rope.

For a perception-only task, leave **ARM off**: the drive refuses every GO. For a task with motion,
do steps 5 to 8 of `docs/DEPLOYMENT_G1_THOR.md` §5: a person starts SONIC (`just groot-sonic-cmd`
prints the line), you press **1 · ARM** and, at **LOADED ✓**, **3 · START**, then you reset the map
and align the floor. Each button asks for the gate token one time per browser session. Then motion
happens only per card: hold **GO**, or type a reason and press **DENY**.

While the robot is up, the power chain locks itself against a stray click that sets ARM off. The 🔒
button unlocks it for 10 s. HALT and KILL are never locked.

| Control | The robot | The jaws |
|---|---|---|
| **HALT** on the deck, X on the remote | Stops everything and sets ARM off. The robot stands. Press ARM again before the next GO | Freeze. A hold keeps its grip, never tighter |
| **STOP** on the deck | Stops the current job. ARM stays on | Freeze |
| **KILL** on the deck (two taps within 3 s), Select on the remote | Cuts the controller | Go limp and drop what they hold |
| **RELEASE R** on the deck | No effect | The right jaws open fully: one tap, no token, never locked. It frees a pinched finger |

HALT and STOP end a held or kept arm pose. The drive then brings the arm home slowly.

- **WARNING:** KILL cuts the controller, and the robot falls. Support the robot before you use KILL.
- **WARNING:** The deck and the remote reach the jaws only through the drive. With the drive down or
  restarting, no control reaches the jaws, and a hold has no deadman. So never run `just groot-up`
  or relaunch `drive_motion` while the jaws hold an object: step 4 of `groot-up` and the STACK tab
  restart `drive_motion`. The fallback goes over ssh to the gripper service, with no token:
  `just groot-gripper kill` (limp) or `just groot-gripper release`. Add `left` for the left one.

## 4. Start a task

**From the deck.** With no task open, the task card shows a text box and **START TASK**. Write the
task as you would brief a person, and say whether motion is allowed. Pick the runtime (`claude`, the
default, or `codex`, §4b) and the effort (the default is the top one). Press **START TASK**, and give
the gate token one time. The deck starts the harness detached and jailed, as the command below does.
It refuses a new task while a task is open: give a verdict, or HALT and abort the task, first.
During a task, **SEND** posts a note. The agent reads it at its next step, and the bag keeps it. A
note is only words: HALT remains the stop.

**From the Mac.** `just thor` refuses command lines that can cause motion. This one has none:

```
just thor 'cd $ASENA_ROOT && PYTHONPATH=. \
  $ASENA_HOME/.venv/bin/python scripts/coding_agent/run_agent.py --detach \
  --root /srv/asena_agent --jail-user asena-agent --jail-group asena \
  --python-bin $ASENA_HOME/.venv/bin/python \
  --cli-path /home/unitree/.local/bin/claude \
  --task "…the task, in the words you would say to a person…"'
```

The defaults are the model `claude-fable-5-1`, effort `max`, at most 2000 turns, and 900 s of wait
for your verdict. The command prints the pid. Under `/srv/asena_agent/`, the log is
`run_agent.log`, the transcript is `transcripts/<task_id>.md`, and the agent's files are in
`scratch/<task_id>/`. Run one task at a time: there is one device server.

To resume a stopped task, run the same command with `--resume <task_id>` in place of `--task`. The
agent keeps its task text, scratch, jail and context. It is told that a tool call in flight can be
incomplete. The deck does not offer resume.

## 4b. The Codex runtime: the same task with a different model

1. Install the SDK, which brings its own runtime and needs no node:
   `just thor '$ASENA_HOME/.venv/bin/python -m pip install openai-codex'`. For a newer CLI than the
   one on PyPI, rsync all of `package/vendor/aarch64-unknown-linux-musl/` from the npm package
   `@openai/codex` (`linux-arm64`) into the venv root: the binary alone fails every tool call. The
   harness takes `<venv>/bin/codex` if it is there, else the bundled runtime. `--codex-bin`
   overrides both.
2. Run the jail script again (§1). It opens the proxy port 3128 to the jailed user and makes
   `/srv/asena_agent/codex_home`.
3. Log the jailed user in, one time:
   `just thor 'bash $ASENA_ROOT/scripts/coding_agent/codex_jail_login.sh'`.
   It starts the model-API proxy and runs `codex login --device-auth` as `asena-agent`. Open the
   printed URL on the Mac and enter the code. Then run the script with `status` (expect
   `auth.json: present`), and with `stop` (it stops the login and the proxy).
4. Start a task from the deck (runtime `codex`), or from the Mac with the command of §4: use
   `scripts/coding_agent/run_agent_codex.py`, and `--model gpt-6-astra --effort xhigh --api-proxy
   auto` in place of `--cli-path …`. `--api-proxy auto` starts the allow-listed model-API proxy on
   127.0.0.1:3128, the only road out for the jailed user. The log is
   `/srv/asena_agent/run_agent_codex.log`. The thread id is in `transcripts/<task_id>.codex_thread`,
   and `--resume <task_id>` reopens it.

## 4c. The physics twin: the agent's experiment room beside the robot

The twin is the upstream MuJoCo simulation loop and its own SONIC in `sim` mode, on the Thor's
loopback. Its drive has its own ports (REP :5662, planner :5656, SONIC state :5657, body :5673). Its
scene is a pool of 8 fixed and 8 free boxes. It starts with a table and an upright carton, one step
ahead. The agent's nine `twin_*` tools rehearse without a card, and they refuse while the twin is down.

1. One time: `just groot-twin-install`. Then `just groot-twin-up` starts `sim_loop` and
   `drive_twin` and leaves the real stack as it is. `just groot-twin-status` shows the twin's state.
2. Start SONIC in `sim` mode in a terminal of your own: the line of `just groot-sonic-cmd` with
   `sim` in place of `real`, `--zmq-port 5656` in place of `--zmq-port 5556`, and
   `--zmq-out-port 5657`. Wait for `Init Done`. The simulated robot hangs from a virtual band.

   **CAUTION:** Without the two port flags, SONIC subscribes to the REAL drive's port 5556.
3. Run `just groot-twin-arm` (ARM and START of the twin drive, your act). It refuses while a SONIC
   on a real interface uses :5656. Then `just groot-twin-ctl drop` drops the band, and the simulated
   robot lands and stands.

`just groot-twin-isolation` proves the isolation with subscribers only. From the Mac,
`just groot-twin-ctl <verb>` (the verbs are in `scripts/g1/twin_ctl.py`), `groot-twin-set` and
`groot-twin-view` show and edit the scene. `groot-twin-scene` writes a new world file: restart
`sim_loop` to load it. `just groot-twin-down` stops the twin.

## 4d. A fetch task

The agent's procedure is `refs/robot/grasp/README.md`, and the grasp lane is in
`docs/GRASP_PERCEPTION.md`. Every stage of every try is a card. The jaws move only on a card or on
your RELEASE.

**Before the first fetch on a robot**, pass these gates in order. Each one is a gate for the next:

1. On the gantry, with nothing in the jaws: run the jail script again with the gripper service up
   (§1). Test the standalone gripper cards (open, close, release), then HALT, STOP, RELEASE R and
   KILL. Check each transition in `/drive/state`.
2. The head calibration: at five guided poses, compare the card's projected grip with the jaws in
   the image.
3. The keep window: hold three reach poses for 5 s, 10 s and 15 s while the robot stands, under a
   real card wait. The heading and the stance must move 5° or less, and the grip point must land
   within 1.5 cm. To change the window, set the drive's cap `UB_KEEP_MAX_S` and the facade's
   `STAGE_KEEP_S` (a facade restart).
4. The sidestep: 0.12 m, 0.20 m and 0.30 m to each side, with the heading held. The limits: lateral
   error 0.10 m, yaw 4°, forward creep 5 cm. Set `SIDESTEP_MIN_M` and `SIDESTEP_MAX_M` in the facade
   from the result.
5. A grasp from a stand at counter height, with no walk: at least 3 of 5 tries end HOLDING after
   LIFT. Compare the error that the card predicts with the error that you see.
6. Then the full fetch below, with REC on.

1. Do §2 with step 4b. Without the head calibration, `point_to_3d` refuses, and the cards carry the
   grasp line but no picture.
2. Put one object on the counter, and nothing else. For the grasp lane, place it as
   `docs/GRASP_PERCEPTION.md` §4b says. For a chain that the agent builds itself, use a counter at
   0.85 m to 0.95 m, with the body of the object at least 0.20 m in from the edge.
3. A person waits to receive the object, 2 m to 4 m away, where the robot can walk. Park the robot
   1 m to 2 m from the counter, facing it, and reset the map after the stand-up.
4. Set ARM on (§3). Stand where you see the jaws and the object.
5. Write the task as in §4. Name the object, where you stand and the number of tries. Ask the agent
   to say where the jaws will close before it reaches, and to note what it measured after each card.

| Phase | Cards |
|---|---|
| Walk | One WALK card per leg of up to 2 m. A SIDESTEP (0.12 m to 0.30 m, heading held) crosses a strip that the lidar cannot see: look at the floor by that foot yourself |
| Pick, grasp lane | OPEN, PRE-GRASP, SLIDE IN, CLOSE, LIFT, CARRY. After the close, the next card shows HOLDING with the width, or EMPTY |
| Pick, a chain of the agent | An OPEN card or stage, then REACH, CLOSE, LIFT |
| Carry | WALK cards that read `carrying: right HOLDING 36 mm`. With `hold=True`, the arm re-tucks to the lift pose at each leg |
| Hand-off | PRESENT (the saved `present_right`: the hand goes out in front at shoulder height), then RELEASE |

**The keep window.** After each arm stage, the drive keeps the arm where it stopped for 30 s while
the next card waits, and the card counts down. The next arm stage takes over with no relax. The last
jaw stage of the chain, a stop or the end of the window ends the keep, and the drive then brings the
arm home slowly.

- **CAUTION:** GO promptly. When the window runs out, the waiting card turns to denied
  (`keep window expired (30 s) …`), and the chain ends. Jaws still open around the object drag it.
- **CAUTION:** A DENY ends the chain but NOT the keep: the arm stays out until the window runs out.
  After a DENY, move the object clear of the jaws before then.
- **WARNING:** Never leave a card to expire with the arm over the counter. Approve within the
  window, or deny deliberately.

What you do:

- GO only when the HEAD CAM pane shows the jaws where the card says. If it draws no jaws, its caption
  says why: the body moved since the card, there is no live frame, or the calibration changed. If
  the picture and the plan disagree, DENY with what you see ("the jaws close on the seal").
- HALT if the jaws close on a finger or the object tears: the jaws freeze and keep their grip. Then
  RELEASE R opens the right jaws. The left jaws open without a card only with
  `just groot-gripper release left`.
- On the RELEASE card, GO only when the person holds the object. Then set the jaws back to their
  rest width: `just groot-gripper open right --width-mm 26`. If two tries look alike, SEND a note.
- The agent can end a task while the jaws hold. It is told to say so and to leave the object to
  you. In the reflection, its motion tools are refused (`docs/CODING_AGENT.md` §3). Take the object
  first. Then press RELEASE R, or run `just groot-gripper release`.

The bag records each card (`/nav/proposal`) and the drive's arm job and jaws (`/drive/state`). The
keep window, the sidestep bounds and the hand-off pose of `present_right` are provisional.

## 5. During the task: what you do on the deck

- A card turns amber and shows the BEV (the corridor yellow, the goal green, the end of the leg
  amber) and the safety plan. Hold **GO**, or type a reason and press **DENY**. A DENY on a leg ends
  the walk. The agent gets your reason word for word, and it is told to write it into its notes. Say
  what you see, not what to do next (`refs/attendant_protocol.md`).
- When the agent declares the task done, give the verdict (completed, not completed or aborted) and
  your feedback. The harness waits up to 15 minutes. Then the agent reflects, with its motion tools
  refused. It writes its lessons to `workspace/notes.md` and the code that it keeps to
  `workspace/skills/`. Then the harness commits the workspace.
- To correct the agent's memory, append one top-level `- ` entry to
  `/srv/asena_agent/workspace/notes.md` (the file is group-writable). Start it with the stamp of the
  template, `- [platform: <tag>] [evidence: <source>]`, and name yourself as the source. At the next
  commit, the harness moves each entry without a stamp to `workspace/scratch/`. Do not rewrite the
  agent's words.

## 6. Between tasks, and the end of the session

- The workspace (the notes, `normal.md`, the skills) carries over to the next task. Each task gets a
  new scratch directory.
- `just groot-pull-agent` backs up the agent's work into `data/coding_agent/` on the Mac, which git
  ignores: the workspace, a git bundle of its history, the transcripts and the scratch files below
  1 MB. The copy goes one way, from the Thor to the Mac, and is safe during a task.

  **CAUTION:** Never rsync the workspace back. The live workspace belongs to the robot. Put
  corrections in as notes (§5).
- `just groot-mode none` stops the device unit, and the platform stays up. To stop another unit, run
  `uv run python scripts/g1/stack_ctl.py stop <unit>` (`status` lists them). A kill of the
  supervisor (in tmux) does not stop the stack.
- At the end of the session, run `just groot-gripper-service-stop` and stop REC (this needs the gate
  token). Then shut down (`docs/DEPLOYMENT_G1_THOR.md` §8).

## 7. Troubleshooting

For the platform (the 360 camera, the lidar, SLAM, SONIC, `stt`, the MODE pill, a GO that the deck
refuses), see `docs/DEPLOYMENT_G1_THOR.md` §9.

| Symptom | Cause | Fix |
|---|---|---|
| A recipe given `name=value` does the wrong thing. Example: `just groot-mode mode=none` prints `unknown mode mode=none` | `just` reads `name=value` after a recipe name as a positional value. Only some recipes strip the prefix | Give the word alone: `just groot-mode none`, `just groot-oak-up stereo`, `just groot-gripper-service motion` |
| START TASK with `codex` fails at once | The SDK or the runtime is missing (the deck shows why), or the harness of the previous task, still in its reflection, holds the proxy port | Install `openai-codex` (§4b), or wait until that reflection ends |
| A gripper card refuses before it shows: `not running`, `not answering`, `not homed`, a FAULT, `already holding — release first` | The service is down, the jaws are not homed, a fault is latched, or a close comes over a hold | Do §2 step 4b. A FAULT stays latched: run `just groot-gripper reset`, then `just groot-gripper home`. A `release` is proposed even unhomed |
| A jaw stage of a chain refuses at its GO. The gripper row reads `R: not on drive` or `R OFF not homed` | A chain's jaw stages get no check before their card | The chain ends, and the kept arm stays out until the window runs out. Then do §2 step 4b |
| An arm pose with `hold=True` relaxes a few seconds after the motion | By design: between motions the drive is silent, and SONIC relaxes the arms | The hold rides the frames of the next motion, which re-tuck the arms at 2.5 rad/s. Without fresh lowstate the re-tuck waits (`re-grab DEFERRED`), and an arm motion blocked for more than 0.5 s fails. Between the cards of a chain, the keep window holds the pose |
| REC shows off after a restart of the deck | The recorder is a child of the `deck` unit | Press REC again. Restart or sync the deck between tasks, not during a task |
| The sim loop of the twin logs one `[ChannelFactory] create domain error` at the start | Upstream initialises the DDS factory two times in one process. The first one works | Nothing: the line is harmless |
