<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Grasp perception: SAM and GraspGenX on the Thor

This document tells you how to grasp an object with the robot (a Unitree G1 EDU) through the grasp
lane. You point at an object in the head camera's image. SAM 2.1 returns its mask, GraspGenX
proposes grasps for the YAM gripper, and the planner solves the arm path on the robot model. A
person approves each stage of the chain as a card on the deck. HALT, KILL and RELEASE R work as
always (`docs/CODING_AGENT_COOKBOOK.md` §3 and §4d). The recipes are in `just/g1-real.just`: if
this text and a recipe disagree, the recipe is correct. `<thor-ip>` is the Thor's robot-LAN address
(`ASENA_THOR_IP`, default `192.168.123.166`). `backends/g1_real/grasp/README.md` maps the files.

## 1. What runs where

| What | On the Mac | On the Thor (`$ASENA_THOR_HOST`) |
|---|---|---|
| The weights: SAM, GraspGenX, the wheels, the YAM gripper | `~/.asena/weights` | `~/.asena/weights`, copied by `just groot-grasp-sync` |
| The GraspGenX clone (upstream) | `~/.asena/src/GraspGenX` | the same path, copied. The installer adds its `ext/` links |
| SAM | `~/.asena/venvs/sam` (MPS) | the runtime venv `$ASENA_PY` (GPU). The installer never writes to it |
| GraspGenX | `~/.asena/venvs/graspgenx` (CPU). Optional: make it as the GraspGenX README says | `$ASENA_HOME/.venv_graspgenx` (GPU), made by the installer on the runtime venv's torch |
| The planner `grasp_plan.py` (numpy, OpenCV, mujoco; up to 2.8 GB of memory) | the repo's venv (`just fly-sync`) | the runtime venv, in the mirror `$ASENA_ROOT` |
| The device server `:5580` | | serves the looks (`/raw/oak…`) and takes the cards (`/tool/upper_body`) |
| The deck | a browser (`just groot-deck-open`) | `http://<thor-ip>:8092/`: one card per stage |

## 2. Install: sync, install, check

### 2.1 What you need on the Mac

The weights and the clone stay outside the repo. The Thor gets them from the Mac, so it needs no
Hugging Face token.

| Item | Where on the Mac | Where it comes from |
|---|---|---|
| SAM 2.1 base | `~/.asena/weights/sam2.1_b.pt` (162 MB) | The ultralytics assets release (<https://github.com/ultralytics/assets/releases>). `sam2.1_l.pt` is optional |
| The GraspGenX source | `~/.asena/src/GraspGenX` | <https://github.com/NVlabs/GraspGenX> |
| The GraspGenX checkpoints | `~/.asena/weights/graspgenx/graspgenx_checkpoints/release/`: `gen/` (`config.yaml`, `epoch_736.pth`), `dis/` (`config.yaml`, `epoch_1056.pth`) | The GraspGenX release. Its README says where to get them |
| aarch64 wheels for GraspGenX's imports | `~/.asena/weights/graspgenx/wheelhouse_linux_aarch64_cp312/` | Optional. Without them, stage `ggx` stops, unless `GRASP_ALLOW_PYPI=1` on a Thor with internet |
| The YAM gripper for GraspGenX | `~/.asena/weights/graspgenx/custom_grippers/x_grippers/yam_finray/` | `just groot-grasp-sync` writes it with `yam_graspgenx.py` |

```bash
# the SAM venv, one time; it pins the ultralytics version of the Thor's runtime venv
uv venv ~/.asena/venvs/sam --python 3.12
uv pip install --python ~/.asena/venvs/sam/bin/python ultralytics==8.4.120 torch torchvision \
    opencv-python numpy pillow timm git+https://github.com/ultralytics/CLIP.git pytest
```

### 2.2 Sync, install and check

```bash
# about ten minutes; nothing moves, the robot can stand or not
just thor-status && just groot-sync-all && just groot-drift  # the usual start (cookbook §2)
just groot-grasp-sync     # 2.8 GB the first time; ends "identical on both machines"
just groot-grasp-install  # a few minutes, safe to repeat; ends with the state of each model
just groot-grasp-check    # later: what is usable now? Runs both models (a minute), installs nothing
just groot-grasp-check --quick                               # files and imports only: seconds
```

The installer runs the stages `sam`, `sam3` (§6), `ggx` and `smoke`, and
`bash scripts/g1/install_grasp_thor.sh --help` says what each does.
`just groot-grasp-install ggx smoke` runs only the named stages. Stage `ggx` does not honour
GraspGenX's pins, on purpose: torch<2.7 does not exist for CUDA 13 on aarch64. So GraspGenX runs on
the runtime venv's torch, and `.venv_graspgenx/ASENA_OVERLAY.txt` records the relaxed pins.

If a stage fails, the installer prints `*** FAILED`, the reason (most reasons name their fix), a
`fallback:` line and the command that runs the stage again. The next stage still runs, but `smoke`
skips after a failed `ggx`. The log is `/tmp/grasp-install.log` on the Thor. For `cuda: NONE` or
`torch reports no CUDA device`, check CUDA in the runtime venv from a login shell on the Thor (a
plain ssh shell can miss it), or use §5. For `the wheels did not install`, with internet on the
Thor, run there `GRASP_WHEELHOUSE=/nonexistent GRASP_ALLOW_PYPI=1 bash $ASENA_ROOT/scripts/g1/install_grasp_thor.sh ggx`.

## 3. Where the planner runs

The planner starts SAM and GraspGenX as two other interpreters on its own machine:

| | SAM | GraspGenX | To get it |
|---|---|---|---|
| A. Planner on the Mac, GraspGenX on the Thor | Mac (MPS) | Thor (GPU), its server: no model load per grasp, and no seed (each run draws new proposals) | On the Thor, in a tmux pane, run the server line that the installer printed (`… graspgenx_server.py … --host 127.0.0.1 --port 5791`). On the Mac: `ssh -N -L 5791:127.0.0.1:5791 $ASENA_THOR_HOST` in a second terminal, then `export ASENA_GGX_SERVER=tcp://127.0.0.1:5791` |
| B. Everything on the Thor | Thor (GPU) | Thor (GPU), one process per grasp | On the Thor, in `$ASENA_ROOT`, run the look and the plan of §4 with `$ASENA_PY` in place of `uv run …`, the look at `/tmp/grasp/g1`, and no `--base`. Copy `/tmp/grasp/g1_rulers.png` and `/tmp/grasp/g1_plan/` to the Mac. Needs mujoco in the runtime venv (the installer's last lines say) |
| C. Everything on the Mac | Mac (MPS) | Mac (CPU, about 0.8 s per pass) | Nothing: these are the defaults |

**WARNING:** Start GraspGenX's server only with `--host 127.0.0.1 --port 5791`, and reach it only
through the tunnel. It has no authentication, and its default port, 5556, is the SONIC planner's.

## 4. Per grasp: look, pick a point or a box, plan, preview, cards

- **WARNING:** The jaws open only to grasp: the chain's first card opens them. They rest at 26 mm.
  Never rest them at 20 mm: that width freezes the motor. After `home` or a release, run
  `just groot-gripper open <side> --width-mm 26`.
- **WARNING:** Never return the arm to idle without consent. Never override the battery floor: at
  20 %, the drive refuses all motion, and a release stays available.
- **WARNING:** Give GO only if the HEAD CAM pane shows the jaws where the card says. GO is a hold:
  press it for a quarter second, until the hint reads `GO sent`. A tap does nothing.
- **WARNING:** Post `reach` first, and read where the hand lands, before you post a chain. The hand
  lands 1 cm to 4.5 cm from its command, and the offset changes from run to run.
- **WARNING:** Use `--stale-body-ok` (`grab_look.py`, `grasp_plan.py`, `locate.py`) only if the
  robot has not moved since the frame: no arm stage, no step, no lean. A frame pinned during a reach
  can be 12 mm to 23 mm off at the desk's edge, and the poster's waist guard cannot see the error.
- **A chain card lives 30 s.** After each stage, the arm holds its pose for 30 s while the next card
  counts down. Then the arm goes home slowly and the chain ends. A DENY ends the chain at once, but
  the arm stays out until the 30 s window ends. Any refusal also ends the chain.

```bash
# once per session, before any grasp (cookbook §2, step 4b)
just groot-oak-up stereo                     # the head camera with depth (the head calibration installed)
just groot-grippers                          # read-only probe. On a `***`, start nothing: resolve it first
just groot-gripper-service motion            # `motion left` for the left gripper
just groot-gripper home                      # nothing between the jaws: they sweep to the open stop
just groot-gripper calibrate right --yes     # once per gripper (the service reloads it); EMPTY jaws
just groot-gripper open right --width-mm 26  # the jaws rest at 26 mm
just groot-token-pull                        # the gate token: the planner on the Mac reads /raw
# then, for each grasp, on the Mac from the repo root (§8 lists each tool's files and refusals)
L=data/grasp/looks; G=backends/g1_real/grasp       # git ignores data/; g1 is the look's name
uv run --no-sync python $G/grab_look.py $L/g1 --base http://<thor-ip>:5580                  # 1. look
uv run --no-sync python $G/grasp_plan.py g1 --looks $L --point 717,530 --height 0.02 --name bar  # 3. plan
post() { uv run --no-sync python $G/grasp_post.py "$@"; }   # a function: zsh does not split a variable
post $L/g1_plan/bar_plan.json reach --base http://<thor-ip>:5580 --dry   # 5. cards. --dry: validate only
post $L/g1_plan/bar_plan.json reach --base http://<thor-ip>:5580         # 1 card: 3 s to the pre-grasp, 2 s hold, back
post $L/g1_plan/bar_plan.json chain --base http://<thor-ip>:5580         # open, PRE-GRASP, SLIDE IN, close, LIFT, CARRY
```

1. **Look.** Stand the robot still, with the arm at rest. `grab_look.py` only reads. Give each look
   a new name (`g2`, …): it refuses a name that exists.
2. **Pick a point or a box** on `$L/g1_rulers.png`, in full-frame raw 1280×800 pixels (u to the
   right, v down). A plain object takes one point. An object with print or parts takes a box
   (`--box x0,y0,x1,y1`): a point on a logo can return the logo. A flat object needs `--height`:
   the stereo cannot measure it.
3. **Plan.** The planner commands no motion. If it refuses the prompt (the mask took the desk, the
   floor or the background: see `bar_sam.jpg`), give another pixel on the object, or a box.
4. **Preview.** Show `$L/g1_plan/bar_plan_preview.jpg` and the `[5/7 chains]` lines: the winner
   (GraspGenX or geometric), its rooms in mm to the robot's body and the desk, and why the others
   failed. A person approves the preview before you post any card.
5. **Cards.** The poster rebuilds the stages on the live joints, not on a new picture, and repeats
   every check. If the object or the feet moved since the look, take a new look.
6. **Read the landing after every stage**: the line
   `settled (torso frame, grip): right … mm off the command`. The corrections files are priors from
   one family of poses on one robot. Measure again on your robot after each chain.

### 4b. At a counter: what changes

| Item | Do |
|---|---|
| The counter's edge | On a dark counter, the edge can come out 6 cm to 8 cm too far. Check the edge on the preview. If it is wrong, curved, or out of view, pass the edge that you see: `--edge=KE,BE` (the line x = KE·y + BE in the torso frame) |
| `only N stereo points on the desk within 25 cm` | Pass `--desk-radius 0.55` |
| `--waist` | Plans the waist's pitch and roll with the arm. The yaw stays locked: a yaw turn during SLIDE IN moves the grip by centimetres. With the waist free, the resting left arm can touch the left hip in the model, and the poster refuses. Try the arm alone first |
| The reach rule | Put the object straight in front of the grasping shoulder (right hand: torso-frame y −0.11 m to −0.18 m), at most about 0.54 m ahead of the torso origin, 5 cm to 6 cm in from the edge. 3 cm farther, or 3 cm nearer the body's centre, leaves only grasps a finger's width above the counter, and the poster refuses those. Prefer 20 mm or more of desk room in `[5/7]`. A counter at torso height, its edge about 0.33 m ahead, leaves little reach: the straight front pinch is mostly out of reach, top-down and oblique pinches are not |
| A `*** CARRY:` line | The arm goes home the way it came, and the held object can hit the counter. Do not post that chain: plan again (another point, side or stance). Once the chain runs, a walk is refused while the arm is out, and a stop also brings the arm home |
| The keep window | **WARNING:** Never let a card expire with the arm over the counter. Approve within the 30 s window, or deny on purpose |
| `upper-body motion only while standing still` | The odometry read more than 8 cm/s at the GO. Post the chain again |
| The left gripper | `just groot-gripper-service motion left`, `just groot-gripper home left`, `just groot-gripper state left`. A left plan posts and closes like a right plan. Treat the first left reach as a calibration reach |

### 4c. From the agent on the Thor

In mode `coding_agent`, the device server serves the loop as three tools: `grasp_look("can")` (the
agent reads the picture and picks the pixel), `grasp_plan(look, [u, v], "can", side="auto")` (1 min
to 3 min, both generators, the side-pinch files of both hands; a NO CHAIN returns the stance to
take as a `nudge`) and `grasp_post(plan)` (the six cards; `mode="reach"` for the reach test). The
device server runs the planner and the poster as the robot's user, because the jail cannot, and
keeps the files in `/srv/asena_agent/scratch/grasp/`. The agent walks with `goto` or `nudge`. Its
own grasp procedure is `refs/robot/grasp/README.md`.

## 5. When a piece is not usable

| Not usable | The lane falls back on | How |
|---|---|---|
| GraspGenX on the Thor | The geometric candidates (an edge pinch, top-down and side pinches), or the Mac's GraspGenX (§3, row C) | Automatic if GraspGenX does not answer: step 4 of the planner says which generator ran. If stage `smoke` failed but GraspGenX answers, force `--generator geometric` |
| SAM on the Thor, or anywhere | SAM on the Mac, against the live robot; or a mask that you supply | §3, row A or C (run `just groot-token-pull` first); or `grasp_plan.py … --mask mask.png` |
| A chain | The reasons, per candidate | Read `<name>_candidates.json`. The usual reason is reach (§4b). With no candidate at all, the `NO CHAIN` line says what each generator answered |

## 6. SAM 3 (text prompts): the gated weights

SAM 2.1 needs none of this. SAM 3 adds a phrase (`--text "the green snack bar"`). Its code path in
`segment.py` is untested.

1. Sign in on Hugging Face, open <https://huggingface.co/facebook/sam3> and fill in "Request
   access". Meta approves by hand, so it is not instant. Ultralytics never downloads this file.
2. After the approval, put `sam3.pt` (3,450,062,241 bytes, sha256 `9999e2341cee…`) on the Mac at
   `~/.asena/weights/sam3.pt`: from the page's "Files and versions" tab, or with
   `~/.asena/venvs/sam/bin/hf auth login`, then
   `~/.asena/venvs/sam/bin/hf download facebook/sam3 sam3.pt --local-dir ~/.asena/weights`. Test it:
   `~/.asena/venvs/sam/bin/python backends/g1_real/grasp/selftest.py --model sam3.pt`.
3. Run `just groot-grasp-sync` (3.5 GB more) and `just groot-grasp-install sam3`. If the runtime
   venv lacks `timm` or ultralytics' CLIP fork, the stage prints two `uv pip install … --no-deps`
   lines (one needs internet) and stops: a person decides, because the stack's units run from it.
4. Set `ASENA_SAM_MODEL=sam3.pt` (or `--sam-model sam3.pt`) and give `--text "…"`. A point or a box
   with the phrase picks among the instances that SAM 3 finds.

## 7. Limits

- The waist yaws 2° to 4° while the arm reaches. Objects on the desk then sit 16 mm to 26 mm farther
  to the robot's left in the torso frame. The torso shift correction stands for this.
- The stereo reads a 20 mm bar anywhere from 7 mm to 21 mm, so the planner places a flat object
  from its outline. The desk plane's height can differ by about 2 cm between looks: lay the
  calibration board on the desk once and compare, before you trust a grasp height to 1 cm.
- One camera, one view. A tall object is its visible surface. A flat object's footprint is exact
  only for an upright prism: for a banana or a mug with a handle, read the overlay.
- The planner sees only what stands 3 cm above the desk: the arm can sweep a flat neighbour. It
  models the held object as a rigid box or cylinder, not as a soft or pivoting one.
- The rooms are a model's, often under 20 mm to the desk. The model's jaws end at 0.205 m, the real
  fingers at 0.222 m: the planner keeps the real finger ends 12 mm short of the desk.
- A GraspGenX score says nothing about reach or the desk: GraspGenX proposes grasps from below and
  through the desk. The planner's screen refuses those, and its rank weighs room with score.
- HOLDING means that the jaws stopped wider than the calibrated empty width. If the calibration
  refuses (`span … is shorter than 5.5`, for example when the fingers meet early), the prior
  calibration stays, and a close on nothing reads about 21 mm HOLDING.
- After a cold start, the Thor can miss the USB devices behind its hub: both CAN dongles and the
  head camera. Plug the hub's dongle in again, run `lsusb`, then `just groot-grippers`.

## 8. Reference

| Item | Facts |
|---|---|
| `grab_look.py` | Saves `<look>_rgb.jpg`, `_depth.zip`, `_body.json`, `_calib.json`, `_frame.json` and `_rulers.png` (the frame with rulers in full-frame pixels). Refuses, and saves nothing: a body sample more than 1 s from the frame, a calibration not solved in this frame, an unknown depth lens, a look that exists |
| `grasp_plan.py` files | In `<look>_plan/`: `<name>_plan.json`, `<name>_plan_preview.jpg` (the outline, the desk's edge, the open gripper per stage), `<name>_candidates.json` (each candidate and its fate), `<name>_sam.jpg` (SAM's overlay), `<name>_nochain.jpg` (after a NO CHAIN) |
| `grasp_plan.py` exit | 0: a plan. 1: `NO CHAIN`. 2: a refused argument, look or prompt (a mask over a tenth of the frame, or an object longer than 40 cm) |
| `grasp_plan.py` checks | Every stage keeps 3 mm from the robot's body, the desk and the neighbours. Chains rank by `min(room, 30 mm) / 30 + score`. The rooms are read on `--clearance-model` or `ASENA_GRASP_REAL_MODEL`, else `data/grasp/g1_with_yam_real.xml` if it exists, else (or with `platform`) on the platform's model with a box for the real fingers' travel |
| `grasp_plan.py` options | `--neg u,v`, `--pick N`, `--side right/left/auto` (auto: the left after a NO CHAIN on the right), `--generator auto/graspgenx/geometric/both`, `--live [URL]` (the newest look), `--seq N` (a pinned frame, with the body sample of now), `--stale-body-ok`, `--mask PNG`, `--text`, `--sam-model`. `--help` lists all |
| Corrections | Two parts: the hand's offset from its command at each stage, and the torso's shift while the arm is out. `--corrections FILE`, once per hand: each file names its side, and a hand without a file plans uncorrected. `grasp_corrections.json` (the default: the right hand at an edge pinch), `grasp_corrections_right.json` (the right hand, a side pinch at chest height), `grasp_corrections_left.json` (the left hand, a side pinch). `--no-hand-offsets` and `--no-torso-shift` turn the parts off |
| `grasp_post.py` | Refuses a waist more than 0.05 rad from the look's (`--waist-ok` overrides; it warns past 0.02 rad), a plan without its object, and a plan without its body-sample record. The token: `$ASENA_TOK`, else `~/.asena/gate_token`. Waits for each card (up to 25 min), and saves the answer beside the plan |
| The planner's environment | `ASENA_SAM_PYTHON`, `ASENA_GGX_PYTHON` (default: the venvs of §1), `ASENA_SAM_MODEL` (`sam2.1_b.pt`), `ASENA_SAM_DEVICE`, `ASENA_WEIGHTS` (`~/.asena/weights`), `ASENA_GGX_ASSETS`, `ASENA_GGX_GRIPPER` (`yam_finray`), `ASENA_GGX_SERVER`, `ASENA_GGX_TIMEOUT` (300 s), `ASENA_GRASP_REAL_MODEL`. The docstring of `grasp_plan.py` describes each |
| The installer's switches | `ASENA_ROOT`, `ASENA_HOME`, `ASENA_PY`, `ASENA_WEIGHTS`, `GRASP_GGX_VENV`, `GRASP_GGX_SRC`, `GRASP_WHEELHOUSE`, `GRASP_SAM_PY`. `GRASP_ALLOW_PYPI=1`: stage `ggx` may use PyPI. `GRASP_ALLOW_CPU=1`: the smoke tests run without CUDA. Each run keeps its files in `/tmp/grasp-install.XXXXXX/` |

**CAUTION:** Use `GRASP_ALLOW_CPU=1` only for a rehearsal off the Thor. On the Thor, in the shell
that runs SAM, run `export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false`: then ultralytics does not
probe the network at import, and does not pip-install into the runtime venv what it finds missing.

**Licences:** GraspGenX's code is Apache-2.0. Its checkpoints are under the NVIDIA Open Model
License. The built-in gripper assets keep the licences of their sources. SAM 3's checkpoint carries
Meta's own licence, shown on its Hugging Face page.
