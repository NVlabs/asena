# Grasp perception: a prompted mask and generated grasps (SAM and GraspGenX on the Thor)

This document tells you how to grasp an object with the robot (a Unitree G1 EDU) through the grasp
lane. The steps: install the models on the Thor, take a look, plan a chain, and approve its cards.

The grasp lane works in these steps. You, or the coding agent, point at an object in the head camera
image. SAM returns the mask. GraspGenX proposes grasps for the YAM gripper. The planner's checks pick
a chain that the arm can play. Every stage of the chain is a card.

The source of each `just` recipe is `just/g1-real.just`. If this text and the recipe disagree, read
the recipe.

Nothing in this document changes how motion happens. Every arm stage and every jaw motion is a card.
A person approves each card on the deck. HALT, KILL and RELEASE R work as always
(`docs/CODING_AGENT_COOKBOOK.md` §3 and §4d). The three recipes of §2 install software. They command
no motion.

---

## 1. What runs where

```
 the Mac                                      the Thor ($CAPRA_THOR_HOST)
 ───────                                      ─────────────────────────────────────────
 this repo, just groot-grasp-*                $CAPRA_ROOT                           the mirror (rsync)
 ~/.capra/weights        ── grasp-sync ──▶    ~/.capra/weights                      SAM + GraspGenX weights, wheels, the YAM gripper
 ~/.capra/src/GraspGenX  ── grasp-sync ──▶    ~/.capra/src/GraspGenX                the upstream clone, unmodified
 ~/.capra/venvs/sam          SAM (MPS)        the runtime venv ($CAPRA_PY)          SAM and the planner; the installer never writes to it
 ~/.capra/venvs/graspgenx    GraspGenX (CPU)  $CAPRA_HOME/.venv_graspgenx           GraspGenX: made by the installer, on the runtime venv's torch
 grasp_plan.py  (numpy, OpenCV, mujoco)       device server :5580                   the looks (/raw/oak…) and the cards (/tool/upper_body)
 browser ──▶ http://<thor-ip>:8092/           the deck: one card per stage
```

The planner (`backends/g1_real/grasp/grasp_plan.py`) starts SAM and GraspGenX as two other
interpreters. It finds them by the machine that it runs on. So the same command works on both
machines, each with its own venvs. §3 lists the three ways to split
the work. `backends/g1_real/grasp/README.md` is the manual of the files.

---

## 2. Install: sync, install, check

### 2.1 What you need on the Mac

The weights and the GraspGenX clone live outside the repo, under `~/.capra/`. `just
groot-grasp-sync` copies them to the Thor. The Thor needs no Hugging Face token.

| Item | Where on the Mac | Where it comes from |
|---|---|---|
| SAM 2.1 base | `~/.capra/weights/sam2.1_b.pt` (162 MB) | The ultralytics assets release (`https://github.com/ultralytics/assets/releases`). `sam2.1_l.pt` is optional |
| The GraspGenX source | `~/.capra/src/GraspGenX` | `https://github.com/NVlabs/GraspGenX`. The installer reads its torch pin from its `pyproject.toml` |
| The GraspGenX checkpoints | `~/.capra/weights/graspgenx/graspgenx_checkpoints/release/{gen/epoch_736.pth, dis/epoch_1056.pth}` | The release checkpoints of GraspGenX (its README says where to get them) |
| aarch64 wheels for GraspGenX's imports | `~/.capra/weights/graspgenx/wheelhouse_linux_aarch64_cp312/` | Optional. Without them, stage `ggx` stops, unless `GRASP_ALLOW_PYPI=1` on a Thor with internet |
| The YAM gripper for GraspGenX | `~/.capra/weights/graspgenx/custom_grippers/x_grippers/yam_finray/` | Generated from this repo by `yam_graspgenx.py`. The sync script writes it |
| SAM 3 (text prompts, optional) | `~/.capra/weights/sam3.pt` | Gated on Hugging Face (§6) |

The Mac's SAM venv is `~/.capra/venvs/sam`. `backends/g1_real/grasp/README.md` gives the two
commands that make it. A GraspGenX venv on the Mac (`~/.capra/venvs/graspgenx`) is optional: it is
row C of §3. Make it as the GraspGenX README says.

### 2.2 Sync, install and check

This takes about ten minutes. Most of that time is the first copy. The robot can be standing or not.
The stack can run or not. Nothing in this section moves anything.

```bash
# 0. the session's usual start (cookbook §2): the Thor answers and carries this checkout
just thor-status
just groot-sync-all && just groot-drift

# 1. the weights and the GraspGenX clone: about 2.8 GB the first time, seconds after that
just groot-grasp-sync
#    ends with:  [grasp-sync] identical on both machines. Next: just groot-grasp-install

# 2. install and smoke-test: a few minutes, safe to repeat
just groot-grasp-install
#    ends with three lines like these (the numbers are the Thor's own):
#      SAM 2.1    usable         sam2.1_b.pt on cuda:0 · encode … s · … ms per prompt
#      SAM 3      not installed  no sam3.pt (gated checkpoint): docs/GRASP_PERCEPTION.md §6
#      GraspGenX  usable         cuda · … s per pass warm (…) · about 1000 of 3008 proposals >= 0.7 · gripper yam_finray · ggx_propose.py answers

# 3. any time later: what is usable now? It installs nothing.
just groot-grasp-check            # runs both models: about a minute
just groot-grasp-check --quick    # files and imports only: seconds
```

The installer runs these stages. `just groot-grasp-install ggx smoke` runs only the named stages.

- **`sam`**: This stage checks the venv's imports, the grasp code in the mirror, and
  `sam2.1_b.pt`. It compares the size and the sha256 of `sam2.1_b.pt` with the Mac's copy. It
  measures how long `import ultralytics` takes without `YOLO_OFFLINE`. Then it runs
  `backends/g1_real/grasp/selftest.py` and reports the compute device and the encode time.
- **`sam3`**: This stage reports the gated checkpoint as absent. If the checkpoint is there, it
  reports what the venv lacks for it, then runs its selftest (§6).
- **`ggx`**: This stage makes `$CAPRA_HOME/.venv_graspgenx` with uv on the interpreter of the
  runtime venv. It checks that the new venv is a tree of its own. It writes one `.pth` file that puts
  the packages of the runtime venv and the GraspGenX source on the new venv's path. It installs with
  `--no-deps`, from the wheelhouse, only the packages that do not import yet. It never installs from
  PyPI unless you set `GRASP_ALLOW_PYPI=1`. It links the checkpoints into the clone's `ext/`, so that
  `import graspgenx` never clones 1.6 GB. It writes the YAM gripper with
  `yam_graspgenx.py --out ~/.capra/weights/graspgenx/custom_grippers`.
  **The stage does not honour GraspGenX's pins, on purpose.** GraspGenX asks for torch<2.7. That
  version does not exist for CUDA 13 on aarch64. So the stage does not pip-install GraspGenX, and
  GraspGenX runs on the torch of the runtime venv. The stage prints the pins that it found beside
  what it runs on. It leaves the same text in `.venv_graspgenx/CAPRA_OVERLAY.txt`. It never writes
  into the runtime venv.
- **`smoke`**: This stage sends a synthetic 12 × 4 × 2 cm box through GraspGenX on the GPU. It
  times a cold pass and a warm pass. It prints the counts beside the reference counts: 3008
  proposals, about 1000 at 0.7 or more, all of the best 100 clear. Then it sends the same box
  through `ggx_propose.py`, the planner's own entry point.

**If a stage fails**, the installer prints `*** FAILED · stage '…' · step: …`, the reason, a
`fallback:` line, and the command that runs that stage again. The next stage still runs. The log
stays on the Thor in `/tmp/grasp-install.log`.

| It says | It means | Do |
|---|---|---|
| `sam2.1_b.pt is not in …` / a checkpoint `is missing` | The copy did not happen. | Run `just groot-grasp-sync`. |
| `… is N bytes, the Mac's copy is M` | A transfer stopped early. | Run `just groot-grasp-sync` again. It resumes the transfer. Then run the stage. |
| `…/selftest.py is missing` | The mirror is old. | Run `just groot-sync-all`. |
| `cuda: NONE` (SAM) or `torch reports no CUDA device` (GraspGenX) | The venv is not the expected one, or a plain ssh shell cannot see CUDA. | Check CUDA in the runtime venv from a login shell on the Thor. Until you have a fix, use §5. |
| `no wheels at …` | The wheelhouse did not arrive. | Run `just groot-grasp-sync`. The installer never goes to PyPI by itself. |
| `the wheels did not install` | A wheel does not fit the Thor. | Read uv's own message above the line. If the Thor has internet, run on the Thor: `GRASP_WHEELHOUSE=/nonexistent GRASP_ALLOW_PYPI=1 bash $CAPRA_ROOT/scripts/g1/install_grasp_thor.sh ggx`. This uses PyPI, the same versions, still with `--no-deps`. |
| `… is not a venv of its own` / `would not load the synced clone` | `.venv_graspgenx` is an alias of the base venv, or another `graspgenx` sits before the clone on the path. The installer wrote nothing. | Move the venv away with `mv`. Run the stage again. |
| `the base venv does not provide '…'` | The runtime venv is not what the script expected. | The line names the one `uv pip install` command that adds the package to `.venv_graspgenx`. |
| `the numbers are not the Mac's` | GraspGenX runs on this GPU, but it returns other numbers. | Do not use it. Use `--generator geometric` (§5). Keep the log. |
| `ggx_propose.py exits …` | GraspGenX runs, but the planner's call of it fails. | Its message is above the line. Until you have a fix, use `--generator geometric`. |

---

## 3. Where the planner runs

The machine that runs the planner decides where the two models run:

| | SAM | GraspGenX | To get it |
|---|---|---|---|
| A. Planner on the Mac, GraspGenX on the Thor | Mac (MPS) | **Thor (GPU)**, its server | On the Thor, in a tmux pane, run the server line that the installer printed (`… graspgenx_server.py … --host 127.0.0.1 --port 5791`). On the Mac, run `ssh -N -L 5791:127.0.0.1:5791 $CAPRA_THOR_HOST` in a second terminal, then `export CAPRA_GGX_SERVER=tcp://127.0.0.1:5791`. |
| B. Everything on the Thor | **Thor (GPU)** | **Thor (GPU)**, one process per grasp | On the Thor, run `cd $CAPRA_ROOT`. Then run steps 1 and 3 of §4 with `$CAPRA_PY` in place of `uv run …`, with the look at `/tmp/grasp/g1`, and without `--base`. The default is this machine's device server. Copy `/tmp/grasp/g1_rulers.png` to the Mac to pick the pixel. Copy `/tmp/grasp/g1_plan/` to the Mac for the preview and the cards. |
| C. Everything on the Mac | Mac (MPS) | Mac (CPU, about 0.8 s per pass) | Nothing. These are the defaults. |

**WARNING:** Always start GraspGenX's server (row A) with `--host 127.0.0.1 --port 5791`, and always
use the tunnel. The server has **no authentication, and its default port, 5556, is the SONIC
planner's port**.

The planner reads the rooms on a clearance model of the real fingers if `CAPRA_GRASP_REAL_MODEL` (or
`--clearance-model`) names one. Otherwise it reads them on the platform's model, with the travel box
of the real fingers added. Row B needs mujoco in the runtime venv. The installer's last lines say
whether mujoco is there, and which interpreter and assets the planner will find.

**Through the server (row A), the answer changes from run to run.** No seed reaches the server, so
every request is a new draw. The one-process paths (rows B and C) use a seed. CUDA can draw other
proposals than a CPU for the same seed.

Read the `[5/7 chains]` lines. If the first choice is not the one you want, plan again or use
`--pick N`.

---

## 4. Per grasp: look, pick a point or a box, plan, preview, cards

**Before the first grasp of the session**, run these commands (cookbook §2, step 4b):

```bash
just groot-oak-up stereo                     # the head camera with depth; the head calibration must be installed
just groot-gripper-service motion            # `motion left` for the left gripper
just groot-gripper home                      # nothing between the jaws: they sweep to the open stop
just groot-gripper calibrate right --yes     # EMPTY jaws. Until this has run, HOLDING cannot be trusted (§7)
just groot-gripper open right --width-mm 26  # the jaws rest at 26 mm
just groot-token-pull                        # the gate token, for a planner on the Mac that reads /raw
```

**1. Look.** A look is one frame of the head camera with its depth, the body's joints at that
moment, and the installed calibration. The robot must stand still, with the arm at rest, when you
take the look. Run this on the Mac, from the repo root:

```bash
L=data/grasp/looks                     # your looks directory (git ignores data/); g1 is this look's name
uv run --no-sync python backends/g1_real/grasp/grab_look.py $L/g1 --base http://<thor-ip>:5580
```

The command only reads from the device server. It writes `g1_rgb.jpg`, `g1_depth.zip`,
`g1_body.json`, `g1_calib.json`, `g1_frame.json` and `g1_rulers.png`. The last file is the whole
frame as `head_look` draws it, with rulers in full-frame pixels. The command refuses, and writes
nothing, in three cases:

- The body sample is more than one second from the frame.
- The device server says that the installed calibration was not solved in this frame's image.
- The lens of the depth image is unknown.

The command never writes over a look (`REFUSED: a look named g1 exists`): the next look is `g2`.

**2. Pick a point or a box** on `g1_rulers.png`. Give the point or the box in full-frame raw
1280×800 pixels (u to the right, v down), as the rulers show them.

- One point on the object is enough for a plain object.
- If the object carries print or has parts, give a box (`--box x0,y0,x1,y1`). A point on a logo can
  return the logo.
- `--neg u,v` marks a pixel that is not the object.
- For a flat object, give its height (`--height 0.02`). The stereo cannot measure the height of a
  flat object (§7).

**3. Plan.** Run one command on that look:

```bash
uv run --no-sync python backends/g1_real/grasp/grasp_plan.py g1 --looks $L \
    --point 717,530 --height 0.02 --name bar
```

The planner prints seven steps: look, mask, cloud, grasps, chains, correct, plan. It writes these
files beside the look: `g1_plan/bar_plan.json`, its preview `bar_plan_preview.jpg`,
`bar_candidates.json`, and SAM's overlay `bar_sam.jpg`. `bar_candidates.json` lists every candidate
and what became of it. The planner commands no motion.

`--pick 2` takes the second-ranked chain. `--generator geometric` skips GraspGenX. `--side left`
plans the left arm, and `--side auto` tries the left after a NO CHAIN on the right. `--help` lists
every argument. The same command with another pixel, a box or `--pick` plans the same look again.
The next grasp is a new look under another name (`g2`).

The planner refuses a prompt that took the desk, the floor or the background instead of one object
(`REFUSED: …`, exit 2). The test: a mask over a tenth of the frame, or an object longer than 40 cm.
The refusal line gives the mask's size and names `bar_sam.jpg`. Then give another pixel on the
object, or a box.

**The pixel and the body must belong to the frame.** The plan takes the waist, the tilt and the
arm's start pose from the look's body sample. It takes the object from the look's frame. The device
server serves a named frame of any age, but only the NEWEST body sample. So:

- `--live URL` replaces step 1. It takes the newest look inside the planner, in one command. Use it
  if you already know the pixel from a `head_look` of a moment ago, and nothing moved since. A pixel
  is a prompt, and `bar_sam.jpg` shows what the prompt took. The planner never overwrites a look
  (`REFUSED: --live would overwrite a look that exists`).
- `--live URL --seq N` names a frame that a `head_look` pinned. Its body sample is the one of NOW.
  If that sample is more than one second from the frame, the planner refuses the look and writes
  nothing.

  **WARNING:** Use `--stale-body-ok` (on `grab_look.py` and on `grasp_plan.py`) only if the robot
  has not moved since the pin: no arm stage, no step, no lean. The flag is your statement of that.
  The waist yaws 2° to 4° while the arm reaches (§7). A frame pinned during a reach, and planned
  after it, can be 12 mm to 23 mm off at the desk's edge. The poster's waist guard cannot see this
  error. If in doubt, take a new look.

**4. Preview, before any card.** Show the preview image. It shows the look with the object's outline
and the desk's edge. It also shows the open gripper drawn at the end of each stage: 1 PRE-GRASP,
2 SLIDE IN / 3 CLOSE, 4 LIFT.

Read the planner's `[5/7 chains]` lines with the preview. They say which candidate won: a GraspGenX
proposal or a geometric one. They give its rooms in millimetres to the robot's own body and to the
desk. They say why the other candidates failed. A person must approve the preview before you post
any card.

**5. Cards.** Post the chain. Every stage becomes its own card on the deck,
`http://<thor-ip>:8092/` (the same page is at `/agent`).

Before it posts, the poster rebuilds the stages on the live joints, validates them, and repeats the
planner's own checks. The poster refuses three things:

- A waist more than 0.05 rad from the look's waist. `--waist-ok` overrides this check.
- A plan that does not carry its object.
- A plan that does not say how its look was paired with its body sample.

The poster names a plan whose look passed on `--stale-body-ok`. `--dry` stops before the post.

```bash
P=$L/g1_plan/bar_plan.json       # what step 3 wrote
post() { uv run --no-sync python backends/g1_real/grasp/grasp_post.py "$@"; }
post $P reach --base http://<thor-ip>:5580 --dry   # reads the joints, rebuilds, validates; posts nothing
post $P reach --base http://<thor-ip>:5580         # ONE card: out to the pre-grasp, hold 2 s, back. Where does the hand land?
post $P chain --base http://<thor-ip>:5580 --dry
post $P chain --base http://<thor-ip>:5580         # six cards: OPEN, PRE-GRASP, SLIDE IN, close, LIFT, CARRY
```

**Note:** `post` is a shell function on purpose. zsh does not split a command kept in a variable, so
`POST="uv run …"; $POST …` ends in "no such file or directory".

The gate token for the live-joints read comes from `$CAPRA_TOK`, or else from `~/.capra/gate_token`
(`just groot-token-pull`). The call waits for the person's decision on each card, and it prints where
each stage landed.

**WARNING:** Give GO on a card only if the HEAD CAM pane shows the jaws where the card says.

After a stage ends, the arm holds its position for a bounded window (30 s) while the next card waits.
The card counts down. Then the arm goes home slowly and the chain ends. Decide before the window
ends, and give GO promptly (cookbook §4d).

**6. After every stage, read the landing** in the tool's answer
(`settled (torso frame, grip): right … mm off the command`). The planner applies two corrections
from a corrections file: the hand's offset from its command, and the torso's shift while the arm is
out. It commands each stage with the offset that the hand showed at that stage. Three files ship in
`backends/g1_real/grasp/`:

- `grasp_corrections.json`, the default: the right hand at an edge pinch (the gripper level in front
  of a desk's edge, jaws vertical, at about the height of the torso origin).
- `grasp_corrections_right.json`: the right hand at a side pinch of an upright object at chest
  height.
- `grasp_corrections_left.json`: the left hand at a side pinch of an upright object.

Give `--corrections <file>` once per hand. Each file names its side, and the hand that plans takes
the file measured on it. The agent's `grasp_plan` tool passes the two side-pinch files. Every file is
a prior from one family of poses on one robot. `--no-hand-offsets` and `--no-torso-shift` turn the
parts off. Measure again on your robot after each chain.

### 4b. At a counter: what changes

A counter at chest height changes the per-grasp steps:

- **The counter's edge.** On a dark counter, `find_desk_edge` can fall back to the stereo and put the
  front edge 6 cm to 8 cm too far, on the counter top. Draw the planner's edge on the look before you
  trust it. If the edge is wrong, pass the line that you can see as `--edge=KE,BE`. The line is
  x = KE·y + BE in the torso frame.
- **Too few points on the counter.** If `[3/7]` refuses with `only N stereo points on the desk within
  25 cm`, pass `--desk-radius 0.55`.
- **`--waist`** plans the waist with the arm (pitch and a little roll). The planner locks the waist
  yaw, because a yaw turn during SLIDE IN moves the grip by centimetres. With the waist free, the
  left arm at rest can touch the left hip in the MuJoCo model, and the poster then refuses. Try the
  arm alone first.
- **Where the object must stand.** Straight in front of the shoulder of the grasping hand (for the
  right hand: torso-frame y of about −0.11 to −0.18). No more than about 0.54 m in front of the torso
  origin. Between 5 cm and 6 cm in from the counter's edge. The straight arm reaches 0.56 m from the
  shoulder. Move the object 3 cm farther, or 3 cm toward the body's centre, and only grasps a
  finger's width above the counter remain. The poster refuses those on the live joints. Prefer a chain
  with 20 mm or more of desk room in the `rooms mm` of `[5/7]`.
- **Read `[5/7 chains]`.** A `*** CARRY:` line means that the arm goes home the way it came, and the
  held object can hit the counter.
- **A denied or expired card.** The drive brings the arm home slowly.

  **WARNING:** Never leave a card to expire with the arm over the counter. Approve within the 30 s
  window, or deny deliberately.
- **GO** is press-and-HOLD for a quarter second, until the hint reads `GO sent`. A tap does nothing.
  Any refusal ends the chain. `upper-body motion only while standing still` means that the drive's
  odometry read more than 8 cm/s at the GO. Post the chain again.
- **Battery.** The robot uses about 1 % per 1.5 min with the arm out. A look, a plan and a chain take
  about 4 min.

  **WARNING:** Do not override the battery floor. At 20 %, the drive refuses all motion. A release
  stays available.
- **The left gripper.** The recipes: `just groot-gripper-service motion left`,
  `just groot-gripper home left`, `just groot-gripper state left`. A left-side plan posts and closes
  like a right-side plan. Treat the first left reach as a calibration reach.
- **The jaws rest at 26 mm and open as the chain's first card.** After `home` and after any release,
  run `just groot-gripper open <side> --width-mm 26`.

### 4c. From the agent on the Thor

In mode `coding_agent`, the device server serves the same loop as three tools. So a task on the deck
can say "grasp the red can". The loop:

1. `grasp_look("can")`. The agent reads the picture and picks the pixel.
2. `grasp_plan(look, [u, v], "can", side="auto")`. This takes 1 min to 3 min on the Thor. The
   corrections files of both sides go in. A NO CHAIN comes back with the stance to take, as a
   `nudge`.
3. `grasp_post(plan)`. This posts the six cards. The person approves each card. It returns the
   chain's outcome.

The device server runs the planner and the poster under the robot's own user account. The jail
cannot run them. The device server keeps the look and the plan under
`/srv/capra_agent/scratch/grasp/`. The walk to the counter is the agent's own `goto` or `nudge`.

## 5. When a piece is not usable

| Not usable | The lane falls back on | How |
|---|---|---|
| GraspGenX on the Thor | **The geometric candidates**: an edge pinch, top-down and side pinches, through the same screen and the same chain. | Automatic if GraspGenX does not answer. Step 4 of the planner says which generator ran. The planner does not read the installer's verdict. If stage `smoke` failed but GraspGenX still answers with wrong numbers on this GPU, force the fallback with `--generator geometric`. |
| GraspGenX on the Thor, but you want its proposals | The Mac's GraspGenX on the CPU (row C of §3). | Use the defaults on the Mac. |
| SAM on the Thor | SAM on the Mac, against the live robot. | Use row A or C of §3. The look comes over the network. Run `just groot-token-pull` first. |
| SAM altogether | A mask that you supply. | Run `grasp_plan.py … --mask mask.png`. |
| The prompt took the desk, the floor or the background | Nothing. The planner stops at step 3 (`REFUSED: the mask is … px, …% of the frame, and the thing it gives measures …`, exit 2). | Give another pixel on the object, or `--box`. `<name>_sam.jpg` shows what the mask took. |
| The planner finds no chain | Its reasons, per candidate. | Read `<name>_candidates.json`. The usual reason is reach (§7). If the planner built no candidate at all, the `NO CHAIN` line itself says what each generator answered. |
| A refused look: the body sample is not the frame's | A new look. | See §4, step 1, and "The pixel and the body must belong to the frame". |

---

## 6. SAM 3 (text prompts): the gated weights

SAM 2.1 needs none of this section. Points and boxes work with it. SAM 3 adds a phrase
(`--text "the green snack bar"`). Its code path is written (`segment.py`, ultralytics'
`SAM3Predictor` and `SAM3SemanticPredictor`) and **has never run**.

1. **Request access. It is not instant.** Sign in on Hugging Face, open
   <https://huggingface.co/facebook/sam3> and fill in "Request access". Meta gates the repository
   with manual approval. Ultralytics never downloads this file.
2. **After the approval, on the Mac**, put the file `sam3.pt` at `~/.capra/weights/sam3.pt`. The
   file is 3,450,062,241 bytes, and the listing's sha256 begins with `9999e2341cee`. Get the file from
   the page's "Files and versions" tab, or with a token of that account:
   ```bash
   ~/.capra/venvs/sam/bin/hf auth login
   ~/.capra/venvs/sam/bin/hf download facebook/sam3 sam3.pt --local-dir ~/.capra/weights
   ```
3. **Try it on the Mac first.**
   ```bash
   ~/.capra/venvs/sam/bin/python backends/g1_real/grasp/selftest.py --model sam3.pt
   ~/.capra/venvs/sam/bin/python backends/g1_real/grasp/segment.py --model sam3.pt \
       --image $L/g1_rgb.jpg --text "snack bar" --overlay /tmp/sam3.jpg
   ```
4. **To the Thor.** Run `just groot-grasp-sync`. It carries everything under `~/.capra/weights`, so
   it moves 3.5 GB more. Then run `just groot-grasp-install sam3`. That stage checks the file. Then it
   checks whether the runtime venv has `timm` and ultralytics' CLIP fork. If not, it prints the two
   `uv pip install … --no-deps` lines and stops. A person must decide to add packages to that venv,
   because the stack's units run from it. One of the two lines needs internet on the Thor. If the
   venv has the packages, the stage runs the selftest with `sam3.pt`.
5. **Use it.** Set `CAPRA_SAM_MODEL=sam3.pt` (or pass `--sam-model sam3.pt`) and give `--text "…"`.
   A point or a box given with the phrase picks among the instances that SAM 3 finds.

If the gate stays shut, another route to text prompts is Grounding DINO, which gives SAM 2.1 a box.
That route is not built.

---

## 7. Known limits, as measured

Measured on the robot, right arm, at a desk:

- **SONIC puts the hand 1–3 cm from its command, and the offset does not repeat from run to run.**
  Settled grip against command, at the pre-grasp: 17 mm to 28 mm. At the grasp: 7 mm to 33 mm. At the
  lift: 28 mm to 45 mm. The corrections files hold means. A mean does not make a run repeat. Read the
  landing after every stage.
- **The waist yaws 2–4° while the arm reaches.** While the arm is out, objects fixed to the desk
  appear further to the robot's left in the torso frame. The offset is 16 mm to 26 mm, compared with
  the look. You take the look with the arm at rest.
- **Stereo depth on a shiny wrapper is poor.** A 20 mm bar read 7 to 21 mm, look to look. So the
  planner places a flat object from its outline on the desk plane, and you give its height.
- **The desk plane's height is the weak number.** The same desk came out 18 mm to 21 mm apart across
  seven looks. Lay the calibration board on the desk once and compare, before you trust a grasp
  height to better than 1 cm.
- **The gripper's HOLDING reading is unreliable until `just groot-gripper calibrate right --yes` has
  run with empty jaws.** HOLDING means that the jaws stopped wider than the calibrated empty width.
  Without the calibration, there is no measured empty width to compare with. On a gripper whose
  fingers meet before the gripper core's span bound (5.5 rad), the calibration refuses
  (`span … is shorter than 5.5`). The gripper then reports widths through the prior calibration, and
  a close on nothing reads about 21 mm HOLDING.
- **A desk at torso height, with its near edge about 0.33 m in front, leaves little reach.** The
  straight front pinch is mostly out of reach. Top-down and oblique pinches are not out of reach.
- **A GraspGenX score says nothing about reach or the desk.** Proposals come from below and through
  the desk. GraspGenX's own scene filter passes a jaw pushed under the desk's top. The planner's
  screen refuses those. Room ranks together with score.
- **The platform's model ends the jaws at 0.205 m. The real fingers end at 0.222 m.** The planner
  keeps the real finger ends 12 mm short of the desk. `validate()` alone does not.
- **A point on print can return the print.** Check SAM's overlay. Give a box.
- **Two processes per grasp cost seconds each** on the Thor, for the imports and the load of the
  models. The server of §3 row A keeps GraspGenX loaded.
- **After a cold start of the robot**, the Thor can miss every USB device behind its external hub:
  the two CAN dongles and the head camera. A person then plugs the hub's dongle in again. Run `lsusb`
  first, then `just groot-grippers`.

---

## 8. Reference

**Paths. They are the same on both machines unless marked.**

| | |
|---|---|
| SAM weights | `~/.capra/weights/sam2.1_b.pt` (162 MB, the one to use), `sam2.1_l.pt`, and `sam3.pt` once you have it. `$CAPRA_WEIGHTS` moves the directory. |
| GraspGenX checkpoints | `~/.capra/weights/graspgenx/graspgenx_checkpoints/release/{gen/epoch_736.pth, dis/epoch_1056.pth}` |
| The YAM gripper for GraspGenX | `~/.capra/weights/graspgenx/custom_grippers/x_grippers/yam_finray/`. To regenerate it, run `yam_graspgenx.py --out ~/.capra/weights/graspgenx/custom_grippers`. |
| aarch64 wheels | `~/.capra/weights/graspgenx/wheelhouse_linux_aarch64_cp312/` |
| The clone | `~/.capra/src/GraspGenX`. The installer makes its `ext/` links on the Thor. |
| Venvs, Thor | the runtime venv (`$CAPRA_PY`: SAM, the planner), `$CAPRA_HOME/.venv_graspgenx` (GraspGenX) |
| Venvs, Mac | `~/.capra/venvs/sam`, `~/.capra/venvs/graspgenx`. The planner uses the repo's venv. |
| Logs, Thor | `/tmp/grasp-install.log`, and each run's own directory `/tmp/grasp-install.XXXXXX/` |

**Environment variables that the planner reads**: `CAPRA_SAM_PYTHON`, `CAPRA_SAM_MODEL`,
`CAPRA_SAM_DEVICE`, `CAPRA_WEIGHTS`, `CAPRA_GGX_PYTHON`, `CAPRA_GGX_ASSETS`, `CAPRA_GGX_SERVER`,
`CAPRA_GGX_GRIPPER`, `CAPRA_GGX_TIMEOUT`, `CAPRA_GRASP_REAL_MODEL`. The docstring of `grasp_plan.py`
describes them.

**CAUTION:** On the Thor, in the shell that runs SAM, run
`export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false`. Then ultralytics does not probe the network at
import, and it does not pip-install into the runtime venv what it finds missing.

**Port.** The port is 5791, on loopback, and only if you start GraspGenX's server (§3 row A). It
belongs to no unit. **WARNING:** **Never 5556**. Do not start the server on port 5556, because the
drive publishes SONIC's planner frames on that port.

**The installer's own switches**: `CAPRA_ROOT`, `CAPRA_HOME`, `CAPRA_PY`, `CAPRA_WEIGHTS`,
`GRASP_GGX_VENV`, `GRASP_GGX_SRC`, `GRASP_WHEELHOUSE`, `GRASP_SAM_PY`.

`GRASP_ALLOW_PYPI=1` lets stage `ggx` fetch from PyPI if there is no wheelhouse. `GRASP_ALLOW_CPU=1`
lets the smoke tests run without CUDA.

**CAUTION:** Use `GRASP_ALLOW_CPU=1` only for a rehearsal, never on the Thor. The installer's header
lists its assumptions about the Thor.

**Licences.** GraspGenX's code is Apache-2.0. Its checkpoints are under the NVIDIA Open Model
License. The built-in gripper assets keep the licences of their sources. SAM 3's checkpoint carries
Meta's own licence, shown on its Hugging Face page.

**Read next.**

- `backends/g1_real/grasp/README.md`: the files of the perception half and of the planner.
- `docs/CODING_AGENT_COOKBOOK.md` §2 to §4d: the session, the cards, the stop tiers.
- `refs/robot/grasp/README.md`: the agent's own grasp procedure.
