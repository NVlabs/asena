# Grasp perception and the grasp planner (SAM, the head camera, GraspGenX)

This document is the manual of the tools in `backends/g1_real/grasp/`. The operator's procedure
(install, look, plan, cards) is in `docs/GRASP_PERCEPTION.md`.

You, or the coding agent, look at the frame of the head camera. You name the object with a pixel on
the frame or with a box around the object. With SAM 3, a phrase also works. The tools give back the
exact pixels of the object, its position in `torso_link`, and a point cloud that a grasp generator
can take. The planner then turns one look and one prompt into a stage chain that the platform
accepts.

```
look (rgb + stereo depth + body + calibration)      a point | a box | a phrase
        │                                                   │
        └──────────────► segment.py   SAM 2.1 / SAM 3 ◄─────┘      the object's mask, a score
                              │
                         points.py    desk_plane        tilt from gravity, height from stereo
                              │       mask_to_points    centre, axes, extents, height, footprint
                              │       object_cloud      depth points, or a synthetic prism if flat
                              │       scene_cloud       what surrounds it (+ the desk it hides)
                              ▼
            <name>.json  <name>_cloud.json / .npz  ───►  GraspGenX, or the geometric candidates
                              │
                         grasp_plan.py   screen, chains on the robot model, corrections, preview
                              ▼
                         <name>_plan.json  ───►  grasp_post.py  ───►  one card per stage
```

Nothing in this directory commands the robot (a Unitree G1 EDU) by itself. The tools read the `/raw`
routes of the device server, or files. The poster only proposes cards. Every returned value is in
`torso_link` (x forward, y left, z up of the chest, metres). This is the frame that
`upper_body.solve_hands(..., frame="torso")` takes.

## On the Mac

```bash
# the SAM venv, once (uv refuses to make a venv where one exists)
uv venv ~/.asena/venvs/sam --python 3.12
uv pip install --python ~/.asena/venvs/sam/bin/python ultralytics==8.4.120 torch torchvision \
    opencv-python numpy pillow timm git+https://github.com/ultralytics/CLIP.git pytest
PY=~/.asena/venvs/sam/bin/python

$PY backends/g1_real/grasp/selftest.py                       # a painted desk through the pipeline: ALL PASS
$PY backends/g1_real/grasp/segment.py --image <look>_rgb.jpg \
    --point 717 530 --out /tmp/grasp/mask.png --overlay /tmp/grasp/overlay.jpg   # --box X0 Y0 X1 Y1, --neg U V
$PY backends/g1_real/grasp/locate.py --look <look> --point 717 530 --height 0.02 --name bar

# the geometry alone needs no torch (the repo venv)
uv run --no-sync python backends/g1_real/grasp/points.py \
    --look <look> --mask /tmp/grasp/mask.png --height 0.02 --cloud /tmp/grasp/bar.npz
uv run --no-sync pytest tests/test_grasp_points.py tests/test_grasp_segment.py \
    tests/device/test_grasp_live_look.py -q
```

`<look>` is the prefix of a look: `<look>_rgb.jpg`, `<look>_depth.zip`, `<look>_body.json`,
`<look>_calib.json`. `grab_look.py` writes one from the device server.

`locate.py` writes these files:

- `bar.json`: the pose, the plane, the candidates of SAM, and every caveat.
- `bar_mask.png` and `bar_overlay.jpg`.
- `bar_cloud.json`: the per-object file of GraspGenX, with the top-level keys `pc` and `pc_color`.
- `bar_cloud.npz`: `points` is the object, and `scene` is what surrounds it.

**Against the live robot.** SAM can run on the Mac while the look comes over the network. A token
gates the `/raw` routes from the network, so pull the token first:

```bash
just groot-token-pull
~/.asena/venvs/sam/bin/python backends/g1_real/grasp/locate.py \
    --live http://<thor-ip>:5580 --point 717 530 --height 0.02 --name bar
```

On the Thor, the same command runs with `$ASENA_PY` and `--live` (the default is this machine's
device server). `--seq N [--run R]` names the frame that a `head_look` pinned. The device server
serves only the NEWEST body sample, so a pinned frame comes with the body of now. If the two are more
than one second apart, the tool refuses the look, unless `--stale-body-ok` says that the robot has
not moved since the pin.

**Without the robot.** `replay_look.py` runs the real device server app on 127.0.0.1 and serves one
recorded look:

```bash
uv run --no-sync python backends/g1_real/grasp/replay_look.py <look> --calib <look>_calib.json &
sleep 5    # until it says "serving ... on http://127.0.0.1:5599"
~/.asena/venvs/sam/bin/python backends/g1_real/grasp/locate.py \
    --live http://127.0.0.1:5599 --point 717 530 --height 0.02 --name bar --out /tmp/grasp
kill %1
```

## From Python

```python
import sys; sys.path.insert(0, "backends/g1_real/grasp")
import points as pt, segment as sg, locate

look = pt.load_look("<look>")                       # image_bgr, depth_m, K, dist, waist, rpy
T = pt.load_calib("<look>_calib.json")              # T_torso_cam_optical (4, 4)
sam = sg.Segmenter("sam2.1_b.pt")                   # loaded once, on the first image

found = locate.locate(look, T, sam, point=(717, 530), height_m=0.02)
obj = found["object"]            # centroid, top_centre, axes, extents, near_end, far_end, notes
found["cloud"]["pc"]             # (N, 3) float32 torso_link; ["synthetic"] says what it is
cup = locate.locate(look, T, sam, box=(418, 340, 576, 517))   # its own plane, measured near it

# or the parts
sam.set_image(look["image_bgr"])                    # encode once (the slow part)
r = sam.predict(point=(717, 530))                   # mask, score, candidates, rule
cam = (look["depth_m"], look["K"], look["dist"], T)
plane = pt.desk_plane(*cam, look["waist"], look["rpy"], near=r["mask"])
obj = pt.mask_to_points(r["mask"], *cam, plane, height_m=0.02)
cloud = pt.object_cloud(obj, 2048, look["image_bgr"])
scene = pt.scene_cloud(*cam, exclude=r["mask"], centre=obj["centroid"], plane=plane,
                       snap_m=0.015, under=obj)
pt.save_cloud("bar_cloud.npz", cloud, scene=scene)
```

## Files

- `segment.py`: SAM with a prompt. `Segmenter(model, device).predict(image_bgr, point= | points=,
  labels= | box= | text=)` → `{mask, score, area, bbox, covers, rule, candidates, …}`.
  `segment(image_bgr, …)` returns `(mask, score)`. The functions that need torch and ultralytics
  import them inside the function body, so `import segment` costs numpy and OpenCV only. **Which
  mask**: a lone point is ambiguous, so `segment.py` asks SAM for its three candidates. The answer is
  the smallest of the candidates that contain the point and whose score is within 0.10 of the best
  and at least 0.80. The docstring has the whole rule. A box or several points get the single answer
  of SAM.
- `points.py`: the geometry, with numpy and OpenCV only. Its functions are `desk_plane`,
  `mask_to_points`, `object_cloud`, `scene_cloud`, `save_cloud`, `load_look` and `load_calib`.
  `desk_plane`: the tilt is the pelvis IMU plus the waist joints plus a measured board offset
  (−0.019, −0.007). The height is the median of the inliers of the stereo plane within 25 cm of the
  object. Pixels become rays through `asena/sensors/oak_geometry.py`. `points.py` does not re-derive
  any lens math.
- `locate.py`: the one command, or the one call. It also has `draw()` for the overlay.
- `grab_look.py`: one look from the device server (`/raw/oak`, `/raw/oak_depth`, `/raw/body`,
  `/raw/oak_calib`) into the files that `points.load_look` reads. It also writes
  `<prefix>_rulers.png`: the frame as `head_look` draws it, with rulers in full-frame pixels, to pick
  the pixel on. It only reads from the device server. **A look is one moment.** The tool reads the
  body sample before and after the frame. It keeps the one nearer to the frame's capture time. If
  that sample is more than one second from the frame (`MAX_BODY_GAP_S`), the tool refuses the look
  and writes nothing. The exception is `--stale-body-ok`, which says that the robot has not moved in
  between. A frame named by `--seq` gets the body of now. The tool also refuses a frame in which the
  installed calibration was not solved. It refuses a depth image whose lens is unknown, and a prefix
  that has a look already. It never writes over a look. `load_look` returns the gap as `body_gap_s`,
  from the time stamps of the files. `locate.py` and `grasp_plan.py` apply the same rule to a saved
  look. `grasp_post.py` does not post a plan that does not carry the gap.
- `selftest.py`: a painted desk through the real pipeline. `--no-sam` tests the geometry alone.
- `replay_look.py`: a rehearsal of the live path with no robot. It runs the real device server app
  on 127.0.0.1 and serves one recorded look.
- `yam_graspgenx.py`, `yam_graspgenx_check.py`: the YAM gripper for GraspGenX. Their docstrings are
  the manual. They hold:
  - The `yam_finray` description, from this project's own numbers.
  - The frame between a GraspGenX grasp and the robot's wrist.
  - The numpy tests of a proposal (`check_grasps`, `scene_hits`).
- `grasp_plan.py`: **the grasp planner**, called "the planner" in this document. One look and one
  prompt go in. A validated stage chain, a plan JSON and a preview come out. Its parts:
  - `grasp_candidates.py`: the desk as a solid and its edge, GraspGenX's file protocol, the screen
    with the real fingers, the geometric fallback, the held object.
  - `grasp_stages.py`: the arm. IK, the stages, the rooms, the checks and `verify`.
  - `ggx_propose.py`: the GraspGenX side of the protocol, run in its venv.
  - `grasp_corrections.json`, `grasp_corrections_right.json`, `grasp_corrections_left.json`: the
    corrections (`docs/GRASP_PERCEPTION.md` §4, step 6).
  - `grasp_post.py`: the chain as cards, after the same checks on the live joints.

## What `mask_to_points` returns, and why two sources

The key `method` says which source positioned the object.

- **`"plane"`**: a flat object, or too little valid depth. The object comes from its *outline on the
  desk plane*. This needs no depth on the object at all: the stereo can read a 20 mm bar as anything
  from 7 mm to 21 mm. The footprint is **not** the mask dropped on the desk. A camera that looks down
  at 45° sees the top *and* the near side. So the mask on the desk is the footprint, smeared away
  from the camera by height × k. The mask on the plane, lifted to the object's top, shows the
  footprint smeared toward the camera by the same amount. For an upright prism, the footprint is
  exactly the intersection of the two. Pass `height_m` if you know it. Without it, the tool uses the
  depth's estimate, and the result says how far that estimate can be off.
- **`"depth"`**: the object stands at least 4 cm above the plane with enough valid depth, or there
  is no plane. The centre, the axes and the extents come from its filtered depth points. These points
  are the *visible* surface. `by_plane` is there beside it, to compare. It is the fit of the outline,
  with the height from the depth.

The top-level keys come from the chosen source:

- `centroid`: the middle of the object's box.
- `top_centre` and `base_centre`.
- `axes`: three rows. The long axis in the plane, pointed back at the robot. The short axis. The
  normal of the plane.
- `extents`: length, width, height.
- `near_end` / `far_end`: the ends of the long axis on the top face.
- `footprint`: a polygon on the plane.
- `height_m` + `height_source` (`given` | `depth` | `None`).
- `points`: the filtered valid-depth points.
- `notes`: every caveat that applies to *this* result.

`by_plane` and `by_depth` hold each source's own fit.

`object_cloud` gives the depth points for a `"depth"` object (partial, `synthetic: False`). For a
`"plane"` object, it gives a **synthetic prism**: the footprint polygon extruded to the height, with
top, sides and bottom. Then `synthetic: True`, and `source` says so in words.
`synthesize=True/False` forces either result. `scene_cloud(..., under=obj)` puts back the desk that
the object hides, inside the hull of the desk points that the camera sees. So a grasp with a jaw
under the object collides with something, except under the part that hangs over the desk's edge.

`desk_plane` reports `local_mm`: where the stereo's own surface, right around the object, sits
against the plane. It warns past 8 mm. `mask_to_points` says if a height that you gave and the
depth's reading differ by more than 8 mm, and which way each explanation points. Neither is ground
truth.

## SAM 3 (text prompts)

`segment.py` supports SAM 3 (`--model sam3.pt`, `--text "snack bar"`, and points and boxes too)
through the `SAM3Predictor` / `SAM3SemanticPredictor` of ultralytics. That path has never run.
Ultralytics never downloads the checkpoint, and Meta gates it on Hugging Face with a manual
approval. `docs/GRASP_PERCEPTION.md` §6 gives the steps. Until then, a text prompt gets a refusal that
lists these steps. Points and boxes on SAM 2.1 need none of this.

## Why it has this design

- **SAM through ultralytics**, not through Meta's packages. The Thor's runtime venv already carries
  ultralytics 8.4.120 with the SAM 2 and SAM 3 predictors. So the install puts nothing on the robot
  except weights. The Mac's venv pins the same version.
- **The predictor, not `SAM(...).predict`.** The wrapper cannot ask SAM for its three candidates, and
  it treats a flat list of points as that many objects. `segment.py` drives
  `SAM2Predictor.inference_features` with `multimask_output`, and it passes the points of one object
  as (1, N, 2).
- **A flat object from its outline, a tall one from its depth.** The tool always computes both
  (`by_plane`, `by_depth`) and names the chosen one (`method`). The stereo is good on a matte object
  that stands up, and poor on a thin shiny one. Nobody can check a result that hides which source it
  used.
- **The desk plane from gravity and the stereo, with a cross-check.** A plane fitted to the stereo
  alone is more repeatable, but it carries the stereo field's own tilt.
- **Weights, venvs and clones go under `~/.asena/`**, never in the repo tree.

## Limits of the perception

- One camera, one view. A `"depth"` object is its visible surface. The footprint of a `"plane"`
  object is exact only for an upright prism that rests on the plane. For an object that is neither
  (a banana, a mug with its handle), the result is an approximation. Read the overlay.
- The plane is the desk under *this* object, from the stereo within 25 cm of it. On another surface
  (a shelf, a box top), pass that surface's plane, or `plane=None` for depth alone.
- The height of a flat object is not measurable here to better than about ±1 cm. Give `height_m`.
- The height of the desk plane is the weak number: the same desk can come out 18 mm to 21 mm apart
  across looks. Lay the calibration board on the desk once and compare, before you trust a grasp
  height to better than 1 cm.
- The desk edge of `scene_cloud` is the stereo's. It can stop 1 cm to 2 cm short of the real edge, or
  run past it.
- A point on a printed picture or a logo can return that part instead of the object. Check
  `candidates` and the overlay, or give a box.

## From the object's points to a stage chain (`grasp_plan.py`)

One look and one prompt go in. Out comes a chain that the platform accepts: OPEN, PRE-GRASP, SLIDE
IN, close, LIFT, CARRY. The chain is a plan JSON. A preview image comes with it, to show before any
card. The planner commands nothing.

```bash
# a recorded look: a name under --looks (default data/grasp/looks), or a path prefix
uv run --no-sync python backends/g1_real/grasp/grasp_plan.py g1 \
    --point 717,530 --height 0.02 --name bar          # --box x0,y0,x1,y1 | --text "..." | --mask png
# live: grab the look (reads only; writes g1_rulers.png to pick the pixel on), then plan on it
uv run --no-sync python backends/g1_real/grasp/grab_look.py data/grasp/looks/g1 --base http://<thor-ip>:5580
uv run --no-sync python backends/g1_real/grasp/grasp_plan.py g1 --point U,V --height 0.02 --name bar
#   (or both in one, when the pixel is known already: ... g1 --live http://<thor-ip>:5580 --point U,V ...)
# the cards: rebuilt on the live joints, checked here, then posted (nothing moves before GO)
uv run --no-sync python backends/g1_real/grasp/grasp_post.py \
    data/grasp/looks/g1_plan/bar_plan.json reach --base http://<thor-ip>:5580 --dry
```

The planner prints one line per step and writes into `<look>_plan/`:

- `<name>_plan.json` and `<name>_plan_preview.jpg`.
- `<name>_candidates.json`: every candidate and what became of it.
- `<name>_sam.jpg`, `<name>_mask.png` and `<name>_cloud.npz`.
- `<name>_ggx/`: the files of the protocol.

The exit code says what happened:

- Exit 0: a plan.
- Exit 1: `NO CHAIN`, with the reasons and `<name>_nochain.jpg`. The picture shows the three poses
  that came nearest. If the generators built no candidate at all, the line says what each generator
  answered instead.
- Exit 2: a refused prompt or look. A refused prompt is a mask that is the desk, the floor or the
  background, and not one object. The rule: the mask covers over a tenth of the frame, or the object
  is longer than 40 cm. The line gives its size and names `<name>_sam.jpg`. A refused look is a look
  whose body sample is not its frame's.

Against `replay_look.py`, `grasp_post.py --dry` validates every stage. Without `--dry`, the device
app validates the chain itself and then answers `error: replay_look serves the head camera only
(nav_upper_body)`: there is no arm behind it.

| Step | What it does |
|---|---|
| 1 look | `points.load_look`. With `--live`, `grab_look.py` runs first and never overwrites a look. The planner refuses a look with a stale body sample (note 1) |
| 2 mask | `segment.py` as a subprocess in the SAM interpreter (`ASENA_SAM_PYTHON`), or `--mask` |
| 3 cloud | The desk plane, the object, its cloud (`points.py`). **The desk's near edge** (`find_desk_edge`). The neighbours, as obstacles (note 2) |
| 4 grasps | GraspGenX (`ASENA_GGX_SERVER`, else `ASENA_GGX_PYTHON` with `ggx_propose.py`), then the screen. Or the **geometric** generator (note 3) |
| 5 chains | Every candidate on the platform's model: multi-start IK, the pre-grasp, SLIDE IN, LIFT, the way out, CARRY with the object in the jaws (note 4) |
| 6 correct | What the corrections did to the chosen chain (`--corrections file`, `--no-hand-offsets`, `--no-torso-shift`) |
| 7 plan | The JSON (it carries the object and its cloud), the chain after every check again (`grasp_stages.verify`), the preview (note 5) |

Notes on the steps:

1. Step 1 refuses a look whose body sample is more than a second from its frame (`--stale-body-ok`).
   The line gives the gap.
2. Step 3 refuses a mask that is not one object, before any generator (`mask_fault`).
   `find_desk_edge` finds where the stereo's desk surface ends, then the image's own step along that
   line. `--edge KE,BE` gives the edge instead. The neighbours are the objects that stand beside the
   target object.
3. The geometric generator runs if GraspGenX cannot run, or if none of its candidates gives a chain.
   The line says which generator ran (`--generator auto|graspgenx|geometric|both`).
4. The planner backs the pre-grasp off along the approach, or sideways out of the open jaws. The way
   out starts from the arm at rest. Each stage goes through `upper_body.trajectory_between` +
   `validate`, and through the planner's own checks (below).
5. The planner rebuilds the chain as the poster rebuilds it, and then runs every check again.

**Where the other interpreters are.** These environment variables name them.

**CAUTION:** Never use the default port 5556 of `graspgenx_server.py`. It is the SONIC drive's port.

- `ASENA_SAM_PYTHON` (`~/.asena/venvs/sam/bin/python`, else `$ASENA_PY`, else
  `$ASENA_HOME/.venv/bin/python`), `ASENA_SAM_MODEL` (`sam2.1_b.pt`), `ASENA_SAM_DEVICE`,
  `ASENA_WEIGHTS`.
- `ASENA_GGX_PYTHON` (`~/.asena/venvs/graspgenx/bin/python`, else
  `$ASENA_HOME/.venv_graspgenx/bin/python`), `ASENA_GGX_ASSETS`
  (`~/.asena/weights/graspgenx/custom_grippers`), `ASENA_GGX_SERVER` (`tcp://127.0.0.1:5791` if a
  `graspgenx_server.py` runs), `ASENA_GGX_GRIPPER` (`yam_finray`), `ASENA_GGX_TIMEOUT`.
- `ASENA_GRASP_REAL_MODEL`: the MuJoCo model on which the planner reads the rooms. `platform` means
  the platform's own MuJoCo model.

The planner itself needs numpy, OpenCV and mujoco: the repo's venv on the Mac, and the runtime venv
on the Thor. A run peaks at 2.8 GB of memory, because of the robot's compiled models.

**The file protocol** (`asena.grasp_proposals/1`) lets anything stand in for GraspGenX. The request
is `ggx_request.json` = `{"protocol", "cloud": <.npz with points (N, 3)>, "gripper": "yam_finray",
"assets_dir", "planner", "num_grasps", "seed", "max_points", "out"}`. The answer is that `.npz`
file, with these arrays:

- `grasps` (K, 4, 4): the pose of the gripper's base frame G in the cloud's frame, as
  `yam_graspgenx.py` describes it.
- `scores` (K,).
- `tags` (K,).
- `reply`: a JSON object as a string.

Every proposal comes back. There is no threshold and no collision filter on the GraspGenX side. An
unreadable answer, a failed worker or a timeout means "GraspGenX unavailable". Then, with
`--generator auto`, the geometric generator takes over, and the line says so.

**What the screen does** (`grasp_candidates.screen`):

1. It keeps the proposals with a score of 0.7 or more.
2. It keeps those that straddle the object and cut nothing.
3. It keeps those that are clear of the neighbours.
4. It keeps those with the REAL fingers off the desk and the pads on the object's body.
5. It drops the duplicates.

The platform's model ends the jaws at 0.205 m. The real fingers end at 0.222 m. So the screen tests
every candidate with the fingers as they are, against the desk as a solid. The solid is everything
under the desk's top and past its edge. The screen pulls a candidate back along its fingers, by up to
3 cm, until the finger ends are 12 mm short of the desk.

The jaw of a candidate is an axis, and the arm takes one of its two rolls about the fingers. The
screen passes a pose only if BOTH rolls pass. The gripper's base is not symmetric.

A pulled-back pose keeps the score that GraspGenX gave to the pose it proposed. Its label says by how
much it moved. A grasp must hold a long object at least 25 mm in from its end (`--end-margin`). A
wrapper's sealed end is not the object, and GraspGenX proposes pinches of the end itself.

**The geometric candidates** (`geometric_candidates`). For a flat object with an end over the desk's
edge, the generator proposes pinches of that end. The jaws are vertical, and the fingers turn 0 to 90
degrees about the vertical. The generator also proposes top-down pinches across the width. For an
upright object, it proposes side pinches at mid height, from eight directions for a round object, or
along its length.

**What a chain must pass** (`grasp_stages.ChainPlanner`), beyond the platform's `validate`:

- *Rooms with the real fingers.* The planner reads the rooms on the clearance model
  (`--clearance-model`, `ASENA_GRASP_REAL_MODEL`) if one is given. Else it reads them on the
  platform's model. Either model gets, in memory, one box for the fingers over their whole travel.
  The box reaches to 0.222 m and is as wide as the open fingers, with the space between them. After
  the close, the fingers are in that space. The planner never uses the platform's jaws as they are.
  The planner refuses a requested model that does not load.
- *Where the hand is expected to be.* The corrections move the command. A still model reads that as
  room. So the planner moves the robot against the scene by each stage's offset, and the rooms are
  those of the hand's expected place. Each stage has the offset measured AT that stage.
- *3 mm.* The planner refuses a stage that comes within 3 mm of the robot's own body, the desk or a
  neighbour. This applies to the arm, the gripper and the held object, on the way out, in, up and
  back.
- *The solved pose itself.* The IK lands within 4 mm and 6 degrees of the candidate and takes one
  roll. The planner tests that pose again. The real fingers must be at least 6 mm from the desk
  solid. The open gripper must not go through the object's points.
- *The object is not pushed.* The platform's scene does not hold the object. So the planner sweeps
  the open gripper against the object's cloud, on the way to the pre-grasp and on the way in. The
  sweep uses the validator's own 20 Hz samples, the last pose included.
- *The held object.* After the close, the object rides in the jaws where the SOLVED pose holds it.
  The planner models it as a box or a cylinder. It checks the object against the desk, the
  neighbours and the robot's body, through LIFT and CARRY. The object still rests on the desk during
  the lift's first 1.2 s. In that time it can leave the desk, but the chain must not press it more
  than 2 mm into the desk.

**The rank order.** A chain's room is the least of three values:

- The room of its arm to the robot's own body.
- Twice its room to the desk and the neighbours.
- The carry's room, with the held object.

`merit = min(room, 30 mm) / 30 + score`. A tie goes to the score. `--pick N` takes the N-th chain.

**What the poster repeats** (`grasp_post.py`, `grasp_stages.verify`). The poster rebuilds the stages
on the LIVE joints: the planned arm on the waist and the other arm as they are now. It makes every
check above again, on exactly the trajectories that it posts, in the LOOK's frame. A waist that
turned since the look carries the hand, and the checks see the hand there. The plan file carries what
that needs (`object`, `object_cloud`). The poster does not post a plan without them, or a plan with
an object that is not where its cloud is.

The poster reports a waist more than 0.02 rad from the look's. It refuses a waist more than 0.05 rad
from it (`--waist-ok`). Then take a new look. The waist "of the look" is its BODY SAMPLE's (the
plan's `q0`). That guard is blind to a body sample that was not the frame's. This is why step 1
refuses such a look.

The poster refuses a plan that does not record how its look pairs the frame with the body sample
(`body_gap_s`, `stale_body_ok`). The poster names a plan made past the refusal (`--stale-body-ok`).

`reach` posts one card: out to the pre-grasp in 3 s, held 2 s, back the same way. That round trip
gets its own rooms and its own sweep against the object.

**WARNING:** Post `reach` first and read where the hand lands, before you post any chain. The
corrections are means, and a run is not its mean.

### Limits of the planner

- The rooms and the validation are a MODEL's. The hand lands 1 cm to 4.5 cm from its command before
  the corrections. The corrections are means from a few chains at one family of poses. For another
  pose family, they are a prior. Read the landing after PRE-GRASP.
- The rooms are thin: often under 20 mm to the desk. An edge pinch leaves no more room, because the
  finger ends stay 12 mm short of the desk's face.
- The desk is one plane with one straight near edge, found within 22 cm of the object. A table whose
  edge curves there, or a look with no edge in view, needs `--edge KE,BE`.
- The neighbours are what stands 3 cm above the desk in the stereo. The planner does not see a flat
  neighbour (a second bar), and the arm can sweep it.
- The held object is a box or a cylinder of the object's fitted size, rigid in the jaws. The model
  does not include an object that pivots in the fin-ray fingers, or a soft wrapper.
- A flat object's cloud is a synthetic prism of the height that you give. `--height` matters.
- Through GraspGenX's server, the first choice can change from run to run: no seed reaches the
  server.
- The plan is for the joints and the scene of the look. `grasp_post.py` reads the live joints, not a
  new picture. It does not see an object or the robot's feet that moved since the look.
