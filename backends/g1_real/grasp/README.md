<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Grasp lane: the files and the offline tools

The tools in this directory turn one look of the head camera and one prompt (a pixel, a box, or a
phrase with SAM 3) into a grasp chain for the YAM gripper. The procedure (install, look, plan,
preview, cards) is in [`docs/GRASP_PERCEPTION.md`](../../../docs/GRASP_PERCEPTION.md). No tool
here moves the robot: the tools read files or the device server's `/raw` routes, and the poster
only proposes cards. Every position is in `torso_link` (x forward, y left, z up, metres).

## The files

| File | What it does |
|---|---|
| `grab_look.py` | Saves one look from the device server: the frame, its depth, the body sample, the calibration, and `<look>_rulers.png` to pick a pixel on |
| `segment.py` | SAM 2.1 or SAM 3 with a point, a box or a phrase: one object's mask. Its docstring gives the rule that picks one of SAM's three candidates for a lone point |
| `points.py` | The geometry, with numpy and OpenCV only: the desk plane, the object's pose and footprint, its cloud, the scene around it. A flat object is placed from its outline (`method: "plane"`), a tall one from its depth (`"depth"`) |
| `locate.py` | `segment.py` and `points.py` in one command, or one call: the object's pose and its cloud for a grasp generator |
| `grasp_plan.py` | The planner: one look and one prompt in, a validated stage chain, a plan JSON and a preview out. Its docstring lists the seven steps and the environment variables |
| `grasp_candidates.py` | The desk as a solid and its edge, the GraspGenX call, the screen with the real fingers, the geometric candidates |
| `grasp_stages.py` | The arm: IK, the stages, the rooms, the checks, `verify` |
| `ggx_propose.py` | GraspGenX's side of the file protocol `asena.grasp_proposals/1`, in the GraspGenX venv. Its docstring defines the protocol: any program that writes the answer can stand in for GraspGenX |
| `grasp_post.py` | Posts a plan as cards (`reach` or `chain`), after the same checks on the live joints |
| `grasp_corrections*.json` | The corrections. The default: the right hand at an edge pinch (the gripper level in front of a desk's edge, jaws vertical, at about the torso origin's height). `_right` and `_left`: each hand at a side pinch of an upright object (the right at chest height) |
| `yam_graspgenx.py`, `yam_graspgenx_check.py` | The YAM gripper's GraspGenX description (`--out <assets_root>`, or `--show`), and the frame between a GraspGenX grasp and the wrist. The check loads the description through GraspGenX, proposes grasps for test objects and checks each one (in the GraspGenX venv) |
| `selftest.py` | A painted desk through the real pipeline: ends with `ALL PASS`. `--no-sam` tests the geometry alone |
| `replay_look.py` | Serves one recorded look from the real device server app on `127.0.0.1:5599`, to rehearse the live path without the robot |

## Run the offline tools

Run the tools that use SAM in the SAM venv (`docs/GRASP_PERCEPTION.md` §2.1), the others in the
repo's venv. `<look>` is a look's prefix (`<look>_rgb.jpg`, `_depth.zip`, `_body.json`,
`_calib.json`). `segment.py` and `locate.py` take `--point U V`, `grasp_plan.py` `--point U,V`.

```bash
PY=~/.asena/venvs/sam/bin/python; G=backends/g1_real/grasp
$PY $G/selftest.py                                                  # ends with ALL PASS
$PY $G/segment.py --image <look>_rgb.jpg --point 717 530 \
    --out /tmp/grasp/mask.png --overlay /tmp/grasp/overlay.jpg      # or --box X0 Y0 X1 Y1, --neg U V
$PY $G/locate.py --look <look> --point 717 530 --height 0.02 --name bar
uv run --no-sync python $G/points.py --look <look> --mask /tmp/grasp/mask.png \
    --calib <look>_calib.json --height 0.02 --cloud /tmp/grasp/bar.npz   # no torch
```

`locate.py` writes into `<look>_grasp/` (or `--out`): `bar.json` (the pose, the plane, SAM's
candidates, every caveat), `bar_mask.png`, `bar_overlay.jpg`, `bar_cloud.json` (GraspGenX's
per-object file: `pc`, `pc_color`) and `bar_cloud.npz` (`points`: the object, `scene`: what
surrounds it). In place of `--look`, `--live [URL]` takes a new look from a device server (for the
Thor's, run `just groot-token-pull` first), and `--seq N` a frame that a `head_look` pinned. For
SAM 3, add `--model sam3.pt --text "snack bar"` (`docs/GRASP_PERCEPTION.md` §6). From Python,
`locate.locate(look, T, sam, point=(u, v))` returns the same things as arrays: the docstrings of
`segment.py`, `points.py` and `locate.py` show the calls.

**Without the robot**, rehearse the live path against `replay_look.py`:

```bash
uv run --no-sync python $G/replay_look.py <look> --calib <look>_calib.json &
# wait for "serving ... on http://127.0.0.1:5599"
$PY $G/locate.py --live http://127.0.0.1:5599 --point 717 530 --height 0.02 --name bar --out /tmp/grasp
kill %1
```

`grab_look.py --base`, `grasp_plan.py --live` and `grasp_post.py --dry --base` work against it in
the same way. Without `--dry`, the post ends in `replay_look serves the head camera only`.
