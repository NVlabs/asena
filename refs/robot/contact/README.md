<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contact tasks: a box between two grippers, a lever under a gripper

Read-only. This document gives the shape of a procedure for a contact task that adapts to where the
object is. It also gives what your MuJoCo model with the YAM grippers says about it.

The toolkit is described in `../../robot.md` § "Touching things". The worked geometry is in
`face_geometry.py` beside this file. It covers the face fit, pixel to face, the standing spot, the
scene at the spot, and the hug targets. Copy from it into your own skill.

**Status: only a few numbers on this page are measured with the YAM grippers.** They are in the list
below. The procedure holds: the order of the stages, where to stand, the face fit and the scene
boxes. For the heights and widths of your box, `solve_hands` and `validate(scene=…)` decide. Ask
them for your case.

**The words of the grippers**, in `face_geometry.py` and in the solver:

- The hug orientation is `JAWS_ACROSS`. The fingers point forward, and the jaw axes lie across
  your body. So the outer jaw face of each gripper meets a side of the box.
- "Faces on the box" puts the wrists at ±(width/2 + `FACE_OFF_M`), where `FACE_OFF_M` = 0.073 m:
  the outer jaw face is 7.3 cm out along the jaw.
- `anchor="grip"` and `anchor="tip"` are the anchors. `palm` is refused.

**What the YAM model says:**

- `JAWS_ACROSS` solves with the wrists 0.30 m in front, at 0.85 m to 1.00 m above the floor, and
  not at 0.80 m.
- A gripper that lies along a bar (jaw vertical) presses a lever at 0.91 m. It folds the wrist at
  0.96 m and above.
- **Your legs end 0.14 m in front of your centre** (`TOE_M`). A table edge must be at least 0.20 m
  out. With your centre 0.24 m from the near face of the box (`REACH_M`), the wrists are at about
  x = 0.34: 10 cm behind the face.
- Your grippers hang up to 0.23 m IN FRONT of your centre at rest, the left further than the right.
  With a table edge 0.22 m out, the left gripper is already inside the front of the table at rest.
  So `validate(scene=…)` refuses any reach from idle at the table at 0.00 s, with
  `left_gripper hits table`.
- The squeeze is a command 4 cm INSIDE each face. The box stops the jaws short of the command, so
  the over-command is the squeeze. A STALL in the play record means that the joints stop following
  while the command continues to close: the jaws met the box. The box is `touch=true`, so the
  overlap is reported and not refused.

## The order: open the arms a step back, step in, then close

An open gripper that sweeps forward over a table at the spot is a motion that the person has to
watch. So the arms open where nothing is within reach, and the box comes to them:

1. **Open.** Do this one step back. It takes about 3.8 s. Move the arms OUT sideways
   (`OUT_TARGETS`, fingers down). Then move them UP beside the body (`RAISE_TARGETS`,
   `JAWS_ACROSS`). Then OPEN them wider than the box. The targets for OPEN are the `spread` pair
   of `hug_targets(box)`. Propose this motion with `hold=True`. Nothing is in reach there.
2. **Step in.** Use `walk` or `nudge` for about the last 0.4 m, with the pose held. The box comes
   between the open grippers. Check in the MuJoCo model that the open pose clears the box and the
   table at every point of the step: slice the step every 10 cm.
3. **Hug.** Start from the held open pose. It takes about 3.8 s. **Close**: the outer jaw faces
   at the sides. **Squeeze**: 4 cm inside each face. Hold 0.4 s and read the STALL. **Lift**: the
   squeeze raised 15 cm, then hold. Use `hold=True` to carry.
4. **Put down.** Lower to the close height. Open again, with a hold. Step back. Then do the
   opening in reverse.

`scripts/motion_library/replay_video.py --scene` renders a motion with its scene boxes. The box
does not move in the render.

## Perceive and stand (`face_geometry.py`)

- Run `fit_face(xyz_map, floor_z_down, near_xy, robot_xy, h_lo=…, h_hi=…)` on the `points.npz` of
  `observe`, with the band set to the height of the box. It gives the plane of the near face, its
  extent along the face (the width), and its height band (bottom and top). If the table edge
  sticks out, fit it separately in the low band.
- Run `standing_spot(face, face["point"], side="center", reach_m=0.24)`. It gives the spot that
  faces the face squarely. Run `walk_to_spot`. It gives the two or three `walk` waypoints that
  arrive at the spot and face it.
- Run `box_scene_in_body(pose, face, depth_m)`. It gives the box (`touch=true`) and the table slab
  as `scene` boxes from where you stand. Run `hug_targets(box)`. It gives the five wrist pairs.
  Then use `solve_hands(..., scene=)`, `validate(..., scene=)` and
  `upper_body(trajectory, hold, scene=, record_dir=)`.
- **Look before you close.** The blind sphere of the lidar (a Livox Mid-360) is 0.55 m. At the
  spot, the lidar does not see the box. You have only the camera and the plan that you made from
  1 m to 2 m. Measure from a distance, walk, nudge to centre, then reach.

## A lever door

You can meet a door in any task.

- A lever at the usual height of about 1.02 m is above the band where a gripper along the bar
  solves (it folds the wrist at 0.96 m and above).
- For a press with the finger ends, use `anchor="tip"` and an orientation such as
  `orient={"right": {"fingers": [0.707, 0, -0.707]}}` (45° forward-down). Put the panel 0.45 m to
  0.60 m in front, the tips on the bar, then 6 cm down. This press has no validation as a full
  motion.
- **CAUTION:** Do not reach the lever directly from idle. The direct reach sweeps the gripper
  through the panel about a second in. Stage the reach, with a pose beside the body first.
  `door_scene_in_body` and `--mode door` build the panel and the lever as scene boxes.
  `point_from_pixel` puts the lever that you see in the panorama onto the fitted plane.
