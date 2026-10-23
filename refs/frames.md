<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The coordinate contract (frozen)

This document defines the coordinate frames that you see and send, and the
one rule that joins them. Three frames existed in this stack once. A model
that received numbers from all three made the robot walk in the wrong
direction. Now there is one contract, and this page is that contract.

## The one rule

**Every coordinate you see or send is in the MAP frame.** The one exception
is arm work, which is in your body frame or your torso frame (see below).

`state()` reports your pose in the map frame. `goto(x, y)` takes a map-frame
goal. Every tool that returns a position returns it in the map frame.
`point_to_3d` answers in your TORSO frame, and `solve_hands(frame="torso")`
takes that answer as it is. You never convert anything. The conversions
happen below you, at the boundary.

## The map frame, precisely, and the one conversion you can use

The map frame is the raw SLAM map. Its axes are x forward at boot, **y to
the RIGHT, z DOWN**, and the heading is positive clockwise, seen from above.
This is a mirror image of the usual right-handed convention. It stays
because `goto`, `walk` and `state()` all use it.

The raw endpoints give you the same frame: `raw_scan(frame="map")`, and the
x, y and heading of `raw_pose()`. So nothing that you send back needs a
conversion.

For geometry, you can prefer a right-handed, z-up copy: `raw_scan(frame="flu")`
and the `flu` block of `raw_pose()`. `asena.twin` works in that frame. The
way back is one sign change. A goal in map coordinates is `(x, -y_flu)`
(`asena.twin.geometry.to_map_xy`). A heading is `-heading_flu`.

If you mix the two frames, you mirror the world.

## The body frame: arm design only

Hand targets, scene boxes and `hand_positions` do not use the map. They
belong to the upper-body solver and validator (`refs/robot.md`). They use
your levelled BODY frame: x forward, y LEFT, z UP, in metres. Its origin
is under your centre, and **z = 0 is on the floor under your soles**.

This floor is the same floor that the lidar fits, and the height that a tape
measure gives, to about 2 cm. The 2 cm come from the MuJoCo model. It stands on
straight legs, and it puts your lidar at 1.25 m where the robot measures
1.23. The frame stays level: it ignores your pelvis tilt.

`face_geometry.py` (`refs/robot/contact/`) converts between this frame and
the map.

One more sign belongs to this frame. The sign of `nudge(sideways_m)` is a
BODY-frame (FLU) sign: **positive is your LEFT**, like `turn_deg`. It is
not the y of the map frame, which points RIGHT. `nudge(sideways_m=0.20)`
steps you 0.20 m to your left, in whatever direction you face, and holds
the heading.

## The torso frame: for grasps

The arm solver also accepts your TORSO frame.
This is `torso_link` in the MuJoCo model: the frame that your chest carries and
that both arms hang from.

Its origin is the centre of the roll and pitch joints of the waist. In the
MuJoCo model, with the waist straight, the origin is 0.836 m above your soles. The
bent knees of SONIC probably put it about 2 cm lower, as they do the lidar.
Its axes are x forward, y LEFT, z UP, in metres. Forward and up are **of
your chest**, not of the room.

- **It turns with your waist.** At your measured waist at rest
  (`SONIC_IDLE`), it leans 7.9° from the body frame, mostly pitched forward.
  Examples of a point fixed to your chest: the head camera, or a grip target
  in front of it. In body coordinates, such a point sits about 6 cm away
  from where it is with the waist straight.
- **Why you grasp in it.** Every arm joint sits between the torso and the
  gripper. So a torso-frame target depends on the arm alone. Four factors
  do not enter: the floor, your stance (the straight legs of the MuJoCo model,
  about 2 cm), your pelvis tilt and your waist. A body-frame target carries
  all four.
- **The head-camera calibration reports in this frame**. A point
  that the head camera locates is a torso point, with nothing to convert.
- `solve_hands(..., frame="torso")`, `hand_frames(q17, frame="torso")` and
  `hand_positions(q17, frame="torso")` take and give torso coordinates
  (`refs/robot.md`). The default is still `frame="body"`. With
  `frame="torso"`, the waist stays locked, and the `orient` directions are
  torso directions too.
- **Scene boxes stay in the BODY frame**, whichever frame your targets are
  in. The room does not turn with your waist. To put a torso point into a
  scene, or a scene point into the torso frame, use `torso_frame(q_now)`
  from `asena.device.upper_body`. It gives `pos` and `R`. `pos` is the
  torso origin in the body frame. The columns of `R` are the axes of the
  torso in the body frame. Forward: `body = pos + R @ torso`. Back: `torso = R.T @ (body - pos)`.
  Use the MEASURED `q_now`: the waist that you hold is part of the
  conversion.
- A torso target that you converted from a body point brings the errors of
  the body frame back with it. Examples of a body point: a lidar height, a tape
  measure. The torso frame helps only targets measured in it.
- You also read the landing of a held pose in this frame (`refs/robot.md`,
  "Read the play").

## Bearings are physical

Turns are physical, from the point of view of the robot: **positive
`turn_deg` is to the LEFT**, and negative is to the right.
`nudge(turn_deg=90)` turns you a quarter-turn to the left, in whatever
direction you face. A sidestep follows the same rule: positive `sideways_m`
steps to your LEFT, and holds the heading.

## Looks are named from the body

Camera directions are relative to the body. `front`, `right`, `back` and
`left` mean where the robot points *now*, not the map. The horizontal ticks
of a panorama follow the same convention: F at the left edge, then R, B, L.

Some tools take an argument that points into the PANORAMA (view, u, v).
There, `u` runs from left to right and `v` runs from top to bottom, both
0..1. The HEAD camera is different: its pixels are full-frame camera pixels,
0..1279 and 0..799 (next section).

## Head-camera pixels and points

- A `head_look` picture carries rulers at every zoom. The labels of the
  rulers are full-frame camera pixels: u to the right, v down, whole
  numbers at the pixel centres. Read a pixel off the rulers as it is. The
  size of the picture itself means nothing.
- `point_to_3d(frame, u, v)` or `point_to_3d(frame, box=[u0, v0, u1, v1])`
  answers in `torso_link`. This is the same frame that
  `solve_hands(frame="torso", anchor="grip")` takes, with nothing to
  convert. Pass the point straight on. The answer also gives the same point
  in your BODY frame, at the joints of the captured frame, for scene boxes only.
- The answer holds for the moment of the frame capture. If your body has
  moved since then (pelvis, waist or odometry), the tool refuses the answer
  and says why. Then look again, and point again.
- `upper_body(..., grasp={"side": "right", "target": [x, y, z]})` takes
  that torso point. The card then shows how far the grip ends from the
  point: along the fingers, along the jaw and across both. The card also
  shows whether the jaws straddle the point. With a calibration, the card
  also shows the head-camera frame with the planned jaws drawn in.

## The 360 camera is coarsely aligned, not calibrated

The panorama comes from the 360 camera. Its yaw alignment to the body and
the lidar is a **nominal mount constant, not a measured extrinsic**. Trust
a bearing from the panorama to a few degrees at best. Expect a worse error
near the seam. In practice this means:

- A bearing computed from the x-fraction of the panorama is good enough to
  DECIDE where to look or walk next. It is not good enough to file as a
  location, to fuse against grid cells at range, or to measure with.
- The grid (`raw_grid`, from the lidar) is the geometric truth. The camera
  is for reading and recognition. If they disagree about where an object
  is, believe the lidar.
- A few degrees of yaw error are metres of position error at range: at
  10 m out, 5° is about 0.9 m sideways.

## What a coordinate is NOT

A remembered or hunted coordinate is **the approximate position of an
object**, ±1 m. It is often inside an object that you cannot stand in. It
is a place to walk *toward and look at*, never a place to stand on. `goto`
refuses a goal that lands on a wall. `goto` also tells you when you are
near enough that a further walk is pointless. Believe it, and use your eyes
for the last metre.

## Frames that shift between nights

The boot of the robot sets the origin and the orientation of the map. So
they are not the same from one night to the next. Tasks are routeless: every coordinate that you see or store is valid for THIS session
only. A coordinate written into your notes tonight means nothing tomorrow.
Record places as descriptions and relations ("the third door past the
kitchen, west side"), never as saved numbers.
