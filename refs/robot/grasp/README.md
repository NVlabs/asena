<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Grasp (v1): pick up an object with the right gripper, carry it, hand it over

Read-only. This document tells you the procedure for a fetch, as the platform serves it. The
procedure has these parts:

- The card of the right YAM gripper
- The `upper_body(stages=[...])` chains
- The keep between the cards of a chain
- The sidestep
- The saved hand-off `present_right`

The tool reference is `../../robot.md` § "Grasp (v1)". The geometry of the jaws is in
`../gripper_yam.json`. The standing spot and the scene helpers are in
`../contact/face_geometry.py`, copied from the box hug.

**Status: nothing on this page has played on the robot (a Unitree G1 EDU) yet.** The reaches
passed validation in the MuJoCo model with the YAM grippers (the YAM model) only. Tests of the
gripper service ran offline only. The sidestep had no test at all, so its bounds are provisional.

**CAUTION:** Read the landing and the telemetry in every result before you trust a pose.

## The shape of a fetch

1. Look from 1 m to 2 m. Find where the counter is, where the object is, and which way you will
   hold it.
2. Walk to the spot (`standing_spot` and `walk_to_spot`, below). Arrive so that you face the
   counter squarely, with the target on your RIGHT shoulder line. If you are off by more than a
   few centimetres, sidestep to centre.
3. Measure the target from within reach: run `head_look`, then `point_to_3d`. The answer is a
   torso point with its uncertainty. Build on it only if the answer says that the point is
   within the grasp budget.
4. Run chain A, `[reach, close, lift]`: three cards on one slot.
5. Walk to the person while you carry the object (`hold=True` on chain A). Then run chain B,
   `[present, release]`: two cards.
6. Say what you did and what the jaws read. A task that ends while the jaws read HOLDING leaves
   the object to the person. Say so.

## Chain A, pick up: `[reach, close, lift]`

```python
from asena.device import upper_body as ub
q_now = <the 17 measured joints, SONIC order — raw_body, standing still>
tgt   = <point_to_3d's torso point: the middle of the bag's body>       # [x, y, z], torso frame
box   = <the same point in the BODY frame, from the same answer>        # for the scene only
ORIENT = {"right": {"fingers": [0.7, 0.0, -0.7], "jaw": [0.0, 1.0, 0.0]}}  # torso directions:
# fingers down-forward onto the bag, the jaws closing across your body (across a bag lying flat)
scene = [{"name": "counter", "center": [edge_x + 0.30, 0.0, top_z - 0.02], "size": [0.60, 1.20, 0.04]},
         {"name": "bag", "center": box, "size": [0.18, 0.12, 0.06], "touch": True}]
pre   = ub.solve_hands({"right": [tgt[0] - 0.08, tgt[1], tgt[2] + 0.03]}, q_now,
                       frame="torso", anchor="grip", orient=ORIENT, scene=scene)  # 8 cm short
grasp = ub.solve_hands({"right": tgt}, pre["q"],
                       frame="torso", anchor="grip", orient=ORIENT, scene=scene)  # the slide in
reach = ub.trajectory_between(q_now, grasp["q"], duration_s=3.0, hold_s=1.0,
                              via=[*pre["via"], pre["q"]])      # ends AT the grasp; no back=True
ub.validate(reach, q_now=q_now, scene=scene)  # the bag is touch=true: meeting it is the point
q_end = reach["q"][-1]
up    = ub.solve_hands({"right": [tgt[0] - 0.04, tgt[1], tgt[2] + 0.08]}, q_end,
                       frame="torso", anchor="grip", orient=ORIENT, scene=scene)
lift  = ub.trajectory_between(q_end, up["q"], duration_s=2.0, hold_s=1.0)  # row 0 IS q_end: the join
ub.validate(lift, q_now=q_end, scene=scene)
```

Then propose the chain:

```python
upper_body(stages=[{"name": "reach", "trajectory": reach},
                   {"name": "close", "gripper": "right", "width_mm": 36},   # the width you expect
                   {"name": "lift",  "trajectory": lift}],
           hold=True, scene=scene, grasp={"side": "right", "target": tgt, "frame": N},
           record_dir="<scratch>/plays", summary="the bag on the counter, right of centre")
```

- The REACH card carries the grasp line first. The grasp line says how far the grip ends from the
  target, and whether the jaws straddle it. If the head camera is calibrated, the card also
  carries the picture with the planned jaws drawn in. `head_look(gripper="proposal")` shows you
  the same picture before the GO. The person sees the head camera live on every jaw card while
  its unit runs.
- The CLOSE card comes up as soon as the play of the reach ends. The drive keeps the arm where it
  stopped. The LIFT card comes up as soon as the jaws stop. The person gives both GOs inside one
  window (see "The keep between the cards", below).
- `hold=True` on the chain is the hold of the LIFT stage, because the chain ends on that stage.
  This hold means CARRY. The arm hangs while you stand, and it re-tucks to the lift pose as every
  walk starts. The jaws hold either way. `hold=False` lets the arm hang with the bag.
- **WARNING:** Nothing checks the bag against your legs while you walk. Keep the grip point of
  the lift pose in front of and above your hip (`hand_frames` says where). Keep the grip point
  within the planner's clearance in front of you, tucked to the chest. `ub.forward_extent(q17)`
  reads how far forward the jaws end. The platform refuses a lift past the clearance before any
  card (`refs/robot.md`). Look at the bag in the head camera before the walk.
- The result is one block per stage. The reach block is `stage 1 reach: played 4.0 s`, then the
  grasp line, the picture words and the landing. The close block is
  `stage 2 close: HOLDING right 36 mm at 0.50 Nm (…)`. The lift block is `stage 3 lift: …`. A deny
  in the middle of a chain reads `DENIED at CLOSE 2/3: …`, with the blocks that played above it.
  The record file (`record_dir`) holds the play of each arm stage under `stages`.
- A close on a thin seal or on the edge of a bag reads EMPTY. EMPTY means that the jaws stopped
  less than 4 mm above the width that they close to on nothing. Aim at the body of the bag, not
  at its edge. Check the head camera before you reach.

## The keep between the cards

After every arm stage but the last, the drive keeps the arm where the play ended. The keep starts
at that moment, and the card counts down. The keep runs THROUGH whatever comes next: the jaw
stage in between, a DENY on a card, or a refusal by the drive. The keep ends only in one of
these cases:

- The next arm stage splices over it.
- The last gripper stage of the chain completes. This is the release that ends it.
- A stop fires: HALT, STOP, KILL, or one of the drive's own aborts (a lost heartbeat, stale
  odometry).
- The window runs out. Then the platform denies the pending card. The arm relaxes to the idle
  pose of SONIC, and the chain ends with the reason (`keep window expired …`).

There is one window per arm stage, measured from the end of its play. The person's GO on CLOSE
and GO on LIFT both fall inside the window of the reach, with the close itself in between. The
jaws travel at about 14 mm/s, so a close from fully open to a 36 mm bag takes a few seconds.
These actions help:

- Open the jaws to the width of the object plus about two centimetres before the reach. Use
  `gripper(action="open", width_mm=...)` as its own card, or put an `open` stage first in the
  chain.
- Put one short summary on the chain. Do not `say` between cards.
- Close promptly.

**CAUTION:** If the window runs out while the jaws are open around the object, the arm relaxes
and drags the object. The platform only denies the card and tells you.

A keep is not `hold=True`, and a keep does not end with the chain. A declined or refused card in
the middle of a chain ends the chain. The arm stays out and holds what it holds until the window
runs out. A HALT or a STOP ends the keep at once, and the jaws freeze.

A chain that ends on a gripper stage (chain B) ends its keep when that stage completes and the
jaws settle. This is the release that ends it, and then the arm relaxes. A last jaw stage that is
refused, faulted or never settles ends the chain and leaves the keep to run out. If a stop froze
or limped the jaws, that stop ended the keep already. A chain that BEGINS with a gripper stage
keeps nothing until its first arm stage has played.

## Where to stand, then the sidestep to centre

This procedure comes from the box hug (`../contact/README.md`, `../contact/face_geometry.py`),
with one gripper instead of two.

- **Your legs end 0.14 m in front of your centre (`TOE_M`).** A counter edge must be at least
  0.20 m out, or you meet it before the gripper does. With your centre 0.24 m behind the near face
  of the counter (`REACH_M`), a wrist is at about x = 0.34. That is 0.10 m past the face. The grip
  point is 0.175 m along the fingers from the wrist, so it ends 0.2 m to 0.3 m past the face. The
  exact distance depends on how the fingers point. An object further in needs the wrist further
  out. Ask `solve_hands`: its refusal says how far the grip got.
- **Fit the edge from a distance.** Run
  `fit_face(xyz_map, floor_z_down, near_xy, robot_xy, h_lo=…, h_hi=…)` on the `points.npz` of
  `observe`, with the band at the height of the counter. It gives the plane of the near face and
  its extent. Then run `standing_spot(face, target_xy, side="right", reach_m=0.24)`. It gives the
  spot that faces the face squarely, with the target on your RIGHT shoulder line (body y −0.20,
  `SHOULDER_Y`). Then run `walk_to_spot(pose, spot, face)`. It gives the two or three `walk`
  waypoints that arrive at the spot and face it. Use `side="center"` for two grippers.
- **Put `target_xy` on the face.** `target_xy` is a point ON the face, at the lateral position of
  the bag. It is the xy of the bag moved onto the plane of the face: `bag - n * (n @ (bag - p))`,
  with the `normal` and `point` of the face. This matters because `standing_spot` measures
  `reach_m` back from the point that you give it. If you give the bag's own xy, which is 0.20 m or
  more in from the edge, the spot puts your toes inside the counter. The box hug passes
  `face["point"]`. The bag's own xy works only with `reach_m = 0.24 + its inset from the edge`.
- **Look before you reach.** The lidar (a Livox Mid-360) cannot see inside 0.55 m. At the spot,
  the lidar does not see the counter or the object on it. You have only the plan that you made
  from 1 m to 2 m, the head camera, and the memory of the map.
- **The sidestep.** The solver can take up a few centimetres of y. If you arrive with the target
  off your shoulder line by more than the reach can absorb, use `nudge(sideways_m=...)`. `+` is
  your LEFT. The step is 0.12 to 0.30 m. Use it alone, and the heading stays fixed. A smaller step
  does not happen. A larger step is a walk. The platform checks the strip beside you in the MAP,
  from memory, because the lidar cannot see the strip. The platform counts the unseen cells on
  the card and does not refuse. First look at the floor by that foot (the floor band of
  `observe`), and say what you saw before you propose.
- **CAUTION:** The accuracy of the sidestep is unmeasured. The result says how far you stepped
  and how the heading held. Read it.

## The scene at the spot

The scene boxes are in your BODY frame. `torso_frame(q_now)` converts a torso point to the body
frame. `point_to_3d` gives the body point directly, for this purpose.

- `counter`: a slab whose near face is the measured edge. Example for a 0.6 m deep counter whose
  top is at `top_z`:
  `{"name": "counter", "center": [edge_x + 0.30, 0.0, top_z - 0.02], "size": [0.60, 1.20, 0.04]}`.
  A motion that enters the slab is refused, with the link and the time.
- The object: `touch=true`. Its centre is the point that you measured. Its size is what the
  picture shows plus a centimetre. Example:
  `{"name": "bag", "center": [...], "size": [0.18, 0.12, 0.06], "touch": True}`. The checker
  treats the jaws as one block over their whole travel. Without `touch=true`, the checker refuses
  a close on the object as a collision. With `touch=true`, the report says when the jaws first
  meet the object.

## `present_right`: the saved hand-off

Use `upper_body(motion="present_right")`. In chain B, use
`{"name": "present", "motion": "present_right"}`. The right gripper goes out in front at
shoulder height, toward the person. The motion takes 3.5 s and has six rows. It was validated in
the YAM model and not yet played on the robot.

The motion ENDS THERE. Unlike the gestures, it does not come back. The arm stays out and
presents the object while the RELEASE card of the chain waits (the keep). The arm relaxes when
the release completes. If the person declines that card, the arm relaxes when the window runs
out.

In the MuJoCo model, the grip point ends 0.52 m in front of your centre and 0.09 m to the right of it.
It ends 1.09 m above the soles. The fingertips end 0.55 m in front. The fingers point forward and
a little up, turned a little inboard. **The jaw axis lies 45° from the vertical.** So the jaws
hold the object on a diagonal: they offer a bag tilted, not level, and a bottle leans.

The motion was solved for position only. Its render was checked by eye. On the robot it is still
to be seen. If the diagonal proves awkward, a pose with the jaw horizontal or vertical also
solves, with a few degrees of axis error. A horizontal jaw suits an upright bottle. Design it with
`orient` and save it (`../motions/README.md`).

Chain B:

```python
upper_body(stages=[{"name": "present", "motion": "present_right"},
                   {"name": "release", "gripper": "right"}],
           summary="handing the bag to the person in front of me")
```

Propose chain B while you stand still and face the person at about a metre. The first stage
starts where the arms ARE. The motion is re-anchored to your live joints, so its first second
carries the offset. The RELEASE card says "GO only when the person holds it". The person takes
the object, then presses GO.

After the release, the keep ends and the arm relaxes. If you want the arm back beside you first,
add `{"name": "retract", "trajectory": ...}`, built from the last row of `present_right`. Say what
you hand over before you propose. `say` is for the person in front of you.

## What every stop does to the jaws

| Event | the arm's keep | the right jaws |
|---|---|---|
| HALT, from the deck or X on the remote | Ends | FREEZE where they are. A hold continues, never tighter. A motion stops, damped, and a hand can push the jaws open |
| STOP on the deck, or your `halt`. It ends the current job, and ARM stays on | Ends | Freeze the same way |
| KILL, from the deck or Select on the remote | Ends | LIMP. They drop what they hold |
| RELEASE R on the deck | No effect | Open fully. One tap, no card, no token, never locked. It frees a pinched finger |
| the battery floor | Ends | Freeze |
| the drive's own aborts: a lost heartbeat, stale odometry, a planner reset, ARM off | Ends, with no jaw verb | A hold continues. A close in flight completes |
| the gripper service itself | No effect | A hold never outlives the gripper process (see the note below). A motion, not a hold, freezes after 3 s without any request |
| the drive down or restarting (the person restarts it, or it crashes) | Ends. The arm relaxes to idle | Nothing reaches them. A hold has no deadman. The jaws hold until the drive is back or the person opens them from the robot's console |

**Note:** The gripper service hard-exits 0.3 s after a stalled loop. The comm-loss watchdog of the
motor (400 ms) then puts the motor in damping mode. This is why a hold never outlives the gripper
process.

**WARNING:** If you notice that the drive is gone while you hold something, say so at once. While
the drive is down, nothing reaches the jaws: HALT, STOP, KILL and RELEASE on the deck, and the
buttons on the remote, all go through the drive. A hold has no deadman.

A freeze can reach you as `GRIPPER right froze at 52 mm (a HALT/STOP): …`. A slip can reach you as
`GRIPPER right: the object slipped — LOST: …`. A FAULT can reach you as `GRIPPER right FAULT: …`.
The FAULT causes are feedback lost, over-speed, a hot rotor, and travel out of range. A FAULT stays
latched until a person resets and homes the gripper.

Each of these lines comes once, and it is best effort. A line is a change seen between two of your
own reads of the jaws. Your first read seeds the lines silently. A slip released between two reads
shows only as what the jaws read now. The outcome of a stage and the
`grip R=<state> <width> [<Nm>]` line of `state()` are the record to trust. That line is there
whenever the drive serves a gripper.

After a freeze, the jaws stay where they are until a person acts: RELEASE, or a new card. After a
HALT, a new card is possible once ARM is on again. A STOP leaves ARM on. Your `halt` is a STOP.

## Refusals you will meet

- `not homed`: the person homes the gripper each session. Ask the person. The refusal reaches a
  standalone `open` or `close` before its card. It reaches a chain's jaw stage only at its GO, and
  a `release` never. For the jaw stage, its outcome says so and the chain ends. An open is always
  allowed.
- The gripper service `not running` or `not answering`: the person starts the gripper service of
  each side. Ask the person.
- `already holding — release first`: a second close over a hold.
- `no gripper wire for that side`: a side with no configured gripper service.
- A join: `stage 3 (lift) must start where stage 1 (reach) ends: right_elbow_joint is 0.12 rad off (stage join 0.02 rad); begin it at [...]`.
  Build the later stage from the last row of the earlier stage.
- The sidestep: `sideways_m is used alone`, `sideways_m must be 0.12 to 0.30 m`,
  `the strip to your LEFT is blocked in the map`.
- During a reflection, the platform refuses every motion until the next task. This includes the
  jaws.

## Still to be measured: do not assume

These items have no measurement yet. Do not assume them:

- The grip point (0.175 m along the fingers) is a prior until the head-camera calibration
  measures it.
- The settled clause of a held reach is the first check of a real landing.
- The length of the keep on the robot has not been seen.
- The accuracy of the sidestep has not been seen.
- The hand-off geometry of `present_right` has not been seen.

Read every result. Write what you saw in your notes.
