<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Your body

Frozen. Measured in the MuJoCo model, checked against the robot.

This file gives you the numbers of your own body. You need them for geometry: to fit through
a gap, to judge what you can reach, and to know what your own sensors see. You are a Unitree
G1 humanoid robot with 29 joints, and the SONIC whole-body controller walks you. The numbers
come from `scripts/coding_agent/measure_robot.py`, run over the MuJoCo model described in `refs/robot/`. The
raw output is `refs/robot/envelope.json`.

## Size when you stand with the arms down

| | metres |
|---|---|
| height, floor to head top | 1.32 |
| width across the grippers, arms at rest (your widest point when you stand) | 0.58 |
| width across the grippers, arms at the WALKING pose (see below) | 0.66 |
| width of the torso alone | 0.33 |
| depth, front to back (the grippers hang in front of the hips) | 0.30 |
| foot length | 0.21 |
| stance width across both feet | 0.31 |

Each gripper is 14 cm across its jaw axis. At rest, SONIC turns your
wrists, and you are 0.58 m across. While you walk, the drive holds the arms at a pinned pose
with the wrists straight (`neutral` in `refs/robot/poses/`). This pose points both jaw axes
sideways, and you are 0.66 m across in the MuJoCo model.

These are model numbers (`refs/robot/envelope.json`, `poses.json`). A tape measure on the
robot has not checked them yet.

## Arms tucked (elbows bent, hands in front of the belly)

A candidate posture measured 0.57 m across the grippers and 0.35 m deep. With the grippers,
this posture gains almost nothing over the arms-down posture. For a door, plan with your width at **0.66 m**.

## What this means for a door

- At a walking width of 0.66 m, a standard 0.9 m door leaves about 0.12 m on each side. The
  0.72 m door on this floor leaves about 0.03 m on each side. For this door you must line up
  straight and centred, with no room for drift. Both doors need you to line up before you
  enter. To reduce your width by 8 cm, roll both wrists about 90° from the walking pose. The
  wrist roll is +1.57 left and −1.57 right, and the jaws then point forward. Hold this pose
  through the door with `upper_body(..., hold=True)`. The hold continues while you walk. In
  this pose you are 0.58 m across in the MuJoCo model.
- **You cannot see the jambs while you are in the door.** The blind sphere of the lidar (a
  Livox Mid-360) is 0.55 m (`refs/sensors.md`). So a jamb 0.36 m from your centre is
  invisible when you are between the jambs. Measure the gap while you are still 1 m to 2 m
  away. Keep to a straight line through the middle. Do not turn inside the door.
- A person needs about 0.6 m of corridor width to pass you. With your 0.66 m, that is a
  corridor of at least about 1.3 m. If the corridor is narrower, stop and let the person
  pass.

## Reach

- One arm raised forward reaches about 0.46 m in front of your centre, and up to about 1.35 m
  above the floor. Both distances are to the finger ends of the gripper. You cannot reach
  above head height.
- Your hands are YAM parallel grippers.
  Each gripper has two fin-ray jaws that close along one axis. The jaws are about 9 cm apart
  when open. Both grippers are served. The left gripper's landing has fewer measurements
  than the right's, so prefer the right until you have read a left play. Every jaw motion is a card that the person approves, like a step.
  Propose it with `gripper(side, action, width_mm)` on its own, or as a gripper stage inside
  `upper_body(stages=[...])` ("Grasp (v1)", below). HALT and STOP freeze the jaws where they
  are, and a hold continues to hold. KILL makes the jaws limp, and they drop what they hold.
  The person can RELEASE the jaws from the deck at any time, without a card. The geometry of
  the grippers is in `refs/robot/gripper_yam.json`.
- **You can move your upper body**: the waist, the shoulders, the elbows and the wrists, 17
  joint targets over time. Say WHERE the wrists must go and let the platform solve the joints
  (below, in milliseconds). Or design the joints yourself in the MuJoCo model. In both
  cases, propose the motion with `upper_body(trajectory)`. The platform checks the limits,
  the speed, self-collision and the torso lean. It runs the motion only while you stand
  still. A person approves it like any motion.

### Design a motion fast (hand targets to a validated trajectory, about 30 ms)
You can import `asena.device.upper_body` in your Python. The repository root is on
`PYTHONPATH`:
```python
from asena.device import upper_body as ub
q_now = <the 17 measured joints, SONIC order — read them first>
sol  = ub.solve_hands({"right": [0.40, -0.15, 0.9418]}, q_now)          # wrist target(s), metres
traj = ub.trajectory_between(q_now, sol["q"], duration_s=2.5, hold_s=1.0, back=True,
                             gain=1.0, via=sol["via"])                  # from where the arms ARE
ub.validate(traj, q_now=q_now)                                          # the same check the tool runs
ub.hand_positions(q17)                                                  # where the wrists are for any pose
```
- Targets are WRIST positions in your levelled body frame: x forward, y LEFT (+), z up from
  the floor under your soles. This floor is the floor that the lidar fits
  (`refs/frames.md`). Give `{"left": [...], "right": [...]}`, or one side alone. The waist
  stays locked unless you pass `lock_waist=False`. The arm without a target stays where it
  is. The tolerance is 2.5 cm for a wrist target, and 5 mm for the grip or the finger ends
  (next bullet). You have grippers. They reach 0.205 m beyond the wrist. The point between
  the jaws, where a held object sits, is 0.175 m out. `hand_positions` reports this point as
  `left_grip`/`right_grip`. This value is a prior until the head-camera calibration measures
  it. The checker checks the grippers against your body and against each other in the MuJoCo model.
  Two tucked wrists closer than about 0.19 m make the grippers overlap, and the checker
  refuses this as a self-collision.
- **Grasps: aim the grip, in your torso frame.**
  `ub.solve_hands({"right": [x, y, z]}, q_now, frame="torso", anchor="grip")` puts the point
  between the jaws on a target in your TORSO frame (`refs/frames.md`). The floor, your
  stance, your pelvis tilt and your waist do not enter this frame. With `anchor="grip"` or
  `anchor="tip"`, the defaults are grasp-grade: a tolerance of 5 mm and no pull toward your
  current pose. So pass neither `tol_m` nor `pull_back`. The wrist defaults (2.5 cm and a
  small pull) left the grip 22.8 mm off on a test reach. The grasp defaults bring the same
  reach to 4.1 mm. The waist stays locked. The solver refuses `lock_waist=False` with
  `frame="torso"`, because the waist cannot move a point fixed to the torso. `orient`
  directions are then torso directions. "Down" in the torso is about 8° off gravity at your
  waist in the idle pose. The contact constants in `face_geometry.py` (`FINGERS_DOWN`,
  `JAWS_ACROSS`) are body-frame directions, meant for body-frame targets. Scene boxes stay
  in the body frame. `ub.torso_frame(q_now)` does the conversion (`refs/frames.md`). The
  result says `sol["frame"]`. Its `hands`, `orient` and refusals use the frame that you
  asked for. `ub.hand_frames(q17, frame="torso")` and
  `ub.hand_positions(q17, frame="torso")` read any pose in the same way. Give a hold to a
  reach that you want measured: `trajectory_between(..., hold_s=1.0)` ("Read the play",
  below).
- **A target that you SAW.** `point_to_3d(frame, u, v | box)` on a frame that you
  looked at with `head_look` gives a torso point with its 1-sigma. Give this point to
  `solve_hands(frame="torso", anchor="grip")` unchanged. Then propose the reach with
  `upper_body(..., grasp={"side", "target"})`. The first line of the card says how far the
  grip ends from that target (fingers / jaw / across both). It also says whether the jaws
  straddle it. `head_look(gripper="proposal")` draws the jaws of the pending card into the
  live frame, so that you can check the alignment before GO. `gripper="now"` draws where
  your gripper is. Without an installed calibration, these calls refuse and say so. A point
  2 cm from the target is the budget. The residual of the solve itself is the other part of
  the miss.
- **z is the height above the real floor**, the same floor that the lidar measures.
  `hand_positions`, hand targets and scene boxes all use it. Do not add or subtract an
  offset.
- A refusal is an answer. `target out of reach: best residual … reached {…}` tells you how
  far the hand got. `the path to that target self-collides: A would touch B` means that the
  hand must go through your trunk or hip to reach the target. Move the target out from the
  body, or higher.
- `sol["via"]` is the collision-free path that the solver found. The path starts with a
  small sideways lift, so that a gripper that rests against your hip leaves the hip before
  it travels. If the arm starts pressed further in and `validate` names a hip link, pass
  `lift_off_rad=0.2`. `trajectory_between` spreads the vias over the approach, and homes
  back through them in reverse. `gain` scales every excursion from `q_now`. The limits apply
  after the scaling. Leave `gain` at 1.0 (see what the body does with a trajectory, below).
- The table below gives the reach from the idle pose with the right wrist, where the solve
  still succeeds. **It was measured with an earlier hand model: re-measure it for the YAM
  grippers.** Each height in the table is the height of the wrist above the real floor. The
  x values are forward distances in metres, at y −0.05 / −0.20 / −0.35 to the right.

  | wrist height | x at y −0.05 | x at y −0.20 | x at y −0.35 |
  |---|---|---|---|
  | 0.74 | 0.20 | 0.22 | none |
  | 0.89 | 0.36 | 0.36 | 0.30 |
  | 1.04 | 0.40 | 0.42 | 0.36 |
  | 1.19 | 0.38 | 0.40 | 0.34 |

  Nothing solves above about 1.29 m. Until the table is re-measured, ask
  `solve_hands` for your case. Its refusal says how far the wrist got.
- Designed and validated gestures, with renders and their wrist targets, are in
  `refs/robot/poses/` (`gestures.json`, `designed_gestures.png`). The gestures are a forward
  tuck at the belly, a wave, a point, both hands forward, arms out, and a low tuck. If the
  request is close to one of THEM, start from it. Re-solve from your measured joints. The
  vectors there start from the measured idle pose `SONIC_IDLE`. The library also has two
  body-language ANSWERS: `upper_body(motion="yes_circle")` and
  `upper_body(motion="no_shake")`. In `yes_circle`, both arms rise into an arch, with the
  hands near each other at head height. In `no_shake`, the waist shakes 'no' twice, with the
  arms eased out a little so that the grippers clear your hips. An arm-cross 'no' does not
  solve in the MuJoCo model, because the upper arm meets the trunk. Do not spend a task on it.
- At the measured idle pose, your grippers hang against your hips. The MuJoCo model shows each
  gripper in contact with its hip roll link by up to 3 mm. The jaw carriers reach 7 cm along
  the jaw axis. The checker tolerates the contacts that your measured start pose already
  shows, for example this contact or a held tuck. It refuses only NEW contacts, or the same
  contacts pushed deeper by more than 5 mm. The checker never refuses a trajectory for the
  pose that you are already in. If you turn the waist while the arms hang, a hip drives into
  its gripper. Ease the shoulders out first. `no_shake` does this.

### Touching things: the gripper orientation, the scene, the play record
- **Say which way the gripper must point.**
  `ub.solve_hands({"right": [x, y, z]}, q_now, orient={"right": {"fingers": [0, -1, 0], "jaw": [0, 0, 1]}}, tol_deg=15)`
  takes unit directions for the two axes of the gripper. The directions are in your body
  frame, or in the torso frame if you pass `frame="torso"`. `fingers` runs from the wrist
  toward the finger ends. `jaw` is the axis along which the two jaws close. The jaw is an
  AXIS: `[0, 0, 1]` and `[0, 0, -1]` ask for the same gripper, because the gripper looks the
  same after a half turn about its fingers. Either axis alone is fine. Both axes together
  fix the gripper fully: the wrist has three joints, and position plus two axes uses the
  whole arm. The `orient` of the result reports the axes reached and the error per axis. A
  refusal names the axis that the solver did not meet.
- **The gripper geometry.** `ub.hand_frames(q17)` gives, for any pose, the wrist `pos`,
  `fingers` and `jaw`. It also gives the points `grip` (between the jaws, 0.175 m out) and
  `tip` (the finger ends, 0.205 m). `anchor="grip"` puts the point between the jaws on the
  target instead of the wrist ("the bag between the jaws"). `anchor="tip"` puts the finger
  ends on the target ("tips on the bar"). The gripper extends 0.205 m from the wrist along
  `fingers`, ±0.073 m along `jaw` and ±0.042 m across both. **The checker treats the jaws as
  one block over their whole travel**, from open to closed. The space between the jaws
  counts as gripper. So an object that you mean to hold between the jaws (the bag) must be a
  `touch=true` scene object. Otherwise the checker refuses, because the jaws hit the object
  when they close. `palm` and `fingertip` are not anchors of the grippers. They are refused,
  with this explanation. A result key that the grippers do not have (`right_fingers`,
  `palm`, `fingertip`) raises a KeyError that names the right key. A gripper that lies along a
  bar (fingers sideways, jaw vertical) gets its fingers only to within about 10° to 13° of
  exactly sideways. So it still reaches a few cm forward.
- **Tell the checker what is around you.** Pass
  `scene=[{"name": "door_panel", "center": [x, y, z], "size": [lx, ly, lz], "yaw_deg": 0}, {"name": "lever", ..., "touch": true}]`.
  The scene objects are boxes in your body frame, the frame of body-frame hand targets. They
  stay in the body frame when you aim in the torso frame.
  `ub.validate(traj, q_now=q_now, scene=scene)` checks every 20 Hz sample of your motion
  against the boxes, exactly as it checks self-collision. If a link enters an object, the
  checker REFUSES and names the link, the object and the time. An object marked `touch=true`
  is one that you mean to meet. For such an object, the report says when the hand first
  meets it. The nearest approach to every object comes back in `scene_text`.
  `solve_hands(..., scene=scene)` refuses a FINAL pose inside an object, but it does not
  steer the path. `validate` can name a mid-path hit, for example "right_gripper hits
  door_panel" a second into the reach. In this example, the gripper sweeps through the panel
  while it turns. In that case, STAGE the reach: orient the gripper beside the body first,
  then extend, then press. Build the staged reach with
  `trajectory_between(q_now, q_press, via=[q_beside])`. `upper_body(trajectory, scene=scene)`
  runs the same check, and prints your scene on the person's card. The scene is your claim
  about the world. The person is the check on the claim.
- **Read the play.** `upper_body(..., record_dir="<your scratch>/plays")` writes the play as
  JSON: `t` on the clock of the command, `q_meas` and `q_cmd` at every sample, both wrists,
  and the landing. The result also says whether the joints followed the command to the end,
  or STALLED, and when. A stall is a half second in which the command continued to move and
  the measured joint did not. A stall is a contact, a joint limit, or the compliance of the
  body. It is the only touch sense that you have. Calibrate it one time on a motion that
  touches nothing, before you trust it on a lever. The record of a chain
  (`upper_body(stages=[...], record_dir=...)`) carries its plays per stage. There is one
  block per arm stage, with its trajectory, its landing and its play. There is also the
  outcome of each gripper stage. There is no play at the top level.
- **Read where the grip settled.** The `landed:` figure is the measured PEAK. On a
  quick reach, that is the overshoot. After a HELD pose, the result adds a clause about the
  pose that the arm kept after it stopped. The clause takes the median of your measured
  joints over the last 0.3 s of the hold. It compares the grip point in the torso frame with
  the commanded one. It reads
  `settled (torso frame, grip): right 0.4 mm off the command (…), wrist 0.1° — still 0.25 s after it stopped`,
  or `not settled (torso frame, grip): right still moving at the end of the hold (…)`. Still
  means at least 4 samples, the joints of the arm within 0.01 rad, and the grip within 3 mm
  over that 0.3 s. These thresholds are first guesses, not yet tuned on your body. The
  clause measures how well the body TRACKED the command. How well the command meets the
  target is the `err_m` of the solve itself. A grasp misses by both. The drive holds the
  last row of a motion only 0.4 s, and your joints lag 0.2 s to 0.4 s. So without a hold
  there is often nothing to read. Give `hold_s=1.0` to a reach that you want measured. A
  motion with no held pose (a wave) gets no clause. For a motion that goes out and back, the
  clause reads the hold at the far point.
- **When there is no settled reading.** Only what the arm did after the GO counts, measured
  from where it rested immediately before the GO. If the arm was still in motion at the GO,
  or the body wire gave nothing, you get `no timeline and no settled reading` and the reason.
  Let the
  arm come to rest before you propose. A stopped play gets `no settled reading`. If the body
  wire went quiet before the hold ended, the clause says
  `telemetry ended … s before the hold did`. Nobody saw the end of the hold, so there is no
  reading. Play it again. The landing of the play record carries the numbers under
  `settled`.
- **Two arms around a box, worked through.** `refs/robot/contact/README.md` and
  `face_geometry.py` beside it give the worked example. It covers the procedure: raise one
  step back with hold, then step in. Spread, close, squeeze, lift. Put down. It also covers
  the face fit, pixel to face, where to stand, and the walk. It gives the box and the table
  as scene boxes in your body frame at the spot. It also holds the lessons from a lever
  door. Its hug band and its desk, counter and lever verdicts were measured with an earlier
  hand model: **re-measure them for the YAM grippers**. With the grippers, the hug
  orientation is the jaw axes across your body (`JAWS_ACROSS`), with each outer jaw face on
  the box. In the MuJoCo model, this solves with the wrists 0.30 m in front, at 0.85 m to 1.00 m
  above the floor. It does not solve at 0.80.

### Grasp (v1): the right jaws, one card per stage, the arm kept between the cards
- **Where to aim.** A grasp target is a point in your TORSO frame: the point that must end
  up between the jaws. `point_to_3d` gives this point.
  `solve_hands({"right": [x, y, z]}, q_now, frame="torso", anchor="grip")` puts the grip
  point on it ("Grasps: aim the grip", above, and `refs/frames.md`). Say which way the jaws
  close with `orient`. `jaw` is the axis along which the two jaws close. `fingers` runs out
  of the wrist toward the finger ends. The direction matters, because you hold a bag that
  lies flat across its body, and a bottle across its neck. The object that you mean to hold
  must be a `touch=true` scene box. Otherwise the checker refuses the jaws that close on it,
  because the jaws are one block over their travel. The counter is a slab box beside the
  object. The body-frame point of `point_to_3d` is for exactly these boxes.
- **`gripper(side, action, width_mm, summary)`** is ONE jaw motion as its own card. `close`
  squeezes at up to 0.5 Nm until the jaws stop, then HOLDS. The result says
  `HOLDING right <width>` or `EMPTY`. The gripper service reports HOLDING if the jaws
  stopped more than 4 mm above the width that they close to on nothing. A thin seal or the
  edge of a bag reads EMPTY, so check with the head camera. `open` moves the jaws to
  `width_mm`. The default is fully open, about 90 mm. From a hold, the jaws can only open
  further. `gripper` refuses a second close over a hold. Release first. `release` opens the
  jaws fully from a hold. The person has a RELEASE button on the deck that needs no card.
  With `close`, `width_mm` is the width at which you EXPECT the object to stop the jaws. It
  goes on the card and into the result. It does not decide HOLDING. The result of a card
  that ran ends with a `telemetry:` line read from the gripper service itself
  (`right HOLDING 36 mm at 0.50 Nm (…)`). `state()` carries `grip R=…` whenever the drive
  serves the gripper.
- **`upper_body(stages=[...])`** runs 2 to 5 stages as ONE chain, with one card per stage,
  in the way that `walk` shows one card per leg. An arm stage is
  `{"name": "reach", "trajectory": {...}}` or
  `{"name": "present", "motion": "present_right"}`, at most 8 s each. A gripper stage is
  `{"name": "close" | "open" | "release", "gripper": "right", "width_mm": ...}`, with the
  width as `gripper` reads it. The first arm stage starts where the arms ARE. Every later
  arm stage starts where the previous arm stage ENDS, to 0.02 rad per joint. Build it from
  the last row of that stage (`traj["q"][-1]`), not from the measured joints. The platform
  refuses a join that is off, and names the joint. The platform judges `grasp=` at the end
  of the arm stage before the first close, and its line goes first on THAT card. `hold`
  applies to the LAST arm stage, and only if the chain ends on it. After a chain whose last
  stage is a gripper stage, the arm relaxes. Give stages OR a trajectory/motion, not both.
- **The keep.** After every arm stage but the last, the drive KEEPS the arm at the final
  pose of the stage, from the moment its play ends. The person's card counts down during the
  keep. The keep runs THROUGH whatever comes next: the jaw stage in between, a DENY, or a
  refusal by the drive. The keep ends only in these cases:
  - The next ARM stage splices over it.
  - The last gripper stage of the chain completes (the release that ends it).
  - A stop fires: HALT, STOP, KILL, or one of the aborts of the drive itself.
  - The window runs out. Then the card that waits is denied, and the arm relaxes to the idle
    pose of SONIC. The chain ends, with the reason in your result (`keep window expired …`).
- **One window per arm stage.** The person's GOs on the cards that follow all fall inside
  this window. So think before you call, not between cards. Keep the summaries short. Have
  the jaws open to about the width of the object before the reach, with an `open` card or an
  `open` stage first. A close from fully open takes seconds and uses up the window. If the
  window runs out with the jaws open around the object, the arm that relaxes can drag the
  object. Close promptly. DENY or HALT on any card ends the chain
  (`DENIED at CLOSE 2/3: …`). But a card declined or refused mid-chain does NOT end the
  keep. The arm stays out and holds what it holds, until the window runs out. A HALT or STOP
  ends the keep at once. The result reports what played stage by stage. It reads the landing
  of an arm stage from its own GO.
- **Chain A, pick up:** `[reach, close, lift]`. `reach` is one arm stage to the grasp pose,
  with the object between the open jaws. It goes through a pre-grasp about 8 cm short of the
  target along the fingers, then slides in. Solve both poses. Pass the `q` of the pre-grasp,
  after its own `via`, as `via=` to `trajectory_between`. The stage ends AT the grasp pose
  with `hold_s=1.0`, so that you can read the landing. Never use `back=True`: the arm must
  stay there for the close. `close` with the width that you expect. `lift` starts from the
  last row of the reach. It raises the grip a few centimetres and brings it in toward you.
  `lift` is the last arm stage, so `hold=True` there means CARRY: the arm re-tucks to the
  lift pose at every walk. While you stand, the arm hangs. The object stays in the jaws in
  both cases. `hold=False` lets the arm hang with the object. A carried pose must end with
  the jaws within the planner's clearance in front of you. Tuck it to the chest, with
  the GRIP point at the chest rather than the wrist, because the fingers reach past the grip
  point. Otherwise the platform refuses `hold=True` before any card, and says how far in
  front the jaws end. `ub.forward_extent(q17)` reads this distance before you propose. Stand
  so that the target sits on your right shoulder line, an arm's length out. The spot, the
  sidestep to centre and the code are in `refs/robot/grasp/README.md`.
- **Chain B, hand over:** `[present, release]`. The first stage is
  `{"name": "present", "motion": "present_right"}`, the saved hand-off in
  `refs/robot/motions/`. It puts the right hand out in front at shoulder height, ends AT the
  hand-off pose, and does not return. The second stage is
  `{"name": "release", "gripper": "right"}`. The person gives GO to the release when they
  hold the object. If you want the arm back beside you before the chain ends, add a retract
  arm stage after the release. Without one, the arm relaxes on its own. Say what you hand
  over before you propose.
- **Slips and stops.** If the object slips from a hold, the jaws close to EMPTY with a
  `LOST:` reason. A FAULT (`GRIPPER right FAULT: …`) stays latched until a person resets and
  homes the gripper. The `GRIPPER right: the object slipped — …`, `GRIPPER right froze …`
  and `GRIPPER right FAULT: …` lines on a result are best effort. Each line is a change seen
  between two of your own reads of the jaws, pushed one time. Your first read only seeds
  them. A change that comes and goes between two reads is not seen. So the outcome of a
  stage and the `grip R=…` line of `state()` are the record to trust. HALT and STOP freeze
  the jaws and end any keep. A hold continues to hold, never tighter, and a motion stops
  damped. KILL makes the jaws limp.
- **Checks before a jaw card.** `gripper` `open` and `close` refuse before any card in three
  cases. The cases are: the gripper service does not run or does not answer, the jaws are
  not homed, or a FAULT is latched. You can propose a `release` with the jaws not homed,
  because opening is always allowed. `gripper` refuses a `release` only if the gripper
  service is silent or absent, or if a FAULT is latched. The jaw stage of a chain has no
  such check before its card. The chain reaches the stage, the gripper service refuses at
  its GO, the outcome of the stage says so, and the chain ends. Ask the person. Do not work
  around it. A task that ends while you are HOLDING leaves the object to the person. Say so
  before you end.
- **`nudge(sideways_m)`** is a sidestep with the heading held. `+` is your LEFT, like
  `turn_deg`. The range is 0.12 m to 0.30 m, used alone. Below 0.12 m SONIC does not
  step. Further than 0.30 m is a walk. The check of the strip beside you uses the MAP, from
  memory, because the lidar is blind inside 0.55 m. The card counts the unknown cells. Unknown
  cells do not cause a refusal. So look at the floor by that foot before you propose.
  This is how you centre on a counter target without a turn.
- **The twin cannot rehearse a chain.** Where a twin runs beside you, it rehearses one
  motion or one step at a time: no stages, no jaws, no sideways step. You rehearse a grasp
  in the MuJoCo model, with `validate`, the scene boxes, the grasp line of the card and the drawn
  jaws. Then you do it.

### Replay a saved motion (one call, seconds)
- With `upper_body(motion="wave_right")`, the platform re-anchors the saved motion to your
  live joints, re-validates it, and puts it on the card. The saved library is
  `refs/robot/motions/`. Its README lists the motions: the six gestures as timed motions,
  a wave that played on the robot, the yes and no answers, and `present_right`.
  `present_right` is the hand-off that ends AT its hand-off pose ("Grasp (v1)"). Your own
  motions go in `<workspace>/motions/` (`asena.device.upper_body.save_motion`). The platform
  finds them by name too.
- Do NOT redesign, render or record for a repeat. The motion passed validation at save time,
  and the platform re-validates it at replay. The tool result now reports the landing: the
  measured apex against the command, the wrist offset, and the excursion ratio. Design only
  what does not exist yet, then save it.
- The offset between your arms and the saved start of the motion fades out over the first
  second. If the motion returns, the offset fades back in over the last second. So the
  timing is the motion's own. If that offset makes the first second too fast, the platform
  refuses the replay with the reason. Move the arms first.

### Upper-body trajectory format (what `upper_body` accepts)
- `trajectory = {"t": [s, ...], "q": [[17 targets], ...]}` has rows in time order.
  `t[0] >= 0`, the times increase strictly, the last `t <= 8 s`, and there are 2 to 64 rows.
  Targets are joint angles in radians, in SONIC order (17 values). The order is: waist yaw,
  waist roll, waist pitch, then the arm joints. The arm joints are shoulder pitch, shoulder
  roll, shoulder yaw, elbow, wrist roll, wrist pitch and wrist yaw, each LEFT then RIGHT.
- Or give `{"joints": [names], "t": [...], "q": [[one value per named joint], ...]}`. The
  joints that you do not name keep their measured values. The names are the joint names of
  the MuJoCo model, for example `left_elbow_joint` and `waist_yaw_joint`. The model file is
  `backends/g1_mujoco/assets/menagerie/unitree_g1/g1_with_yam.xml`, under the repository
  root named in your first message. It is Menagerie's G1 with the YAM grippers, built from
  `refs/robot/gripper_yam.json`. `refs/robot/README.md` shows how to load it.
- Joint conventions, checked on the robot. Positive shoulder pitch swings an
  arm BACK. Negative shoulder pitch brings the hand forward. Elbow 0 is the forearm
  horizontal and pointed forward. Positive elbow folds the forearm DOWN, toward the pose in
  which the arm hangs. The idle elbow of SONIC, about 1.05, is nearly straight. So a forward
  tuck, with the forearms across the belly, needs elbows near 0 with the shoulders yawed
  inward, not a larger elbow angle. Renders and validated vectors are in
  `refs/robot/poses/README.md`.
- Between motions, your arms are NOT at the neutral of this process. Two sessions of
  measurement gave the idle pose of SONIC (`asena.device.upper_body.SONIC_IDLE`). The
  shoulders are vertical (pitch about 0), rolled out 0.27 and yawed inward 0.55. The elbows
  are at 1.04 to 1.06. The wrists are turned. The waist pitch is 0.14. Your hands hang 6 cm
  to 9 cm IN FRONT of the hip centres, and 19 cm out to each side. The fingers point
  down-forward. The platform starts your trajectory from the MEASURED joints, and row 0 must
  match them. So read them with `raw_body` before you design.
- What the body does with a trajectory. The values come from plays on the robot.
  Row 0 of those plays started from the measured joints. The timing is the command's,
  and the joints lag 0.2 s to 0.4 s. The arm joints reach 86 % to 111 % of the commanded
  excursion: `wave_right` 86 % to 89 %, `yes_circle` 97 % to 101 %. For a held forward tuck,
  the shoulders and elbows reach 93 % to 111 %, and the wrist pitch only 69 % to 88 %. The
  waist reaches much less: `no_shake` 62 %, with the waist yaw 0.61 rad short. So command
  the pose that you want, and keep `gain` at 1.0. Do not over-command: gain 1.3 overshot a
  specified target by about 4 cm.
  Then read the landing in the play record before you trust a pose. Nobody has measured a
  per-joint compensation yet.
- `hold=True` does NOT hold while you stand idle. Between motions the drive is silent, and
  SONIC relaxes the arms to its idle pose within a second. The hold is the pose that the
  frames of every LATER motion carry: tuck, then walk, and the arms re-tuck as the leg
  starts. The one exception is inside a chain. After an arm stage, the drive keeps its final
  pose for a bounded window while the next cards of the chain wait. The card counts down.
  The keep ends when the next arm stage takes over, with no relax: that stage plays on from
  the kept pose. The drive relaxes the keep when the last gripper stage of the chain
  completes, when a stop fires, or when the window runs out. A keep is not `hold=True`. A
  card declined mid-chain does not end the keep: the arm stays out until the window runs out
  (§ "Grasp (v1)"). A pose that you hold stays through every walk. So it must end with the jaws
  within the planner's clearance in front of you, tucked to the chest. Otherwise the
  platform refuses `hold=True` before any card.
- Neutral (arms down) is `[0,0,0, 0.2,0.2, 0.2,-0.2, 0,0, 0.9,0.9, 0,0, 0,0, 0,0]`. It is
  the default of this process, NOT where your arms rest (see the idle pose above). Row 0
  must start where the arms ARE, measured, within 0.3 rad. A refusal tells you the current
  pose. Joints that you do not name keep the measured values. End where you started, unless
  you ask `hold=True`.
- The platform refuses and names the first violation. The violations are:
  - A joint outside its range, with a 0.03 rad margin.
  - Any segment faster than 2.5 rad/s.
  - A speed change of more than 1.5 rad/s at any row. The first and last rows count too,
    so start and end at rest, or ramp.
  - Waist roll or pitch beyond 20°.
  - Any self-collision in the MuJoCo model, at 20 Hz samples, with the legs standing.

  Check the same things yourself in the MuJoCo model first. A refusal costs a turn, not more.
- The playback interpolates between your rows while you STAND STILL. It does not start while
  you walk. The waist and the arms move, and the legs balance. Every vector that the drive
  sends is slew-limited to 2.5 rad/s. `hold=True` keeps the final pose through later walks,
  for example with the arms tucked through a door. The hold lasts until your next upper-body
  motion, your `halt`, or the person's HALT. A motion without hold releases it. Every
  trajectory is a proposal on the person's screen, like a walk, and only a person's GO plays
  it.

## Where your sensors sit on you

- The lidar: 1.23 m above the floor, inside the head. It looks down, from 7° above the
  horizon to 51° below. It is blind inside 0.55 m. It is also blind in two wedges at about
  ±45°. The head skeleton is in these wedges.
- The 360 camera: ON TOP OF YOUR HEAD, 1.47 m above the floor (±0.05). It is about 0.15 m
  above the head shell and 0.23 m above the lidar. It is 6 cm to 8 cm in front of the head
  centre. These values come from your own silhouette in the panorama, fitted against this
  model. Its pitch and roll against gravity change between sessions, because of
  mount play. Measure them each time. Below about −54° elevation, the image behind you
  (azimuth 180° ± 40°) is your head and its mount. The shoulder pads sit at azimuth ±105° to
  ±145°, around −60°. Straight down, the stitch fills in the floor under the mount. So the
  nadir is not you, but it is not measured either.
- The head camera: in your head, pitched down at your hands and at what is within reach. It
  gives a raw, wide 1280×800 frame. Its position relative to your torso is not written here.
  The installed calibration gives it (`Robot.raw_oak_calib()`). Without a calibration,
  nothing measures from this camera. See `refs/sensors.md`, "The head camera".
- Details, limits and the frame convention are in `refs/sensors.md` and `refs/frames.md`.

## Model and joint order

`refs/robot/README.md` names the MuJoCo files and the joint-order mapping. With them you can
run forward kinematics on your own 29-value joint state.
