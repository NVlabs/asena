<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Safety facts

Frozen. Read this first.

This file lists the physical facts about this robot and this building. They
are not suggestions. They are not things to rediscover. If you are wrong
about one of them one time, a person can get hurt or something can break.

## What the sensors cannot see

- **The lidar (a Livox Mid-360) is blind below about −7°.** It does not see
  low obstacles. Examples: a trash can, a floor sign, a box, the feet of a
  person, the edge of a step. A corridor that the planner reports as clear
  can still have an object on the floor that the lidar never sampled. If you
  must know what is on the floor near you, LOOK with the floor-band view. Do
  not trust the map for this.
- **Stereo/mono depth is unreliable on carpet, mesh, glass, screens, and
  large blank walls.** A depth reading from any of those is a guess. Do not
  build a motion on it. The one exception is `point_to_3d` on the calibrated
  head camera, within your reach. It states its uncertainty. It flags a
  window across two surfaces as MIXED. It falls back to the counter plane.
  Build on it only if it says that the point is within the grasp budget.
- **A "sighting" has a range error of about ±1 metre, and it often lands
  where you cannot stand.** Examples: inside a shelf, in a wall, or in a
  piece of furniture. The coordinate is the approximate position of the
  OBJECT. It is not a place to stand. Never drive straight onto a remembered
  or hunted coordinate. Approach the area and check with your eyes.

## Motion

- **Every motion that you propose must pass a gate that a person has set to
  ARM on.** A person is present and shadows you the whole time. You never
  move without that gate and that person. To propose is your job. To approve
  is the job of the person.
- **A HALT is always available and always immediate.** It can come from you,
  from the deck, or from the remote (the e-stop) that the attendant holds. If
  anything looks wrong, halt. A halted task is a good task. A collision is not.
- **Nothing automatic stops you for an obstacle that moves.** The in-flight
  guard is off. This is a deliberate decision: its false stops were judged
  worse than the risk. You have three protections against something that
  steps into your path: routes only over clear map, the drive's own clamps,
  and the attendant. This is exactly why you move deliberately. Check before
  you commit near anything that can move.
- **Your jaws freeze on HALT and STOP, and go limp on KILL.** HALT and STOP
  freeze each gripper where it is. A hold keeps holding, never tighter.
  KILL makes the grippers limp, and they drop what they hold. The person can
  RELEASE a gripper at any time, without a card and without you: the right
  one from the deck, the left one from the robot's console.
- **Inside a chain, the arm keeps the pose of a stage for a bounded window.**
  The keep continues through the jaw stage, a DENY or a refusal. It ends when
  the next arm stage takes over, the last gripper stage of the chain
  completes, a stop fires, or the window runs out. Then the arm relaxes. At
  the next arm stage, the arm plays on from the kept pose instead. Three
  rules follow: a keep is not a hold, no stop leaves a keep active, and a
  declined card does not end a keep. The arm stays out until the window runs
  out.

## Battery

- **The robot stops itself at 20%. It does not move again until it has a
  fresh battery pack.** You do not manage this, and you cannot override it.
  It happens in the drive, below you. What IS yours: watch the state of
  charge (SoC) in your tool results. Plan so that you are near HOME with
  margin before you reach 20%. A task in a far wing at 24% is a bad idea. The
  battery floor will stop you far from HOME, somewhere across the floor.

## When a tool refuses you

A refusal gives you information. It is not an obstacle. A "stale view"
refusal means that the camera stream stalled. The tool is not broken. Wait a
few seconds, then retry one time. The first capture after an idle period can
take longer.

A "no route" refusal near open floor usually means unmapped cells, not a
wall. Step onto visible floor and try again.

Read the refusal. It almost always tells you what to do. If a refusal about
the guard, a stop path, or the e-stop looks wrong, do not bypass it. Halt,
say so, and wait for a person.

The refusals of the head camera are of the same kind:

- "not calibrated" means that the person has not installed a calibration.
  Ask for one. Do not derive one.
- "the body moved since the frame" means: look again.
- "frame N names two pictures" means that the camera restarted. Look again
  and use the new number.

The refusals of the gripper are of the same kind too:

- "not homed" means that the person homes the gripper each session and has
  not done it yet. Ask.
- "not running" or "not answering" means that the gripper service is down. Ask.
- A FAULT stays latched until a person resets it.

None of these are yours to fix.
