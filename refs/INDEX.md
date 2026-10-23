<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# refs: the index

Read this file and `safety.md` first. Open the other files only if the task
needs them.

This index tells you what every file in `refs/` holds and when to open it.
Every file here is short and frozen. To read all of them costs a minute of
your session. Most tasks touch two files. Open a file if its row below
applies to what you are about to do.

| file | what it holds | open it when |
|---|---|---|
| `safety.md` | the lines that never move: a GO from a person for each motion, HALT, what you must never do | **always**, first |
| `brief_coding_agent.md` | how a task runs: the tools, the proposals, the deck, the notes, the reflection | your first task of the day, or if you are not sure how a tool behaves |
| `brief_coding_agent.md` § "Moving, fast" | one look per stretch (`observe`), long goals as chains of leg cards, the reason on the card instead of speech | any walk |
| `robot.md` | your body: size, reach, the upper-body tools, the joint conventions, the sensor placement | any motion, and any question about your own size |
| `robot.md` § "Design a motion fast" | from wrist targets to a validated pose in 30 ms, and the reach table | the design of a NEW upper-body motion |
| `robot.md` § "Touching things" | the hand orientation (`orient`, `hand_frames`, `anchor`), the scene boxes that `validate` and `upper_body` check, the play record, and the STALL | any motion that must meet or avoid something: a box, a lever, a shelf |
| `robot.md` § "Grasp (v1)" | the right gripper's card (`gripper`), the stage chain (`upper_body(stages=...)`), the keep between its cards, the sidestep, what HALT, STOP and KILL do to the jaws | any grasp, hand-off or jaw motion |
| `robot/grasp/README.md` | the v1 grasp: chain A/B, the standing spot, the sidestep, the keep window, present_right | a pick-up of something, or a hand-over |
| `robot/contact/README.md` and `face_geometry.py` | contact tasks as procedures: the two-arm box hug (the measured band, the four stages, a validated sequence), the face fit, pixel to face, the standing spot, the walk, the scene at the spot, and the door notes | a pick-up of a box, a door, or anything wall-mounted or on a table |
| `robot.md` § "Replay a saved motion" | `upper_body(motion="wave_right")`: saved motions that replay from your live joints | a repeat of a gesture that you or the library already have |
| `robot/poses/README.md` | the designed gestures (seven, `present_right` among them), with renders and wrist targets | the choice of a gesture to start from |
| `robot/motions/README.md` | the saved, validated, timed motions, and how to save your own | any gesture, and after you designed one that you want to keep |
| `robot/README.md` | the MuJoCo files, the joint order, forward kinematics in three lines | a computation of your own geometry |
| `sensors.md` | lidar and camera: placement, blind zones, the two panorama paths, per-session tilt. Also the head camera: on demand, raw pixels, measures only with a calibration | any task that looks, maps or measures, and a grasp |
| `frames.md` | the map frame precisely (y right, heading clockwise), the FLU copy, conversions, head-camera pixels and torso points | any walk, any pose arithmetic, the torso frame for a grasp, pointing in the head camera |
| `attendant_protocol.md` | the people at the robot: who holds the remote, how they approve your cards (every card waits for a person's GO), when they HALT, and the reason that every DENY carries to you | if a person denied a card or halted the robot, and you want to know why |

Your own memory is not here. It is in `workspace/notes.md` (read it at the
start of every task) and `workspace/normal.md` (what a normal session looks
like). These two files are yours, and they grow with you.
