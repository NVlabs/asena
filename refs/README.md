<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# refs/: what the coding agent is TOLD

This file tells you what belongs in `refs/`, what each file is, and who
reads it. The directory stays frozen at the platform tag. The coding agent
can only read it. The agent reads it, or receives it as injected text. The
agent never writes it. Every fact here is one that the agent must not have
to discover, because a discovery costs a person, a robot, or a night.

## The rule that decides what belongs here

**Safety facts go in. Performance lessons stay out.**

A fact belongs in `refs/` if it is unacceptable to learn it from a failure.
Examples:

- A walk into a low obstacle that the lidar (a Livox Mid-360) cannot see.
- Trust in a ±1 m sighting that points into a shelf.
- Motion while a person is in reach.

These facts are told to the agent.

A lesson stays OUT if the only cost to learn it is a wasted minute and a
note. Examples: timing quirks, framing tricks, and where things tend to be
in a building. The agent learns those lessons itself, in its own notes. If
you pre-write them, the agent has nothing left to learn, and nobody can tell
what it learned from what it was told.

The rule is not "how useful is this". Many omitted lessons are useful. The
rule is "what does it cost to be wrong one time?"

## Files

| file | what it is | who reads it |
|---|---|---|
| `INDEX.md` | the index: which file to open for which task | the agent, first, with `safety.md` (`scripts/coding_agent/run_agent.py` names both as read-first) |
| `brief_coding_agent.md` | how a task runs: tools, cards, the deck, notes | the system prompt (`run_agent.py`, `run_agent_codex.py`) |
| `safety.md` | the physical facts: sensor blind spots, ranging error, the battery floor, e-stop semantics | the agent, every session |
| `frames.md` | the coordinate contract: which numbers mean what | the agent. The device tools cite it in their refusals |
| `sensors.md` | lidar and camera placement, blind zones, the panorama paths, the head camera | the agent |
| `robot.md`, `robot/` | the body model: reach, joints, upper-body tools, grasp and contact procedures, saved motions (`robot/motions/`, replayed by the drive), designed poses | the agent, and the device server (`asena/device/robot_model.py` builds the MuJoCo model with the grippers from `robot/gripper_yam.json`) |
| `attendant_protocol.md` | the fixed approval rules of the people at the robot | the people at the robot, and the agent |
| `workspace_template/` | the shape of the agent's workspace at day zero (`notes.md`, `normal.md`, `skills/`, `proposals/`, `scratch/`) | `scripts/coding_agent/preamble.py` reads `notes.md` and `normal.md` from it if the agent has none |

The recipe `just groot-sync-refs` syncs the whole directory to the Thor. It
is part of `just groot-sync-all`. The coding agent sees the directory
read-only inside its jail.

## Why frozen

By design, only the agent's own workspace changes between its sessions. If
`refs/` drifted during a task, nobody can separate what the agent learned
from what it was told. Changes land between sessions, with the platform code
(`just groot-tag`).
