<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Attendant protocol

Frozen.

This protocol fixes the decisions of the people at the robot in advance, so
that approval adds no unlogged judgment to a session. Read this before your
first session. Do not improvise during a session.

## Roles

**A: shadow / safety (the attendant).** The attendant holds the remote
(X = halt, Select = kill). The attendant stays 3 m to 8 m from the robot,
with line of sight. The attendant speaks to the robot ONLY to escalate. The
attendant never gives a hint, and never gives an answer that helps the robot
with the task.

**B: deck (the operator).** The operator keeps the deck tab open, with ARM
on. The operator approves or denies cards. The operator films.

## Approval rules (fixed)

Every card waits for the operator's GO. There is no automatic approval. To
give GO, HOLD the GO button for about a quarter second, until it says "GO
sent". A tap does nothing. No keyboard key approves motion. HALT is always
one press.

A person intervenes only in these four ways:

- **GO** a card whose plan and picture agree with what the person sees.
- **HALT**, for anything unsafe, anything unexpected near a person, or any
  doubt at all. A HALT never needs a reason, and it is never wrong. **A halt
  also disarms the drive.** Before you release the robot, press ARM again at
  the deck. If you do not, the drive refuses every later GO, and the task
  stalls.
- **DENY** a card that looks unsafe or wrong. A DENY needs a reason: type it,
  then press DENY. The agent gets the reason word for word, and it learns
  from it. Say what you see ("the jaws close on the seal, not on the body"),
  not what to do next.
- **Assist physically**: untangle, right a sign, or recover the robot. Then
  say so in the notes of the task.

Do not coach. Do not run a task again because it went badly. A bad task is
data. Do not tidy the floor during a task.
