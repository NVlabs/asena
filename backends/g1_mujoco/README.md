<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# backends/g1_mujoco: the facade and the robot model

This file lists the contents of `backends/g1_mujoco/`.

- `nav_facade.py`: the facade that the robot (a Unitree G1 EDU) runs as unit `facade`
  (`backends/g1_real/stack_supervisor.py`). It holds the terrain map from the lidar wire (:5561) and
  the local planner (`asena/nav`: A* + repair + B-spline, in-flight repair, the observe-only guard and
  the safety ladder). It raises the cards with the view of the 360 camera (:5571), and it drives the
  drive (:5562) after a person's GO. Port :5565 is the plan PUB. Port :5566 is the read-only probe
  REP. Port :5568 is the nav ROUTER for the write verbs, token-gated. The device server uses its IPC
  socket (`docs/WIRE.md`). It runs from the runtime venv on the Thor (`ASENA_PY`).
  `just groot-sync-nav` syncs it, with the assets and `*.xml` excluded.
- `g1_joints.py`: the joint order and names of the robot. The Unitree motor order is the MuJoCo hinge
  order. The body wire, the validator and the agent's skills share this file.
- `assets/` (in `.gitignore`): GR00T's public `g1` assets and MuJoCo Menagerie's `unitree_g1`.
  `just install-g1` fetches both. The upper-body validator, the head-camera geometry and the twin
  need the Menagerie model. `asena/device/robot_model.py` builds `g1_with_yam.xml` (the robot with the
  YAM grippers) from it, and `just groot-sync-model` syncs the result to the Thor.
