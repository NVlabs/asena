<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Documentation

| Guide | Contents |
|---|---|
| [`DEPLOYMENT_G1_THOR.md`](DEPLOYMENT_G1_THOR.md) | The safety model, the one-time setup of the Thor, the bring-up at every session, the network, the ports, troubleshooting |
| [`CODING_AGENT_COOKBOOK.md`](CODING_AGENT_COOKBOOK.md) | Run a task: the deck, the Codex runtime, the physics twin, a fetch task with the grippers |
| [`CODING_AGENT.md`](CODING_AGENT.md) | The design of the coding agent: what it gets, the jail, the tools, what it can never reach |
| [`GRASP_PERCEPTION.md`](GRASP_PERCEPTION.md) | The grasp lane: SAM 2.1, GraspGenX, the arm planner and the chain of cards |
| [`G1_PLANNER.md`](G1_PLANNER.md) | The local planner on the built-in lidar |
| [`G1_PERCEPTION_RUNBOOK.md`](G1_PERCEPTION_RUNBOOK.md) | The lidar lane: bring-up, recording, mount calibration and floor alignment |
| [`WIRE.md`](WIRE.md) | The ports, topics and messages between the units |
| [`TESTING.md`](TESTING.md) | The test suite |

Guides next to the code:

| Guide | Contents |
|---|---|
| [`backends/g1_real/README.md`](../backends/g1_real/README.md) | The programs that run on the Thor, and their units |
| [`backends/g1_real/SONIC_NATIVE.md`](../backends/g1_real/SONIC_NATIVE.md) | SONIC, built and run natively on the Thor |
| [`backends/g1_real/grippers/README.md`](../backends/g1_real/grippers/README.md) | The YAM grippers on CAN |
| [`backends/g1_real/head_calib/README.md`](../backends/g1_real/head_calib/README.md) | The head camera calibration |
| [`backends/g1_real/grasp/README.md`](../backends/g1_real/grasp/README.md) | The files of the grasp lane |
| [`backends/g1_mujoco/README.md`](../backends/g1_mujoco/README.md) | The facade and the robot model |
| [`scripts/README.md`](../scripts/README.md) | The installers and the tools |
| [`asena_vln/README.md`](../asena_vln/README.md) | ASENA-VLN: installation, the Python API, one R2R episode in Habitat |

`refs/` is not user documentation: it holds what the coding agent reads at the start of every task.

## Known limitations

Each guide lists its own limits: [`DEPLOYMENT_G1_THOR.md`](DEPLOYMENT_G1_THOR.md) §10,
[`GRASP_PERCEPTION.md`](GRASP_PERCEPTION.md) §7 and [`G1_PLANNER.md`](G1_PLANNER.md) §7. These hold
across the system:

- The deck releases only the right gripper without a card (RELEASE R). The left one opens without a
  card only with `just groot-gripper release left`.
- The gripper services are not part of `just groot-up`. Start them by hand for a grasp session.
- A person who stands still long enough enters the SLAM map as a wall. `just groot-slam-reset`
  clears the map.
- The renders in `refs/robot/poses/` show other hands than the YAM grippers. Their arm poses are
  correct.
- The Thor's runtime venv has no installer. [`DEPLOYMENT_G1_THOR.md`](DEPLOYMENT_G1_THOR.md) §2.2
  lists what it needs.
- Some measured values are provisional: the keep window of a chain, the sidestep bounds, the
  settle thresholds of the jaws and the grip point.
