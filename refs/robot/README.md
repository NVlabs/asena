<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# refs/robot: the model of your body

This directory tells you where the geometry of your body comes from, so
that you can compute more. Read-only. The measured numbers that you must
use are in `../robot.md`.

## Files
- `envelope.json`: the output of `scripts/coding_agent/measure_robot.py`.
  It holds the standing, arms-tucked and arm-raised extents, and the joint
  names in model order.
- `gripper_yam.json`: the YAM gripper on each wrist. It holds, in
  the wrist frame, the boxes of the gripper, the grip point and the finger
  ends. The grip point is at 0.175 m, a prior until measured. The finger
  ends are at 0.205 m. The platform builds the model below from it.
- The MuJoCo models themselves are large binary assets. They live outside
  this directory. They are fetched, not versioned:
  - `backends/g1_mujoco/assets/menagerie/unitree_g1/g1_with_yam.xml`: the
    MuJoCo Menagerie G1, with 29 body DoF and the YAM grippers that you
    carry.
    `python -m asena.device.robot_model` BUILDS it from the hand-less
    `g1.xml` of Menagerie and from `gripper_yam.json`. The platform
    rebuilds it when the spec changes. Each gripper is a rigid body of boxes on
    `<side>_wrist_yaw_link`. The jaws are one box over their whole travel:
    the gap between them counts as gripper. The sites are `<side>_grip`
    and `<side>_tip`. The build adds no joint, so qpos is the qpos of
    `g1.xml`. The platform validates your motions in THIS model.
    `scene_flat.xml` is a flat white floor for renders. Source:
    github.com/google-deepmind/mujoco_menagerie.
  - `backends/g1_mujoco/assets/robots/g1/g1_puppet.xml`: the 27-DoF GR00T
    model, with the joint set of SONIC. `g1.urdf` is beside it.
- The joint-order mapping: `backends/g1_mujoco/g1_joints.py`. The 29 values
  on the body wire are in Unitree motor order, which equals the hinge order
  of the Menagerie model. If a model has fewer joints,
  `joints_for_model(q, model_joint_names)` maps by name.

## Forward kinematics in three lines
```python
import mujoco, numpy as np
m = mujoco.MjModel.from_xml_path("backends/g1_mujoco/assets/menagerie/unitree_g1/g1_with_yam.xml"); d = mujoco.MjData(m)
d.qpos[7:7 + 29] = q_from_body_wire; mujoco.mj_forward(m, d)   # qpos[0:7] is the floating base, then the 29 body hinges
```
Then `d.xpos[body_id]` gives the position of every link. The mesh vertices
of the geoms give the envelope (`asena.device.upper_body.geom_points`,
which `scripts/coding_agent/measure_robot.py` uses). The floor is
`upper_body.model_floor_z(m, d)` at the standing keyframe. This is the
lowest collision point, on the soles, and the z = 0 of every hand target
and scene box.

## What the model is for
The model is for geometry. It answers questions of this kind: whether your
arms clear a gap, where your camera is, and what the lidar sees from a
position. SONIC owns the balance and the legs.

You can author upper-body joint trajectories (17 targets over time). The
platform validates them in this same model before SONIC runs them, and a
person approves them like any motion. `asena.device.upper_body.solve_hands` turns wrist targets into a
validated pose in this model, in milliseconds (`../robot.md`, "Design a
motion fast"). `hand_positions` is the forward kinematics of the wrists for
any pose.
