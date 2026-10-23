# Asset provenance and notices

This file identifies the media and small robot-description assets included in
this repository. Third-party software notices are collected in
[`third_party_dependency.LICENSE`](third_party_dependency.LICENSE). Robot meshes,
downloaded model checkpoints, and third-party evaluation datasets are not included
in this repository; their original terms apply when obtained separately.

## Project demonstration media

`docs/media/asena_teaser.gif` is the ASENA project's real-robot demonstration: a
Unitree G1 finds a can, grasps it, carries it back, and hands it over. It is
introduced in the repository README as an accelerated excerpt of the project
film. The [ASENA project page](https://research.nvidia.com/labs/gear/asena/)
provides the corresponding real-world demonstrations and credits the project
authors.

## Robot-pose illustrations

The following files are project-generated MuJoCo renderings of Unitree G1
upper-body poses, described in
[`refs/robot/poses/README.md`](refs/robot/poses/README.md):

- `refs/robot/poses/neutral_vs_tucked.png`
- `refs/robot/poses/designed_gestures.png`

The underlying Unitree G1 robot model is supplied by
[MuJoCo Menagerie's `unitree_g1` collection](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1).
Its [BSD 3-Clause license](https://github.com/google-deepmind/mujoco_menagerie/blob/main/unitree_g1/LICENSE)
identifies the copyright holder as:

> Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
> All rights reserved.

These illustrations retain the attribution to that underlying model. The
repository's Apache 2.0 software license does not replace the model's BSD
3-Clause terms. The complete model license is reproduced in
[`licenses/Unitree-BSD-3-Clause.txt`](licenses/Unitree-BSD-3-Clause.txt).

## Extracted G1 arm-chain description

`backends/g1_real/head_calib/g1_arm_chain.json` contains selected joint and
transform fields extracted from the G1 URDF distributed in
[GR00T-WholeBodyControl at commit `0e35637c34cb0296658b744735f63c5fdbd4ca62`](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/0e35637c34cb0296658b744735f63c5fdbd4ca62/decoupled_wbc/sim2mujoco/resources/robots/g1/g1.urdf).
The extraction is implemented in
[`backends/g1_real/head_calib/fk.py`](backends/g1_real/head_calib/fk.py).
The file also records the project's gripper geometry parameters.

The pinned upstream repository's
[license](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/0e35637c34cb0296658b744735f63c5fdbd4ca62/LICENSE)
places its source code, scripts, and software components under Apache License
2.0, with this notice:

> Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

The upstream repository separately licenses trained checkpoints and weights;
none are included in this extracted arm-chain file.

## Project geometry, poses, and motions

`refs/robot/gripper_yam.json` describes the project's approximation of the YAM
linear-rail grippers fitted to the robot, using box and cylinder dimensions and
grip locations. Its source field records that the initial dimensions were
derived from the robot's gripper CAD geometry. The repository contains this
numerical description, not the original CAD files or meshes.

`refs/robot/poses/*.json`, `refs/robot/motions/*.json`, and
`refs/robot/envelope.json` contain project pose, motion, and geometry records.
The motion files record their generation source: the project's pose solver,
motion-building scripts, or motions designed and exercised on the robot. The
corresponding scripts are in [`scripts/motion_library/`](scripts/motion_library/),
and the pose and motion READMEs document their contents. These files are robot
configuration and demonstration records, rather than copies of a third-party
training dataset.
