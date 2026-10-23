# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Unitree G1's joint names in `motor_state` order, and the by-name map
onto whatever MuJoCo model is loaded. Stdlib only; the reference
joint-order map for anything that drives a MuJoCo G1 from lowstate.

The 29-DoF wire order is fixed by unitree_hg LowState_. The MuJoCo model on
hand may be a 27-DoF variant (waist yaw only, no waist roll/pitch): mapping by
position would then shift every arm joint by two. Map by name, always.
"""

from __future__ import annotations

UNITREE_29 = [
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
]
_INDEX = {n: i for i, n in enumerate(UNITREE_29)}


def joints_for_model(q, model_joint_names) -> tuple[list[float], list[str]]:
    """Reorder a lowstate joint vector (motor order) onto the model's hinge
    order by name ('left_knee_joint' <- 'left_knee'). Returns (values,
    unmatched model joints); a joint the wire lacks is held at 0."""
    out: list[float] = []
    missing: list[str] = []
    for name in model_joint_names:
        key = name[:-6] if name.endswith("_joint") else name
        i = _INDEX.get(key)
        if i is None or i >= len(q):
            out.append(0.0)
            missing.append(name)
        else:
            out.append(float(q[i]))
    return out, missing
