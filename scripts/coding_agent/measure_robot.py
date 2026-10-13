"""Measure the G1 envelope from the MuJoCo model — the numbers refs/robot.md carries so the agent
does not rediscover them. Uses mesh vertices (not bounding spheres) for extents, and the platform's
own floor (`upper_body.model_floor_z`, the lowest collision point at the standing keyframe).

The model is the one the platform validates in: the G1 with the YAM grippers. "standing"
is the keyframe's legs with the arms at SONIC's measured resting pose (`upper_body.SONIC_IDLE`), the
pose the robot actually stands in — the grippers' width depends on how the wrists hang.

    uv run --with mujoco python scripts/coding_agent/measure_robot.py [path/to/model.xml]
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from capra.device import robot_model  # noqa: E402
from capra.device import upper_body as ub  # noqa: E402

xml = sys.argv[1] if len(sys.argv) > 1 else ub.DEFAULT_MODEL
robot_model.ensure(xml)
m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]


def set_pose(pose: dict):
    mujoco.mj_resetData(m, d)
    if m.nkey:
        d.qpos[:] = m.key_qpos[0]  # the model's standing keyframe if it has one
    for n, v in pose.items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0:
            d.qpos[m.jnt_qposadr[j]] = v
    mujoco.mj_forward(m, d)


def extents(body_filter=None, pose=None):
    P = []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 and m.geom_group[g] >= 3:
            continue  # visual-only groups still count for envelope; keep all
        if body_filter and not body_filter(bn):
            continue
        P.append(ub.geom_points(m, d, g))
    P = np.concatenate(P)
    return P.min(0), P.max(0)


def body_pos(name):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    return d.xpos[b] if b >= 0 else None


out = {"model": xml, "njnt": m.njnt, "joints": names}
# --- standing, arms down: the keyframe's legs, the arms (and waist) where SONIC holds them at rest
STANDING = dict(zip(ub.UPPER_BODY_JOINTS, ub.SONIC_IDLE))
set_pose(STANDING)
lo, hi = extents()
floor = ub.model_floor_z(m, d)
out["standing"] = {
    "height_m": round(float(hi[2] - lo[2]), 3),
    "full_width_y_m": round(float(hi[1] - lo[1]), 3),
    "full_depth_x_m": round(float(hi[0] - lo[0]), 3),
    "arms": "SONIC_IDLE",
}
ls_, rs_ = body_pos("left_shoulder_pitch_link"), body_pos("right_shoulder_pitch_link")
if ls_ is not None and rs_ is not None:
    out["standing"]["shoulder_joint_span_m"] = round(float(np.linalg.norm(ls_ - rs_)), 3)


def arm(bn):
    return "shoulder" in bn or "elbow" in bn or "wrist" in bn or "gripper" in bn


lo_a, hi_a = extents(arm)
out["standing"]["arms_span_y_m"] = round(float(hi_a[1] - lo_a[1]), 3)


def torso(bn):
    return (
        bn in ("torso_link", "pelvis", "waist_yaw_link", "waist_roll_link", "waist_pitch_link")
        or "hip" in bn
    )


lo_t, hi_t = extents(torso)
out["standing"]["torso_width_y_m"] = round(float(hi_t[1] - lo_t[1]), 3)


def foot(bn):
    return "ankle" in bn or "foot" in bn


lo_f, hi_f = extents(foot)
out["standing"]["foot_length_x_m"] = round(float(hi_f[0] - lo_f[0]), 3)
out["standing"]["feet_span_y_m"] = round(float(hi_f[1] - lo_f[1]), 3)


def head(bn):
    return "head" in bn or bn == "torso_link"


out["standing"]["floor_z_m"] = round(floor, 3)
out["standing"]["head_top_z_m"] = round(float(hi[2]), 3)
# --- arms tucked: elbows bent, upper arms slightly forward, hands in front of the belly
tucked = {
    "left_shoulder_pitch_joint": 0.35,
    "right_shoulder_pitch_joint": 0.35,
    "left_shoulder_roll_joint": 0.12,
    "right_shoulder_roll_joint": -0.12,
    "left_elbow_joint": 1.55,
    "right_elbow_joint": 1.55,
    "left_wrist_roll_joint": 0.0,
    "right_wrist_roll_joint": 0.0,
}
set_pose(tucked)
lo2, hi2 = extents()
lo2a, hi2a = extents(arm)
out["arms_tucked_candidate"] = {
    "pose": tucked,
    "full_width_y_m": round(float(hi2[1] - lo2[1]), 3),
    "arms_span_y_m": round(float(hi2a[1] - lo2a[1]), 3),
    "full_depth_x_m": round(float(hi2[0] - lo2[0]), 3),
    "hands_forward_x_m": round(float(hi2a[0]), 3),
}
# --- arms raised forward (wave-like), to know the reach envelope
raised = {"left_shoulder_pitch_joint": -1.2, "left_elbow_joint": 0.3}
set_pose(raised)
lo3, hi3 = extents(arm)
out["left_arm_raised_forward"] = {
    "pose": raised,
    "max_height_z_m": round(float(hi3[2] - floor), 3),
    "reach_forward_x_m": round(float(hi3[0]), 3),
}
print(json.dumps(out, indent=1))
