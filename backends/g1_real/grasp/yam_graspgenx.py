#!/usr/bin/env python3
"""The YAM gripper for GraspGenX: its gripper description from our own numbers, and the fixed frame
between a GraspGenX grasp and our wrist.

GraspGenX (github.com/NVlabs/GraspGenX) proposes 6-DOF grasps for a segmented object's points, for
the gripper it is told about. This module writes that telling for the YAM linear-rail gripper with
fin-ray fingers on the G1's wrists, as a directory GraspGenX loads by name, and turns the poses it
answers into what capra.device.upper_body.solve_hands takes. numpy + stdlib only, and it never
imports graspgenx: it runs in the repo venv, the SAM venv, the GraspGenX venv and on the Thor alike.

    python backends/g1_real/grasp/yam_graspgenx.py --out <assets_root>
        -> <assets_root>/x_grippers/yam_finray/{gripper.urdf, config.json, coll_mesh.obj,
                                                 vis_mesh.obj, README.md}
    GraspGenXSampler(cfg, "yam_finray", assets_dir="<assets_root>")      # in the GraspGenX venv
    ... --gripper_name yam_finray --assets_dir <assets_root>               # its demos, its server

FROM A CLOUD TO THE SOLVER (`points`: the object, `scene`: what surrounds it, both in torso_link,
as locate.py writes them; `ggx`: a client of GraspGenX's server, which needs no file of ours):

    import yam_graspgenx as yg
    grasps, scores, tags = ggx.infer_object(points, yg.sweep_volume_params(), planner="graspmoe",
                               moe_z_offsets_cm=(-2.0, 0.0), moe_obb_density="dense-topandside")
    ok = (scores >= 0.7) & yg.check_grasps(grasps, points)["clear"]
    ok &= yg.scene_hits(grasps, scene)["free"]
    grip, fingers, jaw = yg.grasp_to_wrist(grasps[ok])       # in torso_link; sort by scores[ok]
    upper_body.solve_hands({"right": grip[i]}, q17, anchor="grip", frame="torso",
                           orient={"right": {"fingers": fingers[i], "jaw": jaw[i]}})

THE GEOMETRY is primitives made of numbers, nothing else (no mesh, nothing taken from another
model). In <side>_wrist_yaw_link (+x from the wrist toward the finger ends, +y the axis the jaws
close along, metres):

    motor     cylinder  x 0.042 .. 0.086, radius 0.028              refs/robot/gripper_yam.json
    base      box       x 0.086 .. 0.1266, |y| <= 0.0559, z -0.0421 .. 0.0325        (same file)
    carrier   box x2    x 0.1098 .. 0.1412, |z| <= 0.0337, y from the pad face to 0.0714 when open
                        (the file's one box over both carriers' travel, split under each jaw)
    finger    box x2    x 0.133 .. 0.222, |z| <= 0.010, y from the pad face (0.0465 open) to 0.073
                        (length, width and pad faces: measured on the robot; the outer
                        face: the file's "jaws" box)
    stroke    0.04625 per jaw (the file): pad faces at +-0.0465 open, +-0.00025 closed

The file still carries the prior the solver was built on (tip_m 0.205, open_gap_m 0.09, jaws
44 mm wide); the finger ends are at 0.222 m and the fingers 20 mm wide, so those come from
FINGER_X / FINGER_WIDTH / PAD_Y_OPEN here until the file is measured. Until then the solver's own
model (validate, the scene boxes) has fingers 17 mm shorter than the ones GraspGenX is told about.

GRASPGENX'S CONVENTION, and ours. A GraspGenX grasp is the 4x4 pose T of the gripper's BASE frame
"G" in the frame of the point cloud it was given:

    T[:3, 2]   +Z  the approach: from the gripper base toward the finger ends
    T[:3, 0]   +X  the closing direction: the line the two jaws move along
    T[:3, 1]   +Y  = Z x X, across the pad's width
    T[:3, 3]       the ORIGIN OF THE BASE FRAME, not the point between the pads

    G +Z = wrist +x (fingers)     G +X = wrist +y (jaw)     G +Y = wrist +z
    G's origin = the wrist origin + D0 along the fingers,  D0 = 0.030 m

    T_WRIST_GRASP = [[0, 0, 1, D0],      p_wrist = T_WRIST_GRASP @ p_G
                     [1, 0, 0, 0 ],
                     [0, 1, 0, 0 ],
                     [0, 0, 0, 1 ]]

    grip, fingers, jaw = grasp_to_wrist(T)       # fingers = T[:3, 2], jaw = T[:3, 0]
    grip = T[:3, 3] + (GRIP_M) * T[:3, 2]   # GRIP_M = 0.175: the solver's grip point

The gripper arrives OPEN at T and closes; GraspGenX returns no pre-grasp (retreated(T, back_m)
backs off along the approach). The jaw is an axis: T and flipped(T) are the same grasp with the
wrist rolled half a turn. `grip` is where the solver's anchor goes, not where the object is: a
proposal often holds the object nearer the finger ends (check_grasps' contact_from_tip).

WHERE THE BASE FRAME SITS. It is not a part of the gripper: GraspGenX's model reads the
gripper as 12 numbers (the box between the pads when open and when half open, in G), and D0 slides
those boxes along the approach. 0.030 puts them on a gripper the model was trained with
(parallel_2f_v1_1002: box 0.0988 x 0.0198 x 0.0905 at z 0.1472; ours 0.093 x 0.020 x 0.089 at
z 0.1475) instead of beyond every one of them (D0 = 0: z 0.1775, training range 0.12 .. 0.16).
Measured (below): 0.030 .. 0.065 are alike, 0 and 0.092 (the gripper's mount) are worse.
--d0 writes another one; every function here takes d0 so the two cannot part.

THE URDF's ROOT IS G. GraspGenX's wizard would store the alignment as `base_rotation` in
config.json, but its own demo animation (scripts/demo_object_pc.py) and its 26 shipped grippers
ignore that key and take the URDF's root as G. So the rotation lives in the URDF (the fixed
`world_joint`, world -> wrist_yaw_link) and `base_rotation` is the identity: every upstream tool
then draws the same gripper. config.json's numbers are not typed in: they are computed from the
URDF text by the small forward kinematics below (the pads' boxes at the open and at the half-open
joint state), which is what tests/test_grasp_yam_frames.py checks against the facts.

WHAT GRASPGENX READS. At inference only config.json (the 12 numbers, `fingertip`, `bbox`, `type`)
and coll_mesh.obj (its scene collision filter, its viewer). gripper.urdf is for its viewer's
animation, its wizard and scripts/vis_gripper_desc.py. points.json, tsdf.npy and
proc_gripper_only_pointnet_vae_repr.json are not written: the released checkpoint does not use
them (gripper_backbone: sweep_volume_v2) and the loader says so with three "[WARNING] ... using
dummy values" lines, which are expected. The 12 numbers alone (sweep_volume_params, the server's
infer_object) give the same poses and scores as the directory loaded by name, seed for seed.

check_grasps() is the geometry test of a proposal, numpy only: the object's points must lie
between the two pads and inside no finger, carrier, base or motor box of the open gripper.
scene_hits() asks the same boxes about the desk and the neighbours, and also whether any of them
lies BETWEEN the pads: a camera sees only the top of a desk, so a jaw pushed under its surface
holds no point, and GraspGenX's own filter (gripper surface against scene points) lets it pass.

MEASURED on a CPU (GraspGenX b942909, the released checkpoint), by yam_graspgenx_check.py:
  - loaded by name through GraspGenX's loader, from its clone's assets and from a separate assets
    root: what the loader holds equals config.json; its demo_object_pc.py (with the URDF
    animation) and vis_gripper_desc.py run with it unchanged.
  - of the best 100 proposals scoring >= 0.7 per object, the open gripper straddles the object and
    cuts nothing in 100 % for a 12 x 4 x 2 cm box, 93 % for a 7 x 10 cm cylinder (the rest: a
    finger through it), 94 % over GraspGenX's 21 sample objects (the rest: mostly nothing seen
    between the pads), 100 % and 97 % for a bar and a cup on a recorded look; same test on the 21 samples: 89-93 % at 0, 93-95 % from 0.030 to 0.065, 90-93 % at 0.092.
  - that bar's scene: GraspGenX's filter at 5 mm kept 141 of 784 proposals; 108 of those
    have the desk's top between the two pads. scene_hits leaves 28, two of them from above.
Not measured: anything on the Thor, anything on the robot.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SPEC_PATH = REPO / "refs/robot/gripper_yam.json"

#: the gripper's name for GraspGenX: the directory x_grippers/<NAME>/ and --gripper_name
NAME = "yam_finray"

#: the fields of refs/robot/gripper_yam.json this module uses, as a snapshot: what it
#: falls back on where the file is not on the machine (the Thor gets refs/ only with `just
#: groot-sync-refs`). tests/test_grasp_yam_frames.py keeps the two equal.
_SPEC_SNAPSHOT = {
    "grip_m": 0.175,
    "stroke_per_jaw_m": 0.04625,
    "base": {"center": [0.1063, 0.0, -0.0048], "half": [0.0203, 0.0559, 0.0373]},
    "carriers": {"center": [0.1255, 0.0, 0.0], "half": [0.0157, 0.0714, 0.0337]},
    "jaws": {"center": [0.1715, 0.0, 0.0], "half": [0.0335, 0.073, 0.022]},
    "motor": {
        "center": [0.064, 0.0, 0.0],
        "axis": [1.0, 0.0, 0.0],
        "radius": 0.028,
        "half_length": 0.022,
    },
}


def pick_spec(spec_json: dict) -> dict:
    """The fields this module uses out of refs/robot/gripper_yam.json's content."""
    boxes = {b["name"]: b for b in spec_json["boxes"]}
    cyls = {c["name"]: c for c in spec_json["cylinders"]}

    def box(name):
        return {k: [float(v) for v in boxes[name][k]] for k in ("center", "half")}

    motor = cyls["motor"]
    return {
        "grip_m": float(spec_json["grip_m"]),
        "stroke_per_jaw_m": float(spec_json["stroke_per_jaw_m"]),
        "base": box("base"),
        "carriers": box("carriers"),
        "jaws": box("jaws"),
        "motor": {
            "center": [float(v) for v in motor["center"]],
            "axis": [float(v) for v in motor["axis"]],
            "radius": float(motor["radius"]),
            "half_length": float(motor["half_length"]),
        },
    }


def load_spec(path: str | Path = SPEC_PATH) -> dict:
    """The gripper spec: the committed file where it exists, the snapshot above where it does not.
    `source` says which."""
    path = Path(path)
    if path.exists():
        return {**pick_spec(json.loads(path.read_text())), "source": str(path)}
    return {**json.loads(json.dumps(_SPEC_SNAPSHOT)), "source": "the module's snapshot"}


SPEC = load_spec()
#: the solver's grip point, from the wrist origin along the fingers (upper_body.GRIP_M reads the
#: same number from the same file)
GRIP_M = SPEC["grip_m"]
STROKE_M = SPEC["stroke_per_jaw_m"]

#: the fin-ray fingers, wrist frame, metres: measured on the robot (the spec file carries
#: the earlier, shorter prior: tip_m 0.205)
FINGER_X = (0.133, 0.222)  # finger root .. the real finger end, along the fingers
FINGER_WIDTH = 0.020  # across the pad (wrist z: +-10 mm)
PAD_Y_OPEN = 0.0465  # each pad's inner face when fully open: 93 mm between the pads
#: GraspGenX's "fingertip" point sits this far inside the finger end, as in its training grippers
#: (their config.json: fingertip z = bbox z max - 0.010). Its box-swept candidates put this point
#: on the object's faces, so the finger ends reach 10 mm past the face.
TIP_INSET = 0.010
#: origin of GraspGenX's base frame G: on the wrist's x axis, this far ahead of the wrist origin
D0 = 0.030

#: G's axes in the wrist frame, as columns: G +X = wrist +y, G +Y = wrist +z, G +Z = wrist +x
R_WRIST_GRASP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

_CYLINDER_SIDES = 24  # the motor in the OBJ meshes: a 24-sided prism


# ──────────── the frame: GraspGenX grasp <-> our wrist ────────────


def wrist_grasp_transform(d0: float = D0) -> np.ndarray:
    """T_wrist_grasp (4, 4): p_wrist = T @ p_G. The pose of GraspGenX's base frame G in
    <side>_wrist_yaw_link."""
    T = np.eye(4)
    T[:3, :3] = R_WRIST_GRASP
    T[:3, 3] = [d0, 0.0, 0.0]
    return T


def grasp_wrist_transform(d0: float = D0) -> np.ndarray:
    """T_grasp_wrist (4, 4): p_G = T @ p_wrist. The inverse of wrist_grasp_transform; also what the
    URDF's fixed `world_joint` holds."""
    T = np.eye(4)
    T[:3, :3] = R_WRIST_GRASP.T
    T[:3, 3] = [0.0, 0.0, -d0]
    return T


T_WRIST_GRASP = wrist_grasp_transform()
T_GRASP_WRIST = grasp_wrist_transform()


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n < 1e-9):
        raise ValueError("a zero-length axis")
    return v / n


def grasp_to_wrist(T_grasp, d0: float = D0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A GraspGenX grasp of this gripper -> (grip, fingers, jaw), in whatever frame T_grasp is in.

    T_grasp: (4, 4) or (K, 4, 4), the pose of G (module docstring). Returns
      grip     (3,) / (K, 3)  the point between the jaws, GRIP_M from the wrist origin along the
                              fingers: solve_hands(targets={side: grip}, anchor="grip")
      fingers  unit, wrist +x: from the wrist toward the finger ends (= the approach, G +Z)
      jaw      unit, wrist +y: the axis the jaws close along (= G +X), exactly perpendicular to
               `fingers`. An axis: its sign carries no meaning.
    """
    T = np.asarray(T_grasp, dtype=float)
    if T.shape[-2:] != (4, 4):
        raise ValueError(f"a grasp is a 4x4 pose (or K of them), got shape {T.shape}")
    fingers = _unit(T[..., :3, 2])
    jaw = T[..., :3, 0]
    jaw = _unit(jaw - np.sum(jaw * fingers, axis=-1, keepdims=True) * fingers)
    grip = T[..., :3, 3] + (GRIP_M - d0) * fingers
    return grip, fingers, jaw


def wrist_to_grasp(grip, fingers, jaw, d0: float = D0) -> np.ndarray:
    """The inverse of grasp_to_wrist: the GraspGenX pose T of G, (4, 4) or (K, 4, 4), for a grip
    point, a fingers direction and a jaw axis given in one frame (the jaw is made perpendicular to
    the fingers)."""
    grip = np.asarray(grip, dtype=float)
    z = _unit(np.asarray(fingers, dtype=float))
    x = np.asarray(jaw, dtype=float)
    x = _unit(x - np.sum(x * z, axis=-1, keepdims=True) * z)
    y = np.cross(z, x)
    T = np.zeros(grip.shape[:-1] + (4, 4))
    T[..., :3, 0], T[..., :3, 1], T[..., :3, 2] = x, y, z
    T[..., :3, 3] = grip - (GRIP_M - d0) * z
    T[..., 3, 3] = 1.0
    return T


def grasp_to_wrist_pose(T_grasp, d0: float = D0) -> np.ndarray:
    """The pose of <side>_wrist_yaw_link (its origin, its +x fingers, +y jaw, +z) for a GraspGenX
    grasp, in T_grasp's frame: T_grasp @ T_grasp_wrist."""
    return np.asarray(T_grasp, dtype=float) @ grasp_wrist_transform(d0)


def wrist_pose_to_grasp(T_wrist, d0: float = D0) -> np.ndarray:
    """The GraspGenX pose of G for a wrist_yaw_link pose: T_wrist @ T_wrist_grasp."""
    return np.asarray(T_wrist, dtype=float) @ wrist_grasp_transform(d0)


def flipped(T_grasp) -> np.ndarray:
    """The same grasp with the wrist rolled half a turn about the fingers (the two jaws swap): the
    gripper is symmetric, so both are the one grasp GraspGenX proposed."""
    return np.asarray(T_grasp, dtype=float) @ np.diag([-1.0, -1.0, 1.0, 1.0])


def retreated(T_grasp, back_m: float) -> np.ndarray:
    """The grasp pose backed off by back_m against the approach: a pre-grasp on the line the
    fingers then slide in along."""
    T = np.array(T_grasp, dtype=float)
    T[..., :3, 3] -= back_m * T[..., :3, 2]
    return T


# ──────────── the gripper as primitives ────────────


def wrist_primitives(opening: float = 1.0, spec: dict | None = None) -> list[dict]:
    """The gripper as boxes and one cylinder in the wrist frame, the jaws at `opening` (1 = fully
    open, 0 = closed): [{"name", "link", "kind": "box", "center", "half"} |
    {..., "kind": "cylinder", "center", "radius", "half_length"}  (its axis is wrist x)]."""
    spec = SPEC if spec is None else spec
    if not 0.0 <= opening <= 1.0:
        raise ValueError(f"opening is 0 (closed) .. 1 (open), got {opening}")
    motor, base, car, jaws = spec["motor"], spec["base"], spec["carriers"], spec["jaws"]
    if [abs(v) for v in motor["axis"]] != [1.0, 0.0, 0.0]:
        raise ValueError(
            f"the motor's axis is expected along wrist x, the spec says {motor['axis']}"
        )
    stroke = spec["stroke_per_jaw_m"]
    if PAD_Y_OPEN - stroke < 0.0:
        raise ValueError(f"the pads would cross when closed: {PAD_Y_OPEN} open, stroke {stroke}")
    pad = PAD_Y_OPEN - (1.0 - opening) * stroke  # each pad's inner face
    car_w = car["half"][1] - PAD_Y_OPEN  # a carrier: from under its pad to the carriers' outer face
    fin_w = jaws["half"][1] - PAD_Y_OPEN  # a finger: from its pad to the jaws' outer face
    if car_w <= 0.0 or fin_w <= 0.0:
        raise ValueError("the spec's carriers / jaws boxes end inside the open pads")
    out = [
        {
            "name": "motor",
            "link": "wrist_yaw_link",
            "kind": "cylinder",
            "center": np.array(motor["center"], dtype=float),
            "radius": float(motor["radius"]),
            "half_length": float(motor["half_length"]),
        },
        {
            "name": "base",
            "link": "wrist_yaw_link",
            "kind": "box",
            "center": np.array(base["center"], dtype=float),
            "half": np.array(base["half"], dtype=float),
        },
    ]
    for sign, side in ((+1.0, "plus_y"), (-1.0, "minus_y")):
        out.append(
            {
                "name": f"carrier_{side}",
                "link": f"carrier_{side}",
                "kind": "box",
                "center": np.array(
                    [car["center"][0], sign * (pad + car_w / 2.0), car["center"][2]]
                ),
                "half": np.array([car["half"][0], car_w / 2.0, car["half"][2]]),
            }
        )
        out.append(
            {
                "name": f"finger_{side}",
                "link": f"finger_{side}",
                "kind": "box",
                "center": np.array(
                    [(FINGER_X[0] + FINGER_X[1]) / 2.0, sign * (pad + fin_w / 2.0), 0.0]
                ),
                "half": np.array(
                    [(FINGER_X[1] - FINGER_X[0]) / 2.0, fin_w / 2.0, FINGER_WIDTH / 2.0]
                ),
            }
        )
    return out


def grasp_primitives(opening: float = 1.0, d0: float = D0, spec: dict | None = None) -> list[dict]:
    """wrist_primitives in GraspGenX's base frame G, each as an axis-aligned box: [{"name", "link",
    "kind", "lo" (3,), "hi" (3,)}], and for the motor also "center", "radius" (its axis is G z).
    Exact: G's axes are the wrist's, renamed."""
    T = grasp_wrist_transform(d0)
    R, t = T[:3, :3], T[:3, 3]
    out = []
    for p in wrist_primitives(opening, spec):
        c = R @ p["center"] + t
        if p["kind"] == "box":
            h = np.abs(R) @ p["half"]
            out.append(
                {"name": p["name"], "link": p["link"], "kind": "box", "lo": c - h, "hi": c + h}
            )
        else:
            h = np.abs(R) @ np.array([p["half_length"], p["radius"], p["radius"]])
            out.append(
                {
                    "name": p["name"],
                    "link": p["link"],
                    "kind": "cylinder",
                    "lo": c - h,
                    "hi": c + h,
                    "center": c,
                    "radius": p["radius"],
                }
            )
    return out


def pad_gap(opening: float = 1.0, spec: dict | None = None) -> float:
    """The distance between the two pads' inner faces at `opening` (1 = open: 0.093 m)."""
    spec = SPEC if spec is None else spec
    return 2.0 * (PAD_Y_OPEN - (1.0 - opening) * spec["stroke_per_jaw_m"])


# ──────────── the URDF, and a forward kinematics for it ────────────


def _n(v: float, nd: int | None = 9) -> str:
    """A number for the URDF: a length rounded to the nanometre (nd=None: every digit, for
    angles), as the shortest text that reads back as that float."""
    v = float(v) if nd is None else round(float(v), nd)
    return "0" if v == 0.0 else repr(v)


def _xyz(v, nd: int | None = 9) -> str:
    return " ".join(_n(x, nd) for x in v)


def _rpy_matrix(rpy) -> np.ndarray:
    """URDF's fixed-axis roll, pitch, yaw -> R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = (float(a) for a in rpy)
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


#: roll, pitch, yaw of the URDF's world_joint: wrist_yaw_link's axes in G (R_WRIST_GRASP.T)
_WORLD_JOINT_RPY = (-math.pi / 2.0, -math.pi / 2.0, 0.0)
#: the motor cylinder in wrist_yaw_link: URDF cylinders lie along their own z, the motor along x
_MOTOR_RPY = (0.0, math.pi / 2.0, 0.0)


def urdf_text(d0: float = D0, spec: dict | None = None) -> str:
    """gripper.urdf: the YAM gripper as primitives. Root link `world` IS GraspGenX's base frame G
    (+Z approach, +X closing); the fixed `world_joint` carries G -> wrist_yaw_link, so the boxes
    below it are written in our wrist frame with the spec's own numbers. Two prismatic joints, one
    per jaw, mirrored, 0 = closed, upper limit (the stroke) = open; the second mimics the first
    (one motor drives both jaws)."""
    spec = SPEC if spec is None else spec
    stroke = spec["stroke_per_jaw_m"]
    closed = {p["name"]: p for p in wrist_primitives(0.0, spec)}
    if not np.allclose(_rpy_matrix(_WORLD_JOINT_RPY), R_WRIST_GRASP.T, atol=1e-12):
        raise AssertionError("world_joint's rpy no longer spells R_WRIST_GRASP.T")

    def box(p, indent="    "):
        geom = f'<geometry><box size="{_xyz(2.0 * p["half"])}"/></geometry>'
        origin = f'<origin xyz="{_xyz(p["center"])}" rpy="0 0 0"/>'
        return "\n".join(
            f"{indent}<{tag}>\n{indent}  {origin}\n{indent}  {geom}\n{indent}</{tag}>"
            for tag in ("visual", "collision")
        )

    motor = closed["motor"]
    motor_geom = (
        f'<geometry><cylinder radius="{_n(motor["radius"])}" '
        f'length="{_n(2.0 * motor["half_length"])}"/></geometry>'
    )
    motor_origin = f'<origin xyz="{_xyz(motor["center"])}" rpy="{_xyz(_MOTOR_RPY, None)}"/>'
    motor_xml = "\n".join(
        f"    <{tag}>\n      {motor_origin}\n      {motor_geom}\n    </{tag}>"
        for tag in ("visual", "collision")
    )
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<!-- The YAM linear-rail gripper with fin-ray fingers on the G1's wrists, as primitives.",
        "     GENERATED by backends/g1_real/grasp/yam_graspgenx.py (Capra) from",
        "     refs/robot/gripper_yam.json and the fin-ray facts in that module:",
        "     do not edit, regenerate.",
        "     Root link `world` = GraspGenX's gripper base frame G: +Z approach (base toward the",
        "     finger ends), +X closing direction. wrist_yaw_link = <side>_wrist_yaw_link of the",
        "     G1: +x toward the finger ends, +y the jaw axis.",
        "     Jaw joints: 0 = closed, upper limit = open.",
        "     Kinematics and collision primitives only: no inertials, not a simulation model. -->",
        f'<robot name="{NAME}">',
        '  <link name="world"/>',
        '  <joint name="world_joint" type="fixed">',
        '    <parent link="world"/>',
        '    <child link="wrist_yaw_link"/>',
        f'    <origin xyz="{_xyz([0.0, 0.0, -d0])}" rpy="{_xyz(_WORLD_JOINT_RPY, None)}"/>',
        "  </joint>",
        '  <link name="wrist_yaw_link">',
        "    <!-- motor: the DM4310 between the wrist flange and the rail -->",
        motor_xml,
        "    <!-- base: rail, sensor mount slab, rim and ears -->",
        box(closed["base"]),
        "  </link>",
    ]
    for side, axis, mimic in (("plus_y", "0 1 0", None), ("minus_y", "0 -1 0", "jaw_plus_y_joint")):
        lines += [
            f'  <joint name="jaw_{side}_joint" type="prismatic">',
            '    <parent link="wrist_yaw_link"/>',
            f'    <child link="carrier_{side}"/>',
            '    <origin xyz="0 0 0" rpy="0 0 0"/>',
            f'    <axis xyz="{axis}"/>',
            f'    <limit lower="0" upper="{_n(stroke)}" effort="0" velocity="0"/>',
        ]
        if mimic:
            lines.append(f'    <mimic joint="{mimic}" multiplier="1" offset="0"/>')
        lines += [
            "  </joint>",
            f'  <link name="carrier_{side}">',
            "    <!-- the finger carrier, drawn where it sits with the jaws closed -->",
            box(closed[f"carrier_{side}"]),
            "  </link>",
            f'  <joint name="finger_{side}_joint" type="fixed">',
            f'    <parent link="carrier_{side}"/>',
            f'    <child link="finger_{side}"/>',
            '    <origin xyz="0 0 0" rpy="0 0 0"/>',
            "  </joint>",
            f'  <link name="finger_{side}">',
            "    <!-- the fin-ray finger as a box; its inner face is the pad -->",
            box(closed[f"finger_{side}"]),
            "  </link>",
        ]
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def _origin(elem) -> np.ndarray:
    T = np.eye(4)
    o = None if elem is None else elem.find("origin")
    if o is not None:
        T[:3, :3] = _rpy_matrix([float(v) for v in o.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


def urdf_model(text: str) -> dict:
    """Parse a primitives-only URDF (fixed and prismatic joints, mimic, box and cylinder visuals):
    {"links": [names, file order], "root", "joints": [{name, type, parent, child, T, axis, lower,
    upper, mimic}], "visuals": [{link, kind, T, size | radius + length}]}."""
    robot = ET.fromstring(text)
    links = [link.get("name") for link in robot.findall("link")]
    joints = []
    for j in robot.findall("joint"):
        lim, mim, ax = j.find("limit"), j.find("mimic"), j.find("axis")
        joints.append(
            {
                "name": j.get("name"),
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"),
                "T": _origin(j),
                "axis": np.array([float(v) for v in ax.get("xyz").split()])
                if ax is not None
                else None,
                "lower": float(lim.get("lower", 0.0)) if lim is not None else None,
                "upper": float(lim.get("upper", 0.0)) if lim is not None else None,
                "mimic": None
                if mim is None
                else (
                    mim.get("joint"),
                    float(mim.get("multiplier", 1.0)),
                    float(mim.get("offset", 0.0)),
                ),
            }
        )
        if joints[-1]["type"] not in ("fixed", "prismatic"):
            raise ValueError(
                f"joint {joints[-1]['name']}: only fixed and prismatic joints are handled"
            )
    children = {j["child"] for j in joints}
    roots = [name for name in links if name not in children]
    if len(roots) != 1:
        raise ValueError(f"expected one root link, found {roots}")
    visuals = []
    for link in robot.findall("link"):
        for vis in link.findall("visual"):
            geom = vis.find("geometry")
            b, c = geom.find("box"), geom.find("cylinder")
            if b is not None:
                visuals.append(
                    {
                        "link": link.get("name"),
                        "kind": "box",
                        "T": _origin(vis),
                        "size": np.array([float(v) for v in b.get("size").split()]),
                    }
                )
            elif c is not None:
                visuals.append(
                    {
                        "link": link.get("name"),
                        "kind": "cylinder",
                        "T": _origin(vis),
                        "radius": float(c.get("radius")),
                        "length": float(c.get("length")),
                    }
                )
            else:
                raise ValueError(
                    f"link {link.get('name')}: only box and cylinder geometry is handled"
                )
    return {"links": links, "root": roots[0], "joints": joints, "visuals": visuals}


def urdf_fk(model: dict, cfg: dict | None = None) -> dict:
    """{link: T_root_link (4, 4)} at joint values `cfg` = {actuated joint: metres} (missing: 0).
    A mimic joint follows its master."""
    cfg = cfg or {}
    by_name = {j["name"]: j for j in model["joints"]}
    unknown = set(cfg) - set(by_name)
    if unknown:
        raise ValueError(f"no such joint: {sorted(unknown)}")

    def value(j):
        if j["mimic"] is not None:
            master, mult, off = j["mimic"]
            return mult * value(by_name[master]) + off
        return float(cfg.get(j["name"], 0.0))

    T = {model["root"]: np.eye(4)}
    todo = list(model["joints"])
    while todo:
        ready = [j for j in todo if j["parent"] in T]
        if not ready:
            raise ValueError("the URDF's joints do not form a tree from the root")
        for j in ready:
            M = j["T"].copy()
            if j["type"] == "prismatic":
                S = np.eye(4)
                S[:3, 3] = value(j) * j["axis"]
                M = M @ S
            T[j["child"]] = T[j["parent"]] @ M
            todo.remove(j)
    return T


def urdf_primitives(model: dict, cfg: dict | None = None) -> list[dict]:
    """Every visual primitive of the URDF in its ROOT frame at `cfg`: [{"link", "kind", "T" (4, 4,
    the primitive's own frame), "size" | "radius" + "length", "lo", "hi" (its axis-aligned bounds
    in the root frame)}]."""
    T_link = urdf_fk(model, cfg)
    out = []
    for v in model["visuals"]:
        T = T_link[v["link"]] @ v["T"]
        R, c = T[:3, :3], T[:3, 3]
        if v["kind"] == "box":
            h = np.abs(R) @ (v["size"] / 2.0)
        else:  # a cylinder along its own z: half-extent along world axis i
            a = R[:, 2]
            h = (v["length"] / 2.0) * np.abs(a) + v["radius"] * np.sqrt(
                np.clip(1.0 - a * a, 0.0, 1.0)
            )
        out.append({**{k: v[k] for k in v if k != "T"}, "T": T, "lo": c - h, "hi": c + h})
    return out


def _actuated(model: dict) -> dict:
    """The one independent jaw joint of the URDF."""
    act = [j for j in model["joints"] if j["type"] == "prismatic" and j["mimic"] is None]
    if len(act) != 1:
        raise ValueError(
            f"expected one independent prismatic joint, found {[j['name'] for j in act]}"
        )
    return act[0]


def _pad_box(model: dict, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(extents, centre) of the box between the two fingers' inner faces at `cfg`, root frame:
    the closing-axis extent is the gap between the pads, the others are the fingers' own."""
    fingers = [p for p in urdf_primitives(model, cfg) if p["link"].startswith("finger_")]
    if len(fingers) != 2:
        raise ValueError(f"expected two finger boxes, found {len(fingers)}")
    # the two fingers in order along the root's x, the closing axis
    a, b = sorted(fingers, key=lambda p: float(p["T"][0, 3]))
    lo = np.minimum(a["lo"], b["lo"])
    hi = np.maximum(a["hi"], b["hi"])
    lo[0], hi[0] = a["hi"][0], b["lo"][0]
    if hi[0] <= lo[0]:
        raise ValueError("the fingers overlap along the root's x: is the root frame G?")
    return hi - lo, (hi + lo) / 2.0


def _r(v, nd: int = 9):
    """Floats for config.json: FK noise (1e-17) rounded away, -0.0 written as 0.0."""
    a = np.round(np.asarray(v, dtype=float), nd) + 0.0
    return a.tolist()


def config_from_urdf(text: str) -> dict:
    """config.json in GraspGenX's schema, computed from the URDF's own geometry (root = G):

    open / close    the jaw joint at its upper / lower limit (the mimic joint follows)
    sweep_volume    extents, offset: the box between the pads fully open, [closing gap, pad width,
                    pad length] and its centre; extents2, offset2: the same at the half-open joint
                    state. The 12 numbers the model is conditioned on.
    fingertip       [0, 0, finger end - TIP_INSET]: `depth`, the point the box-swept candidates put
                    on the object's faces
    bbox            bounds of the whole open gripper
    standoff        [0, pad length / 2] (the wizard's rule)
    type, symmetric, links, base_rotation (identity: the URDF's root is already G)
    """
    model = urdf_model(text)
    jaw = _actuated(model)
    open_js, close_js = {jaw["name"]: jaw["upper"]}, {jaw["name"]: jaw["lower"]}
    half_js = {jaw["name"]: (jaw["upper"] + jaw["lower"]) / 2.0}
    ext, off = _pad_box(model, open_js)
    ext2, off2 = _pad_box(model, half_js)
    prims = urdf_primitives(model, open_js)
    lo = np.min([p["lo"] for p in prims], axis=0)
    hi = np.max([p["hi"] for p in prims], axis=0)
    tip_z = off[2] + ext[2] / 2.0
    return {
        "open": {k: _r(v) for k, v in open_js.items()},
        "close": {k: _r(v) for k, v in close_js.items()},
        "fingertip": _r([off[0], off[1], tip_z - TIP_INSET]),
        "sweep_volume": {
            "extents": _r(ext),
            "offset": _r(off),
            "extents2": _r(ext2),
            "offset2": _r(off2),
        },
        "links": list(model["links"]),
        "standoff": _r([0.0, ext[2] / 2.0]),
        "bbox": [_r(lo), _r(hi)],
        "symmetric": True,
        "type": "parallel_2f",
        "base_rotation": np.eye(4).tolist(),
    }


def description(d0: float = D0, spec: dict | None = None) -> dict:
    """The whole gripper description as {file name: text}: gripper.urdf, config.json,
    coll_mesh.obj, vis_mesh.obj, README.md. Deterministic: the same numbers give the same bytes."""
    spec = SPEC if spec is None else spec
    urdf = urdf_text(d0, spec)
    config = config_from_urdf(urdf)
    # ours, ignored by GraspGenX: the frame, for whoever holds only this directory.
    # T_wrist_G / grip_point_G are the keys ~/.capra/src/graspgenx_tools/ggx_infer_npz.py reads.
    config["d0_wrist_to_G_m"] = float(d0)
    config["T_wrist_G"] = _r(wrist_grasp_transform(d0))
    config["grip_point_G"] = _r([0.0, 0.0, spec["grip_m"] - d0])
    config["capra"] = {
        "generator": "backends/g1_real/grasp/yam_graspgenx.py",
        "frame": "G +Z (approach) = wrist +x (fingers), G +X (closing) = wrist +y (jaw), "
        "G +Y = wrist +z; origin d0 ahead of the <side>_wrist_yaw_link origin along the fingers",
        "grip_m": float(spec["grip_m"]),
        "finger_x_wrist_m": list(FINGER_X),
        "finger_width_m": FINGER_WIDTH,
        "pad_y_open_m": PAD_Y_OPEN,
        "stroke_per_jaw_m": float(spec["stroke_per_jaw_m"]),
        "tip_inset_m": TIP_INSET,
    }
    model = urdf_model(urdf)
    mesh = mesh_obj(urdf_primitives(model, config["open"]))
    readme = (
        f"# {NAME}\n\n"
        "The YAM linear-rail gripper with fin-ray fingers on the Unitree G1's wrists, as a\n"
        "GraspGenX gripper description made of primitives. GENERATED by\n"
        "`backends/g1_real/grasp/yam_graspgenx.py` in the Capra repository: do not edit,\n"
        "regenerate with\n\n"
        "    python backends/g1_real/grasp/yam_graspgenx.py --out <assets_root>\n\n"
        "where <assets_root> is the directory that holds x_grippers/ (GraspGenX's assets_dir).\n\n"
        "Frame G (what GraspGenX returns): +Z approach = wrist +x, +X closing = wrist +y, origin\n"
        f"{d0:g} m ahead of the wrist_yaw_link origin. `config.json` holds `T_wrist_G`.\n"
        "points.json, tsdf.npy and the pointnet representation are absent on purpose: the\n"
        "released checkpoint does not read them, and the loader's three dummy-value warnings are\n"
        "expected.\n"
    )
    return {
        "gripper.urdf": urdf,
        "config.json": json.dumps(config, indent=4) + "\n",
        "coll_mesh.obj": mesh,
        "vis_mesh.obj": mesh,
        "README.md": readme,
    }


def sweep_volume_params(d0: float = D0, spec: dict | None = None) -> dict:
    """The 12 conditioning numbers + fingertip depth, as GraspGenX's server takes them
    (`infer_object`'s sweep_volume_params, SweepVolumeParams.from_dict): no files needed."""
    c = config_from_urdf(urdf_text(d0, spec))
    sv = c["sweep_volume"]
    return {
        "extents_open": sv["extents"],
        "offset_open": sv["offset"],
        "extents_mid": sv["extents2"],
        "offset_mid": sv["offset2"],
        "gripper_type": 0,
        "fingertip_depth": c["fingertip"][2],
    }


# ──────────── the meshes ────────────


def _box_mesh(T: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(size, dtype=float) / 2.0
    corners = (
        np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        * h
    )
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    return corners @ T[:3, :3].T + T[:3, 3], faces


def _cylinder_mesh(T: np.ndarray, radius: float, length: float, n: int = _CYLINDER_SIDES):
    ang = 2.0 * math.pi * np.arange(n) / n
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)
    bottom = np.column_stack([ring, np.full(n, -length / 2.0)])
    top = np.column_stack([ring, np.full(n, length / 2.0)])
    verts = np.vstack([bottom, top, [[0.0, 0.0, -length / 2.0]], [[0.0, 0.0, length / 2.0]]])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return verts @ T[:3, :3].T + T[:3, 3], np.array(faces)


def _outward(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Wind every triangle of a convex solid so its normal points away from the solid's centre."""
    centre = verts.mean(axis=0)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    inward = np.sum(np.cross(b - a, c - a) * ((a + b + c) / 3.0 - centre), axis=1) < 0.0
    faces = faces.copy()
    faces[inward] = faces[inward][:, ::-1]
    return faces


def mesh_obj(prims: list[dict]) -> str:
    """A Wavefront OBJ of urdf_primitives' output (root frame): one closed, outward-wound solid per
    primitive, the cylinder a 24-sided prism."""
    lines = [f"# {NAME}: generated by backends/g1_real/grasp/yam_graspgenx.py, frame G, jaws open"]
    base = 0
    for i, p in enumerate(prims):
        if p["kind"] == "box":
            verts, faces = _box_mesh(p["T"], p["size"])
        else:
            verts, faces = _cylinder_mesh(p["T"], p["radius"], p["length"])
        faces = _outward(verts, faces)
        lines.append(f"o {p['link']}_{i}")
        lines += ["v " + " ".join(f"{x:.6f}" for x in v + 0.0) for v in np.round(verts, 6)]
        lines += ["f " + " ".join(str(base + int(k) + 1) for k in f) for f in faces]
        base += len(verts)
    return "\n".join(lines) + "\n"


# ──────────── writing it where GraspGenX looks ────────────


def ensure(assets_root: str | Path, name: str = NAME, d0: float = D0) -> tuple[Path, list[str]]:
    """Write the description to <assets_root>/x_grippers/<name>/ where it is missing or differs
    from what this module generates now. Returns (the directory, the files it wrote: empty when it
    was already current). <assets_root> is what GraspGenX calls assets_dir / --assets_dir."""
    d = Path(assets_root).expanduser() / "x_grippers" / name
    d.mkdir(parents=True, exist_ok=True)
    wrote = []
    for fname, text in description(d0).items():
        f = d / fname
        if not f.exists() or f.read_text() != text:
            f.write_text(text)
            wrote.append(fname)
    return d, wrote


# ──────────── is a proposed grasp a grasp of THIS gripper? ────────────


def check_grasps(
    T_grasp,
    points,
    *,
    solid=None,
    margin_m: float = 0.002,
    min_between: int | None = None,
    opening: float = 1.0,
    d0: float = D0,
    chunk: int = 32,
) -> dict:
    """Does the open gripper at each pose straddle the object without cutting into it?

    T_grasp: (K, 4, 4) or (4, 4), GraspGenX poses in the frame of `points` (N, 3), the object's
    points. `solid`: more points of the same object for the inside tests, e.g. samples of its
    volume: a finger wholly inside a big solid touches no surface point. Per grasp:

      between     object points between the two pads: inside the box the pads close through
                  (|closing| < the pad face, across the pad's width, along the pad's length)
      width       the extent of those points along the closing axis: what the jaws close down to
      contact_from_tip  how far behind the finger ends the pads first meet the object (the nearer
                  of the two sides; NaN with nothing between): a few millimetres means the object
                  is held by the very ends of the fingers
      in_fingers  points inside either finger box, shrunk by margin_m (touching a pad is not a cut)
      in_body     points inside a carrier, the base or the motor, shrunk by margin_m
      straddles   between >= min_between and in_fingers == 0: the two fingers pass either side of
                  the object and it is between the pads
      clear       straddles and in_body == 0

    min_between defaults to max(10, 0.5 % of the points). The object alone is tested here: the
    desk and the neighbours are scene_hits' business, the arm the planner's. On a cloud that is
    only the seen side of the object, "nothing between the pads" can also mean that the pads would
    close on the side nobody saw.
    """
    T = np.asarray(T_grasp, dtype=float).reshape(-1, 4, 4)
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n_obj = len(pts)
    if solid is not None:  # the object's own points stay first
        pts = np.vstack([pts, np.asarray(solid, dtype=float).reshape(-1, 3)])
    if min_between is None:
        min_between = max(10, int(0.005 * n_obj))
    prims = grasp_primitives(opening, d0)
    fingers = [p for p in prims if p["link"].startswith("finger_")]
    body = [p for p in prims if not p["link"].startswith("finger_")]
    pad = pad_gap(opening) / 2.0
    slab_lo = np.array([-pad, -FINGER_WIDTH / 2.0, FINGER_X[0] - d0])
    slab_hi = np.array([pad, FINGER_WIDTH / 2.0, FINGER_X[1] - d0])
    grow = max(-margin_m, 0.0)  # the whole gripper's bounds: only points inside them can count
    near_lo = np.min([p["lo"] for p in prims], axis=0) - grow
    near_hi = np.max([p["hi"] for p in prims], axis=0) + grow

    def inside(p, q):  # q: (m, 3) in G
        m = np.all((q > p["lo"] + margin_m) & (q < p["hi"] - margin_m), axis=-1)
        if p["kind"] == "cylinder":  # its axis is G z
            r = np.hypot(q[:, 0] - p["center"][0], q[:, 1] - p["center"][1])
            m &= r < p["radius"] - margin_m
        return m

    K = len(T)
    out = {
        "between": np.zeros(K, dtype=int),
        "width": np.zeros(K),
        "contact_from_tip": np.full(K, np.nan),
        "in_fingers": np.zeros(K, dtype=int),
        "in_body": np.zeros(K, dtype=int),
    }
    for s in range(0, K if len(pts) else 0, chunk):  # no points at all: every count stays 0
        R, t = T[s : s + chunk, :3, :3], T[s : s + chunk, :3, 3]
        k = len(R)
        # every point in each grasp's own frame, R^T (p - t) as rows; then only the few that are
        # inside the gripper's bounds
        q = (pts[None, :, :] - t[:, None, :]) @ R
        kk, nn = np.nonzero(np.all((q > near_lo) & (q < near_hi), axis=-1))
        q = q[kk, nn]  # (m, 3), with kk the grasp each belongs to
        for group, key in ((fingers, "in_fingers"), (body, "in_body")):
            hit = np.zeros(len(q), dtype=bool)
            for p in group:
                hit |= inside(p, q)
            out[key][s : s + k] = np.bincount(kk[hit], minlength=k)
        m = (nn < n_obj) & np.all((q > slab_lo) & (q < slab_hi), axis=-1)  # between the pads
        km, x, z = kk[m], q[m, 0], q[m, 2]
        between = np.bincount(km, minlength=k)
        x_hi, x_lo = np.full(k, -np.inf), np.full(k, np.inf)
        np.maximum.at(x_hi, km, x)
        np.minimum.at(x_lo, km, x)
        some = between > 0
        out["between"][s : s + k] = between
        out["width"][s : s + k] = np.where(some, x_hi - x_lo, 0.0)
        # where each closing pad first meets the object: its points within 2 mm of the extreme
        z_contact = []
        for side in (x >= x_hi[km] - 0.002, x <= x_lo[km] + 0.002):
            n_side = np.bincount(km[side], minlength=k)
            z_contact.append(
                np.bincount(km[side], weights=z[side], minlength=k) / np.maximum(n_side, 1)
            )
        out["contact_from_tip"][s : s + k] = np.where(
            some, slab_hi[2] - np.maximum(*z_contact), np.nan
        )
    out["straddles"] = (out["between"] >= min_between) & (out["in_fingers"] == 0)
    out["clear"] = out["straddles"] & (out["in_body"] == 0)
    out["min_between"] = min_between
    return out


def scene_hits(
    T_grasp,
    scene_points,
    *,
    clearance_m: float = 0.005,
    max_hits: int = 0,
    max_between: int = 0,
    opening: float = 1.0,
    d0: float = D0,
    chunk: int = 32,
) -> dict:
    """Does the open gripper at each pose run into what surrounds the object? numpy only: the
    stand-in, where there is no torch, for GraspGenX's filter_colliding_grasps (which its server
    does not run either).

    scene_points: (M, 3) in the frame of T_grasp, WITHOUT the object's own points (the desk, the
    neighbours; points.scene_cloud builds it, the object's mask grown by a few pixels). Per grasp:

      hits     scene points inside a finger, a carrier, the base or the motor, each grown by
               clearance_m on every side
      between  scene points between the two pads: something that is not the object would be
               closed on. A camera sees a desk's TOP only, so a jaw pushed under the desk's
               surface has no point inside it: the desk shows up here, between the jaws, instead.
      free     hits <= max_hits and between <= max_between (both 0: one stray stereo point
               refuses a grasp; raise them for a noisy scene)

    The pose alone is tested, jaws at `opening`: not the way in, not the arm behind the wrist.
    """
    c = check_grasps(
        T_grasp,
        scene_points,
        margin_m=-abs(clearance_m),
        min_between=1,
        opening=opening,
        d0=d0,
        chunk=chunk,
    )
    hits = c["in_fingers"] + c["in_body"]
    return {
        "hits": hits,
        "between": c["between"],
        "free": (hits <= max_hits) & (c["between"] <= max_between),
    }


# ──────────── command line ────────────


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Write the YAM gripper's GraspGenX description: <out>/x_grippers/<name>/"
        "{gripper.urdf, config.json, coll_mesh.obj, vis_mesh.obj, README.md}.",
        epilog="<out> is what GraspGenX calls assets_dir. On the Mac the staged one is "
        "~/.capra/weights/graspgenx/custom_grippers (it travels to the Thor with the weights); "
        "the GraspGenX clone's own is <clone>/assets, where its demos look by default.",
    )
    ap.add_argument(
        "--out", help="assets root: the directory that holds (or will hold) x_grippers/"
    )
    ap.add_argument("--name", default=NAME, help="the directory's name: what GraspGenX loads it by")
    ap.add_argument(
        "--d0",
        type=float,
        default=D0,
        help=f"base frame origin ahead of the wrist origin, m (default {D0})",
    )
    ap.add_argument("--show", action="store_true", help="print config.json; write nothing")
    a = ap.parse_args(argv)
    if not a.out and not a.show:
        ap.error("give --out <assets_root>, or --show")
    desc = description(a.d0)
    if a.show:
        print(desc["config.json"], end="")
    if not a.out:
        return 0
    d, wrote = ensure(a.out, a.name, a.d0)
    config = json.loads(desc["config.json"])
    sv = config["sweep_volume"]
    print(
        f"[yam_graspgenx] {d}: {'wrote ' + ', '.join(wrote) if wrote else 'already current'}\n"
        f"[yam_graspgenx] use: --gripper_name {a.name} --assets_dir {Path(a.out).expanduser()}\n"
        f"[yam_graspgenx] spec: {SPEC['source']}\n"
        f"[yam_graspgenx] sweep volume open {sv['extents']} at {sv['offset']}, "
        f"half open {sv['extents2']} at {sv['offset2']}\n"
        f"[yam_graspgenx] fingertip {config['fingertip']}, bbox {config['bbox']}\n"
        f"[yam_graspgenx] G -> wrist: p_wrist = T_wrist_G @ p_G, T_wrist_G =\n"
        f"{np.array2string(wrist_grasp_transform(a.d0), precision=4, suppress_small=True)}\n"
        f"[yam_graspgenx] grip = T[:3, 3] + {SPEC['grip_m'] - a.d0:.4f} * T[:3, 2]; "
        f"fingers = T[:3, 2]; jaw = T[:3, 0]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
