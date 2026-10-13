"""backends/g1_real/grasp/yam_graspgenx.py: the YAM gripper's GraspGenX description, and the fixed
frame between a GraspGenX grasp and our wrist.

numpy only. The frame is checked against GraspGenX's convention (a grasp is the pose of the gripper
base: +Z the approach, +X the closing direction) and against the URDF the module generates, read
back by its own small forward kinematics; config.json against the gripper's facts (pads 93 mm
apart, 20 mm wide, fingers 0.133 .. 0.222 m from the wrist, 46.25 mm of travel per jaw) and against
the arithmetic GraspGenX's loader does on it. Three tests at the end run only where more is
installed: the solver's own wrist frames (mujoco: `uv run --no-sync --with mujoco pytest ...`),
and the same URDF and mesh through upstream's libraries (yourdfpy, trimesh: the GraspGenX venv).
"""

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/grasp"))
import yam_graspgenx as yg  # noqa: E402

D0 = yg.D0
URDF = yg.urdf_text()
MODEL = yg.urdf_model(URDF)
CONFIG = yg.config_from_urdf(URDF)
OPEN, CLOSE = CONFIG["open"], CONFIG["close"]


def pose(approach, closing, origin=(0.0, 0.0, 0.0)):
    """A GraspGenX grasp: the base frame's +Z along `approach`, +X along `closing`, at `origin`."""
    z = np.asarray(approach, dtype=float)
    x = np.asarray(closing, dtype=float)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, origin
    return T


def random_poses(k, seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(k, 3, 3)))
    q[:, :, 2] *= np.sign(np.linalg.det(q))[:, None]
    T = np.tile(np.eye(4), (k, 1, 1))
    T[:, :3, :3] = q
    T[:, :3, 3] = rng.uniform(-0.5, 0.5, size=(k, 3))
    return T


def in_wrist(prims):
    """urdf_primitives' bounds (root = G) as bounds in the wrist frame, by link."""
    T = yg.wrist_grasp_transform(D0)
    out = {}
    for p in prims:
        corners = np.array(
            [
                [x, y, z]
                for x in (p["lo"][0], p["hi"][0])
                for y in (p["lo"][1], p["hi"][1])
                for z in (p["lo"][2], p["hi"][2])
            ]
        )
        w = corners @ T[:3, :3].T + T[:3, 3]
        lo, hi = out.get(p["link"], (np.full(3, np.inf), np.full(3, -np.inf)))
        out.setdefault(p["link"] + "/" + p["kind"], (w.min(0), w.max(0)))
        out[p["link"]] = (np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0)))
    return out


# ──────────── the spec ────────────


def test_the_snapshot_is_the_committed_spec():
    if not yg.SPEC_PATH.exists():
        pytest.skip("refs/robot/gripper_yam.json is not on this machine")
    assert yg.pick_spec(json.loads(yg.SPEC_PATH.read_text())) == yg._SPEC_SNAPSHOT
    assert yg.SPEC["source"] == str(yg.SPEC_PATH)
    assert {
        k: v for k, v in yg.load_spec("/nonexistent/gripper_yam.json").items() if k != "source"
    } == yg._SPEC_SNAPSHOT


def test_the_grip_point_is_the_solvers():
    assert yg.GRIP_M == pytest.approx(0.175)
    assert yg.STROKE_M == pytest.approx(0.04625)
    if yg.SPEC_PATH.exists():
        spec = json.loads(yg.SPEC_PATH.read_text())  # what capra.device.upper_body.GRIP_M reads
        assert yg.GRIP_M == spec["grip_m"]
        assert spec["fingers_axis"] == [1.0, 0.0, 0.0] and spec["jaw_axis"] == [0.0, 1.0, 0.0]


# ──────────── the frame ────────────


def test_approach_along_torso_x_closing_along_torso_z():
    """The example of the task: a grasp whose approach points along +x of the torso with the
    closing axis along +z gives fingers [1, 0, 0], jaw [0, 0, +-1], and the grip point 0.175 m from
    the wrist origin along the fingers."""
    origin = np.array([0.30, -0.10, 0.05])
    T = pose([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], origin)
    grip, fingers, jaw = yg.grasp_to_wrist(T)
    np.testing.assert_allclose(fingers, [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.abs(jaw), [0.0, 0.0, 1.0], atol=1e-12)
    wrist = yg.grasp_to_wrist_pose(T)
    np.testing.assert_allclose(wrist[:3, 3], origin - D0 * fingers, atol=1e-12)  # the wrist origin
    np.testing.assert_allclose(grip - wrist[:3, 3], 0.175 * fingers, atol=1e-12)
    np.testing.assert_allclose(grip, origin + (0.175 - D0) * np.array([1.0, 0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(wrist[:3, 0], fingers, atol=1e-12)  # wrist +x: the fingers
    np.testing.assert_allclose(wrist[:3, 1], jaw, atol=1e-12)  # wrist +y: the jaw axis


def test_the_fixed_transform():
    Twg, Tgw = yg.T_WRIST_GRASP, yg.T_GRASP_WRIST
    np.testing.assert_allclose(Twg @ Tgw, np.eye(4), atol=1e-15)
    assert np.linalg.det(Twg[:3, :3]) == pytest.approx(1.0)
    np.testing.assert_allclose(Twg[:3, :3] @ [0, 0, 1], [1, 0, 0])  # G +Z (approach) = wrist +x
    np.testing.assert_allclose(Twg[:3, :3] @ [1, 0, 0], [0, 1, 0])  # G +X (closing)  = wrist +y
    np.testing.assert_allclose(Twg[:3, :3] @ [0, 1, 0], [0, 0, 1])  # G +Y            = wrist +z
    np.testing.assert_allclose(
        Twg[:3, 3], [D0, 0.0, 0.0]
    )  # G's origin: D0 ahead of the wrist origin
    np.testing.assert_allclose(Twg, [[0, 0, 1, 0.030], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def test_round_trip_and_shapes():
    T = random_poses(50)
    grip, fingers, jaw = yg.grasp_to_wrist(T)
    assert grip.shape == fingers.shape == jaw.shape == (50, 3)
    np.testing.assert_allclose(yg.wrist_to_grasp(grip, fingers, jaw), T, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(fingers, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(fingers * jaw, axis=1), 0.0, atol=1e-12)
    g1, f1, j1 = yg.grasp_to_wrist(T[7])
    assert g1.shape == (3,)
    np.testing.assert_allclose(yg.wrist_to_grasp(g1, f1, j1), T[7], atol=1e-12)
    np.testing.assert_allclose(yg.wrist_pose_to_grasp(yg.grasp_to_wrist_pose(T)), T, atol=1e-12)
    wrist = yg.grasp_to_wrist_pose(T)
    np.testing.assert_allclose(grip, wrist[:, :3, 3] + yg.GRIP_M * wrist[:, :3, 0], atol=1e-12)
    np.testing.assert_allclose(wrist[:, :3, 1], jaw, atol=1e-12)
    with pytest.raises(ValueError):
        yg.grasp_to_wrist(np.eye(3))


def test_float32_poses_give_exact_axes():
    """GraspGenX returns float32 poses: the axes come back unit and perpendicular all the same."""
    T = random_poses(20, seed=3).astype(np.float32)
    T[:, :3, 0] *= 1.0003  # and a rotation that is a little off
    grip, fingers, jaw = yg.grasp_to_wrist(T)
    np.testing.assert_allclose(np.linalg.norm(fingers, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(jaw, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(fingers * jaw, axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(grip, T[:, :3, 3] + (yg.GRIP_M - D0) * fingers, atol=1e-12)


def test_flipped_and_retreated():
    T = random_poses(10, seed=1)
    grip, fingers, jaw = yg.grasp_to_wrist(T)
    F = yg.flipped(T)
    g2, f2, j2 = yg.grasp_to_wrist(F)
    np.testing.assert_allclose(g2, grip, atol=1e-12)
    np.testing.assert_allclose(f2, fingers, atol=1e-12)
    np.testing.assert_allclose(j2, -jaw, atol=1e-12)  # the same axis, the wrist rolled half a turn
    np.testing.assert_allclose(np.linalg.det(F[:, :3, :3]), 1.0, atol=1e-12)
    B = yg.retreated(T, 0.08)
    g3, f3, j3 = yg.grasp_to_wrist(B)
    np.testing.assert_allclose(g3, grip - 0.08 * fingers, atol=1e-12)
    np.testing.assert_allclose(B[:, :3, :3], T[:, :3, :3])
    assert not np.shares_memory(B, T)


def test_d0_moves_the_base_frame_not_the_gripper():
    """One wrist pose, two choices of D0: two GraspGenX poses 2 cm apart along the approach, one
    grip point."""
    W = random_poses(5, seed=2)
    a, b = yg.wrist_pose_to_grasp(W, 0.030), yg.wrist_pose_to_grasp(W, 0.050)
    np.testing.assert_allclose(b[:, :3, 3] - a[:, :3, 3], 0.020 * a[:, :3, 2], atol=1e-12)
    np.testing.assert_allclose(
        yg.grasp_to_wrist(a, 0.030)[0], yg.grasp_to_wrist(b, 0.050)[0], atol=1e-12
    )
    np.testing.assert_allclose(
        yg.grasp_to_wrist(a, 0.030)[0], W[:, :3, 3] + yg.GRIP_M * W[:, :3, 0], atol=1e-12
    )


# ──────────── the URDF ────────────


def test_the_urdf_root_is_the_grasp_frame():
    assert MODEL["root"] == "world"
    assert MODEL["links"] == [
        "world",
        "wrist_yaw_link",
        "carrier_plus_y",
        "finger_plus_y",
        "carrier_minus_y",
        "finger_minus_y",
    ]
    T = yg.urdf_fk(MODEL, OPEN)
    np.testing.assert_allclose(
        T["wrist_yaw_link"], yg.T_GRASP_WRIST, atol=1e-12
    )  # read off the URDF text
    np.testing.assert_allclose(np.linalg.inv(T["wrist_yaw_link"]), yg.T_WRIST_GRASP, atol=1e-12)
    # in G the wrist's x axis (fingers) is +Z and its y axis (jaw) is +X: GraspGenX's convention
    np.testing.assert_allclose(T["wrist_yaw_link"][:3, :3] @ [1, 0, 0], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(T["wrist_yaw_link"][:3, :3] @ [0, 1, 0], [1, 0, 0], atol=1e-12)
    other = yg.urdf_fk(yg.urdf_model(yg.urdf_text(0.05)))["wrist_yaw_link"]
    np.testing.assert_allclose(other, yg.grasp_wrist_transform(0.05), atol=1e-12)


def test_the_jaw_joints():
    joints = {j["name"]: j for j in MODEL["joints"]}
    a, b = joints["jaw_plus_y_joint"], joints["jaw_minus_y_joint"]
    assert a["type"] == b["type"] == "prismatic"
    assert (
        (a["lower"], a["upper"]) == (b["lower"], b["upper"]) == (0.0, 0.04625)
    )  # the stroke, each
    np.testing.assert_allclose(a["axis"], [0, 1, 0])  # in wrist_yaw_link: mirrored
    np.testing.assert_allclose(b["axis"], [0, -1, 0])
    assert a["mimic"] is None and b["mimic"] == (
        "jaw_plus_y_joint",
        1.0,
        0.0,
    )  # one motor, two jaws
    assert list(OPEN) == list(CLOSE) == ["jaw_plus_y_joint"]
    assert OPEN["jaw_plus_y_joint"] == 0.04625 and CLOSE["jaw_plus_y_joint"] == 0.0  # 0 = closed
    T_open, T_closed = yg.urdf_fk(MODEL, OPEN), yg.urdf_fk(MODEL, CLOSE)
    for link, sign in (("finger_plus_y", +1.0), ("finger_minus_y", -1.0)):
        travel = T_open[link][:3, 3] - T_closed[link][:3, 3]
        np.testing.assert_allclose(
            travel, [sign * 0.04625, 0, 0], atol=1e-12
        )  # along G +-X: the closing axis
    with pytest.raises(ValueError):
        yg.urdf_fk(MODEL, {"no_such_joint": 0.01})


def test_the_urdf_is_the_gripper_we_measured():
    """The URDF's boxes, read back in the wrist frame, against the facts and the spec file."""
    w = in_wrist(yg.urdf_primitives(MODEL, OPEN))
    lo, hi = w["finger_plus_y"]
    np.testing.assert_allclose(lo, [0.133, 0.0465, -0.010], atol=1e-9)  # root, pad face, half width
    np.testing.assert_allclose(hi, [0.222, 0.073, 0.010], atol=1e-9)  # finger end, outer face
    lo, hi = w["finger_minus_y"]
    np.testing.assert_allclose(lo, [0.133, -0.073, -0.010], atol=1e-9)
    np.testing.assert_allclose(hi, [0.222, -0.0465, 0.010], atol=1e-9)
    lo, hi = w["carrier_plus_y"]
    np.testing.assert_allclose(lo, [0.1098, 0.0465, -0.0337], atol=1e-9)
    np.testing.assert_allclose(hi, [0.1412, 0.0714, 0.0337], atol=1e-9)
    lo, hi = w["wrist_yaw_link/box"]  # the base
    np.testing.assert_allclose(lo, [0.086, -0.0559, -0.0421], atol=1e-9)
    np.testing.assert_allclose(hi, [0.1266, 0.0559, 0.0325], atol=1e-9)
    lo, hi = w["wrist_yaw_link/cylinder"]  # the motor, its axis along the fingers
    np.testing.assert_allclose(lo, [0.042, -0.028, -0.028], atol=1e-9)
    np.testing.assert_allclose(hi, [0.086, 0.028, 0.028], atol=1e-9)
    closed = in_wrist(yg.urdf_primitives(MODEL, CLOSE))
    assert closed["finger_plus_y"][0][1] == pytest.approx(0.00025)  # the pads all but meet
    assert closed["finger_minus_y"][1][1] == pytest.approx(-0.00025)
    assert closed["finger_plus_y"][0][1] > closed["finger_minus_y"][1][1]  # and never cross


@pytest.mark.parametrize("opening", [0.0, 0.5, 1.0])
def test_fk_of_the_urdf_equals_the_primitives(opening):
    """Two roads to the same boxes: the URDF text through its forward kinematics, and
    grasp_primitives (what check_grasps tests against)."""
    fk = yg.urdf_primitives(MODEL, {"jaw_plus_y_joint": opening * yg.STROKE_M})
    direct = yg.grasp_primitives(opening)
    assert len(fk) == len(direct) == 6
    for a, b in zip(fk, direct):
        assert a["link"] == b["link"] and a["kind"] == b["kind"]
        np.testing.assert_allclose(a["lo"], b["lo"], atol=1e-9)
        np.testing.assert_allclose(a["hi"], b["hi"], atol=1e-9)
    assert yg.pad_gap(opening) == pytest.approx(0.0005 + opening * 0.0925)


def test_the_urdf_is_plain_urdf():
    robot = ET.fromstring(URDF)
    assert robot.tag == "robot" and robot.get("name") == yg.NAME
    assert not robot.findall(".//mesh")  # primitives only: nothing to ship beside it
    for link in robot.findall("link"):
        assert len(link.findall("visual")) == len(link.findall("collision"))
    for j in robot.findall("joint"):
        if j.get("type") == "prismatic":
            assert {"lower", "upper", "effort", "velocity"} <= set(j.find("limit").attrib)


# ──────────── config.json ────────────


def test_config_has_graspgenx_s_schema():
    c = json.loads(yg.description()["config.json"])
    for key in (
        "open",
        "close",
        "fingertip",
        "sweep_volume",
        "links",
        "standoff",
        "bbox",
        "symmetric",
        "type",
        "base_rotation",
    ):
        assert key in c, key
    assert c["type"] == "parallel_2f" and c["symmetric"] is True
    assert set(c["sweep_volume"]) == {"extents", "offset", "extents2", "offset2"}
    assert all(len(c["sweep_volume"][k]) == 3 for k in c["sweep_volume"])
    assert len(c["fingertip"]) == 3 and len(c["standoff"]) == 2
    assert np.asarray(c["bbox"]).shape == (2, 3)
    assert c["links"] == MODEL["links"]
    assert set(c["open"]) == set(c["close"]) <= {j["name"] for j in MODEL["joints"]}
    np.testing.assert_array_equal(c["base_rotation"], np.eye(4))  # the URDF's root is already G
    json.dumps(c)  # nothing numpy left inside


def test_the_twelve_numbers():
    sv = CONFIG["sweep_volume"]
    np.testing.assert_allclose(
        sv["extents"], [0.093, 0.020, 0.089], atol=1e-9
    )  # gap, pad width, pad length
    np.testing.assert_allclose(sv["offset"], [0.0, 0.0, (0.133 + 0.222) / 2 - D0], atol=1e-9)
    np.testing.assert_allclose(
        sv["extents2"], [0.093 - 0.04625, 0.020, 0.089], atol=1e-9
    )  # jaws half way
    np.testing.assert_allclose(sv["offset2"], sv["offset"], atol=1e-9)
    np.testing.assert_allclose(sv["offset"], [0.0, 0.0, 0.1475], atol=1e-9)
    np.testing.assert_allclose(CONFIG["fingertip"], [0.0, 0.0, 0.222 - 0.010 - D0], atol=1e-9)
    np.testing.assert_allclose(CONFIG["standoff"], [0.0, 0.0445], atol=1e-9)
    np.testing.assert_allclose(
        CONFIG["bbox"], [[-0.073, -0.0421, 0.042 - D0], [0.073, 0.0337, 0.222 - D0]], atol=1e-9
    )
    p = yg.sweep_volume_params()
    assert p["extents_open"] == sv["extents"] and p["offset_open"] == sv["offset"]
    assert p["extents_mid"] == sv["extents2"] and p["offset_mid"] == sv["offset2"]
    assert p["gripper_type"] == 0 and p["fingertip_depth"] == CONFIG["fingertip"][2]
    # another D0 slides both boxes and the fingertip along the approach, and changes nothing else
    q = yg.sweep_volume_params(0.05)
    assert q["extents_open"] == p["extents_open"] and q["extents_mid"] == p["extents_mid"]
    assert q["offset_open"][2] == pytest.approx(p["offset_open"][2] - 0.02)
    assert q["fingertip_depth"] == pytest.approx(p["fingertip_depth"] - 0.02)


def test_what_graspgenx_s_loader_computes_from_it():
    """graspgenx/x_grippers.py get_gripper_info, its arithmetic on config.json redone here."""
    c = CONFIG
    depth = c["fingertip"][-1]
    width = c["bbox"][1][0] - c["bbox"][0][0]
    gripper_depth = c["bbox"][1][-1]
    ext, off, standoff = (
        (np.array(c["sweep_volume"][k]) for k in ("extents", "offset")),
        None,
        np.array(c["standoff"]),
    )
    ext, off = ext
    grasp_volume = [off - ext / 2 + [0, 0, standoff[0]], off + ext / 2 + [0, 0, standoff[1]]]
    assert {"parallel_2f": 0, "revolute_2f": 1, "revolute_3f": 2}[c["type"]] == 0
    assert (
        depth == pytest.approx(0.182)
        and width == pytest.approx(0.146)
        and gripper_depth == pytest.approx(0.192)
    )
    np.testing.assert_allclose(grasp_volume[0], [-0.0465, -0.010, 0.103], atol=1e-9)
    np.testing.assert_allclose(grasp_volume[1], [0.0465, 0.010, 0.192 + 0.0445], atol=1e-9)
    # the pads' box touches the two fingers and nothing of the gripper is inside it
    lo, hi = off - ext / 2, off + ext / 2
    for p in yg.grasp_primitives(1.0):
        overlap = np.minimum(hi, p["hi"]) - np.maximum(lo, p["lo"])
        assert not np.all(overlap > 1e-9), p["name"]
    fingers = {p["name"]: p for p in yg.grasp_primitives(1.0) if p["link"].startswith("finger_")}
    assert fingers["finger_plus_y"]["lo"][0] == pytest.approx(hi[0])
    assert fingers["finger_minus_y"]["hi"][0] == pytest.approx(lo[0])


def test_the_frame_written_into_config():
    c = json.loads(yg.description()["config.json"])
    np.testing.assert_allclose(c["T_wrist_G"], yg.T_WRIST_GRASP, atol=1e-12)
    np.testing.assert_allclose(c["grip_point_G"], [0.0, 0.0, yg.GRIP_M - D0], atol=1e-12)
    assert c["d0_wrist_to_G_m"] == D0
    T = random_poses(8, seed=5)
    grip = (T @ np.array(c["grip_point_G"] + [1.0]))[
        :, :3
    ]  # how ggx_infer_npz.py uses the two keys
    np.testing.assert_allclose(grip, yg.grasp_to_wrist(T)[0], atol=1e-12)
    np.testing.assert_allclose(
        T @ np.linalg.inv(c["T_wrist_G"]), yg.grasp_to_wrist_pose(T), atol=1e-12
    )


# ──────────── the mesh ────────────


def read_obj(text):
    verts, solids = [], []
    for line in text.splitlines():
        if line.startswith("o "):
            solids.append([])
        elif line.startswith("v "):
            verts.append([float(v) for v in line.split()[1:]])
        elif line.startswith("f "):
            solids[-1].append([int(v) - 1 for v in line.split()[1:]])
    return np.array(verts), [np.array(s) for s in solids]


def test_the_collision_mesh_is_six_closed_solids():
    desc = yg.description()
    assert desc["coll_mesh.obj"] == desc["vis_mesh.obj"]
    verts, solids = read_obj(desc["coll_mesh.obj"])
    assert len(solids) == 6
    np.testing.assert_allclose([verts.min(0), verts.max(0)], CONFIG["bbox"], atol=1e-6)
    r, length, n = 0.028, 0.044, 24
    want = [
        0.5 * n * r * r * math.sin(2 * math.pi / n) * length,
        0.0406 * 0.1118 * 0.0746,
        0.0314 * 0.0249 * 0.0674,
        0.089 * 0.0265 * 0.020,
    ]
    want = want + want[2:]  # motor, base, carrier, finger, carrier, finger
    for faces, volume in zip(solids, want):
        a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        signed = np.sum(a * np.cross(b, c)) / 6.0  # > 0 only when every face is wound outward
        assert signed == pytest.approx(volume, rel=1e-4)
        edges = np.sort(
            np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
        )
        _, counts = np.unique(edges, axis=0, return_counts=True)
        assert np.all(counts == 2)  # closed: every edge shared by exactly two triangles


# ──────────── check_grasps ────────────

BOX = np.array([0.12, 0.04, 0.02])  # a bar lying on z = 0, long along x


def box_points(step=0.004):
    axes = [np.arange(-s / 2 + step / 2, s / 2, step) for s in BOX]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    g[:, 2] += BOX[2] / 2
    return g


def from_above(closing, x=0.001, y=0.001, depth_below_top=0.011):
    """A top-down grasp of the bar at (x, y) on it: the finger ends `depth_below_top` under its
    top. The defaults keep every face of the gripper's boxes off the layers of box_points' grid, so
    no count hangs on the rounding of a point that sits exactly on a face."""
    T = pose([0.0, 0.0, -1.0], closing)
    tip_z = BOX[2] - depth_below_top
    T[:3, 3] = [
        x,
        y,
        tip_z + (yg.FINGER_X[1] - D0),
    ]  # the finger ends are FINGER_X[1] - D0 along +Z of G
    return T


def test_check_accepts_a_pinch_across_the_bar():
    pts = box_points()
    chk = yg.check_grasps(from_above([0.0, 1.0, 0.0]), pts, solid=pts)
    assert chk["straddles"].tolist() == [True] and chk["clear"].tolist() == [True]
    assert (
        chk["in_fingers"][0] == 0
        and chk["in_body"][0] == 0
        and chk["between"][0] >= chk["min_between"]
    )
    assert chk["width"][0] == pytest.approx(
        BOX[1], abs=0.005
    )  # the jaws close down to the bar's 4 cm
    grip, fingers, jaw = yg.grasp_to_wrist(from_above([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(fingers, [0, 0, -1], atol=1e-12)
    assert grip[2] == pytest.approx(
        BOX[2] - 0.011 + (0.222 - 0.175)
    )  # 47 mm behind the finger ends


def test_check_says_how_deep_the_pads_hold():
    """The bar pinched across its width, the finger ends 11 mm under its top: the pads meet its
    side faces over those 11 mm, so the contact sits about half of that behind the finger ends.
    Pushed 30 mm further down a taller block, the contact moves back with it."""
    pts = box_points()
    chk = yg.check_grasps(from_above([0.0, 1.0, 0.0]), pts, solid=pts)
    assert 0.003 < chk["contact_from_tip"][0] < 0.008
    tall = pts * [1.0, 1.0, 4.0]  # the same bar, 8 cm tall
    T = from_above([0.0, 1.0, 0.0], depth_below_top=0.011)
    T[2, 3] += 0.08 - BOX[2] - 0.030  # the finger ends 41 mm under the tall block's top
    deep = yg.check_grasps(T, tall, solid=tall)
    assert deep["clear"][0] and 0.015 < deep["contact_from_tip"][0] < 0.025
    nothing = yg.check_grasps(pose([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), pts)
    assert np.isnan(nothing["contact_from_tip"][0])


def test_check_rejects_fingers_through_the_bar():
    pts = box_points()
    chk = yg.check_grasps(
        from_above([1.0, 0.0, 0.0]), pts, solid=pts
    )  # closing along its 12 cm: wider than the jaws
    assert chk["in_fingers"][0] > 0 and not chk["straddles"][0] and not chk["clear"][0]


def test_check_rejects_a_grasp_of_nothing_and_a_palm_in_the_object():
    pts = box_points()
    away = from_above([0.0, 1.0, 0.0])
    away[:3, 3] += [0.0, 0.0, 0.20]
    chk = yg.check_grasps(away, pts)
    assert chk["between"][0] == 0 and chk["width"][0] == 0.0 and not chk["straddles"][0]
    # a tall thin post pushed in until it meets the base between the carriers
    post = np.stack(
        np.meshgrid(
            np.arange(-0.008, 0.008, 0.002),
            np.arange(-0.008, 0.008, 0.002),
            np.arange(0.0, 0.16, 0.002),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    deep = pose(
        [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.16 + 0.07]
    )  # the base's front face is 0.0966 along G z
    chk = yg.check_grasps(deep, post)
    assert (
        chk["in_fingers"][0] == 0
        and chk["straddles"][0]
        and chk["in_body"][0] > 0
        and not chk["clear"][0]
    )


def test_check_many_at_once():
    pts = box_points()
    T = np.stack(
        [from_above([0.0, 1.0, 0.0], x) for x in (-0.039, 0.001, 0.041)]
        + [from_above([1.0, 0.0, 0.0])]
    )
    chk = yg.check_grasps(T, pts, solid=pts, chunk=2)
    assert chk["clear"].tolist() == [True, True, True, False]
    one = yg.check_grasps(T[1], pts, solid=pts)
    assert one["between"][0] == chk["between"][1]
    with_margin = yg.check_grasps(from_above([0.0, 1.0, 0.0]), pts, margin_m=0.0)["in_fingers"][0]
    assert with_margin == 0


def test_check_does_not_depend_on_the_frame():
    """The bar and its grasps moved together by any rigid motion: the same verdicts, the same
    counts (the points are taken into each grasp's own frame)."""
    pts = box_points()
    T = np.stack(
        [from_above([0.0, 1.0, 0.0], x) for x in (-0.031, 0.021)] + [from_above([1.0, 0.0, 0.0])]
    )
    here = yg.check_grasps(T, pts, solid=pts)
    M = random_poses(1, seed=11)[0]
    there = yg.check_grasps(M @ T, pts @ M[:3, :3].T + M[:3, 3], solid=pts @ M[:3, :3].T + M[:3, 3])
    for key in ("between", "in_fingers", "in_body", "straddles", "clear"):
        assert there[key].tolist() == here[key].tolist(), key
    np.testing.assert_allclose(there["width"], here["width"], atol=1e-9)
    assert here["clear"].tolist() == [True, True, False]


def test_check_counts_exactly_the_sweep_volume():
    """`between` is the box config.json calls the open sweep volume: a point just inside each of
    its corners counts, a point just outside does not."""
    sv = CONFIG["sweep_volume"]
    lo = np.array(sv["offset"]) - np.array(sv["extents"]) / 2
    hi = np.array(sv["offset"]) + np.array(sv["extents"]) / 2
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    centre = (lo + hi) / 2
    inside = centre + (corners - centre) * 0.999
    outside = centre + (corners - centre) * 1.001
    T = random_poses(1, seed=4)[0]

    def world(q):
        return q @ T[:3, :3].T + T[:3, 3]

    assert yg.check_grasps(T, world(inside), min_between=1)["between"][0] == 8
    assert yg.check_grasps(T, world(outside), min_between=1)["between"][0] == 0
    # and a point in the middle of each finger is a cut
    fingers = [p for p in yg.grasp_primitives(1.0) if p["link"].startswith("finger_")]
    mid = np.array([(p["lo"] + p["hi"]) / 2 for p in fingers])
    assert yg.check_grasps(T, world(mid), min_between=1)["in_fingers"][0] == 2


def test_scene_hits_finds_the_desk():
    """The bar on a desk (z = 0, a grid of points): a pinch from above with the finger ends 11 mm
    over the desk is free at 5 mm of clearance and hits at 15 mm; the same pinch 2 cm lower has its
    finger ends in the desk; a neighbour standing between the pads is `between`, and refuses it."""
    g = np.arange(-0.25, 0.25, 0.004)
    desk = np.stack(np.meshgrid(g, g, [0.0], indexing="ij"), axis=-1).reshape(-1, 3)
    desk = desk[
        ~((np.abs(desk[:, 0]) < BOX[0] / 2) & (np.abs(desk[:, 1]) < BOX[1] / 2))
    ]  # not under the bar
    T = from_above([0.0, 1.0, 0.0], depth_below_top=0.009)  # finger ends 11 mm above the desk
    assert yg.scene_hits(T, desk)["free"].tolist() == [True]
    assert yg.scene_hits(T, desk, clearance_m=0.015)["free"].tolist() == [False]
    low = T.copy()
    low[2, 3] -= 0.02
    hit = yg.scene_hits(np.stack([T, low]), desk)
    assert hit["free"].tolist() == [True, False] and hit["hits"][1] > 0
    assert (
        hit["between"][0] == 0 and hit["between"][1] > 0
    )  # lowered, the desk beside the bar is between the pads
    # a second thing standing 3 cm beside the bar, between the open pads
    post = np.stack(
        np.meshgrid([0.001], [0.030, 0.034], np.arange(0.0, 0.03, 0.002), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    both = yg.scene_hits(T, np.vstack([desk, post]))
    assert both["hits"][0] == 0 and both["between"][0] > 0 and both["free"].tolist() == [False]
    assert yg.scene_hits(T, np.vstack([desk, post]), max_between=100)["free"].tolist() == [True]
    assert yg.scene_hits(T, np.zeros((0, 3)))["free"].tolist() == [True]


# ──────────── the files ────────────


def test_ensure_writes_once(tmp_path, capsys):
    d, wrote = yg.ensure(tmp_path)
    assert d == tmp_path / "x_grippers" / yg.NAME
    assert sorted(wrote) == [
        "README.md",
        "coll_mesh.obj",
        "config.json",
        "gripper.urdf",
        "vis_mesh.obj",
    ]
    assert yg.ensure(tmp_path)[1] == []  # already current: nothing rewritten
    (d / "config.json").write_text("{}")
    assert yg.ensure(tmp_path)[1] == ["config.json"]  # a stale file is replaced
    assert json.loads((d / "config.json").read_text())["type"] == "parallel_2f"
    assert yg.description() == yg.description()  # deterministic: no clock, no random numbers
    assert yg.main(["--out", str(tmp_path / "again"), "--name", "yam_other"]) == 0
    assert (tmp_path / "again" / "x_grippers" / "yam_other" / "gripper.urdf").read_text() == URDF
    assert yg.main(["--show"]) == 0
    assert '"type": "parallel_2f"' in capsys.readouterr().out


INSTALLED = [
    Path.home() / ".capra/weights/graspgenx/custom_grippers/x_grippers" / yg.NAME,
    Path.home() / ".capra/src/GraspGenX/assets/x_grippers" / yg.NAME,
]


@pytest.mark.parametrize("d", INSTALLED, ids=["custom_grippers", "clone_assets"])
def test_the_installed_description_is_current(d):
    """Where the description is installed on this machine it must be what the module writes today:
    regenerate with `python backends/g1_real/grasp/yam_graspgenx.py --out <x_grippers' parent>`."""
    if not d.is_dir():
        pytest.skip(f"{d} is not on this machine")
    for fname, text in yg.description().items():
        assert (d / fname).read_text() == text, f"{d / fname} is stale"


# ──────────── the platform's own model, where mujoco is installed ────────────


def test_the_solver_s_hand_frames_are_this_frame():
    """capra.device.upper_body is what a grasp is handed to. Its wrist pose, taken through
    wrist_pose_to_grasp and back through grasp_to_wrist, must give its own grip point, fingers and
    jaw: the same wrist axes and the same GRIP_M on both sides of GraspGenX."""
    pytest.importorskip("mujoco")
    from capra.device import upper_body as ub

    assert ub.GRIP_M == yg.GRIP_M
    assert tuple(ub.FINGERS_AXIS) == (1.0, 0.0, 0.0) and tuple(ub.JAW_AXIS) == (0.0, 1.0, 0.0)
    try:
        mc = ub._scratch(ub._load(ub.DEFAULT_MODEL))
    except Exception as e:  # the Menagerie base model is not on this machine
        pytest.skip(f"the platform model does not load here: {e}")
    rng = np.random.default_rng(0)
    for _ in range(5):
        q17 = np.asarray(ub.SONIC_IDLE) + rng.uniform(-0.4, 0.4, 17)
        for frame in ("torso", "body"):
            hands = ub._hand_frames(mc, q17, frame, raw=True)
            for side in ("right", "left"):  # both wrists carry the same gripper at the same mount
                h = hands[side]
                T_wrist = np.eye(4)
                T_wrist[:3, :3], T_wrist[:3, 3] = h["R"], h["pos"]
                T = yg.wrist_pose_to_grasp(T_wrist)
                grip, fingers, jaw = yg.grasp_to_wrist(T)
                np.testing.assert_allclose(grip, h["grip"], atol=1e-9)
                np.testing.assert_allclose(fingers, h["fingers"], atol=1e-9)
                np.testing.assert_allclose(jaw, h["jaw"], atol=1e-9)
                np.testing.assert_allclose(
                    T[:3, 2], h["fingers"], atol=1e-9
                )  # GraspGenX's approach
                np.testing.assert_allclose(
                    T[:3, 3], h["pos"] + D0 * h["fingers"], atol=1e-9
                )  # its base origin


# ──────────── upstream's own libraries, where installed ────────────


def test_yourdfpy_reads_the_same_gripper(tmp_path):
    yourdfpy = pytest.importorskip("yourdfpy")
    d, _ = yg.ensure(tmp_path)
    robot = yourdfpy.URDF.load(
        str(d / "gripper.urdf"),
        build_scene_graph=True,
        load_meshes=True,
        build_collision_scene_graph=False,
        load_collision_meshes=False,
    )
    assert robot.base_link == "world" and robot.actuated_joint_names == ["jaw_plus_y_joint"]
    np.testing.assert_allclose(
        robot.get_transform("wrist_yaw_link", "world"), yg.T_GRASP_WRIST, atol=1e-12
    )
    for js in (OPEN, CLOSE, {"jaw_plus_y_joint": 0.02}):
        robot.update_cfg(js)
        for geom, mine in zip(robot.scene.geometry, yg.urdf_primitives(MODEL, js)):
            T = robot.scene.graph.get(geom)[0]
            v = np.asarray(robot.scene.geometry[geom].vertices) @ T[:3, :3].T + T[:3, 3]
            np.testing.assert_allclose(v.min(0), mine["lo"], atol=1e-9)
            np.testing.assert_allclose(v.max(0), mine["hi"], atol=1e-9)


def test_trimesh_reads_the_collision_mesh(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    d, _ = yg.ensure(tmp_path)
    mesh = trimesh.load(str(d / "coll_mesh.obj"), force="mesh")  # as get_gripper_info loads it
    assert mesh.is_watertight and len(mesh.faces) == 156
    np.testing.assert_allclose(mesh.bounds, CONFIG["bbox"], atol=1e-6)
    assert len(mesh.split(only_watertight=True)) == 6
