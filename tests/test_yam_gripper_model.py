"""The model the agent designs in carries the YAM grippers — built from Menagerie's
hand-less g1.xml and refs/robot/gripper_yam.json, rigid, the jaws one box over their whole travel,
no joint added — and the words of a hand are not in the solver or the refs."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from asena.device import robot_model
from asena.device import upper_body as ub

REPO = Path(__file__).resolve().parents[1]
MENAGERIE = REPO / robot_model.MENAGERIE
BASE = REPO / robot_model.BASE
MODEL = REPO / ub.DEFAULT_MODEL
SPEC = robot_model.load_spec()
needs_base = pytest.mark.skipif(not BASE.exists(), reason="Menagerie G1 model not fetched")

#: a CAD model's gripper collision boxes, re-expressed in the
#: wrist_yaw_link frame through its mount joint, the sliders at 0 (open) and -0.04625 (closed) —
#: (min xyz, max xyz). The fin-ray shells are meshes there: their frame origin and centre of mass
#: stand in. The spec must contain every one of them.
SOURCE = {
    "slab": ([0.086, -0.0559, -0.0421], [0.1237, 0.0559, -0.0368]),
    "rim": ([0.1238, -0.0327, -0.0421], [0.1265, 0.0327, -0.0299]),
    "ear_neg": ([0.086, -0.0559, -0.0365], [0.105, -0.0521, -0.0162]),
    "ear_pos": ([0.086, 0.0521, -0.0365], [0.105, 0.0559, -0.0162]),
    "rail": ([0.091, -0.051, -0.0325], [0.1043, 0.051, 0.0325]),
    "carrier1_open": ([0.1098, 0.00024, -0.0146], [0.1412, 0.07134, 0.0337]),
    "carrier2_open": ([0.1098, -0.07134, -0.0337], [0.1412, -0.00024, 0.0146]),
    "carrier1_closed": ([0.1098, -0.04601, -0.0146], [0.1412, 0.02509, 0.0337]),
    "carrier2_closed": ([0.1098, -0.02509, -0.0337], [0.1412, 0.04601, 0.0146]),
    "finray1_open": ([0.13804, 0.05292, -0.01], [0.17054, 0.05897, -0.00175]),
    "finray2_open": ([0.13804, -0.05897, 0.00175], [0.17054, -0.05292, 0.01]),
    "finray1_closed": ([0.13804, 0.00667, -0.01], [0.17054, 0.01272, -0.00175]),
    "finray2_closed": ([0.13804, -0.01272, 0.00175], [0.17054, -0.00667, 0.01]),
}


# ---- the spec (no mujoco needed)


def _box(name: str) -> dict:
    return next(b for b in SPEC["boxes"] if b["name"] == name)


def _inside(lo, hi, box, tol=1e-6) -> bool:
    c, h = np.asarray(box["center"]), np.asarray(box["half"])
    return bool(np.all(np.asarray(lo) >= c - h - tol) and np.all(np.asarray(hi) <= c + h + tol))


@pytest.mark.parametrize("part", sorted(SOURCE))
def test_every_source_collision_box_open_or_closed_is_inside_the_spec(part):
    lo, hi = SOURCE[part]
    assert any(_inside(lo, hi, b) for b in SPEC["boxes"]), part


def test_the_spec_is_self_consistent():
    lo, hi = robot_model._envelope(SPEC)
    jaws = _box("jaws")
    # the finger ends are the far end of the jaws, the grip point between them, on the axis
    assert SPEC["tip_m"] == pytest.approx(jaws["center"][0] + jaws["half"][0], abs=1e-3)
    assert SPEC["tip_m"] == pytest.approx(hi[0], abs=1e-3)
    assert jaws["center"][0] - jaws["half"][0] < SPEC["grip_m"] < SPEC["tip_m"]
    # the jaws are one box over their whole travel: the gap between them counts as gripper, so
    # closing jaws never reach anything the validator let through
    assert jaws["center"][1] == 0 and jaws["half"][1] >= SPEC["open_gap_m"] / 2
    assert np.dot(SPEC["fingers_axis"], SPEC["jaw_axis"]) == 0
    assert SPEC["measured"] is False  # a prior until the lab measures it; flip it then
    # the gripper starts beyond the wrist link's own collision (it ends at x 0.0415)
    assert lo[0] >= 0.0415 - 1e-9


def test_the_solver_speaks_the_gripper_and_refuses_the_dex3_words():
    assert ub.ORIENT_KEYS == ("fingers", "jaw") and ub.UNSIGNED_AXES == ("jaw",)
    assert ub.ANCHORS == {"wrist": 0.0, "grip": SPEC["grip_m"], "tip": SPEC["tip_m"]}
    assert set(ub.RETIRED_WORDS) == {"palm", "fingertip"}
    assert ub.DEFAULT_MODEL == robot_model.MODEL
    from asena.device.config import DeviceConfig
    from asena.device.tools import Toolbox

    assert DeviceConfig().robot_model == robot_model.MODEL
    assert Toolbox.robot_model == robot_model.MODEL


def test_no_agent_facing_text_points_at_the_dex3_model():
    for p in [REPO / "refs/robot.md", *sorted((REPO / "refs/robot").rglob("*.md")),
              *sorted((REPO / "refs/robot").rglob("*.py")), REPO / "asena/device/upper_body.py",
              REPO / "asena/device/tools.py", REPO / "asena/device/config.py"]:
        assert "g1_with_hands" not in p.read_text(), p


def test_building_needs_no_mujoco_and_marks_the_spec(tmp_path):
    if not BASE.exists():
        pytest.skip("Menagerie G1 model not fetched")
    text = robot_model.build_xml(BASE, SPEC)
    assert f"spec sha256 {robot_model.spec_hash(SPEC)}" in text[:400]
    assert "rubber_hand" not in text.split("<worldbody")[1]  # the rubber-hand visual is gone
    for side in robot_model.SIDES:
        assert f'name="{side}_gripper"' in text
        assert f'name="{side}_grip"' in text and f'name="{side}_tip"' in text
    assert text.count("<joint") == Path(BASE).read_text().count("<joint")  # no joint added


# ---- ensure(): built on demand, rebuilt when the spec changes, never touches other models


@needs_base
def test_ensure_builds_next_to_g1_rebuilds_on_a_spec_change_and_leaves_others(tmp_path):
    d = tmp_path / "unitree_g1"
    d.mkdir()
    shutil.copy(BASE, d / "g1.xml")
    (d / "assets").symlink_to(MENAGERIE / "assets", target_is_directory=True)
    spec = tmp_path / "gripper_yam.json"
    spec.write_text(json.dumps(SPEC))
    out = d / robot_model.MODEL_NAME
    assert robot_model.ensure(out, spec) == out and out.exists()
    assert out.stat().st_mode & 0o777 == 0o644  # the jailed agent, another user, loads it too
    first = out.stat().st_mtime_ns
    robot_model.ensure(out, spec)
    assert out.stat().st_mtime_ns == first  # current: not rewritten
    changed = {**SPEC, "grip_m": 0.18}
    spec.write_text(json.dumps(changed))
    robot_model.ensure(out, spec)
    assert robot_model.model_spec_hash(out) == robot_model.spec_hash(changed)
    assert '<site name="right_grip" pos="0.18 0 0"' in out.read_text()
    assert out.stat().st_mode & 0o777 == 0o644
    other = d / "g1.xml"
    before = other.read_text()
    assert robot_model.ensure(other, spec) == other and other.read_text() == before
    # no temp files left behind
    assert sorted(p.name for p in d.iterdir()) == ["assets", "g1.xml", "g1_with_yam.xml"]


@needs_base
def test_a_read_only_tree_keeps_what_is_there_and_says_so(tmp_path, capsys):
    d = tmp_path / "unitree_g1"
    d.mkdir()
    shutil.copy(BASE, d / "g1.xml")
    out = d / robot_model.MODEL_NAME
    spec = tmp_path / "gripper_yam.json"
    spec.write_text(json.dumps({**SPEC, "grip_m": 0.19}))
    out.write_text("<mujoco/>\n")  # stale
    os.chmod(d, 0o555)
    try:
        assert robot_model.ensure(out, spec) == out
    finally:
        os.chmod(d, 0o755)
    assert out.read_text() == "<mujoco/>\n"
    assert "could not rebuild" in capsys.readouterr().err


def test_relative_model_paths_mean_the_repository_not_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert robot_model.resolve(robot_model.MODEL) == REPO / robot_model.MODEL
    assert robot_model.resolve(tmp_path / "x.xml") == tmp_path / "x.xml"
    if BASE.exists():
        assert robot_model.ensure(robot_model.MODEL) == MODEL and MODEL.exists()
        pytest.importorskip("mujoco")
        assert ub._load(ub.DEFAULT_MODEL)["path"] == str(MODEL)  # from another cwd


# ---- fail closed: the model on disk must be the one this process's spec describes


@needs_base
def test_a_stale_model_that_cannot_be_rebuilt_is_refused_not_used(tmp_path):
    pytest.importorskip("mujoco")
    d = tmp_path / "unitree_g1"
    d.mkdir()
    shutil.copy(BASE, d / "g1.xml")
    (d / "assets").symlink_to(MENAGERIE / "assets", target_is_directory=True)
    out = d / robot_model.MODEL_NAME
    out.write_text(robot_model.build_xml(d / "g1.xml", {**SPEC, "grip_m": 0.15}))  # another spec
    os.chmod(d, 0o555)  # the jail's view: it cannot rebuild
    try:
        with pytest.raises(ub.TrajectoryError, match="built from gripper spec .* restart"):
            ub._load(out)
        with pytest.raises(ub.TrajectoryError, match="cannot check this motion"):
            ub.validate({"t": [0.0, 1.0], "q": [list(ub.SONIC_IDLE)] * 2}, out)
    finally:
        os.chmod(d, 0o755)
    # once it can be rebuilt it is, from the spec this process runs on, and loads
    assert ub._load(out)["path"] == str(out)
    assert robot_model.model_spec_hash(out) == ub._SPEC_HASH


@needs_base
def test_a_rebuilt_file_is_compiled_anew_not_served_from_the_cache(tmp_path):
    mj = pytest.importorskip("mujoco")
    d = tmp_path / "m"
    d.mkdir()
    (d / "assets").symlink_to(MENAGERIE / "assets", target_is_directory=True)
    f = d / "robot.xml"
    f.write_text(robot_model.build_xml(BASE, SPEC))
    first = ub._load(f)
    gid = mj.mj_name2id(first["m"], mj.mjtObj.mjOBJ_GEOM, "right_gripper_jaws")
    assert first["m"].geom_size[gid][0] == pytest.approx(0.0335)
    wider = {**SPEC, "boxes": [{**b, "half": [0.05, *b["half"][1:]]} if b["name"] == "jaws" else b
                               for b in SPEC["boxes"]]}
    f.write_text(robot_model.build_xml(BASE, wider))
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 1_000_000))
    again = ub._load(f)
    assert again is not first and again["m"].geom_size[gid][0] == pytest.approx(0.05)
    scene = [{"name": "cup", "center": [0.4, -0.2, 1.0], "size": [0.05, 0.05, 0.05]}]
    assert ub.scene_model(f, scene)["stamp"] == again["stamp"]  # the scene cache follows it


# ---- the compiled model (mujoco)


@pytest.fixture(scope="module")
def mj():
    return pytest.importorskip("mujoco")


@needs_base
def test_the_yam_model_is_g1_plus_rigid_grippers(mj):
    robot_model.ensure(MODEL)
    g1 = mj.MjModel.from_xml_path(str(BASE))
    yam = mj.MjModel.from_xml_path(str(MODEL))
    assert (yam.nq, yam.nv, yam.njnt) == (g1.nq, g1.nv, g1.njnt)
    assert np.array_equal(yam.key_qpos, g1.key_qpos)
    for side in ("left", "right"):
        b = mj.mj_name2id(yam, mj.mjtObj.mjOBJ_BODY, f"{side}_gripper")
        assert b > 0 and yam.body_parentid[b] == mj.mj_name2id(
            yam, mj.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
        n_col = sum(1 for g in range(yam.ngeom) if yam.geom_bodyid[g] == b and yam.geom_contype[g])
        assert n_col == len(SPEC["boxes"]) + len(SPEC["cylinders"])


@needs_base
def test_the_wrists_are_menageries_and_the_grip_point_is_the_site(mj):
    rng = np.random.default_rng(7)
    for _ in range(50):
        q = np.asarray(ub.SONIC_IDLE) + rng.uniform(-0.8, 0.8, 17)
        a = ub.hand_positions(q, BASE)
        b = ub.hand_positions(q, MODEL)
        assert a["left"] == b["left"] and a["right"] == b["right"]
        mc = ub._scratch(ub._load(MODEL))
        ub._set_upper(mc, q)
        for side in ("left", "right"):
            s = mj.mj_name2id(mc["m"], mj.mjtObj.mjOBJ_SITE, f"{side}_grip")
            site = mc["d"].site_xpos[s] - np.array([0, 0, mc["z0"]])
            assert np.allclose(b[f"{side}_grip"], site, atol=1e-4)


@needs_base
def test_the_floor_is_still_the_soles(mj):
    assert ub._load(MODEL)["z0"] == pytest.approx(ub._load(BASE)["z0"], abs=1e-9)


@needs_base
def test_every_shipped_motion_validates_with_the_grippers(mj):
    for name, path in sorted(ub.list_motions().items()):
        mot = json.loads(Path(path).read_text())
        rep = ub.validate({"t": mot["t"], "q": mot["q"]}, MODEL, q_now=mot["q"][0])
        assert rep["ok"], name


@needs_base
def test_no_shake_eases_the_arms_out_because_the_hips_hit_the_grippers(mj):
    mot = ub.load_motion("no_shake")
    q0 = mot["q"][0]
    # the old shake (arms at rest the whole time) drives the left hip into its gripper
    k = ub.UPPER_BODY_JOINTS.index("waist_yaw_joint")
    at_rest = [list(q0) for _ in mot["q"]]
    for row, src in zip(at_rest, mot["q"]):
        row[k] = src[k]
    with pytest.raises(ub.TrajectoryError, match="hip_roll_link touches left_gripper"):
        ub.validate({"t": mot["t"], "q": at_rest}, MODEL, q_now=q0)
    roll = ub.UPPER_BODY_JOINTS.index("left_shoulder_roll_joint")
    assert max(r[roll] for r in mot["q"]) == pytest.approx(q0[roll] + 0.12, abs=1e-3)


def _width(q17) -> float:
    mc = ub._scratch(ub._load(MODEL))
    ub._set_upper(mc, q17)
    m, d = mc["m"], mc["d"]
    P = np.concatenate([ub.geom_points(m, d, g) for g in range(m.ngeom) if m.geom_bodyid[g]])
    return float(P[:, 1].max() - P[:, 1].min())


@needs_base
def test_the_published_widths_are_what_the_model_measures(mj):
    """refs/robot.md, envelope.json and poses.json against the compiled model, not each other."""
    rest = _width(ub.SONIC_IDLE)
    walking = _width(ub.NEUTRAL)  # the pose the drive pins while walking
    rolled = list(ub.NEUTRAL)
    rolled[ub.UPPER_BODY_JOINTS.index("left_wrist_roll_joint")] = 1.57
    rolled[ub.UPPER_BODY_JOINTS.index("right_wrist_roll_joint")] = -1.57
    env = json.loads((REPO / "refs/robot/envelope.json").read_text())
    assert env["model"] == robot_model.MODEL and env["standing"]["arms"] == "SONIC_IDLE"
    assert env["standing"]["full_width_y_m"] == pytest.approx(rest, abs=0.001)
    poses = json.loads((REPO / "refs/robot/poses/poses.json").read_text())
    assert poses["neutral"]["span_m"] == pytest.approx(walking, abs=0.006)
    text = (REPO / "refs/robot.md").read_text()
    assert f"| {rest:.2f} |" in text and f"| {walking:.2f} |" in text
    assert f"**{walking:.2f} m**" in text
    assert f"{_width(rolled):.2f} m across in the MuJoCo model" in text
    assert ub.validate({"t": [0.0, 3.0], "q": [list(ub.NEUTRAL), rolled]}, MODEL,
                       q_now=list(ub.NEUTRAL))["ok"]


@needs_base
def test_something_between_the_jaws_is_a_collision_unless_it_is_the_grip(mj):
    """Review (Codex): with the jaws modelled open, a thing in the gap passed the
    validator and closing jaws would hit it. The jaws are one box now: it collides, and marking it
    touch=true (it is what the grip meets) reports the meeting instead."""
    grip = ub.hand_positions(ub.NEUTRAL, MODEL)["right_grip"]
    thing = {"name": "bag", "center": grip, "size": [0.015, 0.015, 0.015]}
    hold = {"t": [0.0, 1.0], "q": [list(ub.NEUTRAL)] * 2}
    with pytest.raises(ub.TrajectoryError, match="right_gripper hits bag"):
        ub.validate(hold, MODEL, q_now=list(ub.NEUTRAL), scene=[thing])
    rep = ub.validate(hold, MODEL, q_now=list(ub.NEUTRAL), scene=[{**thing, "touch": True}])
    assert rep["scene"][0]["first_touch_s"] == 0.0


@needs_base
def test_an_old_skill_reading_a_hand_key_is_told_the_new_one(mj):
    pos = ub.hand_positions(ub.SONIC_IDLE, MODEL)
    with pytest.raises(KeyError, match="'right_fingers' is not a key of the YAM gripper.*'right_grip'"):
        pos["right_fingers"]
    fr = ub.hand_frames(ub.SONIC_IDLE, MODEL)["left"]
    with pytest.raises(KeyError, match="'palm' is not a key of the YAM gripper.*'jaw'"):
        fr["palm"]
    with pytest.raises(KeyError, match="'fingertip' is not a key of the YAM gripper.*'tip'"):
        fr["fingertip"]
    with pytest.raises(KeyError, match="elbow"):
        pos["elbow"]  # any other missing key is a plain KeyError
    assert json.loads(json.dumps(pos)) == pos and pos.get("right_fingers") is None
