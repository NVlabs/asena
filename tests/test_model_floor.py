"""The solver's floor is the lowest point of the model's COLLISION geometry at the standing
keyframe — on the soles — not the bottom of a bounding sphere, which put the Menagerie G1's floor
0.108 m under its feet. Hand targets, scene boxes and hand_positions all measure z from it, so a
height from the lidar, the twin or a tape measure means the same thing to the solver. The shipped
gestures and motions were converted by exactly that shift and still regenerate to the same
joints."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
REPO = Path(__file__).resolve().parents[1]
from asena.device import upper_body as ub  # noqa: E402

MODEL = REPO / ub.DEFAULT_MODEL
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="Menagerie G1 model not fetched")
#: the Mid-360's origin on torso_link (backends/g1_mujoco/assets/robots/g1/g1.urdf, mid360_joint)
MID360_ON_TORSO = np.array([0.0002835, 0.00003, 0.41618])
LIDAR_MEASURED_M = 1.23  # refs/sensors.md: above the floor, the robot standing


def _model(body_xml: str, asset_xml: str = "") -> tuple:
    m = mujoco.MjModel.from_xml_string(
        f"<mujoco><asset>{asset_xml}</asset><worldbody>{body_xml}</worldbody></mujoco>"
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _rbound_floor(m, d) -> float:
    """The floor as an earlier upper_body computed it: the lowest bounding sphere."""
    return min(float(d.geom_xpos[g][2] - m.geom_rbound[g]) for g in range(m.ngeom))


SOLE_MESH = (
    '<mesh name="sole" vertex="-0.1 -0.03 0  0.1 -0.03 0  0.1 0.03 0  -0.1 0.03 0 '
    '-0.1 -0.03 0.02  0.1 -0.03 0.02  0.1 0.03 0.02  -0.1 0.03 0.02"/>'
)
TWO_FEET = """
<body name="pelvis" pos="0 0 0.8">
  <freejoint/>
  <geom type="capsule" size="0.05 0.1"/>
  <body name="left_foot" pos="0 0.1 -0.79"><geom type="box" size="0.10 0.03 0.01"/></body>
  <body name="right_ankle_roll_link" pos="0 -0.1 -0.8"><geom type="mesh" mesh="sole"/></body>
  {extra}
</body>
"""


def test_a_flat_box_foot_and_a_mesh_foot_stand_on_z_zero():
    m, d = _model(TWO_FEET.format(extra=""), SOLE_MESH)
    assert abs(ub.model_floor_z(m, d)) < 1e-6
    # the bounding-sphere floor this replaces sat ~9.5 cm under these soles
    assert _rbound_floor(m, d) == pytest.approx(-0.095, abs=0.001)


def test_only_collision_geometry_sets_the_floor_and_it_must_be_a_foot():
    visual = (
        '<body name="left_hand"><geom type="sphere" size="0.03" pos="0 0.3 -0.85" '
        'contype="0" conaffinity="0"/></body>'
    )
    m, d = _model(TWO_FEET.format(extra=visual), SOLE_MESH)
    assert abs(ub.model_floor_z(m, d)) < 1e-6  # a visual-only part below the soles is ignored
    cable = '<body name="gripper_cable"><geom type="sphere" size="0.03" pos="0 0.3 -0.85"/></body>'
    m, d = _model(TWO_FEET.format(extra=cable), SOLE_MESH)
    with pytest.raises(ub.TrajectoryError, match="gripper_cable, not a foot"):
        ub.model_floor_z(m, d)


def _tilted(geom: str, deg: float) -> str:
    return (
        f'<body name="foot" pos="0 0 0.5" euler="{deg} 0 0"><geom {geom}/></body>'
        '<body name="head" pos="0 0 1.5"><geom type="sphere" size="0.1"/></body>'
    )


@pytest.mark.parametrize(
    "geom, lowest",
    [
        ('type="sphere" size="0.05"', 0.5 - 0.05),
        ('type="capsule" size="0.04 0.1"', 0.5 - 0.1 * math.cos(math.radians(30)) - 0.04),
        (
            'type="cylinder" size="0.04 0.1"',
            0.5 - 0.1 * math.cos(math.radians(30)) - 0.04 * math.sin(math.radians(30)),
        ),
        (
            'type="ellipsoid" size="0.03 0.05 0.1"',
            0.5 - math.hypot(0.05 * math.sin(math.radians(30)), 0.1 * math.cos(math.radians(30))),
        ),
        (
            'type="box" size="0.03 0.05 0.1"',
            0.5 - 0.05 * math.sin(math.radians(30)) - 0.1 * math.cos(math.radians(30)),
        ),
    ],
)
def test_each_primitive_contributes_its_exact_lowest_point(geom, lowest):
    m, d = _model(_tilted(geom, 30.0))
    assert ub.model_floor_z(m, d) == pytest.approx(lowest, abs=1e-9)


@needs_model
def test_the_g1_floor_is_its_soles_and_the_envelope_agrees():
    z0 = ub._load(MODEL)["z0"]
    assert z0 == pytest.approx(-0.0019, abs=0.001)
    env = json.loads((REPO / "refs/robot/envelope.json").read_text())
    assert z0 == pytest.approx(env["standing"]["floor_z_m"], abs=0.003)


@needs_model
def test_measure_robot_reproduces_the_envelope():
    out = subprocess.run(
        [sys.executable, str(REPO / "scripts/coding_agent/measure_robot.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.rstrip("\n") == (REPO / "refs/robot/envelope.json").read_text().rstrip("\n")


def _sole_z(mc) -> float:
    """The feet's lowest collision point, found without upper_body's floor."""
    m, d = mc["m"], mc["d"]
    low = []
    for g in range(m.ngeom):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if "ankle" in body and (m.geom_contype[g] or m.geom_conaffinity[g]):
            low.append(float(ub.geom_points(m, d, g)[:, 2].min()))
    return min(low)


def _box_bottom(scene: list[dict], name: str) -> tuple[float, float]:
    mc = ub.scene_model(MODEL, scene)
    g = mujoco.mj_name2id(mc["m"], mujoco.mjtObj.mjOBJ_GEOM, f"scene:{name}")
    return float(mc["d"].geom_xpos[g][2] - mc["m"].geom_size[g][2]), _sole_z(mc)


@needs_model
def test_a_box_standing_on_the_floor_has_its_bottom_on_the_soles():
    bottom, sole = _box_bottom(
        [{"name": "desk", "center": [0.7, 0.0, 0.375], "size": [0.6, 0.8, 0.75]}], "desk"
    )
    assert bottom == pytest.approx(sole, abs=0.001)


@needs_model
def test_a_twin_object_reaches_the_validator_at_its_height_above_the_soles():
    from asena.device.twin import to_validator_scene

    twin = {
        "objects": [
            {
                "name": "table",
                "center_body": [0.7, 0.0, 0.375],
                "center_world": [2.7, 1.0, 0.375],
                "size": [0.6, 0.8, 0.75],
                "fixed": True,
            }
        ]
    }
    bottom, sole = _box_bottom(to_validator_scene(twin), "table")
    assert bottom == pytest.approx(sole, abs=0.001)


@needs_model
def test_the_model_lidar_sits_within_the_stance_residual_of_the_measured_height():
    mc = ub._load(MODEL)
    b = mujoco.mj_name2id(mc["m"], mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    lidar = mc["d"].xpos[b] + mc["d"].xmat[b].reshape(3, 3) @ MID360_ON_TORSO
    # the model stands on straight legs; SONIC bends its knees a little (~2 cm, not modelled)
    assert float(lidar[2] - mc["z0"]) == pytest.approx(LIDAR_MEASURED_M, abs=0.03)


def _build(script: str, tmp: Path, **paths):
    spec = importlib.util.spec_from_file_location(
        Path(script).stem + "_adr117", REPO / "scripts/motion_library" / script
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k, v in paths.items():
        setattr(mod, k, v)
    return mod


@needs_model
def test_the_converted_targets_regenerate_the_shipped_motions(tmp_path, monkeypatch):
    """Every shipped motion with hand targets is rebuilt from them into a temp dir by its own
    builder: the joints match the committed file, so the targets are in the solver's frame."""
    monkeypatch.chdir(REPO)  # the builders use DEFAULT_MODEL, a repository-relative path
    shipped = tmp_path / "shipped"
    yesno = tmp_path / "yesno"
    shipped.mkdir()
    yesno.mkdir()
    gestures = tmp_path / "gestures.json"
    shutil.copy(REPO / "refs/robot/poses/gestures.json", gestures)
    _build("build_shipped_motions.py", tmp_path, OUT=shipped).main([])
    _build(
        "build_yesno_motions.py", tmp_path, OUT=yesno, GESTURES=gestures, README=yesno / "R.md"
    ).main(["--only", "yes_circle"])
    built_by = {
        "gestures.json + solve_hands": shipped,
        "build_yesno_motions.py + solve_hands": yesno,
    }
    checked = []
    for f in sorted((REPO / "refs/robot/motions").glob("*.json")):
        doc = json.loads(f.read_text())
        if not doc.get("targets_m"):
            continue
        new = json.loads((built_by[doc["source"]] / f.name).read_text())
        assert new["targets_m"] == doc["targets_m"], f.name
        assert np.allclose(new["t"], doc["t"], atol=2e-3), f.name
        dq = np.abs(np.asarray(new["q"]) - np.asarray(doc["q"])).max()
        assert dq < 1e-3, f"{f.name}: max |dq| {dq:.2e} rad"
        checked.append(f.stem)
    assert len(checked) == 7, checked


@needs_model
def test_the_gesture_catalogue_is_in_the_solver_frame():
    g = json.loads((REPO / "refs/robot/poses/gestures.json").read_text())
    for name, ent in g.items():
        if not isinstance(ent, dict) or "targets_m" not in ent:
            continue
        hands = ub.hand_positions(ent["q"], MODEL)
        for side, tgt in ent["targets_m"].items():
            assert np.linalg.norm(np.subtract(hands[side], tgt)) < 0.025 + 1e-3, (name, side)
        for key, xyz in ent["hands"].items():
            assert np.allclose(hands[key], xyz, atol=1e-3), (name, key)
