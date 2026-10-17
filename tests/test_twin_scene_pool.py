"""The twin's scene is a pool the agent edits at run time: slots, frames, physics
parameters, parking, readback; the world generator ships the pool with the fixture pre-placed."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

REPO = Path(__file__).resolve().parents[1]


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load("scripts/g1/twin_box_scene.py", "twin_box_scene_adr114")
ts = _load("backends/g1_real/sonic/twin_scene.py", "twin_scene_adr114")

# a stand-in for upstream's scene_43dof.xml: a floor and a free "pelvis" as the FIRST joint
STUB_BASE = """<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint name="root"/>
      <geom name="pelvis_geom" type="box" size="0.1 0.1 0.1" mass="10"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def world(tmp_path):
    (tmp_path / "scene_43dof.xml").write_text(STUB_BASE)
    args = (
        gen.TABLE_CENTER,
        gen.TABLE_SIZE,
        gen.CARTON_CENTER,
        gen.CARTON_SIZE,
        gen.CARTON_MASS_KG,
        gen.CARTON_FRICTION,
    )
    out = tmp_path / "asena_twin_box.xml"
    out.write_text(gen.render_xml(*args))
    meta = {"objects": gen.meta_objects(*args)}
    (tmp_path / "asena_twin_box.xml.meta.json").write_text(json.dumps(meta))
    m = mujoco.MjModel.from_xml_path(str(out))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, meta


def test_world_ships_the_pool_with_the_fixture_pre_placed(world):
    m, d, meta = world
    assert m.nmocap == gen.N_STATIC
    assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE, "robot root first (upstream's fall check)"
    sc = ts.TwinScene(m, d, meta)
    assert sc.static_slots == [f"static_{k}" for k in range(8)]
    assert sc.free_slots == [f"free_{k}" for k in range(8)]
    assert set(sc.objects) == {"table", "carton"}
    carton = sc.get_one("carton")
    assert carton["slot"] == "free_0" and carton["mass_kg"] == 1.0 and not carton["fixed"]
    assert carton["center_world"][2] == pytest.approx(gen.CARTON_CENTER[2], abs=1e-3)
    # parked slots: statics have collisions off, frees sit far away on the floor
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "static_3_geom")
    assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "free_5")
    assert d.xpos[b][0] > 30


def test_set_places_fixed_and_free_objects_in_the_body_frame(world):
    m, d, meta = world
    sc = ts.TwinScene(m, d, meta)
    # turn the robot 90° left, 1 m along +y; body (1, 0) must land at world (1, 2)
    d.qpos[0:3] = [1.0, 1.0, 0.8]
    d.qpos[3:7] = ts.yaw_quat(math.pi / 2)
    mujoco.mj_forward(m, d)
    placed = sc.set(
        [
            {"name": "shelf", "center": [1.0, 0.0, 0.5], "size": [0.4, 0.8, 1.0], "fixed": True},
            {
                "name": "box2",
                "center": [0.6, 0.2, 1.2],
                "size": [0.2, 0.3, 0.4],
                "mass_kg": 2.0,
                "yaw_deg": 10.0,
            },
        ],
        replace=False,
    )
    assert [p["slot"] for p in placed] == ["static_1", "free_1"]
    shelf = sc.get_one("shelf")
    assert shelf["center_world"][:2] == pytest.approx([1.0, 2.0], abs=1e-6)
    sb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "static_1")
    assert list(m.body_pos[sb][:2]) == pytest.approx([1.0, 2.0], abs=1e-6), "model pose too"
    assert shelf["center_body"][:2] == pytest.approx([1.0, 0.0], abs=1e-6)
    assert list(d.qpos[0:3]) == [1.0, 1.0, 0.8], (
        "an edit never moves the robot (mj_setConst on scratch data)"
    )
    box2 = sc.get_one("box2")
    assert box2["yaw_deg_world"] == pytest.approx(100.0, abs=1e-6)
    assert box2["yaw_deg_body"] == pytest.approx(10.0, abs=1e-6)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "free_1")
    g = m.body_geomadr[b]
    assert m.body_mass[b] == 2.0
    assert list(m.geom_size[g]) == pytest.approx([0.1, 0.15, 0.2])
    assert list(m.body_inertia[b]) == pytest.approx(ts.box_inertia(2.0, [0.2, 0.3, 0.4]))
    sg = m.body_geomadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "static_1")]
    assert (m.geom_contype[sg], m.geom_conaffinity[sg]) == ts.STATIC_COLL
    assert sc.get()["pool_free"] == {"static": 6, "free": 6}
    # a loop that resets data from the model keeps the placement (mocap_pos <- body_pos)
    mujoco.mj_resetData(m, d)
    assert list(d.mocap_pos[m.body_mocapid[sb]][:2]) == pytest.approx([1.0, 2.0], abs=1e-6)


def test_move_remove_clear_reset_and_the_pool_limit(world):
    m, d, meta = world
    sc = ts.TwinScene(m, d, meta)
    moved = sc.move("carton", center=[0.9, 0.0, 1.2], frame="world")
    assert moved["center_world"][:2] == pytest.approx([0.9, 0.0])
    assert sc.remove("carton")["slot"] == "free_0"
    with pytest.raises(KeyError):
        sc.get_one("carton")
    # the parked slot is far away again and tiny
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "free_0")
    mujoco.mj_forward(m, d)
    assert d.xpos[b][0] >= 30
    assert sc.clear() == 1  # the table
    assert sc.get()["objects"] == []
    placed = sc.reset()
    assert {p["name"] for p in placed} == {"table", "carton"}
    assert sc.get_one("carton")["center_world"] == pytest.approx(list(gen.CARTON_CENTER), abs=1e-6)
    # nine free objects do not fit in eight slots
    sc.clear()
    objs = [{"name": f"o{i}", "center": [1 + i, 0, 0.5], "size": [0.1, 0.1, 0.1]} for i in range(9)]
    with pytest.raises(ValueError, match="no free slot"):
        sc.set(objs)


def test_physics_a_placed_carton_settles_on_a_placed_table(world):
    m, d, meta = world
    sc = ts.TwinScene(m, d, meta)
    sc.set(
        [
            {
                "name": "desk",
                "center": [1.0, 0.0, 0.4],
                "size": [0.6, 0.6, 0.8],
                "fixed": True,
                "frame": "world",
            },
            {
                "name": "parcel",
                "center": [1.0, 0.0, 0.95],
                "size": [0.2, 0.2, 0.2],
                "mass_kg": 1.5,
                "frame": "world",
            },
        ]
    )
    for _ in range(400):  # 2 s at the default 5 ms
        mujoco.mj_step(m, d)
    parcel = sc.get_one("parcel")
    assert parcel["center_world"][2] == pytest.approx(0.8 + 0.1, abs=0.01), "rests on the desk top"
    assert sc.get_one("desk")["center_world"] == pytest.approx([1.0, 0.0, 0.4], abs=1e-9), (
        "mocap: unmoved"
    )


def test_generator_meta_and_check_shape():
    args = (
        gen.TABLE_CENTER,
        gen.TABLE_SIZE,
        gen.CARTON_CENTER,
        gen.CARTON_SIZE,
        gen.CARTON_MASS_KG,
        gen.CARTON_FRICTION,
    )
    objs = gen.meta_objects(*args)
    assert [o["slot"] for o in objs] == ["static_0", "free_0"]
    assert objs[1]["mass_kg"] == 1.0 and objs[0]["fixed"] and not objs[1]["fixed"]
    assert gen.PARK_X == ts.PARK_X
    xml = gen.render_xml(*args)
    assert xml.count("<freejoint") == gen.N_FREE and xml.count('mocap="true"') == gen.N_STATIC
