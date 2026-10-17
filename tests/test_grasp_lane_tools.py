"""The grasp lane as device tools — grasp_look, grasp_plan, grasp_post on the coding-agent arm
where a head camera and a gripper wire are configured; the helpers in asena/device/grasp_lane.py
(argv builders, the planner's lines, the stance hint, the poster's rebuild) and the planner's
one-corrections-file-per-hand rule."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "backends/g1_real/grasp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asena.device import grasp_lane as gl  # noqa: E402
from asena.device.config import DeviceConfig  # noqa: E402
from asena.device.server import build_toolbox, tool_names  # noqa: E402
from asena.device.tools import (  # noqa: E402
    GRASP_TOOLS,
    GRIP_TOOLS,
    HEAD_TOOLS,
    LANE_TOOLS,
    Toolbox,
)

RIGHT_WIRE = "tcp://127.0.0.1:5576"
LEFT_WIRE = "tcp://127.0.0.1:5578"


def _served(**kw) -> set:
    return set(tool_names(build_toolbox(DeviceConfig(events_pub="", **kw))))


# ---- the lane ---------------------------------------------------------------------------------


def test_the_grasp_tools_ride_the_rawnav_arm_with_a_camera_and_a_gripper():
    assert GRASP_TOOLS == {"grasp_look", "grasp_plan", "grasp_post"} and GRASP_TOOLS <= LANE_TOOLS
    for name in GRASP_TOOLS:
        assert asyncio.iscoroutinefunction(getattr(Toolbox, name, None)), name
    raw = _served(toolset="raw")
    assert GRASP_TOOLS <= raw and HEAD_TOOLS <= raw and GRIP_TOOLS <= raw
    # no camera: no look to plan from; no gripper wire at all: no close — the lane is absent
    assert not _served(toolset="raw", oak_wire="") & GRASP_TOOLS
    assert not _served(toolset="raw", gripper_wires={}) & GRASP_TOOLS
    # the left wire alone serves it (and the gripper tool)
    left_only = _served(toolset="raw", gripper_wires={"left": LEFT_WIRE})
    assert GRASP_TOOLS <= left_only and GRIP_TOOLS <= left_only


def test_the_tools_refuse_off_the_lane():
    # no head camera configured: the grasp lane is off, and a direct call says so
    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw", oak_wire=""))
    assert not GRASP_TOOLS & box.lanes
    for name, kw in (
        ("grasp_look", {}),
        ("grasp_plan", {"look": "x", "point_uv": [1, 2]}),
        ("grasp_post", {"plan": "x.json"}),
    ):
        out = asyncio.run(getattr(box, name)(**kw))
        assert out.startswith("REFUSED: the grasp tools ride the coding-agent arm"), (name, out)


# ---- the helpers --------------------------------------------------------------------------------


def test_names_points_edges_and_paths_are_checked():
    assert gl.safe_name("can_221530", "look") == "can_221530"
    for bad in ("", "../x", "a b", "x" * 70):
        with pytest.raises(gl.LaneError):
            gl.safe_name(bad, "look")
    assert gl.check_point([725, 274.4]) == (725.0, 274.4)
    for bad in ([1], "725,274", [float("nan"), 1], [-1, 5], [5000, 5]):
        with pytest.raises(gl.LaneError):
            gl.check_point(bad)
    assert gl.check_edge("") == "" and gl.check_edge("0.126,0.532") == "0.126,0.532"
    for bad in ("0.1", "a,b", "5,0.5", "0.1,3.0"):
        with pytest.raises(gl.LaneError):
            gl.check_edge(bad)
    root = Path("/srv/asena_agent/scratch")
    inside = gl.under(root / "grasp/can_plan/can_plan.json", gl.scratch_dir(root))
    assert inside.name == "can_plan.json"
    with pytest.raises(gl.LaneError):
        gl.under(root / "grasp/../../etc/passwd", gl.scratch_dir(root))


def test_argv_carries_both_hands_corrections_and_the_edge():
    argv = gl.plan_argv("py", Path("/s/grasp"), "can_1", (725, 274), "can", "auto", "0.1,0.4")
    assert argv[:3] == ["py", str(gl.GRASP_DIR / "grasp_plan.py"), "can_1"]
    assert argv[argv.index("--point") + 1] == "725,274" and "--generator" in argv
    assert argv[argv.index("--side") + 1] == "auto" and argv[-1] == "--edge=0.1,0.4"
    assert argv.count("--corrections") == 2
    assert gl.look_argv("py", Path("/s/grasp/can_1"), "http://127.0.0.1:5580")[1].endswith(
        "grab_look.py"
    )


def test_the_planners_lines_are_condensed_in_order():
    out = gl.summarize(
        "[1/7 look] stuff\n[2/7 mask] SAM ok\n  chatter\n[3/7 cloud] can: 72 x 55 x 122 mm\n"
        "[5/7 chains] 35 candidates: 1 valid\n      #1 merit 1.69 | side pinch\n      note: x\n"
        "[7/7 plan] wrote p.json\n" + "y" * 600
    )
    heads = ["[2/7 mask", "[3/7 clou", "[5/7 chai", "#1 merit ", "note: x", "[7/7 plan"]
    assert [s[:9] for s in out] == heads
    assert all(len(s) <= 420 for s in out)


def test_standing_and_the_stance_hint():
    q = [0.0] * 29
    q[3] = q[9] = 0.17
    q[14] = 0.14
    ok, text = gl.standing({"q": q})
    assert ok and "standing" in text
    q[3] = 0.6
    assert gl.standing({"q": q})[0] is False
    assert gl.standing({})[0] is False
    hint = gl.stance_hint(np.array([0.52, -0.03, 0.2]), "right")
    assert "0.52 m ahead" in hint and "+0.05 m forward" in hint and "+0.07 m to the left" in hint
    assert gl.stance_hint(np.array([0.52, -0.03, 0.2]), "auto").count("hand a step") == 2
    assert gl.stance_hint(None, "right") == ""


def test_run_planner_refuses_before_running_anything(tmp_path):
    with pytest.raises(gl.LaneError, match="grasp_look first"):
        gl.run_planner("py", tmp_path, "nolook", [1, 2], "can")
    gl.scratch_dir(tmp_path).mkdir(parents=True)
    (gl.scratch_dir(tmp_path) / "look1_rgb.jpg").write_bytes(b"x")
    with pytest.raises(gl.LaneError, match="side must be"):
        gl.run_planner("py", tmp_path, "look1", [1, 2], "can", side="both")
    with pytest.raises(gl.LaneError, match="point_uv"):
        gl.run_planner("py", tmp_path, "look1", "1,2", "can")


def test_post_params_applies_the_posters_waist_rule(tmp_path, monkeypatch):
    import grasp_post as gpost

    q0 = [0.1] * 17
    plan = {"q0": q0, "look": "x", "object": {}, "object_cloud": [], "stages": {}}
    path = tmp_path / "p.json"
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(gpost, "look_fault", lambda p: None)
    monkeypatch.setattr(gpost, "build", lambda p, q, m: ({"stages": [1]}, ["built"]))
    turned = list(q0)
    turned[0] += 0.06  # the waist yaw moved more than WAIST_REFUSE_RAD
    with pytest.raises(gl.LaneError, match="waist has moved"):
        gl.post_params(path, turned, "chain")
    params, lines = gl.post_params(path, q0, "chain")
    assert params == {"stages": [1]} and lines[-1] == "built" and "at most 0.000 rad" in lines[0]
    with pytest.raises(gl.LaneError, match="mode must be"):
        gl.post_params(path, q0, "hold")
    with pytest.raises(gl.LaneError, match="17 upper-body"):
        gl.post_params(path, q0[:5], "chain")


# ---- the planner: one corrections file per hand -------------------------------------------------


def test_the_planner_takes_one_corrections_file_per_hand(tmp_path):
    import grasp_plan as gp

    right = tmp_path / "r.json"
    left = tmp_path / "l.json"
    right.write_text(json.dumps({"hand_offsets": {"enabled": True, "default": [0, 0, -0.04]}}))
    left.write_text(
        json.dumps({"side": "left", "hand_offsets": {"enabled": True, "default": [0, 0.01, -0.05]}})
    )
    args = ["look", "--mask", "m.png", "--name", "x"]
    assert gp.parse(args)[0].corrections is None  # the default file, resolved by choose_corrections
    a, _ = gp.parse(args + ["--corrections", str(right), "--corrections", str(left)])
    assert a.corrections == [str(right), str(left)]
    doc, path, note = gp.choose_corrections(a.corrections, "left")
    assert path == str(left) and doc["hand_offsets"]["enabled"] and note is None
    doc, path, note = gp.choose_corrections(a.corrections, "right")
    assert path == str(right) and doc["hand_offsets"]["default"] == [0, 0, -0.04] and note is None
    doc, path, note = gp.choose_corrections([str(right)], "left")  # none for the left
    assert doc["hand_offsets"]["enabled"] is False and "LEFT hand" in note and "r.json" in note
    doc, path, note = gp.choose_corrections(None, "right")
    assert Path(path).name == "grasp_corrections.json" and note is None
