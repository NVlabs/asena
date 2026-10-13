"""The twin lane: served only where a twin is configured, reaches the twin drive and
the sim loop only, rehearsals need a standing, armed twin, and the readbacks read like a scene."""

from __future__ import annotations

import asyncio

import pytest

from capra.device import twin as tw
from capra.device.config import DeviceConfig
from capra.device.server import build_toolbox, tool_names
from capra.device.tools import LANE_TOOLS, TWIN_TOOLS


def _cfg(**kw) -> DeviceConfig:
    base = dict(toolset="raw", lidar_wire="", body_wire="", camera_wire="", events_pub="")
    base.update(kw)
    return DeviceConfig(**base)


def test_twin_tools_appear_only_with_a_configured_twin(monkeypatch):
    monkeypatch.setattr(tw.TwinLane, "__init__", lambda self, d, s, b="": None)
    plain = build_toolbox(_cfg())
    assert not (TWIN_TOOLS & set(tool_names(plain))), (
        "no twin, no twin tools — the raw arm as measured"
    )
    assert plain.toolset_name == "raw"
    with_twin = build_toolbox(
        _cfg(twin_drive="tcp://127.0.0.1:5662", twin_socket="ipc:///tmp/x.sock")
    )
    assert TWIN_TOOLS <= set(tool_names(with_twin))
    assert with_twin.toolset_name == "raw+twin"
    assert TWIN_TOOLS <= LANE_TOOLS, "lane-gated: absent, not refused, where the lane is off"
    # a twin rides the raw toolset only: no other label is served, twin or not
    with pytest.raises(ValueError):
        build_toolbox(
            _cfg(toolset="full", twin_drive="tcp://127.0.0.1:5662", twin_socket="ipc:///tmp/x")
        )


def test_scene_texts_and_validator_scene():
    scene = {
        "objects": [
            {
                "name": "table",
                "fixed": True,
                "size": [0.6, 0.8, 0.805],
                "mass_kg": 0.0,
                "center_body": [0.94, -0.075, 0.403],
                "center_world": [0.94, -0.075, 0.403],
                "yaw_deg_body": 0.0,
                "quat": [1, 0, 0, 0],
            },
            {
                "name": "carton",
                "fixed": False,
                "size": [0.14, 0.27, 0.67],
                "mass_kg": 1.0,
                "center_body": [0.71, -0.075, 1.14],
                "center_world": [0.71, -0.075, 1.14],
                "yaw_deg_body": 0.0,
                "quat": [1, 0, 0, 0],
            },
        ],
        "robot": {"position": [0.0, 0.0, 0.79], "yaw_deg": 0.0},
        "pool_free": {"static": 7, "free": 7},
    }
    txt = tw.scene_text(scene)
    assert (
        "table: fixed" in txt
        and "carton: free, 1 kg" in txt
        and "slots free: 7 fixed, 7 movable" in txt
    )
    v = tw.to_validator_scene(scene)
    assert v[0]["touch"] is False and v[1]["touch"] is True, "fixed: keep out; free: meant to meet"
    after = {
        "objects": [
            dict(scene["objects"][0]),
            {
                **scene["objects"][1],
                "center_world": [0.72, -0.07, 1.26],
                "quat": [0.9962, 0.0872, 0, 0],
            },
        ]
    }
    d = tw.scene_delta_text(scene, after)
    assert d.startswith("carton: rose 12.0 cm") and "tilt 10.0°" in d
    assert (
        tw.scene_delta_text(scene, scene) == "carton: stayed level 0.0 cm, slid 0.0 cm, tilt 0.0°"
    )
    assert tw.quat_tilt_deg([1, 0, 0, 0]) == 0.0


class _FakeEndpoint:
    def __init__(self, replies):
        self.replies, self.calls = replies, []

    async def acall(self, action, params=None, rcv_ms=None):
        self.calls.append((action, params or {}))
        r = self.replies.get(action)
        return r(params or {}) if callable(r) else (r or {"status": "error", "message": "no reply"})


def _lane(sim: dict, drive: dict) -> tw.TwinLane:
    lane = tw.TwinLane.__new__(tw.TwinLane)
    lane.sim, lane.drive, lane.tap = _FakeEndpoint(sim), _FakeEndpoint(drive), None
    lane._token = None
    return lane


def test_ready_names_the_persons_step():
    hanging = {"get_state": {"status": "ok", "dropped": False, "pelvis_z": 0.96}}
    standing = {"get_state": {"status": "ok", "dropped": True, "pelvis_z": 0.78}}
    disarmed = {"get_state": {"status": "ok", "armed": False, "sonic_started": False, "job": None}}
    armed = {"get_state": {"status": "ok", "armed": True, "sonic_started": True, "job": None}}
    busy = {
        "get_state": {"status": "ok", "armed": True, "sonic_started": True, "job": {"type": "x"}}
    }
    run = asyncio.run
    assert "not standing" in run(_lane(hanging, armed).ready())
    assert "groot-twin-arm" in run(_lane(standing, disarmed).ready())
    assert "still moving" in run(_lane(standing, busy).ready())
    assert run(_lane(standing, armed).ready()) is None
    assert "is the sim loop up" in run(_lane({}, armed).ready())
    moving = {
        "get_state": {
            "status": "ok",
            "armed": True,
            "sonic_started": True,
            "job": None,
            "odom": {"velocity": [0.3, 0.0, 0.0]},
        }
    }
    assert "still moving" in run(_lane(standing, moving).ready(settle_s=0.3))


def test_rehearsal_sends_to_the_twin_drive_and_reads_the_scene_back():
    scene0 = {
        "status": "ok",
        "objects": [
            {
                "name": "carton",
                "fixed": False,
                "size": [0.1] * 3,
                "center_world": [0.7, 0, 1.0],
                "quat": [1, 0, 0, 0],
            }
        ],
    }
    scene1 = {
        "status": "ok",
        "objects": [
            {
                "name": "carton",
                "fixed": False,
                "size": [0.1] * 3,
                "center_world": [0.7, 0, 1.15],
                "quat": [1, 0, 0, 0],
            }
        ],
    }
    scenes = iter([scene0, scene1])
    ticks = {"n": 0}

    def status(_p):
        ticks["n"] += 1
        # a job appears on the first poll and is gone by the third
        return {
            "status": "ok",
            "job": {"type": "upper_body"} if ticks["n"] < 3 else None,
            "last_result": {"result": "done"},
            "odom": {"position": [0, 0, 0.79], "yaw": 0.0},
        }

    lane = _lane(
        {"scene_get": lambda _p: next(scenes)},
        {"upper_body_traj": {"status": "ok", "accepted": {}}, "get_state": status},
    )
    res = asyncio.run(lane.rehearse_upper_body([[0.0] + [0.0] * 17, [1.0] + [0.1] * 17], True, 1.0))
    assert res["result"] == {"result": "done"}
    assert lane.drive.calls[0] == (
        "upper_body_traj",
        {"rows": [[0.0] + [0.0] * 17, [1.0] + [0.1] * 17], "hold": True, "tag": "twin_rehearsal"},
    )
    assert tw.scene_delta_text(res["scene_before"], res["scene_after"]).startswith(
        "carton: rose 15.0 cm"
    )
    refused = _lane(
        {"scene_get": scene0}, {"upper_body_traj": {"status": "error", "message": "not armed"}}
    )
    with pytest.raises(tw.TwinError, match="not armed"):
        asyncio.run(refused.rehearse_upper_body([[0.0] * 18, [1.0] * 18], False, 1.0))


def test_twin_tools_refuse_without_a_lane_and_never_name_the_real_drive():
    from capra.device.tools import Toolbox

    box = Toolbox.__new__(Toolbox)
    box.twin = None
    assert asyncio.run(Toolbox.twin_scene(box, [])).startswith(
        "REFUSED: this device serves no twin lane"
    )
    src = open(tw.__file__).read()
    assert "5562" not in src and "facade" not in src.lower(), (
        "the lane knows only the twin drive and the sim loop"
    )


def test_twin_view_is_a_lane_tool_and_the_sim_loop_png_is_a_png():
    import importlib.util

    assert "twin_view" in TWIN_TOOLS
    spec = importlib.util.spec_from_file_location(
        "sim_loop_png", "backends/g1_real/sonic/sim_loop.py"
    )
    sl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sl)
    np = pytest.importorskip("numpy")
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0] = (255, 0, 0)
    png = sl.png_bytes(rgb)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and b"IHDR" in png and b"IEND" in png
    try:
        import io

        from PIL import Image

        im = Image.open(io.BytesIO(png))
        assert im.size == (3, 2) and im.getpixel((0, 0)) == (255, 0, 0)
    except ImportError:
        pass
    assert set(sl.VIEWS) == {"third", "front", "side", "top", "head", "ego"}
