"""The raw arm and the tap-backed raw endpoints (coding-agent).

Raw sensors in, proposals out: the arm serves exactly seventeen tools (the
head camera's two only where an OAK wire is configured; the gripper
only where a gripper wire is; the grasp lane's three where both are), and /raw/scan|pose|body serve
the newest wire frames — converted to the agent's one map frame where a
frame is involved, and refused with a 503 (with the age) when the wire is
silent or stale.
"""

from __future__ import annotations

import io
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from asena.device.config import DeviceConfig  # noqa: E402
from asena.device.server import RAW_STALE_S, build_app, build_toolbox, tool_names  # noqa: E402
from asena.device.tap import WireTap  # noqa: E402

RAWNAV_TOOLS = {
    "pano",
    "state",
    "goto",
    "nudge",
    "halt",
    "say",
    "listen",
    "escalate",
    "upper_body",
    "observe",
    "walk",
    "head_look",
    "point_to_3d",
    "gripper",
    "grasp_look",
    "grasp_plan",
    "grasp_post",
}


def _box(**cfg_kw):
    box = build_toolbox(DeviceConfig(events_pub="", **cfg_kw))
    box.probe = FakeEndpoint({"get_state": {"status": "ok", "soc": 70}})
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    return box


def _client(box):
    from fastapi.testclient import TestClient as FTC

    return FTC(build_app(box), client=("127.0.0.1", 4242))


# ---- the arm


def test_rawnav_arm_serves_exactly_the_seventeen_and_nothing_derived():
    box = _box(toolset="raw")
    assert set(tool_names(box)) == RAWNAV_TOOLS
    assert box.toolset_name == "raw"


def test_the_head_tools_are_lane_tools_of_the_rawnav_arm_with_an_oak_wire():
    for name in ("head_look", "point_to_3d"):
        assert name in tool_names(build_toolbox(DeviceConfig(events_pub="", toolset="raw")))
        no_oak = build_toolbox(DeviceConfig(events_pub="", toolset="raw", oak_wire=""))
        assert name not in tool_names(no_oak)
    # no camera: no head tools, and no grasp lane either (its look needs the camera)
    assert set(tool_names(no_oak)) == RAWNAV_TOOLS - {"head_look", "point_to_3d",
                                                      "grasp_look", "grasp_plan", "grasp_post"}


def test_rawnav_experts_and_census_verbs_are_absent_not_refusing():
    c = _client(_box(toolset="raw"))
    for name in ("verify", "expert_on", "report", "run_skill", "frontiers"):
        gone = c.post(f"/tool/{name}", json={"params": {}})
        ghost = c.post("/tool/never_a_tool", json={"params": {}})
        assert gone.status_code == ghost.status_code == 404
        assert gone.json().keys() == ghost.json().keys()
    listing = c.get("/tools").json()
    assert listing["toolset"] == "raw" and set(listing["tools"]) == RAWNAV_TOOLS
    # no withheld count: the listing is the served tools, the label, the clock and the phase
    assert set(listing) == {"tools", "toolset", "now", "phase"}


# ---- the tap


def _tap_with(now: float, **frames) -> WireTap:
    tap = WireTap(None, None)  # no sockets: fed by hand
    for topic, (meta, payload) in frames.items():
        tap.offer([topic.encode(), json.dumps(meta).encode(), payload], now=now)
    return tap


def _lidar_window(n=50):
    pts = np.zeros((n, 4), np.float32)
    pts[:, 0] = np.linspace(1.0, 5.0, n)
    pts[:, 1] = 0.5
    pts[:, 2] = -1.23
    pts[:, 3] = 10.0
    return {"t": 100.0, "n": n, "fmt": "f32x4", "window_s": 0.1, "frame": "flu"}, pts.tobytes()


def test_raw_scan_serves_the_body_frame_window_as_npz():
    import time

    box = _box(toolset="raw")
    box.tap = _tap_with(time.time(), lidar=_lidar_window())
    r = _client(box).get("/raw/scan")
    assert r.status_code == 200 and r.headers["content-type"] == "application/octet-stream"
    z = np.load(io.BytesIO(r.content))
    assert z["pts"].shape == (50, 4) and float(z["pts"][0, 2]) == pytest.approx(-1.23)
    assert str(z["frame"]) == "body_flu" and float(z["window_s"]) == pytest.approx(0.1)
    assert float(z["age_s"]) < 1.0


def test_raw_scan_map_frame_is_the_agent_frame_and_flu_is_the_flip():
    import time

    raw = np.array(
        [[1.0, 2.0, 1.2], [3.0, -1.0, 0.5]], np.float32
    )  # raw map frame (z down, y right)
    box = _box(toolset="raw")
    box.tap = _tap_with(
        time.time(),
        slam_scan=({"t": 5.0, "n": 2, "fmt": "f32x3", "frame": "slam_raw"}, raw.tobytes()),
    )
    z = np.load(io.BytesIO(_client(box).get("/raw/scan?frame=map").content))
    assert str(z["frame"]) == "map"  # exactly as goto()/state() speak it
    np.testing.assert_allclose(z["pts"], raw)
    f = np.load(io.BytesIO(_client(box).get("/raw/scan?frame=flu").content))
    assert str(f["frame"]) == "map_flu"  # right-handed, z up: y and z flipped
    np.testing.assert_allclose(f["pts"], [[1.0, -2.0, -1.2], [3.0, 1.0, -0.5]])


def test_raw_pose_matches_the_facade_map_pose_convention():
    """The numbers the agent gets from /raw/pose must be the ones state() reports — the facade's
    map_pose is the RAW SLAM frame (x, y_raw, yaw_raw: its _on_slam converts to FLU and get_state
    flips back); the `flu` block is the right-handed copy (x, -y, z_up, -yaw). Found live:
    the endpoint served the flu numbers under the map name and the agent caught the
    mirror against state()."""
    import time

    yaw = math.radians(30.0)
    q = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]  # xyzw, pure yaw
    box = _box(toolset="raw")
    box.tap = _tap_with(
        time.time(),
        slam_pose=(
            {
                "t": 7.0,
                "frame": "map",
                "child": "laser",
                "position": [2.0, 3.0, -0.4],
                "quat_xyzw": q,
            },
            b"",
        ),
    )
    p = _client(box).get("/raw/pose").json()
    assert p["status"] == "ok" and p["frame"] == "map"
    assert p["x"] == pytest.approx(2.0) and p["y"] == pytest.approx(3.0)
    assert p["heading_deg"] == pytest.approx(30.0, abs=1e-3)
    assert p["flu"]["y"] == pytest.approx(-3.0) and p["flu"]["z_up"] == pytest.approx(0.4)
    assert p["flu"]["heading_deg"] == pytest.approx(-30.0, abs=1e-3)


def test_raw_body_serves_the_joint_state_json():
    import time

    st = {
        "t": 9.0,
        "mode_machine": 5,
        "q": [0.1] * 29,
        "dq": [0.0] * 29,
        "quat_wxyz": [1, 0, 0, 0],
        "rpy": [0.0, 0.05, 0.0],
        "gyro": [0, 0, 0],
        "odom_position": [1, 2, 0.73],
        "odom_yaw": 0.2,
        "order": "unitree_hg motor_state[:29] == mujoco hinge order",
    }
    box = _box(toolset="raw")
    box.tap = _tap_with(time.time(), state=(st, b""))
    b = _client(box).get("/raw/body").json()
    assert b["status"] == "ok" and len(b["q"]) == 29 and b["rpy"][1] == pytest.approx(0.05)


def test_stale_or_missing_wire_is_a_structured_503():
    import time

    box = _box(toolset="raw")
    box.tap = _tap_with(time.time() - RAW_STALE_S - 5.0, lidar=_lidar_window())
    r = _client(box).get("/raw/scan")
    assert (
        r.status_code == 503 and "stale" in r.json()["message"] and r.json()["age_s"] > RAW_STALE_S
    )
    assert _client(box).get("/raw/pose").status_code == 503  # never received
    box.tap = None
    assert _client(box).get("/raw/body").status_code == 503  # no tap at all
    assert _client(box).get("/raw/nonsense").status_code == 404


def test_tap_offer_ignores_malformed_frames():
    tap = WireTap(None, None)
    tap.offer([b"lidar"])  # too short
    tap.offer([b"lidar", b"not json", b""])  # bad meta
    assert tap.latest("lidar") is None


def test_raw_pano_is_the_wire_frame_untouched_and_falls_back_to_the_facade():
    import base64
    import time

    from fakes import FakeEndpoint

    jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 64 + b"\xff\xd9"
    box = _box(toolset="raw")
    meta = {"w": 2880, "h": 1440, "seq": 7, "camera": "insta360_x5"}
    box.tap = _tap_with(time.time(), rgb360=(meta, jpeg))
    r = _client(box).get("/raw/pano")
    assert r.status_code == 200 and r.content == jpeg
    assert r.headers["x-pano-width"] == "2880" and r.headers["x-pano-source"] == "wire"
    # a stale wire frame -> the facade's reduced copy, as before
    box.tap = _tap_with(time.time() - 10, rgb360=({"w": 2880, "h": 1440}, jpeg))
    small = base64.b64encode(b"small").decode()
    box.main = FakeEndpoint({"pano": {"status": "ok", "jpeg_b64": small}})
    r2 = _client(box).get("/raw/pano")
    assert r2.status_code == 200 and r2.content == b"small"


@pytest.mark.asyncio
async def test_walk_proposes_the_agents_line_through_the_campaign_and_reads_the_outcome():
    """Walk is goto with the agent's own corridor — the same nav_campaign proposal on the
    probe port, the same wait on the person's card, never a GO from here."""
    from asena.device.config import DeviceConfig
    from asena.device.server import build_toolbox, tool_names

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    assert "walk" in tool_names(box)
    box.events = FakeEvents()
    box.probe = FakeEndpoint(
        {
            "nav_campaign": {"status": "ok", "result": "proposed", "campaign": True},
            "pixel_proposal": [
                {"status": "ok", "proposal": {"t": 7.0, "state": "proposed", "campaign": True}},
                {"status": "ok", "proposal": {"t": 7.0, "state": "approved", "campaign": True}},
                {
                    "status": "ok",
                    "proposal": {
                        "t": 7.0,
                        "state": "done_arrived",
                        "campaign": True,
                        "outcome": "walked 5.1 m — at the goal coordinate",
                        "approved_by": "deck_human",
                    },
                },
            ],
        }
    )
    out = await box.walk([[0.5, 0.0], [3.0, -0.5], [5.0, -0.5]], summary="along the aisle")
    sent = [p for a, p in box.probe.calls if a == "nav_campaign"]
    assert sent and sent[0]["waypoints"] == [[0.5, 0.0], [3.0, -0.5], [5.0, -0.5]]
    assert sent[0]["summary"] == "along the aisle"
    assert "ARRIVED" in out and "5.1 m" in out
    assert not [a for a, _ in box.probe.calls if a == "nav_campaign_go"], "never a GO from the tool"
    assert (await box.walk([[1.0, 0.0]])).startswith("REFUSED")
    assert (await box.walk("x")).startswith("REFUSED")
