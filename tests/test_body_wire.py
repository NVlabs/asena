"""The robot's body rides the bag: joints + IMU from the one
lowstate subscription the drive server holds, published on :5573, recorded as
/robot/lowstate (and the SONIC policy state as /robot/sonic)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_SONIC = str(REPO / "backends" / "g1_real" / "sonic")
if _SONIC not in sys.path:
    sys.path.insert(0, _SONIC)

import remote  # noqa: E402


class _Motor:
    def __init__(self, q, dq=0.0):
        self.q, self.dq = q, dq


class _Imu:
    quaternion = [1.0, 0.0, 0.0, 0.0]
    rpy = [0.0, 0.01, 0.5]
    gyroscope = [0.0, 0.0, 0.1]


class _LowState:
    mode_machine = 4
    imu_state = _Imu()
    motor_state = [_Motor(0.1 * i, 0.01 * i) for i in range(35)]  # 35 slots on the wire
    wireless_remote = bytes(40)


def test_body_sample_is_29_joints_in_motor_order_with_a_wxyz_quaternion():
    b = remote.body_from_lowstate(_LowState(), t=123.0)
    assert len(b["q"]) == 29 and len(b["dq"]) == 29, "35 wire slots, 29 real joints"
    assert b["q"][3] == pytest.approx(0.3) and b["dq"][3] == pytest.approx(0.03)
    assert b["quat_wxyz"] == [1.0, 0.0, 0.0, 0.0] and b["t"] == 123.0
    assert b["mode_machine"] == 4 and "mujoco hinge order" in b["order"]


def test_null_remote_has_no_body():
    assert remote.NullRemote().snapshot() is None


def test_body_frame_adds_the_odometry_and_the_publish_time():
    import drive_server as ds

    frame = ds.body_frame(
        {"q": [0.0] * 29, "t": 1.0}, {"position": [1.0, 2.0, 0.7], "yaw": 0.5}, t=9.0
    )
    assert frame["odom_position"] == [1.0, 2.0, 0.7] and frame["odom_yaw"] == 0.5
    assert frame["t_pub"] == 9.0 and frame["t"] == 1.0
    assert "odom_position" not in ds.body_frame({"q": []}, None, 1.0)


def test_the_drive_server_cli_has_the_body_wire_off_by_default_for_tests():
    import drive_server as ds

    src = Path(ds.__file__).read_text()
    assert '"--body-port", type=int, default=5573' in src
    assert 'getattr(args, "body_port", 0)' in src, "a bare test namespace must not bind :5573"


def _recorder():
    spec = importlib.util.spec_from_file_location(
        "flight_recorder", REPO / "scripts/g1/flight_recorder.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flight_recorder"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_recorder_routes_state_and_sonic_from_the_body_wire():
    pytest.importorskip("mcap", reason="bags extra not installed")
    fr = _recorder()
    writes: list = []
    mc = types.SimpleNamespace(
        write=lambda topic, schema, msg, t: writes.append((topic, schema, msg))
    )
    route = fr._route_stream(mc, camera_every=1)
    body = {"q": [0.0] * 29, "quat_wxyz": [1, 0, 0, 0], "t": 1.0}
    route([b"state", json.dumps(body).encode(), b""], 10)
    route([b"sonic", json.dumps({"seq": 3, "base_lin_vel": [0.1, 0, 0]}).encode(), b""], 11)
    assert writes[0][0] == "/robot/lowstate" and writes[0][2]["q"] == [0.0] * 29
    assert writes[1][0] == "/robot/sonic" and writes[1][2]["seq"] == 3
    src = (REPO / "scripts/g1/flight_recorder.py").read_text()
    assert '"--body-port", type=int, default=5573' in src and "--no-body" not in src
    assert '"operator", "body"' in src, "the body lane has its --no-body switch"
    assert 'ep(a.body_port), stream_route, "body"' in src


def test_policy_fields_accepts_both_codecs_decode_shapes():
    import drive_server as ds

    assert ds.policy_fields({"v": [1.0]}) == {"v": [1.0]}  # sonic_wire
    assert ds.policy_fields((b"g1_debug", {"v": [1.0]})) == {"v": [1.0]}  # thor_wire
    assert ds.policy_fields(None) is None and ds.policy_fields(b"junk") is None


def test_joints_map_by_name_onto_a_27_dof_model():
    sys.path.insert(0, str(REPO / "backends" / "g1_mujoco"))
    import g1_joints as rp
    q = [float(i) for i in range(29)]  # motor index as value
    model27 = [n + "_joint" for n in rp.UNITREE_29 if n not in ("waist_roll", "waist_pitch")]
    vals, missing = rp.joints_for_model(q, model27)
    assert missing == [] and len(vals) == 27
    assert vals[12] == 12.0, "waist_yaw stays"
    assert vals[13] == 15.0, "left_shoulder_pitch is motor 15 — positional truncation would say 13"
    assert vals[-1] == 28.0
    vals, missing = rp.joints_for_model(q[:20], ["left_wrist_yaw_joint", "torso_joint"])
    assert vals == [0.0, 0.0] and missing == ["left_wrist_yaw_joint", "torso_joint"]
