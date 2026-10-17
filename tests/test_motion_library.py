"""A validated motion is a file, a repeat is one call — load/anchor/save, the landing
report, and the upper_body tool's motion= path (named replay from the live joints)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
sys.path.insert(0, str(REPO / "tests/device"))
from asena.device import upper_body as ub  # noqa: E402

MODEL = REPO / ub.DEFAULT_MODEL
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="Menagerie G1 model not fetched")
IDLE = list(ub.SONIC_IDLE)


def test_shipped_library_lists_loads_and_replays_from_the_idle_pose():
    names = ub.list_motions()
    assert {
        "wave_right",
        "tuck_forward",
        "arms_out",
        "point_right",
        "reach_both",
        "hands_low_front",
    } <= set(names)
    wave = ub.load_motion("wave_right")
    assert wave["played_on_robot"] is True and len(wave["q"][0]) == 17
    traj = ub.anchor_motion(wave, IDLE, MODEL)
    assert traj["q"][0] == [round(v, 4) for v in IDLE] and traj["q"][-1] == [
        round(v, 4) for v in IDLE
    ]
    assert traj["t"][-1] == pytest.approx(
        wave["t"][-1] - wave["t"][0]
    )  # the motion keeps its own timeline
    assert ub.validate(traj, MODEL, q_now=IDLE)["ok"]
    with pytest.raises(
        ub.TrajectoryError, match="unknown motion 'nope'; saved motions: .*wave_right"
    ):
        ub.load_motion("nope")


def test_anchor_fades_the_start_offset_and_a_far_start_fails_the_speed_check():
    wave = ub.load_motion("wave_right")
    shifted = list(IDLE)
    shifted[12] += 0.4  # the passive right wrist rests differently between sessions
    traj = ub.anchor_motion(wave, shifted, MODEL)
    Q = np.asarray(traj["q"])
    t = np.asarray(traj["t"])
    # the offset is present at t=0, gone after BLEND_S, back at the end
    saved = np.asarray(wave["q"])
    assert abs(Q[0, 12] - shifted[12]) < 1e-6
    mid = np.argmin(np.abs(t - wave["t"][-1] / 2))
    assert abs(Q[mid, 12] - saved[mid, 12]) < 1e-6
    assert abs(Q[-1, 12] - shifted[12]) < 1e-6
    assert ub.validate(traj, MODEL, q_now=shifted)["ok"]
    far = list(IDLE)
    far[3] -= 2.0  # left shoulder swung far forward: fading 2 rad in 1 s peaks at 3 rad/s
    with pytest.raises(ub.TrajectoryError, match="too fast"):
        ub.validate(ub.anchor_motion(wave, far, MODEL), MODEL, q_now=far)


def test_save_and_reload_round_trip(tmp_path):
    traj = {
        "t": [0.0, 1.0, 2.0],
        "q": [IDLE, [v + (0.2 if i == 4 else 0) for i, v in enumerate(IDLE)], IDLE],
    }
    p = ub.save_motion(
        tmp_path / "nod.json", "nod", "a small right shoulder move", traj, played="test"
    )
    got = ub.load_motion("nod", (tmp_path,))
    assert (
        got["text"] == "a small right shoulder move"
        and got["played"] == "test"
        and len(got["q"]) == 3
    )
    assert ub.list_motions((tmp_path, "refs/robot/motions"))["nod"] == p  # first directory wins


def test_landing_report_compares_measured_apex_with_the_command():
    wave = ub.load_motion("wave_right")
    traj = ub.anchor_motion(wave, IDLE, MODEL)
    Q = np.asarray(traj["q"])
    k = ub.apex_row(traj)
    assert k > 0
    # the body tracks 65 % of the excursion: samples along the way and at the apex
    start = Q[0]
    samples = [start + f * 0.65 * (Q[k] - start) for f in np.linspace(0, 1, 12)] + [start]
    rep = ub.landing_report(traj, [s.tolist() for s in samples], MODEL)
    assert rep["excursion_ratio"] == pytest.approx(0.65, abs=0.02)
    assert rep["wrist_err_m"]["right"] > 0.02 and "landed: right wrist" in rep["text"]
    assert ub.landing_report(traj, [], MODEL)["text"].startswith("landing unknown")


@pytest.mark.asyncio
async def test_device_tool_replays_a_saved_motion_by_name(monkeypatch, tmp_path):
    from fakes import FakeEndpoint, FakeEvents

    from asena.device.config import DeviceConfig
    from asena.device.server import build_toolbox

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    box.probe = FakeEndpoint(
        {
            "nav_upper_body": {
                "status": "ok",
                "result": "proposed",
                "proposal": {"state": "proposed", "t": 1.0},
            },
            "pixel_proposal": {
                "status": "ok",
                "proposal": {
                    "state": "done_arrived",
                    "t": 1.0,
                    "approved_by": "deck_human",
                    "outcome": "upper-body motion played (7.7 s)",
                },
            },
            "get_state": {"status": "ok"},
            "nav_upper_body_pose": {
                "status": "ok",
                "upper_body_pose": IDLE,
                "upper_body_hold": None,
            },
        }
    )
    seen = {}

    def fake_validate(traj, model, q_now=None):
        seen["traj"] = traj
        seen["q_now"] = q_now
        return {"ok": True, "duration_s": traj["t"][-1]}

    monkeypatch.setattr(ub, "validate", fake_validate)
    out = await box.upper_body(motion="wave_right")
    assert out.startswith("ARRIVED")
    sent = [c for c in box.probe.calls if c[0] == "nav_upper_body"][0][1]
    assert len(sent["rows"]) == 48 and sent["summary"].startswith("saved motion wave_right")
    assert seen["traj"]["q"][0] == [round(v, 4) for v in IDLE]  # anchored to the live pose
    # unknown names list what exists; both inputs at once are refused
    out = await box.upper_body(motion="moonwalk")
    assert out.startswith("REFUSED: unknown motion 'moonwalk'") and "wave_right" in out
    out = await box.upper_body(trajectory={"t": [0, 1], "q": [IDLE, IDLE]}, motion="wave_right")
    assert out.startswith("REFUSED: give either")
    # the agent's own directory is searched after the shipped one
    ub.save_motion(
        tmp_path / "salute.json",
        "salute",
        "right hand to the brow",
        {"t": [0.0, 2.0, 4.0], "q": [IDLE, IDLE, IDLE]},
    )
    box.motion_dirs = ("refs/robot/motions", str(tmp_path))
    out = await box.upper_body(motion="salute")
    assert out.startswith("ARRIVED")
