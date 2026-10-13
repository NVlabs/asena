"""The arm-side toolkit for contact tasks (a two-arm box hug first; a lever door parked) —
gripper orientation in the solver, the agent's scene boxes in validation, the play recorded against
the command (onset, stall, the record file). The door scenes below are boxes like any other.

The hands are YAM grippers. The axes are "fingers" and "jaw" (an axis, either sign), the points
"grip" and "tip"; the words of a hand (palm, fingertip) are refused with what replaces them. The
contact numbers below are measured in the YAM model."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
sys.path.insert(0, str(REPO / "tests/device"))
from capra.device import upper_body as ub  # noqa: E402

MODEL = REPO / ub.DEFAULT_MODEL
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="Menagerie G1 model not fetched")
IDLE = list(ub.SONIC_IDLE)
LEVER_Y = -0.20
#: a lever inside the along-the-bar press band (the band sits under the usual 1.02 m lever;
#: with the YAM grippers 0.91 m solves and 0.96 m and up fold the wrist into itself)
LOW_LEVER_Z = 0.91
#: the gripper lying along the bar, its jaw axis vertical: the lower jaw's outer face presses
ALONG_THE_BAR = {"right": {"jaw": [0, 0, 1], "fingers": [0, -1, 0]}}


def _door(panel_x: float, lever_z: float = LOW_LEVER_Z) -> list[dict]:
    return [
        {"name": "door_panel", "center": [panel_x, 0.0, 1.025], "size": [0.04, 0.9, 2.05]},
        {"name": "jamb", "center": [panel_x, 0.50, 1.025], "size": [0.10, 0.10, 2.05]},
        {
            "name": "lever",
            "center": [panel_x - 0.05, LEVER_Y - 0.04, lever_z],
            "size": [0.03, 0.12, 0.02],
            "touch": True,
        },
    ]


def test_hand_frames_report_the_gripper_axes_and_points():
    fr = ub.hand_frames(IDLE, MODEL)
    pos = ub.hand_positions(IDLE, MODEL)
    for side in ("left", "right"):
        f = fr[side]
        assert f["pos"] == pos[side] and f["grip"] == pos[f"{side}_grip"]
        assert f["fingers"][2] < -0.85  # hanging: the fingers point down
        assert abs(np.linalg.norm(f["jaw"]) - 1) < 1e-2
        assert abs(np.dot(f["jaw"], f["fingers"])) < 0.05  # perpendicular axes
        # the grip point and the finger ends lie along the fingers, GRIP_M and TIP_M out
        for key, dist in (("grip", ub.GRIP_M), ("tip", ub.TIP_M)):
            v = np.subtract(f[key], f["pos"])
            assert abs(np.linalg.norm(v) - dist) < 1e-3 and np.dot(v, f["fingers"]) > dist - 3e-3
        assert f["tip"][2] < f["grip"][2] < f["pos"][2]  # hanging, so below the wrist
        assert "palm" not in f and "fingertip" not in f  # the words of a hand are not keys


def test_orientation_is_solved_with_the_position_and_reported():
    sol = ub.solve_hands(
        {"right": [0.33, LEVER_Y, 0.9518]}, IDLE, MODEL, tol_m=0.03, orient=ALONG_THE_BAR
    )
    o = sol["orient"]["right"]
    assert abs(o["jaw"][2]) > 0.95 and o["fingers"][1] < -0.9
    assert max(o["err_deg"].values()) < ub.TOL_DEG
    assert sol["err_m"]["right"] < 0.03
    # only the targeted hand is in "orient" (both are in "hands", as before)
    assert "left" not in sol["orient"] and "left" in sol["hands"]
    # the same target with ONLY the jaw constrained leaves the fingers free (and pointing forward)
    free = ub.solve_hands(
        {"right": [0.33, LEVER_Y, 0.9518]},
        IDLE,
        MODEL,
        tol_m=0.03,
        orient={"right": {"jaw": [0, 0, 1]}},
    )
    assert free["orient"]["right"]["err_deg"].keys() == {"jaw"}
    assert free["orient"]["right"]["fingers"][0] > 0.5
    # the jaw is an axis: its opposite asks for the same gripper, and gets the same pose
    flipped = ub.solve_hands(
        {"right": [0.33, LEVER_Y, 0.9518]},
        IDLE,
        MODEL,
        tol_m=0.03,
        orient={"right": {"jaw": [0, 0, -1]}},
    )
    assert flipped["q"] == free["q"]
    assert flipped["orient"]["right"]["err_deg"] == free["orient"]["right"]["err_deg"]


def test_orientation_refusals_name_the_axis_or_the_argument():
    # the wrist turns the jaw to point forward to within ~7°: at a 5° tolerance the refusal names
    # the axis
    with pytest.raises(ub.TrajectoryError, match="orientation out of reach: right jaw is") as ei:
        ub.solve_hands(
            {"right": [0.30, -0.20, 0.8918]},
            IDLE,
            MODEL,
            tol_m=0.03,
            orient={"right": {"jaw": [1, 0, 0]}},
            tol_deg=5.0,
        )
    assert "reached fingers" in str(ei.value) and "jaw [" in str(ei.value)
    # the same pose at the default tolerance is accepted, with the error reported
    sol = ub.solve_hands(
        {"right": [0.30, -0.20, 0.8918]},
        IDLE,
        MODEL,
        tol_m=0.03,
        orient={"right": {"jaw": [1, 0, 0]}},
    )
    assert 5.0 < sol["orient"]["right"]["err_deg"]["jaw"] < ub.TOL_DEG
    with pytest.raises(ub.TrajectoryError, match="unknown orientation key"):
        ub.solve_hands(
            {"right": [0.3, LEVER_Y, 1.0]}, IDLE, MODEL, orient={"right": {"thumb": [1, 0, 0]}}
        )
    with pytest.raises(ub.TrajectoryError, match="needs a position target"):
        ub.solve_hands(
            {"right": [0.3, LEVER_Y, 1.0]}, IDLE, MODEL, orient={"left": {"jaw": [0, 0, 1]}}
        )
    with pytest.raises(ub.TrajectoryError, match="roughly perpendicular"):
        ub.solve_hands(
            {"right": [0.3, LEVER_Y, 1.0]},
            IDLE,
            MODEL,
            orient={"right": {"jaw": [0, 0, -1], "fingers": [0, 0.2, -1]}},
        )
    with pytest.raises(ub.TrajectoryError, match="non-zero direction"):
        ub.solve_hands(
            {"right": [0.3, LEVER_Y, 1.0]}, IDLE, MODEL, orient={"right": {"jaw": [0, 0, 0]}}
        )
    with pytest.raises(ub.TrajectoryError, match="anchor must be one of 'wrist', 'grip', 'tip'"):
        ub.solve_hands({"right": [0.3, LEVER_Y, 1.0]}, IDLE, MODEL, anchor="elbow")
    # the words of a hand are refused with what replaces them
    with pytest.raises(ub.TrajectoryError, match="has no palm.*'jaw'"):
        ub.solve_hands(
            {"right": [0.3, LEVER_Y, 1.0]}, IDLE, MODEL, orient={"right": {"palm": [0, 0, -1]}}
        )
    with pytest.raises(ub.TrajectoryError, match="no fingertips.*'grip'"):
        ub.solve_hands({"right": [0.3, LEVER_Y, 1.0]}, IDLE, MODEL, anchor="fingertip")


@pytest.mark.parametrize("anchor", ["grip", "tip"])
def test_the_grip_and_tip_anchors_place_those_points(anchor):
    tgt = [0.42, -0.22, 0.9418]
    sol = ub.solve_hands(
        {"right": tgt},
        IDLE,
        MODEL,
        tol_m=0.02,
        anchor=anchor,
        orient={"right": {"fingers": [0.707, 0, -0.707]}},
    )
    fr = ub.hand_frames(sol["q"], MODEL)["right"]
    assert np.linalg.norm(np.array(fr[anchor]) - np.array(tgt)) < 0.02
    # the point is ANCHORS[anchor] from the wrist along the fingers; the wrist sits behind and above
    reach = np.linalg.norm(np.array(fr[anchor]) - np.array(fr["pos"]))
    assert abs(reach - ub.ANCHORS[anchor]) < 1e-3
    back = 0.4 * ub.ANCHORS[anchor]  # fingers asked 45° down and forward: ~0.7 of it each way
    assert fr["pos"][0] < tgt[0] - back and fr["pos"][2] > tgt[2] + back
    # "hands" stays the wrist (the solver's unrounded pose vs its 4-decimal copy: 0.1 mm apart)
    assert np.allclose(sol["hands"]["right"], fr["pos"], atol=2e-4)


def test_scene_spec_is_checked_and_named():
    with pytest.raises(ub.TrajectoryError, match="scene must be a list"):
        ub.check_scene({})
    with pytest.raises(ub.TrajectoryError, match="needs center"):
        ub.check_scene([{"name": "x", "size": [1, 1, 1]}])
    with pytest.raises(ub.TrajectoryError, match="appears twice"):
        ub.check_scene([{"name": "a", "center": [1, 0, 1], "size": [0.1, 0.1, 0.1]}] * 2)
    with pytest.raises(ub.TrajectoryError, match="each size must be"):
        ub.check_scene([{"name": "a", "center": [1, 0, 1], "size": [0.1, 9, 0.1]}])
    with pytest.raises(ub.TrajectoryError, match="cap is"):
        ub.check_scene(
            [{"name": f"o{i}", "center": [1, 0, 1], "size": [0.1] * 3} for i in range(20)]
        )
    objs = ub.check_scene([{"center": [1, 0, 1], "size": [0.1, 0.1, 0.1], "touch": 1}])
    assert objs[0]["name"] == "object1" and objs[0]["touch"] is True and objs[0]["yaw_deg"] == 0


def test_a_pose_inside_a_scene_object_is_refused_and_a_touch_object_is_not():
    door = _door(0.50)
    press_z = LOW_LEVER_Z + 0.06  # the wrist over the bar
    # the jaw alone constrained: the solver's free fingers point into the panel -> refused
    with pytest.raises(ub.TrajectoryError, match="right_gripper .*inside door_panel"):
        ub.solve_hands(
            {"right": [0.33, LEVER_Y, press_z]},
            IDLE,
            MODEL,
            tol_m=0.03,
            orient={"right": {"jaw": [0, 0, 1]}},
            scene=door,
        )
    with pytest.raises(ub.TrajectoryError, match="inside door_panel"):
        ub.solve_hands(
            {"right": [0.40, LEVER_Y, press_z]},
            IDLE,
            MODEL,
            tol_m=0.03,
            orient={"right": {"fingers": [1, 0, 0]}},
            scene=door,
        )
    # the gripper along the bar clears the panel; the lever's distance is reported
    sol = ub.solve_hands(
        {"right": [0.33, LEVER_Y, press_z]},
        IDLE,
        MODEL,
        tol_m=0.03,
        orient=ALONG_THE_BAR,
        scene=door,
    )
    by = {o["name"]: o for o in sol["scene"]}
    assert by["door_panel"]["min_dist_m"] is not None and by["door_panel"]["min_dist_m"] > 0.03
    assert by["jamb"]["min_dist_m"] is None  # never within the margin
    assert by["lever"]["touch"] is True
    # a gripper INSIDE a touch object is fine for the solver
    inside = [
        {"name": "pad", "center": [0.33, LEVER_Y, press_z], "size": [0.3, 0.3, 0.3], "touch": True}
    ]
    sol2 = ub.solve_hands(
        {"right": [0.33, LEVER_Y, press_z]}, IDLE, MODEL, tol_m=0.03, scene=inside
    )
    assert sol2["scene"][0]["first_touch_s"] == 0.0
    # the same press over a lever at the usual 1.02 m: above the along-the-bar band on the real
    # floor, the wrist folds into itself (measured with the grippers)
    with pytest.raises(ub.TrajectoryError, match="self-collides"):
        ub.solve_hands(
            {"right": [0.33, LEVER_Y, 1.02 + 0.06]},
            IDLE,
            MODEL,
            tol_m=0.03,
            orient=ALONG_THE_BAR,
            scene=_door(0.50, lever_z=1.02),
        )


def test_validate_refuses_a_path_through_the_panel_with_link_object_and_time():
    # a wrist-only reach to 0.42 m ahead swings the hand straight through a panel at 0.40 m
    sol = ub.solve_hands({"right": [0.42, LEVER_Y, 1.10]}, IDLE, MODEL, tol_m=0.03)
    through = ub.trajectory_between(
        IDLE, sol["q"], duration_s=3.0, back=True, gain=1.0, via=sol["via"], model_xml=MODEL
    )
    panel = [{"name": "door_panel", "center": [0.40, 0.0, 1.025], "size": [0.04, 0.9, 2.05]}]
    with pytest.raises(ub.TrajectoryError) as ei:
        ub.validate(through, MODEL, q_now=IDLE, scene=panel)
    msg = str(ei.value)
    assert msg.startswith("collision at t=") and "hits door_panel" in msg and "right_" in msg
    # without the scene the same motion is fine: the panel is what refuses it
    assert ub.validate(through, MODEL, q_now=IDLE)["ok"]
    # the same object marked touch=true does not refuse, it reports the meeting
    pad = [{**panel[0], "name": "pad", "touch": True}]
    rep = ub.validate(through, MODEL, q_now=IDLE, scene=pad)
    assert rep["scene"][0]["first_touch_s"] is not None and "pad: met at" in rep["scene_text"]
    assert rep["scene"][0]["min_dist_m"] < 0


def test_a_staged_press_validates_against_the_door_and_reports_the_approach():
    door = _door(0.50)
    beside = ub.solve_hands(
        {"right": [0.24, -0.22, LOW_LEVER_Z - 0.04]},
        IDLE,
        MODEL,
        tol_m=0.03,
        orient=ALONG_THE_BAR,
        scene=door,
    )
    press = ub.solve_hands(
        {"right": [0.33, LEVER_Y, LOW_LEVER_Z + 0.04]},
        IDLE,
        MODEL,
        tol_m=0.03,
        orient=ALONG_THE_BAR,
        scene=door,
    )
    down = ub.solve_hands(
        {"right": [0.35, LEVER_Y, LOW_LEVER_Z - 0.03]},
        IDLE,
        MODEL,
        tol_m=0.03,
        orient=ALONG_THE_BAR,
        scene=door,
    )
    leg1 = ub.trajectory_between(
        IDLE,
        press["q"],
        duration_s=2.5,
        hold_s=0.3,
        back=False,
        gain=1.0,
        via=[beside["q"]],
        model_xml=MODEL,
    )
    leg2 = ub.trajectory_between(
        leg1["q"][-1], down["q"], duration_s=0.8, hold_s=0.5, back=False, gain=1.0, model_xml=MODEL
    )
    t = list(leg1["t"]) + [round(leg1["t"][-1] + x, 3) for x in leg2["t"][1:]]
    q = list(leg1["q"]) + leg2["q"][1:]
    back = ub.trajectory_between(
        q[-1],
        IDLE,
        duration_s=2.2,
        back=False,
        gain=1.0,
        via=[press["q"], beside["q"]],
        model_xml=MODEL,
    )
    t += [round(t[-1] + x, 3) for x in back["t"][1:]]
    q += back["q"][1:]
    rep = ub.validate({"t": t, "q": q}, MODEL, q_now=IDLE, scene=door)
    assert rep["ok"] and rep["duration_s"] < ub.MAX_DURATION_S
    by = {o["name"]: o for o in rep["scene"]}
    assert 0.03 < by["door_panel"]["min_dist_m"] < 0.10 and by["door_panel"]["link"].startswith(
        "right_"
    )
    assert "door_panel: nearest" in rep["scene_text"] and "jamb: clear" in rep["scene_text"]


def _samples(traj, T, wait_s=3.0, ratio=0.65, lag=0.15, freeze_at=None, seed=0):
    Q = np.asarray(traj["q"])
    tt = np.asarray(traj["t"])
    rng = np.random.default_rng(seed)
    out = []
    for tk in T:
        tr = tk - wait_s
        if tr < 0:
            out.append((Q[0] + rng.normal(0, 0.005, 17)).tolist())
            continue
        te = tr - lag if freeze_at is None else min(tr - lag, freeze_at)
        qc = np.stack([np.interp(te, tt, Q[:, j]) for j in range(17)])
        out.append((Q[0] + ratio * (qc - Q[0])).tolist())
    return out


def _wave():
    return ub.anchor_motion(ub.load_motion("wave_right"), IDLE, MODEL)


def test_timeline_finds_the_onset_and_a_stall_and_a_clean_follow():
    traj = _wave()
    T = np.arange(0, 3.0 + traj["t"][-1] + 1.0, 0.05)
    stuck = ub.landing_report(traj, _samples(traj, T, freeze_at=1.0), MODEL, t_samples=T.tolist())
    assert stuck["stall"] is not None and 0.8 < stuck["stall"]["at_s"] < 2.0
    assert stuck["stall"]["joint"].startswith("right_") and "STALLED at" in stuck["text"]
    assert abs(stuck["onset_s"] - 3.0) < 0.3
    clean = ub.landing_report(traj, _samples(traj, T), MODEL, t_samples=T.tolist())
    assert clean["stall"] is None and "followed the command" in clean["text"]
    assert clean["excursion_ratio"] == pytest.approx(0.65, abs=0.03)
    # without times the report is the old one: no timeline fields
    plain = ub.landing_report(traj, _samples(traj, T), MODEL)
    assert "stall" not in plain and plain["text"].startswith("landed:")
    # a timeline needs one time per sample; a mismatch is ignored, not an error
    assert "stall" not in ub.landing_report(traj, _samples(traj, T), MODEL, t_samples=[1.0])


def test_play_record_carries_the_command_on_the_same_clock_and_both_wrists():
    traj = _wave()
    T = np.arange(0, 3.0 + traj["t"][-1] + 0.5, 0.05)
    S = _samples(traj, T, freeze_at=1.0)
    rec = ub.play_record(traj, S, T.tolist(), MODEL)
    n = len(rec["t"])
    assert n == len(S) and len(rec["q_meas"]) == n == len(rec["q_cmd"])
    assert rec["t"][0] < 0 < rec["t"][-1]  # samples before the command started are kept
    assert rec["joints"] == list(ub.UPPER_BODY_JOINTS)
    assert len(rec["wrist_meas"]["right"]) == n and len(rec["wrist_cmd"]["left"]) == n
    assert rec["stall"]["joint"].startswith("right_")
    json.dumps(rec)  # a file's worth of plain numbers
    idle_only = ub.play_record(traj, [IDLE] * 30, T[:30].tolist(), MODEL)
    assert idle_only["note"].startswith("no onset") and idle_only["n_samples"] == 30


class _Tap:
    """A body wire that always has a fresh frame: the arms at rest."""

    def __init__(self, q17):
        q29 = [0.0] * 29
        for name, v in zip(ub.UPPER_BODY_JOINTS, q17):
            q29[ub.BODY_JOINTS_29.index(name)] = float(v)
        self.q29 = q29

    def latest(self, topic):
        assert topic == "state"
        return ({"q": list(self.q29)}, b"", time.time())


@pytest.mark.asyncio
async def test_device_tool_takes_a_scene_and_writes_the_record_into_the_scratch(tmp_path):
    from fakes import FakeEndpoint, FakeEvents

    from capra.device.config import DeviceConfig
    from capra.device.server import build_toolbox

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
    box.tap = _Tap(IDLE)
    box.agent_scratch_root = str(tmp_path / "scratch")
    (tmp_path / "scratch" / "task-1").mkdir(parents=True)
    # a record directory outside the scratch is refused BEFORE anything is proposed
    out = await box.upper_body(motion="wave_right", record_dir=str(tmp_path / "elsewhere"))
    assert out.startswith("ERROR: record_dir must be inside your scratch")
    assert not [c for c in box.probe.calls if c[0] == "nav_upper_body"]
    # a wave through a door-sized box beside the robot: the scene rides the card and the result
    pad = [
        {"name": "pad", "center": [0.15, -0.40, 1.30], "size": [0.4, 0.3, 0.5], "touch": True},
        {"name": "wall", "center": [1.5, 0.0, 1.0], "size": [0.1, 2.0, 2.0]},
    ]
    out = await box.upper_body(
        motion="wave_right", scene=pad, record_dir=str(tmp_path / "scratch" / "task-1" / "plays")
    )
    assert out.startswith("ARRIVED") and "scene: pad:" in out and "wall: clear" in out
    sent = [c for c in box.probe.calls if c[0] == "nav_upper_body"][0][1]
    assert "pad:" in sent["summary"]  # the person sees the agent's claim on the card
    assert "record: " in out
    files = list((tmp_path / "scratch" / "task-1" / "plays").glob("upper_body_*.json"))
    assert len(files) == 1
    doc = json.loads(files[0].read_text())
    assert doc["scene"] == pad and doc["trajectory"]["q"][0] == [round(v, 4) for v in IDLE]
    assert doc["record"]["note"].startswith("no onset")  # the fake arms never moved
    assert "landing" in doc
    # a scene that the motion enters is refused verbatim, nothing proposed
    n_before = len([c for c in box.probe.calls if c[0] == "nav_upper_body"])
    block = [{"name": "shelf", "center": [0.15, -0.40, 1.30], "size": [0.4, 0.3, 0.5]}]
    out = await box.upper_body(motion="wave_right", scene=block)
    assert out.startswith("REFUSED: collision at t=") and "hits shelf" in out
    assert len([c for c in box.probe.calls if c[0] == "nav_upper_body"]) == n_before
    # a malformed scene is refused with the spec
    out = await box.upper_body(motion="wave_right", scene=[{"name": "x"}])
    assert out.startswith("REFUSED: scene object 'x' needs center")


# ---- the two-arm box hug (with the YAM grippers: the jaw axes across the body, so each gripper's outer jaw face meets the box)
JAWS_ACROSS = {
    "left": {"jaw": [0, 1, 0], "fingers": [1, 0, 0]},
    "right": {"jaw": [0, 1, 0], "fingers": [1, 0, 0]},
}
FINGERS_DOWN = {"left": {"fingers": [0, 0, -1]}, "right": {"fingers": [0, 0, -1]}}
OUT_Z, RAISE_Z = 0.8118, 0.9118  # face_geometry OUT_TARGETS / RAISE_TARGETS


def _both(x, half_gap, z):
    return {"left": [x, half_gap, z], "right": [x, -half_gap, z]}


def _box_scene(face_x, table_z=0.75, w=0.30, d=0.25, h=0.32):
    return [
        {
            "name": "box",
            "center": [face_x + d / 2, 0.0, table_z + h / 2],
            "size": [d, w, h],
            "touch": True,
        },
        {
            "name": "table",
            "center": [face_x + 0.30, 0.0, table_z / 2],
            "size": [0.60, 0.80, table_z],
        },
    ]


def _chain(legs):
    t, q = list(legs[0]["t"]), list(legs[0]["q"])
    for leg in legs[1:]:
        t += [round(t[-1] + x, 3) for x in leg["t"][1:]]
        q += leg["q"][1:]
    return {"t": t, "q": q}


def test_two_grippers_jaws_across_solve_in_the_band_and_not_below_it():
    sol = ub.solve_hands(_both(0.30, 0.18, 1.00), IDLE, MODEL, tol_m=0.025, orient=JAWS_ACROSS)
    o = sol["orient"]
    assert abs(o["left"]["jaw"][1]) > 0.95 and abs(o["right"]["jaw"][1]) > 0.95  # across the body
    assert o["left"]["fingers"][0] > 0.9 and o["right"]["fingers"][0] > 0.9
    assert all(max(v["err_deg"].values()) < ub.TOL_DEG for v in o.values())
    with pytest.raises(ub.TrajectoryError):  # the arms cannot hold that orientation at 0.80 m
        ub.solve_hands(_both(0.30, 0.18, 0.80), IDLE, MODEL, tol_m=0.025, orient=JAWS_ACROSS)
    # a narrow box still solves (wrists 0.18 m apart)…
    ub.solve_hands(_both(0.28, 0.06 + 0.03, 0.97), IDLE, MODEL, tol_m=0.025, orient=JAWS_ACROSS)
    with pytest.raises(ub.TrajectoryError, match="left_gripper would touch right_gripper"):
        ub.solve_hands(_both(0.28, 0.05, 0.97), IDLE, MODEL, tol_m=0.025, orient=JAWS_ACROSS)


def test_the_hug_validates_from_the_raised_pose_and_a_reach_from_idle_at_the_table_does_not():
    far, near = _box_scene(0.22 + 0.40), _box_scene(0.22)
    # A: arms out, then up beside the body — one step back
    out = ub.solve_hands(
        _both(0.06, 0.36, OUT_Z), IDLE, MODEL, tol_m=0.03, orient=FINGERS_DOWN, scene=far
    )
    raised = ub.solve_hands(
        _both(0.15, 0.30, RAISE_Z),
        out["q"],
        MODEL,
        orient=JAWS_ACROSS,
        scene=far,
        lift_off_rad=0.0,
    )
    a = _chain(
        [
            ub.trajectory_between(
                IDLE, out["q"], duration_s=1.2, gain=1.0, via=out["via"], model_xml=MODEL
            ),
            ub.trajectory_between(
                out["q"], raised["q"], duration_s=1.0, hold_s=0.3, gain=1.0, model_xml=MODEL
            ),
        ]
    )
    rep_a = ub.validate(a, MODEL, q_now=IDLE, scene=far)
    assert rep_a["ok"] and all(o["min_dist_m"] is None for o in rep_a["scene"])
    q_raise = a["q"][-1]
    # B: from the held raise pose at the table: spread, close, squeeze, lift
    gx, gz = 0.32, 0.75 + 0.32 - 0.07
    kw = dict(orient=JAWS_ACROSS, scene=near, lift_off_rad=0.0)
    spread = ub.solve_hands(_both(gx, 0.15 + 0.12, gz + 0.05), q_raise, MODEL, **kw)
    close = ub.solve_hands(_both(gx, 0.15 + 0.03, gz), q_raise, MODEL, **kw)
    squeeze = ub.solve_hands(_both(gx, 0.15 + 0.03 - 0.04, gz), q_raise, MODEL, **kw)
    lift = ub.solve_hands(_both(gx, 0.15 + 0.03 - 0.04, gz + 0.15), q_raise, MODEL, **kw)
    b = _chain(
        [
            ub.trajectory_between(q_raise, spread["q"], duration_s=1.4, gain=1.0, model_xml=MODEL),
            ub.trajectory_between(
                spread["q"], close["q"], duration_s=0.8, gain=1.0, model_xml=MODEL
            ),
            ub.trajectory_between(
                close["q"], squeeze["q"], duration_s=0.5, hold_s=0.4, gain=1.0, model_xml=MODEL
            ),
            ub.trajectory_between(
                squeeze["q"], lift["q"], duration_s=1.2, hold_s=0.8, gain=1.0, model_xml=MODEL
            ),
        ]
    )
    rep_b = ub.validate(b, MODEL, q_now=q_raise, scene=near)
    by = {o["name"]: o for o in rep_b["scene"]}
    assert by["box"]["first_touch_s"] is not None and by["box"]["min_dist_m"] < -0.03  # the squeeze
    assert by["table"]["min_dist_m"] is None or by["table"]["min_dist_m"] > 0.02
    assert "box: met at" in rep_b["scene_text"]
    # the same reach straight from idle AT the table: the hanging gripper meets the table's front
    with pytest.raises(ub.TrajectoryError, match="hits table"):
        ub.validate(
            ub.trajectory_between(
                IDLE, spread["q"], duration_s=2.0, gain=1.0, via=raised["via"], model_xml=MODEL
            ),
            MODEL,
            q_now=IDLE,
            scene=near,
        )


def test_the_procedure_opens_one_step_back_then_closes_at_the_table():
    """The order a person uses: open the arms where nothing is in reach, step in so the
    box comes between the hands, then close. The open pose must clear the box and the table at
    every point of the step."""
    step = 0.40
    near = _box_scene(0.22)
    far = [{**o, "center": [o["center"][0] + step, o["center"][1], o["center"][2]]} for o in near]
    gx, gz = 0.32, 0.75 + 0.32 - 0.07
    out = ub.solve_hands(
        _both(0.06, 0.36, OUT_Z), IDLE, MODEL, tol_m=0.03, orient=FINGERS_DOWN, scene=far
    )
    raised = ub.solve_hands(
        _both(0.15, 0.30, RAISE_Z),
        out["q"],
        MODEL,
        orient=JAWS_ACROSS,
        scene=far,
        lift_off_rad=0.0,
    )
    opened = ub.solve_hands(
        _both(gx, 0.15 + 0.12, gz + 0.05),
        raised["q"],
        MODEL,
        orient=JAWS_ACROSS,
        scene=far,
        lift_off_rad=0.0,
    )
    a = _chain(
        [
            ub.trajectory_between(
                IDLE, out["q"], duration_s=1.2, gain=1.0, via=out["via"], model_xml=MODEL
            ),
            ub.trajectory_between(out["q"], raised["q"], duration_s=1.0, gain=1.0, model_xml=MODEL),
            ub.trajectory_between(
                raised["q"], opened["q"], duration_s=1.2, hold_s=0.4, gain=1.0, model_xml=MODEL
            ),
        ]
    )
    assert all(
        o["min_dist_m"] is None for o in ub.validate(a, MODEL, q_now=IDLE, scene=far)["scene"]
    )
    q_open = a["q"][-1]
    for dx in (0.3, 0.2, 0.1, 0.0):  # the step, in 10 cm slices: the open arms meet nothing
        sc = [{**o, "center": [o["center"][0] + dx, o["center"][1], o["center"][2]]} for o in near]
        by = {
            o["name"]: o
            for o in ub.validate(
                {"t": [0, 0.5], "q": [q_open, q_open]}, MODEL, q_now=q_open, scene=sc
            )["scene"]
        }
        assert by["box"]["first_touch_s"] is None and (
            by["table"]["min_dist_m"] is None or by["table"]["min_dist_m"] > 0.02
        )
    kw = dict(orient=JAWS_ACROSS, scene=near, lift_off_rad=0.0)
    close = ub.solve_hands(_both(gx, 0.15 + 0.03, gz), q_open, MODEL, **kw)
    squeeze = ub.solve_hands(_both(gx, 0.15 + 0.03 - 0.04, gz), q_open, MODEL, **kw)
    lift = ub.solve_hands(_both(gx, 0.15 + 0.03 - 0.04, gz + 0.15), q_open, MODEL, **kw)
    b = _chain(
        [
            ub.trajectory_between(q_open, close["q"], duration_s=0.9, gain=1.0, model_xml=MODEL),
            ub.trajectory_between(
                close["q"], squeeze["q"], duration_s=0.5, hold_s=0.4, gain=1.0, model_xml=MODEL
            ),
            ub.trajectory_between(
                squeeze["q"], lift["q"], duration_s=1.2, hold_s=0.8, gain=1.0, model_xml=MODEL
            ),
        ]
    )
    rep = ub.validate(b, MODEL, q_now=q_open, scene=near)
    by = {o["name"]: o for o in rep["scene"]}
    assert by["box"]["first_touch_s"] is not None and (
        by["table"]["min_dist_m"] is None or by["table"]["min_dist_m"] > 0.02
    )
