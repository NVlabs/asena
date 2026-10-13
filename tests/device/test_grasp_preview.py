""": upper_body(grasp=) — the grasp line FIRST in the card's summary and the card's
picture block (capra/device/tools.py upper_body, _grasp_*), which the facade stores as the
proposal's `preview` (tests/test_facade_grasp_picture.py) and the deck draws over its head-camera
snapshot.

The line is upper_body's MuJoCo FK against the target and needs no camera; the picture is drawn
through the head camera's calibration (head_view.gripper_marks), and without a calibration for the
camera the deck shows there is no picture while the line stays. The target is in torso_link,
as point_to_3d answers it; with its frame the motion is refused once the body moved since.

The arm tests need mujoco and the Menagerie model:
uv run --no-sync --with mujoco python -m pytest tests/device/test_grasp_preview.py
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
import time

import numpy as np
import pytest

pytest.importorskip("PIL")

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint  # noqa: E402
from test_gripper_overlay import (  # noqa: E402
    IDLE,
    REACH_BODY,
    REPO,
    _body,
    _box,
    _feed,
    _fresh_calib_cache,  # noqa: F401  (autouse: no calibration leaks between tests)
    _grip_reading,
    _install,
    _look,
    _near,
    _still,
)

from capra.device import head_view as hv  # noqa: E402
from capra.device import (
    robot_model,  # noqa: E402
    tools,  # noqa: E402
)
from capra.device import upper_body as ub  # noqa: E402
from capra.device.tools import Toolbox  # noqa: E402

#: the card's picture block, key for key (the facade's PREVIEW_KEYS)
PREVIEW_KEYS = {
    "kind",
    "v",
    "side",
    "w",
    "h",
    "calib_id",
    "text",
    "target_px",
    "grip_px",
    "tip_px",
    "wrist_px",
    "jaw_open",
    "jaw_closed",
    "approach",
    "width_mm",
    "waist_moved_deg",
    "cam",
}
DENIED = {
    "status": "ok",
    "proposal": {"state": "denied", "t": 1.0, "deny_reason": "operator DECLINED: seen"},
}


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("mujoco")
    if not (REPO / robot_model.BASE).exists():
        pytest.skip("Menagerie G1 model not fetched")
    return REPO / ub.DEFAULT_MODEL


@pytest.fixture(scope="module")
def reach(model):
    """The example reach from SONIC_IDLE, as a trajectory, and its grip in the torso frame
    (solve_hands locks the waist: the torso at the reach is the torso at rest)."""
    sol = ub.solve_hands({"right": REACH_BODY}, IDLE, model, anchor="grip")
    traj = ub.trajectory_between(IDLE, sol["q"], 3.0, via=sol.get("via"), model_xml=model)
    hf = ub.hand_frames(sol["q"], model, frame="torso")["right"]
    return {"q": sol["q"], "traj": traj, "grip": hf["grip"], "jaw": hf["jaw"], "hf": hf}


def _card_box(tmp_path, calibrated: bool = True, frame: bool = True):
    """The raw arm with a facade that takes the card and a person who declines it at the first
    look (the tool's poll returns after ~1 s), the arms at SONIC_IDLE on the body wire and, unless
    told otherwise, the head camera's frame and its calibration."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    box = _box(tmp_path)
    box.probe = FakeEndpoint(
        {
            "nav_upper_body_pose": {
                "status": "ok",
                "upper_body_pose": IDLE,
                "upper_body_hold": None,
            },
            "nav_upper_body": {"status": "ok", "result": "proposed"},
            "pixel_proposal": DENIED,
        }
    )
    if calibrated:
        _install(tmp_path)
    if frame:
        _feed(box.tap, 4)
    else:
        _still(box.tap)
    return box


def _sent(box) -> dict:
    """The params the tool proposed the card with (the facade's nav_upper_body)."""
    got = [p for a, p in box.probe.calls if a == "nav_upper_body"]
    assert len(got) == 1, box.probe.calls
    return got[0]


def _grasp_event(box) -> dict:
    return next(
        e
        for e in reversed(box.events.events)
        if e["kind"] == "device_result" and e.get("tool") == "upper_body" and "duration_s" in e
    )


def _in_torso_now(model, q_end, key: str = "grip") -> list[float]:
    """A point of the right gripper at q_end, in torso_link as it stands at SONIC_IDLE (the torso
    the body wire measures now in these tests)."""
    p = np.array(ub.hand_frames(q_end, model, frame="body")["right"][key])
    tf = ub.torso_frame(IDLE, model)
    return (np.array(tf["R"]).T @ (p - np.array(tf["pos"]))).tolist()


# ---- the line --------------------------------------------------------------------------------


async def test_grasp_line_is_first_and_survives_the_160_char_cut(model, reach, tmp_path):
    box = _card_box(tmp_path)
    scene = [{"name": "shelf", "center": [0.0, 0.8, 1.0], "size": [0.3, 0.3, 0.3]}]
    words = "reach the bag on the counter and stop five centimetres short of it " * 3
    out = await box.upper_body(
        trajectory=reach["traj"],
        summary=words,
        scene=scene,
        grasp={"side": "right", "target": reach["grip"]},
    )
    line = (
        "grasp right: grip 0 mm from target (fingers +0, jaw 0, across both 0 mm) · "
        "jaws straddle it"
    )
    summary = _sent(box)["summary"]
    # FIRST, before the agent's words and the scene text, which the 160-character cut takes
    assert summary.startswith(line + " · reach the bag") and len(summary) == 160
    assert "shelf" not in summary
    # the agent reads the outcome, the grasp line in its own words, the picture, then the scene
    assert out.startswith("DENIED: operator DECLINED: seen\ngrasp (right): where this motion ends")
    assert (
        "the grip is 0 mm from the target: the target is 0 mm beyond the grip along the fingers, "
        "0 mm from it along the jaw, 0 mm across both; the jaws straddle it" in out
    )
    assert "\ncard picture: the live head-camera frame" in out and "\nscene: shelf" in out
    ev = _grasp_event(box)["grasp"]
    assert ev == {
        "side": "right",
        "line": line,
        "straddle": True,
        "picture": True,
        "no_picture": None,
    }

    # the longest line the verdicts can make still leaves the agent room on the card
    far = {"dist": 1.4, "along": -1.2, "jaw": 0.9, "across": 0.7, "out": 0.0}
    far["miss"] = [("misses: past the finger ends", "x"), ("misses: outside the open jaws", "y")]
    card, caption, _ = tools._grasp_words("right", far)
    assert len(card) < 115 and len(caption) + len(" · the torso turns 12.3° by the end") <= 120
    assert "misses: past the finger ends" in card and "outside" not in card  # the first reason


async def test_a_motion_without_a_grasp_proposes_as_it_did(model, reach, tmp_path):
    box = _card_box(tmp_path)
    await box.upper_body(trajectory=reach["traj"], summary="tuck")
    assert set(_sent(box)) == {"rows", "hold", "summary"} and _sent(box)["summary"] == "tuck"
    assert "grasp" not in _grasp_event(box)


def test_straddle_verdict(model, reach):
    """Target at the grip: the jaws straddle it. 6 cm along the jaw, past the finger ends, behind
    the jaws or beside them: they do not, and the line says which limit it breaks."""
    q, g = reach["q"], np.array(reach["grip"])
    f, j = np.array(reach["hf"]["fingers"]), np.array(reach["jaw"])
    n = np.cross(f, j)

    def verdict(target):
        geo = tools._grasp_geometry(model, "right", list(target), IDLE, IDLE, q)
        return geo, tools._grasp_words("right", geo)

    geo, (card, _, agent) = verdict(g)
    assert not geo["miss"] and geo["dist"] < 1e-3 and card.endswith("· jaws straddle it")
    assert abs(geo["out"] - ub.GRIP_M) < 1e-3  # the target sits where the grip does
    # 6 cm across the jaws: outside the open jaws (90 mm, 35 mm to spare-adjusted each side)
    geo, (card, _, agent) = verdict(g + 0.06 * j)
    assert card == (
        "grasp right: grip 60 mm from target (fingers +0, jaw 60, across both 0 mm) · "
        "misses: outside the open jaws"
    )
    assert (
        "the jaws do not straddle it: it is 60 mm from the grip along the jaw, outside the fully "
        "open jaws (under 35 mm, a centimetre to spare each side)" in agent
    )
    # 3 cm along the jaw is still between them
    assert not verdict(g + 0.03 * j)[0]["miss"]
    # along the fingers: the jaws run 0.138-0.205 m from the wrist, the grip at 0.175
    geo, (card, _, agent) = verdict(g + 0.05 * f)
    assert card.endswith("(fingers +50, jaw 0, across both 0 mm) · misses: past the finger ends")
    assert "the target is 50 mm beyond the grip along the fingers" in agent
    assert "it sits 225 mm out along the fingers, past the finger ends (205 mm)" in agent
    geo, (card, _, agent) = verdict(g - 0.05 * f)
    assert card.endswith("(fingers -50, jaw 0, across both 0 mm) · misses: behind the jaws")
    assert "50 mm short of the grip along the fingers" in agent
    assert "nearer the wrist than the jaws (138-205 mm)" in agent
    # across both: the jaws are 44 mm thick
    assert not verdict(g + 0.02 * n)[0]["miss"]
    geo, (card, _, agent) = verdict(g + 0.03 * n)
    assert card.endswith("· misses: beside the jaws")
    assert "30 mm from the grip across both, beyond the jaws' half-thickness (22 mm)" in agent
    # two limits broken: the card names the first, the agent both
    geo, (card, _, agent) = verdict(g + 0.05 * f + 0.06 * j)
    assert card.endswith("· misses: past the finger ends") and "outside the fully open" in agent


async def test_the_card_carries_the_straddle_verdict_it_computed(model, reach, tmp_path):
    box = _card_box(tmp_path)
    target = (np.array(reach["grip"]) + 0.06 * np.array(reach["jaw"])).tolist()
    out = await box.upper_body(trajectory=reach["traj"], grasp={"target": target})
    assert _sent(box)["summary"].startswith(
        "grasp right: grip 60 mm from target (fingers +0, jaw 60, across both 0 mm) · "
        "misses: outside the open jaws"
    )
    pv = _sent(box)["preview"]
    assert pv["text"] == "grasp right: grip 60 mm from target · misses: outside the open jaws"
    assert "the jaws do not straddle it" in out and _grasp_event(box)["grasp"]["straddle"] is False


# ---- the picture -----------------------------------------------------------------------------


async def test_preview_block_is_whitelisted_and_under_4096_bytes(model, reach, tmp_path):
    box = _card_box(tmp_path)  # the gripper reports no width: both brackets
    out = await box.upper_body(trajectory=reach["traj"], grasp={"target": reach["grip"]})
    pv = _sent(box)["preview"]
    assert set(pv) == PREVIEW_KEYS
    assert (pv["kind"], pv["v"], pv["side"], pv["w"], pv["h"]) == ("grasp", 1, "right", 1280, 800)
    assert pv["calib_id"] and len(pv["calib_id"]) == 12
    size = len(json.dumps(pv).encode())
    assert 600 < size < 1100 < 4096, size  # measured: 828 B, ~920 with cam
    # the reach through the stock-slot calibration (test_gripper_overlay's numbers): the
    # target is the grip, so both land on (899.2, 296.2)
    _near(pv["grip_px"], [899.2, 296.2])
    _near(pv["target_px"], [899.2, 296.2])
    assert all(len(pv[k]) <= 16 for k in ("jaw_open", "jaw_closed", "approach"))
    assert (len(pv["jaw_open"]), len(pv["jaw_closed"]), len(pv["approach"])) == (10, 10, 6)
    # the open jaws' pads level with the grip, as head_look draws them
    level = sorted([pv["jaw_open"][2], pv["jaw_open"][7]])
    _near(level, [[864.4, 306.2], [939.1, 284.7]])
    assert pv["width_mm"] is None and pv["waist_moved_deg"] == 0.0
    assert pv["text"] == "grasp right: grip 0 mm from target · jaws straddle it"
    # the camera pose the marks were drawn for: the waist of the torso
    # the picture was taken from (SONIC_IDLE's three waist joints) and the body's IMU quaternion
    from capra.device.upper_body import SONIC_IDLE

    cam = pv["cam"]
    assert set(cam) == {"t", "waist", "quat"} and cam["t"] > 1e9
    assert cam["waist"] == [round(float(q), 4) for q in SONIC_IDLE[:3]]
    assert cam["quat"] is None or len(cam["quat"]) == 4
    for k in ("target_px", "grip_px", "tip_px", "wrist_px"):
        u, v = pv[k]
        assert math.isfinite(u) and -1280 <= u <= 2560 and -800 <= v <= 1600
    assert (
        "card picture: the live head-camera frame (calibration " + pv["calib_id"] + ") with the "
        "target (899.2, 296.2), and where this motion ends the grip (899.2, 296.2) and the jaws "
        "fully open (90 mm) and closed, the width being unknown (no reading from the right "
        "gripper: its service is not running)" in out
    )

    # the gripper reports its width: one bracket at it, no closed one
    box = _card_box(tmp_path / "w")
    _install(tmp_path / "w")
    _grip_reading(box.tap, width_mm=62.0)
    out = await box.upper_body(trajectory=reach["traj"], grasp={"target": reach["grip"]})
    pv = _sent(box)["preview"]
    assert pv["width_mm"] == 62.0 and pv["jaw_closed"] == [] and len(pv["jaw_open"]) == 10
    assert len(json.dumps(pv).encode()) < 800  # measured: 651 B, 744 with cam
    assert "and the jaws 62 mm apart, as the gripper reports" in out


def test_the_block_leaves_out_what_the_facade_would_refuse():
    """A point or a line further than a frame outside the frame is left out, a line never holds
    more than 16 points and no string more than 120 characters: the facade refuses a block past
    these, and the card would go with nothing."""

    class Calib:
        width, height, calib_id = 1280, 800, "c" * 200

    gm = {
        "side": "left",
        "grip": [640.0, 400.0],
        "tip": [3000.0, 400.0],  # past 2 w
        "wrist": None,  # not in the camera's view
        "pad_open": [[[1.0, 2.0]] * 5, None],
        "pad_closed": [[[1.0, 2.0]] * 9, [[1.0, 2.0]] * 9],  # 18 points
        "approach": [[0.0, 0.0], [0.0, -900.0]],  # past -h
        "width_mm": None,
        "waist_moved_deg": 0.0,
    }
    pv = tools._grasp_preview(gm, None, Calib(), "x" * 300)
    assert set(pv) == PREVIEW_KEYS
    assert (pv["grip_px"], pv["tip_px"], pv["wrist_px"], pv["target_px"]) == (
        [640.0, 400.0],
        None,
        None,
        None,
    )
    assert pv["jaw_open"] == [[1.0, 2.0]] * 5 and pv["jaw_closed"] == [] and pv["approach"] == []
    assert len(pv["text"]) == 120 and len(pv["calib_id"]) == 120


async def test_no_calibration_keeps_the_line_and_drops_the_picture(model, reach, tmp_path):
    line = (
        "grasp right: grip 0 mm from target (fingers +0, jaw 0, across both 0 mm) · jaws straddle"
    )
    # no calibration installed
    box = _card_box(tmp_path, calibrated=False)
    out = await box.upper_body(trajectory=reach["traj"], grasp={"target": reach["grip"]})
    sent = _sent(box)
    assert "preview" not in sent and sent["summary"].startswith(line)
    assert (
        "no picture on the card: not calibrated: no head-camera calibration is installed on this "
        "robot" in out
    )
    assert "the grasp line is on the card all the same" in out and "the jaws straddle it" in out
    ev = _grasp_event(box)["grasp"]
    assert ev["picture"] is False and ev["no_picture"].startswith("not calibrated")
    # a calibration of another camera is none for the camera the card shows
    box = _card_box(tmp_path / "o", calibrated=False)
    _install(tmp_path / "o", device="OTHER")
    out = await box.upper_body(trajectory=reach["traj"], grasp={"target": reach["grip"]})
    assert "preview" not in _sent(box) and _sent(box)["summary"].startswith(line)
    assert "no picture on the card: not calibrated for this frame: it comes from camera" in out
    # the camera sends nothing: no camera to match the calibration to
    box = _card_box(tmp_path / "n", frame=False)
    out = await box.upper_body(trajectory=reach["traj"], grasp={"target": reach["grip"]})
    assert "preview" not in _sent(box) and _sent(box)["summary"].startswith(line)
    assert "no picture on the card: no head-camera frame has arrived" in out


async def test_a_picture_that_cannot_be_drawn_leaves_the_line(model, reach, tmp_path, monkeypatch):
    def no_model(*a, **kw):
        raise ModuleNotFoundError("No module named 'mujoco'")

    monkeypatch.setattr(hv, "gripper_marks", no_model)
    box = _card_box(tmp_path)
    out = await box.upper_body(trajectory=reach["traj"], grasp={"target": reach["grip"]})
    assert "preview" not in _sent(box) and _sent(box)["summary"].startswith("grasp right: grip 0")
    assert (
        "no picture on the card: the picture could not be drawn (ModuleNotFoundError: No module "
        "named 'mujoco')" in out
    )


async def test_waist_move_is_captioned_not_refused(model, tmp_path):
    turned = list(IDLE)
    turned[0] -= 0.1  # waist yaw, 5.7° to the right (+0.1 brings the left gripper into the hip)
    traj = ub.trajectory_between(IDLE, turned, 3.0, model_xml=model)
    target = _in_torso_now(model, turned)
    box = _card_box(tmp_path)
    out = await box.upper_body(trajectory=traj, grasp={"target": target})
    pv = _sent(box)["preview"]  # proposed, with its picture
    assert pv["waist_moved_deg"] == pytest.approx(5.73, abs=0.01)
    assert pv["text"] == (
        "grasp right: grip 0 mm from target · jaws straddle it · the torso turns 5.7° by the end"
    )
    assert (
        "this motion turns your torso 5.7° by its end, and the camera rides the torso: the "
        "drawing is for the camera as it stands now, so the live picture moves off it while the "
        "motion plays" in out
    )
    # the jaws are drawn where they will be, seen from the camera as it stands now: the turned
    # pose's grip, in the torso at rest, through the calibration
    calib, _ = hv.load_calib_for(box.tap.latest("oak_rgb")[0], box.head_calib_path)
    uv, ok = calib.project_torso(np.array([target]))
    assert ok[0]
    _near(pv["grip_px"], uv[0], tol=0.2)  # the target went through 4-dp frames: 0.1 mm
    # below a degree the caption says nothing
    little = list(IDLE)
    little[0] += 0.01
    box = _card_box(tmp_path / "l")
    _install(tmp_path / "l")
    out = await box.upper_body(
        trajectory=ub.trajectory_between(IDLE, little, 2.0, model_xml=model),
        grasp={"target": _in_torso_now(model, little)},
    )
    assert "torso turns" not in _sent(box)["preview"]["text"] and "turns your torso" not in out


# ---- the arguments and the frame -------------------------------------------------------------


@pytest.mark.parametrize(
    "grasp, says",
    [
        ([0.4, -0.2, 0.2], "grasp must be {"),
        ({"target": [0.4, -0.2, 0.2], "taget": 1}, "taget is not one of its keys"),
        ({"side": "middle", "target": [0.4, -0.2, 0.2]}, "grasp's side must be 'right' or 'left'"),
        ({"target": [0.4, -0.2]}, "grasp's target must be [x, y, z]"),
        ({"target": [0.4, -0.2, math.nan]}, "grasp's target must be [x, y, z]"),
        ({"target": [0.4, -0.2, True]}, "grasp's target must be [x, y, z]"),
        ({"target": [0.4, -0.2, "0.2"]}, "grasp's target must be [x, y, z]"),
        ({"target": [392.0, -190.0, 173.0]}, "from your torso's origin, beyond any reach"),
        ({"target": [0.4, -0.2, 0.2], "frame": "12"}, "grasp's frame must be the frame number"),
        ({"target": [0.4, -0.2, 0.2], "frame": 99}, "grasp's frame: "),
    ],
    ids=[
        "not_a_dict",
        "typo",
        "side",
        "short",
        "nan",
        "bool",
        "text",
        "mm",
        "frame_text",
        "no_pin",
    ],
)
async def test_a_bad_grasp_is_refused_before_anything_is_proposed(tmp_path, grasp, says):
    box = _card_box(tmp_path, calibrated=False)
    t0 = time.monotonic()
    out = await box.upper_body(motion="wave_right", grasp=grasp)
    assert out.startswith("REFUSED: ") and says in out, out
    assert not [a for a, _ in box.probe.calls if a == "nav_upper_body"]
    assert time.monotonic() - t0 < 0.5
    refused = [e for e in box.events.events if e["kind"] == "device_result"][-1]
    assert refused["ok"] is False and refused["refused"] == out.removeprefix("REFUSED: ")[:200]


async def test_with_its_frame_the_target_is_refused_once_the_body_moved(model, reach, tmp_path):
    box = _card_box(tmp_path, frame=False)
    await _look(box, lambda: _feed(box.tap, 7))  # the look that pins frame 7
    _still(box.tap)
    out = await box.upper_body(
        trajectory=reach["traj"], grasp={"target": reach["grip"], "frame": 7}
    )
    assert _sent(box)["summary"].startswith("grasp right: grip 0 mm from target")
    assert "preview" in _sent(box)
    # the pelvis turns 5° after the frame: the target no longer means what it meant
    h = math.radians(5.0) / 2.0
    box.tap.offer(
        [b"state", json.dumps(_body(IDLE, time.time(), (math.cos(h), 0, 0, math.sin(h)))).encode()],
        now=time.time(),
    )
    box.probe.calls.clear()
    out = await box.upper_body(
        trajectory=reach["traj"], grasp={"target": reach["grip"], "frame": 7}
    )
    assert out.startswith(
        "REFUSED: grasp's frame 7: the body moved since the frame was captured: the pelvis turned"
    )
    assert not [a for a, _ in box.probe.calls if a == "nav_upper_body"]


async def test_a_model_that_cannot_place_the_gripper_refuses_the_card(
    model, reach, tmp_path, monkeypatch
):
    def broken(*a, **kw):
        raise ValueError("the robot model has no right wrist")

    monkeypatch.setattr(tools, "_grasp_geometry", broken)
    box = _card_box(tmp_path)
    out = await box.upper_body(trajectory=reach["traj"], grasp={"target": reach["grip"]})
    assert out == (
        "REFUSED: grasp: the robot model could not place your right gripper (ValueError: the "
        "robot model has no right wrist)"
    )
    assert not [a for a, _ in box.probe.calls if a == "nav_upper_body"]


def test_twin_upper_body_takes_no_grasp():
    """The twin has no head camera and no card: a rehearsal takes no grasp — and no stages (the
    twin rehearses one motion at a time): stages= is upper_body's last parameter, after
    grasp."""
    sig = inspect.signature(Toolbox.twin_upper_body)
    assert "grasp" not in sig.parameters and "stages" not in sig.parameters
    ub_sig = inspect.signature(Toolbox.upper_body)
    assert list(ub_sig.parameters)[-2:] == ["grasp", "stages"]
    assert ub_sig.parameters["grasp"].default is None
    assert ub_sig.parameters["stages"].default is None
    doc = inspect.getdoc(Toolbox.upper_body)
    assert 'grasp={"side": "right", "target": [x, y, z], "frame": N}' in doc
    assert "the line still goes on the card" in doc
    assert "stages OR a trajectory/motion, not both" in doc
    twin_doc = inspect.getdoc(Toolbox.twin_upper_body) or ""
    assert "grasp" not in twin_doc and "stages" not in twin_doc
