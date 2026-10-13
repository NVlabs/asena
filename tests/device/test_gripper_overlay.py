""": the YAM gripper drawn into the head camera's frame through the calibration
(capra/device/head_view.py gripper_marks / gripper_draw / gripper_words), the gripper telemetry the
device tap keys by side (capra/device/tap.py), and head_look(gripper=) (capra/device/tools.py).

The overlay is upper_body's MuJoCo FK, expressed in torso_link as the frame's torso stood, and
projected WITH the lens. The pixels pinned here were measured in the Phase 2D investigation, with the stock D435-slot pose as a synthetic calibration, the OAK's native K and its
OAK_DIST padded to 14 coefficients: pinhole alone would put the idle grip below the frame. Without
a calibration the overlay refuses by name and the picture still comes.

The tests that place the arm need mujoco and the Menagerie model:
uv run --no-sync --with mujoco python -m pytest tests/device/test_gripper_overlay.py
"""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from capra.device import head_view as hv  # noqa: E402
from capra.device import robot_model  # noqa: E402
from capra.device import upper_body as ub  # noqa: E402
from capra.device.config import DeviceConfig  # noqa: E402
from capra.device.tap import GRIPPER_TOPICS, WireTap  # noqa: E402
from capra.sensors import head_oak_calib as hoc  # noqa: E402
from capra.sensors import oak_geometry as og  # noqa: E402
from capra.sensors.oak import OAK_DIST  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backends/g1_real/head_calib"))
import fk  # noqa: E402

#: the OAK's native CAM_A intrinsics and its coefficients padded to depthai's 14
K = [[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]]
OAK14 = og.pad_dist(OAK_DIST).tolist()
DEVICE = "1844301011D5F12E00"
RUN = "a1b2c3d4e5f60718"
#: the stock depth-camera slot the OAK sits in, in optical axes: ArmFK().d435_prior() @
#: D435_BODY_TO_OPTICAL (head_calib/solve.py), 6 dp as the solve writes it
T_STOCK = [
    [0.0, -0.738455, 0.674302, 0.057624],
    [-1.0, 0.0, 0.0, 0.01753],
    [0.0, -0.674302, -0.738455, 0.42987],
    [0.0, 0.0, 0.0, 1.0],
]
D435_BODY_TO_OPTICAL = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float
)
IDLE = list(ub.SONIC_IDLE)
#: the example grasp: the right grip to this body-frame point from SONIC_IDLE
REACH_BODY = [0.40, -0.20, 0.95]


def _near(got, want, tol: float = 0.5) -> None:
    np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float), atol=tol)


def _level_with_grip(pads) -> np.ndarray:
    """The two pads' points level with the grip (each pad's middle point), sorted by u: the jaw
    axis carries no sign, so which pad is which is not asked."""
    return np.array(sorted(p[len(p) // 2] for p in pads))


# ---- fixtures -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model():
    """mujoco and the Menagerie G1 the YAM model is built from."""
    pytest.importorskip("mujoco")
    if not (REPO / robot_model.BASE).exists():
        pytest.skip("Menagerie G1 model not fetched")
    return REPO / ub.DEFAULT_MODEL


@pytest.fixture(scope="module")
def reach_q(model):
    return ub.solve_hands({"right": REACH_BODY}, IDLE, model, anchor="grip")["q"]


@pytest.fixture(autouse=True)
def _fresh_calib_cache():
    hoc._CACHE.clear()
    yield
    hoc._CACHE.clear()


def _install(folder: Path, dist=None, device: str = DEVICE, name="head_oak_calib.json") -> Path:
    """A calibration file as `just groot-headcalib-install` writes it, of the stock slot's pose."""
    result = {
        "frame": hoc.FRAME,
        "T_torso_cam_optical": T_STOCK,
        "rms_px": 0.61,
        "trustworthy": True,
        "camera_position_std_mm": [1.2, 0.9, 1.6],
        "camera_rotation_std_deg": [0.11, 0.08, 0.14],
        "frames_used": 19,
    }
    intr = {
        "K": K,
        "dist": OAK14 if dist is None else list(dist),
        "width": 1280,
        "height": 800,
        "model": "CameraModel.Perspective",
        "socket": "CAM_A",
        "device_id": device,
        "depthai": "3.8.0",
    }
    path = folder / name
    path.write_text(json.dumps(hoc.make_doc(result, intr, {"chosen": "test"})))
    return path


def _calib(folder: Path, **kw) -> hoc.HeadCalib:
    calib, why = hoc.load_head_calib(_install(folder, **kw))
    assert calib is not None, why
    return calib


_JPEG: dict = {}


def _grey_jpeg() -> bytes:
    if "grey" not in _JPEG:
        buf = io.BytesIO()
        Image.new("RGB", (1280, 800), (110, 110, 110)).save(buf, "JPEG", quality=90)
        _JPEG["grey"] = buf.getvalue()
    return _JPEG["grey"]


def _body(q17, t: float, quat=(1.0, 0.0, 0.0, 0.0)) -> dict:
    """A body wire sample whose upper-body joints are q17 (SONIC order), at capture time t."""
    q = [0.0] * 29
    for k, i in enumerate(ub.UB_FROM_BODY):
        q[i] = float(q17[k])
    return {"t": t, "q": q, "quat_wxyz": list(quat), "odom_position": [1.0, 2.0, 0.0]}


def _feed(
    tap, seq: int, q17=IDLE, t: float | None = None, quat=(1.0, 0.0, 0.0, 0.0), body: bool = True
) -> float:
    """One oak_rgb frame as the colour unit publishes it, and the body sample of its capture
    (none with body=False: the body wire is silent)."""
    t = time.time() if t is None else t
    meta = {
        "seq": seq,
        "run": RUN,
        "t": t,
        "t_cap": t,
        "t_pub": t + 0.01,
        "w": 1280,
        "h": 800,
        "format": "jpeg",
        "socket": "CAM_A",
        "geometry": "raw",
        "device_id": DEVICE,
        "K": K,
        "dist": OAK14,
        "model": "CameraModel.Perspective",
        "frame_geometry": None,
        "depth": False,
    }
    tap.offer([b"oak_rgb", json.dumps(meta).encode(), _grey_jpeg()], now=time.time())
    if body:
        tap.offer([b"state", json.dumps(_body(q17, t, quat)).encode(), b""], now=time.time())
    return t


def _still(tap, q17=IDLE) -> None:
    """A fresh body sample of the body standing as it stood: whether it moved is then 'no'."""
    tap.offer([b"state", json.dumps(_body(q17, time.time())).encode(), b""], now=time.time())


def _grip_reading(tap, side: str = "right", width_mm=62.0, t_wall: float | None = None) -> None:
    """One telemetry frame as the gripper service publishes it: TWO parts, keyed by its side."""
    snap = {"side": side, "state": "idle", "width_mm": width_mm, "homed": width_mm is not None}
    snap["t_wall"] = time.time() if t_wall is None else t_wall
    snap["instance"] = "i0"
    tap.offer([b"gripper", json.dumps(snap).encode()], now=time.time(), suffix=side)


def _box(tmp_path: Path):
    """The raw arm as build_toolbox makes it, with a colour-only tap fed by hand (the wire is
    configured, never started), the calibration slot and the agent's scratch in tmp."""
    from capra.device.server import build_toolbox

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.probe, box.main = FakeEndpoint({}), FakeEndpoint({})
    box.events = FakeEvents()
    box.tap = WireTap(None, None, oak_wire="tcp://127.0.0.1:1")
    box.head_calib_path = str(tmp_path / "head_oak_calib.json")  # never the real ~/.capra
    (tmp_path / "scratch").mkdir(exist_ok=True)
    box.agent_scratch_root = str(tmp_path / "scratch")
    return box


async def _look(box, feed=None, **kw):
    """head_look as the serving surfaces run it, with `feed()` called 0.05 s after the call
    started (the frame the camera captures meanwhile). (text, attachments, seconds)."""

    async def later():
        await asyncio.sleep(0.05)
        feed()

    task = asyncio.create_task(later()) if feed is not None else None
    t0 = time.monotonic()
    out = await box.head_look(**kw)
    took = time.monotonic() - t0
    if task is not None:
        await task
    return out, box.take_attachments(), took


def _result(box) -> dict:
    return [e for e in box.events.events if e["kind"] == "device_result"][-1]


def _proposal(rows, state: str = "proposed", src: str = "upper_body") -> dict:
    return {
        "status": "ok",
        "proposal": {"src": src, "state": state, "rows": rows, "t": 1000.0, "x": 0.0, "y": 0.0},
    }


# ---- where the gripper lands in the picture ------------------------------------------------------


def test_sonic_idle_right_gripper_lands_on_the_hand_computed_pixels(model, tmp_path):
    # the synthetic calibration is the stock slot the OAK sits in
    np.testing.assert_allclose(fk.ArmFK().d435_prior() @ D435_BODY_TO_OPTICAL, T_STOCK, atol=1e-6)
    calib = _calib(tmp_path)
    gm = hv.gripper_marks(IDLE, IDLE, "right", calib, model_xml=model)
    _near(gm["grip"], [865.1, 727.5])
    _near(gm["tip"], [863.5, 722.8])
    _near(gm["wrist"], [877.8, 764.6])
    _near(_level_with_grip(gm["pad_open"]), [[843.4, 756.4], [886.4, 697.6]])
    assert gm["hidden"] == [] and gm["side"] == "right"
    # the frame's own pose is hand_frames in the torso frame, the grasp planner's numbers
    hf = ub.hand_frames(IDLE, model, frame="torso")["right"]
    for name, key in (("wrist", "pos"), ("grip", "grip"), ("tip", "tip")):
        _near(gm["torso"][name], hf[key], tol=1e-4)
    assert gm["waist_moved_deg"] == pytest.approx(0.0, abs=1e-9)
    # everything drawn went through the calibration's own projection, lens and fold check included
    # (the torso copy is rounded to 0.1 mm: 0.04 px here)
    uv, ok = calib.project_torso(np.array([gm["torso"]["grip"]]))
    assert ok.all()
    _near(gm["grip"], uv[0], tol=0.1)


def test_adr121_reach_grip_projects_to_899_296(model, reach_q, tmp_path):
    calib = _calib(tmp_path)
    grip = ub.hand_frames(reach_q, model, frame="torso")["right"]["grip"]
    _near(grip, [0.3919, -0.1896, 0.1728], tol=2e-4)
    # solve_hands locks the waist: seen from the idle frame or the reach's, the torso is one
    for q_cam in (IDLE, reach_q):
        gm = hv.gripper_marks(reach_q, q_cam, "right", calib, model_xml=model)
        _near(gm["grip"], [899.2, 296.2])
        _near(_level_with_grip(gm["pad_open"]), [[864.4, 306.2], [939.1, 284.7]])
        assert gm["waist_moved_deg"] == pytest.approx(0.0, abs=1e-6)
        assert gm["hidden"] == []


def test_pinhole_only_would_put_the_idle_grip_outside_the_frame(model, tmp_path):
    lens = hv.gripper_marks(IDLE, IDLE, "right", _calib(tmp_path), model_xml=model)
    flat = _calib(tmp_path, dist=[0.0] * 14, name="pinhole.json")
    pinhole = hv.gripper_marks(IDLE, IDLE, "right", flat, model_xml=model)
    _near(pinhole["grip"], [914.7, 802.0])
    assert pinhole["grip"][1] > 800 - 0.5 > lens["grip"][1]  # below the last row, and inside
    whole = hv.window(None)
    assert "grip (914.7, 802.0), outside the frame" in hv.gripper_words(
        pinhole, "as this frame shows it", whole, 1280, 800
    )
    words = hv.gripper_words(lens, "as this frame shows it", whole, 1280, 800)
    assert "grip (865.1, 727.5), tip (863.5, 722.8), wrist (877.8, 764.6)" in words
    # a crop elsewhere says what it leaves out
    crop = hv.window([200, 200], 2.0)
    assert "grip (865.1, 727.5), outside this window" in hv.gripper_words(
        lens, "as this frame shows it", crop, 1280, 800
    )


def test_unknown_width_draws_open_and_closed_and_a_known_width_draws_one(model, tmp_path):
    calib = _calib(tmp_path)
    unknown = hv.gripper_marks(IDLE, IDLE, "right", calib, model_xml=model)
    known = hv.gripper_marks(IDLE, IDLE, "right", calib, width_m=0.062, model_xml=model)
    assert (unknown["width_mm"], unknown["open_mm"]) == (None, 90.0)  # open_gap_m 0.09
    assert (known["width_mm"], known["open_mm"], known["pad_closed"]) == (62.0, 62.0, None)

    def gap(gm) -> float:
        a, b = _level_with_grip(gm["pad_open"])
        return float(np.hypot(*(a - b)))

    assert gap(unknown) == pytest.approx(90 * 0.81, rel=0.03)  # 0.81 px per mm at the idle grip
    assert gap(known) / gap(unknown) == pytest.approx(62 / 90, rel=0.02)
    # closed, the two pads meet on the fingers' line, through the grip; pad a starts at the finger
    # ends and pad b ends there, so the two together are one bracket
    a, b = unknown["pad_closed"]
    _near(a, b[::-1], tol=1e-6)
    _near(a[len(a) // 2], unknown["grip"], tol=0.02)
    _near(a[0], unknown["tip"], tol=0.02)  # the jaws end where the fingers do (0.205 m)
    oa, ob = np.array(unknown["pad_open"][0]), np.array(unknown["pad_open"][1])
    _near((oa[0] + ob[-1]) / 2.0, unknown["tip"], tol=1.5)  # the finger ends, either side
    _near((oa[-1] + ob[0]) / 2.0, a[-1], tol=1.5)  # the jaws' base
    for bad in (-0.01, math.nan, "62", True):
        with pytest.raises(ValueError):
            hv.gripper_marks(IDLE, IDLE, "right", calib, width_m=bad, model_xml=model)

    # drawn: both colours without a width, the open one alone with it
    def colour_px(png: bytes, rgb) -> int:
        arr = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
        return int((arr == np.array(rgb, dtype=np.uint8)).all(axis=2).sum())

    for crop, zoom in ((None, 2.0), (unknown["grip"], 3.0)):
        win = hv.window(crop, zoom)
        both = hv.render(_grey_jpeg(), win, hv.gripper_draw(unknown))
        one = hv.render(_grey_jpeg(), win, hv.gripper_draw(known))
        assert colour_px(both, hv.GRIP_OPEN) > 20 and colour_px(both, hv.GRIP_CLOSED) > 5
        assert colour_px(one, hv.GRIP_OPEN) > 20 and colour_px(one, hv.GRIP_CLOSED) == 0
    # the grip and the wrist are named in the picture; the jaws are told apart by their colour
    for gm in (unknown, known):
        assert {m["label"] for m in hv.gripper_draw(gm) if m.get("label")} == {"grip", "wrist"}
    whole = hv.window(None)
    assert (
        "jaws: width unknown (not homed), so fully open (90 mm, magenta) and closed (violet) are "
        "both drawn" in hv.gripper_words(unknown, "now", whole, 1280, 800, "not homed")
    )
    assert "jaws: 62 mm apart as the gripper reports it (magenta)" in hv.gripper_words(
        known, "now", whole, 1280, 800
    )


def test_a_pose_that_turns_the_waist_is_drawn_against_the_frame_and_said(model, tmp_path):
    """The camera rides torso_link: a pose that turns the waist is drawn where its gripper would be
    against the scene as the frame shows it, p = R^T (p_body - pos) with the FRAME's torso, not
    where the turned torso's own camera would see it."""
    calib = _calib(tmp_path)
    turned = list(IDLE)
    turned[0] += 0.1  # waist yaw
    gm = hv.gripper_marks(turned, IDLE, "right", calib, model_xml=model)
    assert gm["waist_moved_deg"] == pytest.approx(math.degrees(0.1), abs=0.01)
    body = np.array(ub.hand_frames(turned, model, frame="body")["right"]["grip"])
    tf = ub.torso_frame(IDLE, model)
    expect = np.array(tf["R"]).T @ (body - np.array(tf["pos"]))
    _near(gm["torso"]["grip"], expect, tol=3e-4)
    own = np.array(ub.hand_frames(turned, model, frame="torso")["right"]["grip"])
    assert np.linalg.norm(own - expect) > 0.02
    words = hv.gripper_words(gm, "at the pose you gave", hv.window(None), 1280, 800, "x")
    assert "that pose turns your torso 5.7° from this frame's, and the camera rides the torso" in (
        words
    )
    assert "turns your torso" not in hv.gripper_words(
        hv.gripper_marks(IDLE, IDLE, "right", calib, model_xml=model),
        "now",
        hv.window(None),
        1280,
        800,
    )
    with pytest.raises(ValueError, match="17 joint angles"):
        hv.gripper_marks(IDLE[:16], IDLE, "right", calib, model_xml=model)
    with pytest.raises(ValueError, match="side must be"):
        hv.gripper_marks(IDLE, IDLE, "middle", calib, model_xml=model)


def test_what_the_camera_cannot_show_is_said_and_not_drawn():
    """A part behind the camera or past the lens model's fold has no pixel: it is named, never
    drawn at a pixel that shows something else."""
    gm = {
        "side": "right",
        "wrist": [100.0, 100.0],
        "grip": None,
        "tip": [1300.0, 10.0],
        "pad_open": [None, [[1.0, 2.0], [3.0, 4.0]]],
        "pad_closed": None,
        "approach": [[100.0, 100.0], [120.0, 90.0]],
        "width_mm": 62.0,
        "open_mm": 62.0,
        "waist_moved_deg": 0.0,
        "torso": {"grip": [0.1, -0.2, 0.3]},
        "hidden": ["grip", "pad_open"],
    }
    words = hv.gripper_words(gm, "now", hv.window(None), 1280, 800)
    assert "grip: not in this camera's view, tip (1300.0, 10.0), outside the frame, " in words
    assert "wrist (100.0, 100.0) · the grip in your torso frame [0.100, -0.200, 0.300] m" in words
    assert words.endswith(" · not drawn, out of this camera's view: the jaws")
    drawn = hv.gripper_draw(gm)
    assert [m.get("label") for m in drawn if "u" in m] == ["wrist"]
    assert [m["color"] for m in drawn if "poly" in m] == [hv.GRIP_AXIS, hv.GRIP_OPEN]


# ---- the gripper telemetry on the device tap ----------------------------------------------------


def _until(pred, timeout_s: float = 5.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_tap_keys_the_two_grippers_apart():
    """Both gripper services publish b"gripper" (two-part frames): keyed by the topic alone, the
    last one to speak answered for both sides. Keyed by the wire's side, each keeps its own."""
    zmq = pytest.importorskip("zmq")
    cfg = DeviceConfig()
    assert cfg.gripper_wires == (
        ("right", "tcp://127.0.0.1:5576"),
        ("left", "tcp://127.0.0.1:5578"),
    )
    specs = WireTap(None, None, gripper_wires=dict(cfg.gripper_wires))._specs()
    assert specs == [
        ("tcp://127.0.0.1:5576", GRIPPER_TOPICS, "right", None),
        ("tcp://127.0.0.1:5578", GRIPPER_TOPICS, "left", None),
    ]
    assert GRIPPER_TOPICS == (b"gripper",)  # the telemetry, never the b"event" frames
    # the config's pairs are taken as they are; an empty wire leaves its side off
    assert WireTap(None, None, gripper_wires=cfg.gripper_wires)._specs() == specs
    off = WireTap(None, None, gripper_wires={"right": "tcp://x", "left": ""})._specs()
    assert [s[2] for s in off] == ["right"]
    assert WireTap(None, None)._specs() == []  # no gripper wires unless asked
    # the device server hands the config's wires to its tap
    from capra.device import server

    assert "gripper_wires=dict(cfg.gripper_wires)" in inspect.getsource(server.main)

    ctx = zmq.Context.instance()
    pubs, addrs = [], []
    for _ in range(2):
        s = ctx.socket(zmq.PUB)
        s.setsockopt(zmq.LINGER, 0)
        addrs.append(f"tcp://127.0.0.1:{s.bind_to_random_port('tcp://127.0.0.1')}")
        pubs.append(s)
    right, left = pubs
    tap = WireTap(None, None, gripper_wires={"right": addrs[0], "left": addrs[1]}).start()
    try:

        def snap(side, width):
            return [b"gripper", json.dumps({"side": side, "width_mm": width}).encode()]

        def warm():  # the SUBs join late (zmq's slow joiner)
            right.send_multipart(snap("right", 1.0))
            left.send_multipart(snap("left", 2.0))
            return (
                tap.latest("gripper:right") is not None and tap.latest("gripper:left") is not None
            )

        assert _until(warm), "the loopback wires never connected"
        right.send_multipart(snap("right", 62.0))
        left.send_multipart([b"event", json.dumps({"event": "homed"}).encode()])
        left.send_multipart(snap("left", 80.0))  # the left speaks last
        assert _until(
            lambda: (
                tap.latest("gripper:right")[0]["width_mm"] == 62.0
                and tap.latest("gripper:left")[0]["width_mm"] == 80.0
            )
        )
        r, lf = tap.latest("gripper:right"), tap.latest("gripper:left")
        assert r[0]["side"] == "right" and lf[0]["side"] == "left" and r[0] != lf[0]
        assert r[1] == b"" and lf[1] == b""  # two-part frames: no payload
        assert tap.latest("gripper") is None and tap.latest("event") is None
        assert tap.latest("event:left") is None
    finally:
        tap.stop()
        for s in pubs:
            s.close(linger=0)


# ---- head_look(gripper=) -------------------------------------------------------------------------


async def test_uncalibrated_overlay_refuses_and_the_image_is_shown(tmp_path):
    box = _box(tmp_path)
    out, imgs, _ = await _look(box, lambda: _feed(box.tap, 12), gripper="now")
    assert len(imgs) == 1 and "image attached" in out
    assert (
        "gripper overlay refused: not calibrated: no head-camera calibration is installed on this "
        "robot" in out
    )
    # the calibration line and the frame are as they were
    assert "calibration: not calibrated: no head-camera calibration is installed" in out
    assert "pinned: frame 12" in out
    res = _result(box)
    assert res["ok"] is True and res["calibrated"] is False
    assert res["gripper"]["drawn"] is False and res["gripper"]["mode"] == "now"
    assert res["gripper"]["refused"].startswith("not calibrated")
    # the calibration refuses first, whatever else the overlay lacks (no card pending here)
    box.probe = FakeEndpoint({"pixel_proposal": _proposal([], state="denied")})
    out, imgs, _ = await _look(box, frame=12, gripper="proposal")
    assert len(imgs) == 1 and "gripper overlay refused: not calibrated: no head-camera" in out
    # a calibration of another camera is no calibration for this frame
    _install(tmp_path, device="OTHER")
    out, imgs, _ = await _look(box, frame=12, gripper="now")
    assert len(imgs) == 1
    assert "gripper overlay refused: not calibrated for this frame: it comes from camera" in out
    # a plain look's event carries no gripper field
    out, imgs, _ = await _look(box, frame=12)
    assert "gripper" not in _result(box) and "gripper overlay" not in out


async def test_a_model_that_cannot_place_the_arm_refuses_the_overlay_not_the_look(
    tmp_path, monkeypatch
):
    def no_model(*a, **kw):
        raise ModuleNotFoundError("No module named 'mujoco'")

    monkeypatch.setattr(hv, "gripper_marks", no_model)
    box = _box(tmp_path)
    _install(tmp_path)
    out, imgs, _ = await _look(box, lambda: _feed(box.tap, 5), gripper="now")
    assert len(imgs) == 1 and "calibration: ok" in out
    assert (
        "gripper overlay refused: the robot model could not place your arm here "
        "(ModuleNotFoundError: No module named 'mujoco')" in out
    )
    assert _result(box)["gripper"]["drawn"] is False
    # a frame without a body sample of its capture time: where the arm was is unknown
    box = _box(tmp_path)
    out, imgs, _ = await _look(box, lambda: _feed(box.tap, 6, body=False), gripper="now")
    assert len(imgs) == 1 and "pinned: frame 6" in out
    assert "gripper overlay refused: this frame has no body sample with your joints" in out


async def test_the_frames_own_gripper_is_drawn_through_the_calibration(model, tmp_path):
    box = _box(tmp_path)
    _install(tmp_path)
    t = time.time() + 0.05
    _grip_reading(box.tap, width_mm=62.0, t_wall=t)
    out, imgs, _ = await _look(box, lambda: _feed(box.tap, 12, t=t), gripper="now")
    assert len(imgs) == 1 and "calibration: ok" in out
    assert (
        "gripper (right, as this frame shows it): grip (865.1, 727.5), tip (863.5, 722.8), "
        "wrist (877.8, 764.6) · the grip in your torso frame [0.134, -0.255, -0.262] m · "
        "jaws: 62 mm apart as the gripper reports it (magenta)" in out
    )
    g = _result(box)["gripper"]
    assert g["drawn"] is True and g["width_mm"] == 62.0 and g["refused"] is None
    _near(g["grip"], [865.1, 727.5])
    # the attached picture carries the jaws (the look is whole-frame: 0.6 display px per pixel)
    pic = np.asarray(Image.open(io.BytesIO(imgs[0]["data"])).convert("RGB")).astype(int)
    x, y = hv.window(None).to_display(*g["grip"])
    patch = pic[int(y) - 30 : int(y) + 30, int(x) - 30 : int(x) + 30]
    magenta = (patch[..., 0] > 200) & (patch[..., 1] < 150) & (patch[..., 2] > 150)
    assert magenta.sum() > 10

    # the frame's jaws are the reading pinned WITH it: a later reading changes nothing on re-show
    _grip_reading(box.tap, width_mm=0.0, t_wall=t + 1.0)
    out, _, _ = await _look(box, frame=12, gripper="now")
    assert "jaws: 62 mm apart as the gripper reports it" in out
    assert _result(box)["gripper"]["width_mm"] == 62.0
    # the width, and why it is unknown: a new frame whose reading says not homed
    t2 = time.time() + 0.05
    _grip_reading(box.tap, width_mm=None, t_wall=t2)
    out, _, _ = await _look(box, lambda: _feed(box.tap, 13, t=t2), gripper="now")
    assert "jaws: width unknown (the right gripper is not homed, so it reports no width)" in out
    assert _result(box)["gripper"]["width_mm"] is None
    # a frame with no reading within 2 s of its capture (the left service never ran)
    out, _, _ = await _look(box, frame=12, gripper="now", side="left")
    assert "gripper (left, as this frame shows it): grip (" in out
    assert "no reading from the left gripper within 2 s of this frame's capture" in out
    # a pose other than the frame's is drawn with the jaws as they are NOW
    _grip_reading(box.tap, width_mm=40.0)
    _still(box.tap)
    out, _, _ = await _look(box, frame=12, gripper="pose", q17=IDLE)
    assert "jaws: 40 mm apart as the gripper reports it" in out


async def test_proposal_overlay_uses_the_pending_cards_final_row(model, reach_q, tmp_path):
    box = _box(tmp_path)
    _install(tmp_path)
    rows = [[0.0, *IDLE], [2.0, *[round(float(v), 4) for v in reach_q]]]
    box.probe = FakeEndpoint({"pixel_proposal": _proposal(rows)})
    out, imgs, _ = await _look(box, lambda: _feed(box.tap, 30), gripper="proposal")
    assert len(imgs) == 1
    assert "gripper (right, where the pending arm proposal ends): grip (899.2, 296.2)" in out
    assert ("pixel_proposal", {}) in box.probe.calls
    g = _result(box)["gripper"]
    assert g["mode"] == "proposal" and g["drawn"] is True and g["waist_moved_deg"] == 0.0
    _near(g["grip"], [899.2, 296.2])
    # the frame's own gripper is the idle one: the card's final row is what was drawn
    out, _, _ = await _look(box, frame=30, gripper="now")
    assert "grip (865.1, 727.5)" in out
    # a pose given as q17 is drawn the same way
    _still(box.tap)
    out, _, _ = await _look(box, frame=30, gripper="pose", q17=rows[-1][1:])
    assert "gripper (right, at the pose you gave): grip (899.2, 296.2)" in out

    # nothing pending: refused by name, and the picture still comes
    for reply, says in (
        (_proposal(rows, state="done_arrived"), "the last one is done_arrived"),
        (_proposal(rows, src="pixel"), "no arm proposal is waiting on the person's card\n"),
        ({"status": "ok", "proposal": {}}, "no arm proposal is waiting on the person's card\n"),
        ({"status": "error", "message": "probe down"}, "could not be read (probe down)"),
        (_proposal([[0.0, 0.1]]), "the pending arm proposal carries no final pose"),
    ):
        box.probe.replies["pixel_proposal"] = reply
        _still(box.tap)
        out, imgs, _ = await _look(box, frame=30, gripper="proposal")
        assert len(imgs) == 1 and "gripper overlay refused: " in out and says in out + "\n", out


async def test_another_pose_is_refused_once_the_body_moved_and_the_frames_own_is_not(
    model, tmp_path
):
    box = _box(tmp_path)
    _install(tmp_path)
    await _look(box, lambda: _feed(box.tap, 7), gripper="now")
    turned = list(IDLE)
    turned[0] += 0.1
    _still(box.tap)
    out, _, _ = await _look(box, frame=7, gripper="pose", q17=turned)
    assert "gripper (right, at the pose you gave)" in out
    assert "that pose turns your torso 5.7° from this frame's" in out
    # the pelvis turns 5° after the frame: a pose other than the frame's no longer lands where the
    # frame shows the scene; the frame's own gripper is what the frame shows, whatever came after
    h = math.radians(5.0) / 2.0
    box.tap.offer(
        [
            b"state",
            json.dumps(_body(IDLE, time.time(), (math.cos(h), 0.0, 0.0, math.sin(h)))).encode(),
        ],
        now=time.time(),
    )
    out, imgs, _ = await _look(box, frame=7, gripper="pose", q17=turned)
    assert len(imgs) == 1
    assert "gripper overlay refused: the body moved since the frame was captured: the pelvis" in out
    out, _, _ = await _look(box, frame=7, gripper="now")
    assert "gripper (right, as this frame shows it): grip (865.1, 727.5)" in out


@pytest.mark.parametrize(
    "kw, says",
    [
        ({"gripper": "later"}, "gripper must be 'now'"),
        ({"gripper": "now", "side": "middle"}, "side must be 'right' or 'left'"),
        ({"gripper": "now", "q17": IDLE}, "q17 is read only with gripper='pose'"),
        ({"gripper": "pose"}, "q17 must be 17 joint angles in radians"),
        ({"gripper": "pose", "q17": IDLE[:16]}, "q17 must be 17 joint angles in radians"),
        ({"gripper": "pose", "q17": [*IDLE[:16], "0.1"]}, "q17 must be 17 joint angles"),
        ({"gripper": "pose", "q17": [*IDLE[:16], True]}, "q17 must be 17 joint angles"),
        ({"gripper": "pose", "q17": [*IDLE[:16], math.nan]}, "q17 must be 17 joint angles"),
        ({"gripper": "pose", "q17": [*IDLE[:16], 4.0]}, "radians within ±π"),
    ],
    ids=[
        "mode",
        "side",
        "q17_without_pose",
        "pose_without_q17",
        "short",
        "text",
        "bool",
        "nan",
        "deg",
    ],
)
async def test_bad_gripper_arguments_are_refused_before_any_wait(tmp_path, kw, says):
    box = _box(tmp_path)  # no frame ever comes: a look that passed its arguments would wait
    out, imgs, took = await _look(box, **kw)
    assert out.startswith("REFUSED: ") and says in out and imgs == [], out
    assert took < 0.3


def test_head_look_lists_the_gripper_arguments_in_its_schema():
    from capra.device.tools import Toolbox

    sig = inspect.signature(Toolbox.head_look)
    assert [p for p in sig.parameters][-4:] == ["gripper", "q17", "side", "save_dir"]
    assert (sig.parameters["gripper"].default, sig.parameters["side"].default) == ("", "right")
    doc = inspect.getdoc(Toolbox.head_look)
    assert "gripper: draws your `side` gripper" in doc and "'proposal'" in doc and "q17" in doc
    assert "torso_points, the gripper and point_to_3d refuse" in doc
