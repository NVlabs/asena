"""backends/g1_real/grasp against the REAL device server, offline: the live path of
"prompt -> mask -> 3D points" rehearsed without the robot.

The head-camera unit's two wires are fed by hand with one painted frame (colour JPEG + stereo
depth, as head_oak_server publishes them) and a body sample; a calibration is installed as
`just groot-headcalib-install` writes it. grab_look.grab then reads the look through
capra.device.client.Robot from the server's own /raw routes, points.load_look reads the files it
wrote, and locate.locate finds the painted bar where it was painted. What this cannot show is the
camera, the stereo and SAM on the real desk — only that the plumbing between them is right."""

from __future__ import annotations

import http.client
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("fastapi")

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from capra.device import head_view as hv  # noqa: E402
from capra.device.client import DeviceError, Robot  # noqa: E402
from capra.device.config import DeviceConfig  # noqa: E402
from capra.device.tap import WireTap  # noqa: E402
from capra.sensors import head_oak_calib as hoc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backends/g1_real/grasp"))
import grab_look  # noqa: E402
import locate  # noqa: E402
import points as pt  # noqa: E402
import selftest  # noqa: E402

RUN, SEQ, DEVICE = "a1b2c3d4", 42, "19443010514EAB2F00"


class _Reply:
    def __init__(self, body: bytes, headers):
        self._body, self.headers = body, headers

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class PaintedSegmenter:
    """Stands in for segment.Segmenter: the painted bar's mask, whatever the prompt."""

    def __init__(self, mask):
        self.mask = mask

    def predict(self, image_bgr=None, **prompt):
        vs, us = np.nonzero(self.mask)
        return {
            "mask": self.mask,
            "score": 0.97,
            "area": int(self.mask.sum()),
            "model": "painted",
            "bbox": (int(us.min()), int(vs.min()), int(us.max()), int(vs.max())),
            "prompt": {"points": [list(prompt["point"])], "labels": [1], "box": None, "text": None},
            "seconds": {"encode": 0.0, "prompt": 0.0},
        }


#: a depth image with a lens of its own (the device says its pixels need not be the colour's)
K_OWN = (selftest.K * [[0.97], [0.97], [1.0]]).tolist()
DIST_OWN = [0.0] * 14


@pytest.fixture(params=["aligned", "own lens"])
def device(request, tmp_path, monkeypatch):
    """(robot, masks, truth) — the real device app serving one painted look, and its client. The
    depth frame is either aligned to the colour frame (the same K and dist) or
    carries its own lens."""
    from fastapi.testclient import TestClient

    from capra.device.server import build_app, build_toolbox

    hoc._CACHE.clear()
    own = request.param == "own lens"
    lens = (np.array(K_OWN), np.array(DIST_OWN)) if own else ()
    image, depth, masks, n, c = selftest.paint(*lens)
    K, dist = selftest.K.tolist(), selftest.DIST.tolist()
    now = time.time()
    t_cap = now - 0.3
    common = {
        "seq": SEQ,
        "run": RUN,
        "t": t_cap,
        "t_cap": t_cap,
        "t_pub": t_cap + 0.01,
        "w": 1280,
        "h": 800,
        "geometry": "raw",
        "K": K,
        "dist": dist,
    }
    rgb_meta = {
        **common,
        "format": "jpeg",
        "socket": "CAM_A",
        "device_id": DEVICE,
        "model": "CameraModel.Perspective",
        "depth": True,
        "frame_geometry": None,
    }
    depth_meta = {
        **common,
        "fmt": "u16",
        "units": "mm",
        "invalid": 0,
        "aligned_to": "CAM_A",
        "baseline_m": 0.0754,
        "fx_mono": 568.1,
    }
    if own:
        depth_meta.update(K=K_OWN, dist=DIST_OWN)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    depth_mm = np.round(depth * 1000.0).astype("<u2")
    q = [0.0] * 29
    q[12:15] = selftest.WAIST
    state = {
        "t": t_cap + 0.02,
        "q": q,
        "dq": [0.0] * 29,
        "rpy": list(selftest.RPY),
        "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "mode_machine": 5,
    }
    tap = WireTap(None, None, oak_wire="tcp://127.0.0.1:1", oak_depth_wire="tcp://127.0.0.1:2")
    tap.offer([b"oak_depth", json.dumps(depth_meta).encode(), depth_mm.tobytes()], now=now - 0.2)
    tap.offer([b"oak_rgb", json.dumps(rgb_meta).encode(), jpeg.tobytes()], now=now - 0.2)
    tap.offer([b"state", json.dumps(state).encode(), b""], now=now - 0.2)

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.probe, box.main = FakeEndpoint({}), FakeEndpoint({})
    box.events = FakeEvents()
    box.tap = tap
    box.head_pins = hv.PinStore()
    box.head_calib_path = str(tmp_path / "head_oak_calib.json")
    result = {
        "frame": hoc.FRAME,
        "T_torso_cam_optical": selftest.T_CAM.tolist(),
        "rms_px": 0.6,
        "trustworthy": True,
        "camera_position_std_mm": [1.2, 0.9, 1.6],
        "camera_rotation_std_deg": [0.11, 0.08, 0.14],
        "frames_used": 19,
    }
    intr = {
        "K": K,
        "dist": dist,
        "width": 1280,
        "height": 800,
        "model": "CameraModel.Perspective",
        "socket": "CAM_A",
        "device_id": DEVICE,
        "depthai": "3.8.0",
    }
    Path(box.head_calib_path).write_text(json.dumps(hoc.make_doc(result, intr, {"chosen": "test"})))
    client = TestClient(build_app(box), client=("127.0.0.1", 4242))

    def urlopen(req, timeout=None):
        r = client.get(req.full_url.split("http://device", 1)[1], headers=dict(req.header_items()))
        headers = http.client.HTTPMessage()
        for k, v in r.headers.items():
            headers[k] = v
        if r.status_code >= 400:
            raise urllib.error.HTTPError(
                req.full_url, r.status_code, "refused", headers, io.BytesIO(r.content)
            )
        return _Reply(r.content, headers)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    robot = Robot("http://device")
    monkeypatch.setattr(robot, "_raw_headers", dict)
    yield (
        robot,
        masks,
        {
            "image": image,
            "depth": depth,
            "n": n,
            "c": c,
            "tap": tap,
            "now": now,
            "state": state,
            "calib": box.head_calib_path,
            "own": own,
        },
    )
    hoc._CACHE.clear()


def test_grab_look_reads_the_device_and_load_look_reads_what_it_wrote(device, tmp_path):
    robot, masks, truth = device
    info = grab_look.grab(robot, tmp_path / "live" / "a1")
    assert (info["seq"], info["run"]) == (SEQ, RUN) and info["calibration"] == "ok"
    assert info["warnings"] == [] and abs(info["body_gap_s"]) < 0.1 and info["age_s"] > 0.25
    look = pt.load_look(tmp_path / "live" / "a1")
    assert look["depth_m"] == pytest.approx(truth["depth"], abs=1e-9)  # whole millimetres
    assert look["K"] == pytest.approx(selftest.K) and look["dist"] == pytest.approx(selftest.DIST)
    if truth["own"]:  # the colour lens from _frame.json, the depth's own from the npz
        assert look["K_depth"] == pytest.approx(np.array(K_OWN)) and not look["dist_depth"].any()
    else:
        assert look["K_depth"] == pytest.approx(selftest.K)
    assert look["frame"]["seq"] == SEQ and look["frame"]["calibration"] == "ok"
    # the body sample is the frame's, to the 20 ms between them, and the look says so
    assert look["body_gap_s"] == pytest.approx(info["body_gap_s"]) == pytest.approx(0.02, abs=1e-3)
    assert look["frame"]["stale_body_ok"] is False and Path(info["files"]["rulers"]).exists()
    assert look["geometry"] == "raw" and look["image_bgr"].shape == (800, 1280, 3)
    assert np.abs(look["image_bgr"].astype(int) - truth["image"].astype(int)).mean() < 3.0  # JPEG
    assert look["waist"] == pytest.approx(selftest.WAIST) and look["rpy"] == pytest.approx(
        selftest.RPY
    )
    T = pt.load_calib(info["files"]["calib"])
    assert T == pytest.approx(selftest.T_CAM, abs=1e-12)
    # the frame a look pinned is asked for by name, and comes back the same
    truth["tap"].offer([b"state", json.dumps(truth["state"]).encode(), b""], now=time.time())
    again = grab_look.grab(robot, tmp_path / "live" / "a2", seq=SEQ, run=RUN)
    assert again["seq"] == SEQ
    assert Path(again["files"]["rgb"]).read_bytes() == Path(info["files"]["rgb"]).read_bytes()
    with pytest.raises(grab_look.LookError, match="the depth frame"):
        grab_look.grab(robot, tmp_path / "live" / "a3", seq=SEQ + 1)
    assert not (tmp_path / "live" / "a3_rgb.jpg").exists()


def test_a_pinned_frame_is_not_paired_with_the_body_of_now(device, tmp_path):
    """The review's case against the real device app: a frame held from five minutes ago, named
    by its seq, and a body wire whose newest sample has the waist 0.10 rad further round. The
    device serves the frame however old and only the NEWEST body sample: the two are not one
    look, and a plan made on them would put every arm target 33 mm off at 0.33 m."""
    robot, masks, truth = device
    import capra.device.server as srv

    later = truth["now"] + 300.0
    state = dict(truth["state"], t=later - 0.01, q=list(truth["state"]["q"]))
    state["q"][12] += 0.10
    truth["tap"].offer([b"state", json.dumps(state).encode(), b""], now=later - 0.01)
    real_time = srv.time.time
    try:
        srv.time.time = lambda: later
        with pytest.raises(grab_look.LookError, match=r"is \+300\.3 s from the frame") as err:
            grab_look.grab(robot, tmp_path / "pin", seq=SEQ, run=RUN)
        assert str(err.value).startswith("the body sample: the body sample is +300.3 s")
        assert "--stale-body-ok" in str(err.value) and not list(tmp_path.glob("pin*"))
        # a person's word that the robot has not moved since the pin: written, and marked
        info = grab_look.grab(robot, tmp_path / "pin", seq=SEQ, run=RUN, stale_body_ok=True)
    finally:
        srv.time.time = real_time
    assert info["body_gap_s"] == pytest.approx(300.29, abs=0.01)
    assert "accepted on --stale-body-ok" in info["warnings"][0]
    look = pt.load_look(tmp_path / "pin")
    # what that word covers: the waist the plan would use is the one of NOW
    assert look["waist"][0] == pytest.approx(selftest.WAIST[0] + 0.10)
    assert look["body_gap_s"] == pytest.approx(300.29, abs=0.01)
    assert look["frame"]["stale_body_ok"] is True and look["frame"]["seq"] == SEQ


def test_a_frame_the_calibration_was_not_solved_in_is_refused(device, tmp_path):
    robot, masks, truth = device
    tap = truth["tap"]
    meta, jpeg, _ = tap.latest("oak_rgb")
    dmeta, dpayload, _ = tap.latest("oak_depth")
    other, camera, now = SEQ + 2, "14442C10D13EABCE00", time.time()
    tap.offer([b"oak_depth", json.dumps(dict(dmeta, seq=other)).encode(), dpayload], now=now)
    rgb = dict(meta, seq=other, device_id=camera)  # the same picture, from another camera
    tap.offer([b"oak_rgb", json.dumps(rgb).encode(), jpeg], now=now)
    tap.offer([b"state", json.dumps(truth["state"]).encode(), b""], now=now)
    # the device still serves its calibration; it says this frame is not that camera's
    with pytest.raises(grab_look.LookError) as err:
        grab_look.grab(robot, tmp_path / "other", seq=other, run=RUN)
    assert str(err.value).startswith(
        f"the calibration: not calibrated for this frame: it comes from camera {camera}"
    )
    assert not list(tmp_path.glob("other*"))
    # the frame the calibration was solved in is a look still
    assert grab_look.grab(robot, tmp_path / "same", seq=SEQ, run=RUN)["calibration"] == "ok"


def test_the_live_chain_finds_the_painted_bar_where_it_is(device, tmp_path):
    robot, masks, truth = device
    info = grab_look.grab(robot, tmp_path / "a1")
    look = pt.load_look(tmp_path / "a1")
    T = pt.load_calib(info["files"]["calib"])
    found = locate.locate(
        look, T, PaintedSegmenter(masks["bar"]), point=(680.0, 510.0), height_m=0.02
    )
    obj = found["object"]
    base, a1, _ = selftest._frame(selftest.BAR, truth["n"], truth["c"])
    assert obj["method"] == "plane"
    assert np.linalg.norm(obj["centroid"] - (base + truth["n"] * 0.01)) < 0.002
    assert abs(float(obj["axes"][0] @ a1)) > 0.9995
    assert found["cloud"]["synthetic"] and found["scene"]["n_under"] > 100
    json.dumps(locate.report(found))


def test_every_refusal_is_a_look_error_in_the_devices_words(device, tmp_path):
    robot, masks, truth = device
    import capra.device.server as srv

    # no calibration installed: the camera works, pointing does not, and nothing is written
    Path(truth["calib"]).unlink()
    hoc._CACHE.clear()
    with pytest.raises(grab_look.LookError, match="the calibration: .*not calibrated"):
        grab_look.grab(robot, tmp_path / "nocal")
    assert not list(tmp_path.glob("nocal*"))
    # thirty seconds on with nothing new from the robot: the newest frame is stale...
    real_time = srv.time.time
    try:
        srv.time.time = lambda: truth["now"] + 30.0
        with pytest.raises(grab_look.LookError, match="the depth frame"):
            grab_look.grab(robot, tmp_path / "stale")
        # ...and so is the body sample, which the client reports through urllib, not DeviceError:
        # a frame named by its seq is served however old, the body is not
        with pytest.raises(grab_look.LookError, match="the body sample"):
            grab_look.grab(robot, tmp_path / "stale", seq=SEQ, run=RUN)
    finally:
        srv.time.time = real_time
    assert not list(tmp_path.glob("stale*"))
    # the device server itself is down
    down = Robot("http://127.0.0.1:9")
    down._raw_headers = dict
    import urllib.request as ur

    def refuse(req, timeout=None):
        raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))

    real = ur.urlopen
    ur.urlopen = refuse
    try:
        with pytest.raises((grab_look.LookError, DeviceError), match="does not answer|refused"):
            grab_look.grab(down, tmp_path / "down")
    finally:
        ur.urlopen = real
