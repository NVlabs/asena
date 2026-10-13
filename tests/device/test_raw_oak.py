"""The head OAK's raw path on the device server.

The tap: the oak_rgb (:5583) and oak_depth (:5585) wires arrive on two SUB threads, so a colour
frame finds its depth by (run, seq) in a short ring, never by arrival order; the body sample of a
frame is the one nearest its CAPTURE time; and the depth SUB bounds its queue before it connects.

/raw/oak, /raw/oak_depth and /raw/oak_calib: the agent's own code reads the camera through the
device server alone (the jail reaches nothing else). The JPEG is the wire's, byte for byte; a
frame is stale by its capture time however recently it arrived; a frame the agent looked at is
served by its (run, seq) after newer frames pushed it out of the ring; the depth npz loads with
allow_pickle=False; an unknown depth lens is said, never guessed; the calibration is served only
when it loads. The client's readers are driven through the same app.
"""

from __future__ import annotations

import dataclasses
import http.client
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from capra.device import head_view as hv  # noqa: E402
from capra.device.client import DeviceError, Robot  # noqa: E402
from capra.device.config import DeviceConfig  # noqa: E402
from capra.device.tap import (  # noqa: E402
    DEPTH_RCVHWM,
    HISTORY,
    OAK_DEPTH_TOPICS,
    OAK_TOPICS,
    WireTap,
)
from capra.sensors import head_oak_calib as hoc  # noqa: E402
from capra.sensors import oak_geometry as og  # noqa: E402
from capra.sensors.oak import OAK_DIST  # noqa: E402

# ---- the tap

RUN, RUN2 = "a1b2c3d4", "e5f60718"  # two unit starts: seq restarts at 1 in the second


def _rgb(seq: int, run: str, t_cap: float, depth: bool) -> list[bytes]:
    meta = {"seq": seq, "run": run, "t": t_cap, "t_cap": t_cap, "w": 1280, "h": 800}
    meta.update(format="jpeg", geometry="raw", depth=depth)
    return [b"oak_rgb", json.dumps(meta).encode(), f"jpeg {run} {seq}".encode()]


def _depth(seq: int, run: str, t_cap: float, w: int = 10, h: int = 8) -> list[bytes]:
    meta = {"seq": seq, "run": run, "t": t_cap, "t_cap": t_cap, "w": w, "h": h, "fmt": "u16"}
    img = np.full((h, w), 100 * seq, "<u2")  # the frame's seq, readable from its bytes
    return [b"oak_depth", json.dumps(meta).encode(), img.tobytes()]


def _state(t: float | None) -> list[bytes]:
    meta = {"q": [0.0] * 29, "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
    if t is not None:
        meta["t"] = t
    return [b"state", json.dumps(meta).encode(), b""]


def _until(pred, timeout_s: float = 5.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_tap_pairs_colour_with_depth_by_seq_across_two_wires():
    """Two real PUBs on loopback, published as head_oak_server does (depth first, every second
    seq): each colour frame that says depth finds exactly its own depth frame by (run, seq), a
    frame without one finds none, and a unit restart that repeats a seq never hands back the
    other run's frame."""
    zmq = pytest.importorskip("zmq")
    ctx = zmq.Context.instance()
    pubs, addrs = [], []
    for _ in range(2):
        s = ctx.socket(zmq.PUB)
        s.setsockopt(zmq.LINGER, 0)
        addrs.append(f"tcp://127.0.0.1:{s.bind_to_random_port('tcp://127.0.0.1')}")
        pubs.append(s)
    rgb_pub, depth_pub = pubs
    tap = WireTap(None, None, oak_wire=addrs[0], oak_depth_wire=addrs[1]).start()
    try:
        assert {t.name for t in tap._threads} == {f"wiretap:{a}" for a in addrs}

        # the SUBs join late (zmq's slow joiner): warm up until both threads hear their wire
        def warm():
            rgb_pub.send_multipart(_rgb(0, "warmup00", time.time(), False))
            depth_pub.send_multipart(_depth(0, "warmup00", time.time()))
            return tap.latest("oak_rgb") is not None and tap.latest("oak_depth") is not None

        assert _until(warm), "the loopback wires never connected"
        t0 = time.time()
        for seq in range(1, 13):
            has_depth = seq % 2 == 0
            if has_depth:
                depth_pub.send_multipart(_depth(seq, RUN, t0 + 0.1 * seq + 0.004))
            rgb_pub.send_multipart(_rgb(seq, RUN, t0 + 0.1 * seq, has_depth))
            time.sleep(0.005)
        assert _until(
            lambda: (
                tap.latest("oak_rgb")[0].get("seq") == 12
                and tap.latest("oak_depth")[0].get("seq") == 12
            )
        )

        # the colour ring keeps the newest eight, oldest first
        rgb = tap.recent("oak_rgb")
        assert [f[0]["seq"] for f in rgb] == list(range(5, 13))
        assert len(tap.recent("oak_depth")) <= HISTORY["oak_depth"] == 8
        for meta, payload, _t_rx in rgb:
            assert payload == f"jpeg {RUN} {meta['seq']}".encode()
            partner = tap.by_seq("oak_depth", meta["seq"], run=meta["run"])
            if not meta["depth"]:
                assert partner is None
                continue
            dmeta, dpay, _ = partner
            assert (dmeta["seq"], dmeta["run"]) == (meta["seq"], RUN)
            img = np.frombuffer(dpay, "<u2").reshape(dmeta["h"], dmeta["w"])
            assert np.all(img == 100 * meta["seq"])
        # what head_look does: the newest colour frame that has its depth
        paired = next(f for f in reversed(rgb) if tap.by_seq("oak_depth", f[0]["seq"], f[0]["run"]))
        assert paired[0]["seq"] == 12

        # the unit restarts: seq 2 again, a different exposure under a new run
        depth_pub.send_multipart(_depth(2, RUN2, t0 + 5.0))
        rgb_pub.send_multipart(_rgb(2, RUN2, t0 + 5.0, True))
        assert _until(lambda: tap.latest("oak_rgb")[0].get("run") == RUN2)
        assert _until(lambda: tap.latest("oak_depth")[0].get("run") == RUN2)
        old = tap.by_seq("oak_depth", 2, run=RUN)
        new = tap.by_seq("oak_depth", 2, run=RUN2)
        assert old[0]["run"] == RUN and new[0]["run"] == RUN2
        assert tap.by_seq("oak_depth", 2)[0]["run"] == RUN2  # no run given: the newest match
        # a frame that has left the ring is gone, never replaced by another run's
        assert tap.by_seq("oak_rgb", 2, run=RUN) is None
        assert tap.by_seq("oak_rgb", 2, run=RUN2)[1] == f"jpeg {RUN2} 2".encode()
        assert tap.by_seq("oak_rgb", 99) is None and tap.by_seq("oak_depth", 1, run=RUN) is None
    finally:
        tap.stop()
        for s in pubs:
            s.close(linger=0)


def test_tap_nearest_body_sample_by_capture_time():
    """The body sample of a frame is the kept one nearest its capture time, within 0.1 s; outside
    that, or for a frame whose sample is no longer kept, there is none. A frame without its own
    capture time never matches by the time it arrived."""
    tap = WireTap(None, None)
    t0 = 1_000.0
    for k in range(80):  # 4 s of body at 20 Hz, arriving 30 ms after capture
        tap.offer(_state(t0 + 0.05 * k), now=t0 + 0.05 * k + 0.03)
    kept = tap.recent("state")
    assert len(kept) == HISTORY["state"] == 60
    assert kept[0][0]["t"] == pytest.approx(t0 + 0.05 * 20)  # oldest first, 3 s back
    got = tap.nearest("state", t0 + 0.05 * 50 + 0.02)
    assert got[0]["t"] == pytest.approx(t0 + 0.05 * 50)
    assert tap.nearest("state", t0 + 0.05 * 50 - 0.02)[0]["t"] == pytest.approx(t0 + 0.05 * 50)
    # within 0.1 s of the newest sample, and not beyond
    last = t0 + 0.05 * 79
    assert tap.nearest("state", last + 0.09)[0]["t"] == pytest.approx(last)
    assert tap.nearest("state", last + 0.11) is None
    assert tap.nearest("state", last + 0.3, tol_s=0.5)[0]["t"] == pytest.approx(last)
    # a capture time the ring no longer covers has no sample (the nearest kept is 0.5 s away)
    assert tap.nearest("state", t0 + 0.05 * 10) is None
    # never matched by the receipt time: a sample that arrived a second late is found at the time
    # it was captured, not at the time it arrived
    tap.offer(_state(last + 0.05), now=last + 1.0)
    assert tap.nearest("state", last + 1.0) is None
    assert tap.nearest("state", last + 0.06)[2] == last + 1.0
    assert tap.nearest("state", float("nan")) is None and tap.nearest("state", "soon") is None
    assert tap.nearest("oak_rgb", last) is None  # nothing on that topic

    bare = WireTap(None, None)
    bare.offer(_state(None), now=t0)  # no capture time on the frame
    bare.offer([b"state", json.dumps({"t": "soon"}).encode(), b""], now=t0)
    bare.offer([b"state", json.dumps({"t": float("inf")}).encode(), b""], now=t0)
    assert len(bare.recent("state")) == 3 and bare.nearest("state", t0) is None
    # the drive republishes its latest sample: one capture time, two receipts; the later wins
    bare.offer(_state(t0 - 0.2), now=t0 + 0.01)
    bare.offer(_state(t0 - 0.2), now=t0 + 0.06)
    assert bare.nearest("state", t0 - 0.2)[2] == t0 + 0.06
    # any meta key names the capture time: the colour frame's t_cap
    bare.offer(_rgb(7, RUN, t0 + 1.0, False), now=t0 + 1.02)
    assert bare.nearest("oak_rgb", t0 + 1.05, key="t_cap")[0]["seq"] == 7


def test_depth_sub_sets_rcvhwm_4(monkeypatch):
    """The depth SUB (2 MB frames) sets RCVHWM 4 BEFORE it connects, where zmq applies it; every
    other wire keeps zmq's default. Each wire's SUB is driven through a recording socket."""
    zmq = pytest.importorskip("zmq")

    class _Sock:
        def __init__(self, log):
            self.log = log

        def setsockopt(self, opt, val):
            self.log.append(("setsockopt", opt, val))

        def connect(self, addr):
            self.log.append(("connect", addr))

        def recv_multipart(self):
            tap._stop.set()  # one poll, then the loop ends
            raise zmq.Again()

        def close(self, linger=None):
            self.log.append(("close",))

    logs: dict[str, list] = {}

    class _Ctx:
        def socket(self, kind):
            assert kind == zmq.SUB
            log = []
            logs[f"sock{len(logs)}"] = log
            return _Sock(log)

    monkeypatch.setattr(zmq.Context, "instance", lambda *a, **k: _Ctx())
    cfg = DeviceConfig()
    tap = WireTap(cfg.lidar_wire, cfg.body_wire, cfg.camera_wire, cfg.oak_wire, cfg.oak_depth_wire)
    specs = tap._specs()
    assert [s[0] for s in specs] == [
        "tcp://127.0.0.1:5561",
        "tcp://127.0.0.1:5573",
        "tcp://127.0.0.1:5571",
        "tcp://127.0.0.1:5583",
        "tcp://127.0.0.1:5585",
    ]
    by_addr = {s[0]: s for s in specs}
    assert by_addr[cfg.oak_wire][1:] == (OAK_TOPICS, None, None) == ((b"oak_rgb",), None, None)
    assert by_addr[cfg.oak_depth_wire][1:] == (OAK_DEPTH_TOPICS, None, DEPTH_RCVHWM)
    assert DEPTH_RCVHWM == 4
    for spec in specs:
        tap._stop.clear()
        before = set(logs)
        tap._run(*spec)
        (log,) = [logs[k] for k in set(logs) - before]
        hwm = [op for op in log if op[:2] == ("setsockopt", zmq.RCVHWM)]
        connect = log.index(("connect", spec[0]))
        assert ("setsockopt", zmq.SUBSCRIBE, spec[1][0]) in log and log[-1] == ("close",)
        if spec[0] == cfg.oak_depth_wire:
            assert hwm == [("setsockopt", zmq.RCVHWM, 4)]
            assert log.index(hwm[0]) < connect
        else:
            assert hwm == []


def test_tap_wires_default_to_the_head_oak_ports_and_empty_disables_them():
    cfg = DeviceConfig()
    assert (cfg.oak_wire, cfg.oak_depth_wire) == ("tcp://127.0.0.1:5583", "tcp://127.0.0.1:5585")
    assert cfg.head_calib_path == "~/.capra/head_oak_calib.json"
    # empty means off, as for the other wires; the old three-wire call is unchanged
    assert WireTap(None, None, None, "", "")._specs() == []
    assert [s[0] for s in WireTap(None, "tcp://b", oak_depth_wire="tcp://d")._specs()] == [
        "tcp://b",
        "tcp://d",
    ]
    assert WireTap(None, None).start()._threads == []


def test_tap_rings_are_bounded_and_other_topics_keep_only_the_newest():
    tap = WireTap(None, None)
    now = time.time()
    for seq in range(1, 21):
        tap.offer(_rgb(seq, RUN, now + seq, False), now=now + seq)
        tap.offer(_depth(seq, RUN, now + seq), now=now + seq)
    assert [f[0]["seq"] for f in tap.recent("oak_rgb")] == list(range(13, 21))
    assert [f[0]["seq"] for f in tap.recent("oak_depth")] == list(range(13, 21))
    assert tap.latest("oak_rgb")[0]["seq"] == 20  # latest() is unchanged
    # a topic without a ring: recent() is its newest frame, or nothing
    for k in range(3):
        tap.offer([b"slam_pose", json.dumps({"t": now + k}).encode()], now=now + k)
    assert [f[0]["t"] for f in tap.recent("slam_pose")] == [now + 2]
    assert tap.recent("rgb360") == [] and tap.by_seq("rgb360", 1) is None
    # the receipt time given is kept as given, zero included
    tap.offer(_state(5.0), now=0.0)
    assert tap.latest("state")[2] == 0.0
    # a suffix keys a topic two wires share apart ("gripper:<side>")
    tap.offer([b"gripper", json.dumps({"side": "right"}).encode()], now=now, suffix="right")
    tap.offer([b"gripper", json.dumps({"side": "left"}).encode()], now=now, suffix="left")
    assert tap.latest("gripper:right")[0]["side"] == "right"
    assert tap.latest("gripper:left")[0]["side"] == "left" and tap.latest("gripper") is None


# ---- /raw/oak, /raw/oak_depth, /raw/oak_calib

K = [[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]]
OAK14 = og.pad_dist(OAK_DIST).tolist()
DEVICE = "1844301011D5F12E00"
#: the stock D435 slot as T_torso<-optical (tests/test_head_oak_calib.py)
T_STOCK = [
    [0.0, -0.738455, 0.674302, 0.057624],
    [-1.0, 0.0, 0.0, 0.01753],
    [0.0, -0.674302, -0.738455, 0.42987],
    [0.0, 0.0, 0.0, 1.0],
]
#: depth as aligned to CAM_A by the unit (its own K and dist, as WIRE.md says)
K_D = [[566.9, 0.0, 640.1], [0.0, 566.8, 388.0], [0.0, 0.0, 1.0]]


def _oak_rgb(seq: int, run: str, t_cap: float, depth: bool, **over) -> list[bytes]:
    """An oak_rgb frame as head_oak_server publishes it; the payload names its frame."""
    meta = {
        "seq": seq,
        "run": run,
        "t": t_cap,
        "t_cap": t_cap,
        "t_pub": t_cap + 0.01,
        "w": 1280,
        "h": 800,
        "format": "jpeg",
        "socket": "CAM_A",
        "geometry": "raw",
        "device_id": DEVICE,
        "K": K,
        "dist": OAK14,
        "model": "CameraModel.Perspective",
        "fps": 10,
        "quality": 90,
        "dev_seq": seq + 100,
        "depth": depth,
        "frame_geometry": None,
    }
    meta.update(over)
    jpeg = b"\xff\xd8\xff\xe0" + f"frame {run} {seq}".encode() + bytes(range(256)) + b"\xff\xd9"
    return [b"oak_rgb", json.dumps(meta).encode(), jpeg]


def _depth_img(seq: int, w: int = 1280, h: int = 800) -> np.ndarray:
    img = (np.arange(w * h, dtype=np.uint32).reshape(h, w) % 4000 + 150 + seq).astype("<u2")
    img[::7, ::5] = 0  # holes
    return img


def _oak_depth(seq: int, run: str, t_cap: float, w: int = 1280, h: int = 800, **over):
    meta = {
        "seq": seq,
        "run": run,
        "t": t_cap,
        "t_cap": t_cap,
        "t_pub": t_cap + 0.01,
        "w": w,
        "h": h,
        "fmt": "u16",
        "units": "mm",
        "invalid": 0,
        "aligned_to": "CAM_A",
        "geometry": "raw",
        "K": K_D,
        "dist": OAK14,
        "baseline_m": 0.0751,
        "fx_mono": 283.5,
        "stereo": {"mono": [640, 400], "preset": "DEFAULT", "lr_check": True},
        "dt_rgb_ms": 0.0,
    }
    meta.update(over)
    return [b"oak_depth", json.dumps(meta).encode(), _depth_img(seq, w, h).tobytes()]


def _raw_box(tmp_path: Path, tap: WireTap | None, pins: bool = True):
    from capra.device.server import build_toolbox

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.probe, box.main = FakeEndpoint({}), FakeEndpoint({})
    box.events = FakeEvents()
    box.tap = tap
    # never the real ~/.capra: a calibration is installed per test
    box.head_calib_path = str(tmp_path / "head_oak_calib.json")
    if pins:
        box.head_pins = hv.PinStore()
    return box


def _oak_client(box, host: str = "127.0.0.1"):
    from fastapi.testclient import TestClient

    from capra.device.server import build_app

    return TestClient(build_app(box), client=(host, 4242))


def _oak_tap(wired: bool = True) -> WireTap:
    """A tap fed by hand. `wired` configures the head-camera wires (never started here), so a
    silent wire reads as 'the unit is not running', not 'no wire'."""
    if wired:
        return WireTap(None, None, oak_wire="tcp://127.0.0.1:1", oak_depth_wire="tcp://127.0.0.1:2")
    return WireTap(None, None)


def _install(tmp_path: Path, trustworthy: bool = True) -> Path:
    """A calibration file as `just groot-headcalib-install` writes it (the stock slot's pose)."""
    result = {
        "frame": hoc.FRAME,
        "T_torso_cam_optical": T_STOCK,
        "rms_px": 0.61,
        "trustworthy": trustworthy,
        "camera_position_std_mm": [1.2, 0.9, 1.6],
        "camera_rotation_std_deg": [0.11, 0.08, 0.14],
        "frames_used": 19,
    }
    intr = {
        "K": K,
        "dist": OAK14,
        "width": 1280,
        "height": 800,
        "model": "CameraModel.Perspective",
        "socket": "CAM_A",
        "device_id": DEVICE,
        "depthai": "3.8.0",
    }
    path = tmp_path / "head_oak_calib.json"
    path.write_text(json.dumps(hoc.make_doc(result, intr, {"chosen": "test"})))
    return path


@pytest.fixture
def _calib_cache():
    hoc._CACHE.clear()
    yield
    hoc._CACHE.clear()


class _Reply:
    def __init__(self, body: bytes, headers):
        self._body, self.headers = body, headers

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _robot(client, monkeypatch) -> Robot:
    """capra.device.client.Robot with urllib routed through the app, as the jailed agent's own
    code calls it on loopback (no token)."""

    def urlopen(req, timeout=None):
        path = req.full_url.split("http://device", 1)[1]
        r = client.get(path, headers=dict(req.header_items()))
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
    return robot


def test_raw_oak_serves_the_wire_jpeg_untouched_with_headers(tmp_path, monkeypatch, _calib_cache):
    now = time.time()
    tap = _oak_tap()
    tap.offer(_oak_depth(7, RUN, now - 0.296), now=now - 0.2)
    wire = _oak_rgb(7, RUN, now - 0.3, True)
    tap.offer(wire, now=now - 0.2)
    box = _raw_box(tmp_path, tap)
    client = _oak_client(box)

    r = client.get("/raw/oak")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content == wire[2]  # byte for byte: never decoded, never re-encoded
    h = r.headers
    assert (h["x-oak-seq"], h["x-oak-run"], h["x-oak-device"]) == ("7", RUN, DEVICE)
    assert (h["x-oak-width"], h["x-oak-height"], h["x-oak-pinned"]) == ("1280", "800", "false")
    assert float(h["x-oak-t-cap"]) == pytest.approx(now - 0.3, abs=1e-6)
    assert 0.25 < float(h["x-oak-age-s"]) < 1.5  # by capture time: 0.3 s plus the test's own
    info = json.loads(h["x-oak-meta"])
    assert info["K"] == K and info["dist"] == OAK14 and len(info["dist"]) == 14
    assert (info["geometry"], info["model"], info["depth"]) == (
        "raw",
        "CameraModel.Perspective",
        True,
    )
    # no calibration installed: the image still comes, and says pointing has no calibration
    assert info["calibration"] == (
        "not calibrated: no head-camera calibration is installed on this robot"
    )
    assert info["calib_id"] is None

    _install(tmp_path)
    info = json.loads(client.get("/raw/oak").headers["x-oak-meta"])
    assert info["calibration"] == "ok" and len(info["calib_id"]) == 12
    # another camera in the head: the calibration does not apply to its frames, and says why
    tap.offer(_oak_rgb(8, RUN, time.time(), False, device_id="OTHER"), now=time.time())
    info = json.loads(client.get("/raw/oak").headers["x-oak-meta"])
    assert info["calibration"].startswith("not calibrated for this frame: it comes from camera")
    assert info["calib_id"] is None and info["depth"] is False

    # the client: a dict with the headers read, since the seq is what names the frame later
    got = _robot(client, monkeypatch).raw_oak(seq=7)
    assert got["jpeg"] == wire[2] and (got["seq"], got["run"]) == (7, RUN)
    assert (got["w"], got["h"], got["device_id"], got["pinned"]) == (1280, 800, DEVICE, False)
    assert got["t_cap"] == pytest.approx(now - 0.3, abs=1e-6) and got["age_s"] > 0.25
    assert got["K"].shape == (3, 3) and np.array_equal(got["K"], np.asarray(K))
    assert got["dist"].shape == (14,) and got["depth"] is True
    assert got["calibration"] == "ok" and got["geometry"] == "raw"


def test_raw_oak_is_stale_by_capture_time_even_when_just_received(tmp_path, monkeypatch):
    """The unit publishes a frame the camera saw 9 s ago, just now: the receipt time is fresh,
    the frame is not. The newest frame is refused with its capture age; the same frame named by
    its seq is served, with that age."""
    now = time.time()
    tap = _oak_tap()
    tap.offer(_oak_rgb(3, RUN, now - 9.0, True), now=now)
    tap.offer(_oak_depth(3, RUN, now - 9.0, w=16, h=10), now=now)
    client = _oak_client(_raw_box(tmp_path, tap))
    for path, unit in (("/raw/oak", "oak"), ("/raw/oak_depth", "oak_stereo")):
        r = client.get(path)
        assert r.status_code == 503, path
        body = r.json()
        assert body["age_s"] == pytest.approx(9.0, abs=0.5) and body["unit"] == unit
        assert "captured 9." in body["message"] and "stale beyond 2 s" in body["message"]
        assert "STACK panel" in body["message"]
    named = client.get("/raw/oak?seq=3")
    assert named.status_code == 200 and float(named.headers["x-oak-age-s"]) == pytest.approx(
        9.0, abs=0.5
    )
    z = np.load(io.BytesIO(client.get("/raw/oak_depth?seq=3").content), allow_pickle=False)
    assert float(z["age_s"]) == pytest.approx(9.0, abs=0.5)

    # a frame without a capture time has no age: refused, never aged by its receipt
    bare = _oak_rgb(4, RUN, now, False)
    meta = {k: v for k, v in json.loads(bare[1]).items() if k not in ("t", "t_cap")}
    tap.offer([bare[0], json.dumps(meta).encode(), bare[2]], now=time.time())
    r = client.get("/raw/oak")
    assert r.status_code == 503 and "no capture time" in r.json()["message"]
    # a capture time ahead of this clock is no age either
    tap.offer(_oak_rgb(5, RUN, time.time() + 30.0, False), now=time.time())
    r = client.get("/raw/oak")
    assert r.status_code == 503 and "ahead of this computer's clock" in r.json()["message"]
    # the client says the server's words
    with pytest.raises(DeviceError, match="ahead of this computer's clock"):
        _robot(client, monkeypatch).raw_oak()


def test_raw_oak_missing_names_the_unit_and_lan_needs_the_token(tmp_path, monkeypatch):
    from capra.device import server as srv

    client = _oak_client(_raw_box(tmp_path, _oak_tap()))
    r = client.get("/raw/oak")
    assert r.status_code == 503 and r.json()["unit"] == "oak"
    msg = r.json()["message"]
    assert "no head-camera frame has arrived" in msg and "oak_stereo" in msg
    assert "ask the person to start it (the deck's STACK panel)" in msg
    r = client.get("/raw/oak_depth")
    assert r.status_code == 503 and r.json()["unit"] == "oak_stereo"
    assert "depth comes from the oak_stereo unit only" in r.json()["message"]
    # a device server started without the wires says so, rather than blaming the unit
    r = _oak_client(_raw_box(tmp_path, _oak_tap(wired=False))).get("/raw/oak")
    assert r.status_code == 503 and "started without the head-camera wire" in r.json()["message"]
    assert _oak_client(_raw_box(tmp_path, None)).get("/raw/oak").status_code == 503

    # loopback is open, the LAN needs the token (the jail reaches only loopback:5580)
    monkeypatch.setattr(srv, "_phase_token", lambda: "s3cret")
    assert _oak_client(_raw_box(tmp_path, _oak_tap())).get("/raw/oak").status_code == 503
    lan = _oak_client(_raw_box(tmp_path, _oak_tap()), host="10.0.0.9")
    for kind in ("oak", "oak_depth", "oak_calib"):
        r = lan.get(f"/raw/{kind}")
        assert r.status_code == 403 and r.json()["error"] == "auth", kind
        assert lan.get(f"/raw/{kind}", headers={"X-Capra-Token": "wrong"}).status_code == 403
        assert lan.get(f"/raw/{kind}", headers={"X-Capra-Token": "s3cret"}).status_code == 503
    assert lan.get("/raw/oak?seq=1&token=s3cret").status_code == 404


def test_pinned_frame_served_by_seq_after_newer_frames_and_depth_npz_round_trips(
    tmp_path, monkeypatch
):
    """A look pins frame 2 with its depth; 22 newer frames push it out of the tap's ring. It is
    still served by its seq, byte for byte, and its depth comes back through
    np.load(allow_pickle=False) equal to what the unit sent."""
    t0 = time.time() - 3.0
    tap = _oak_tap()
    wires = {}
    for seq in range(1, 5):
        if seq % 2 == 0:
            tap.offer(_oak_depth(seq, RUN, t0 + 0.1 * seq), now=t0 + 0.1 * seq)
        wires[seq] = _oak_rgb(seq, RUN, t0 + 0.1 * seq, seq % 2 == 0)
        tap.offer(wires[seq], now=t0 + 0.1 * seq)
    box = _raw_box(tmp_path, tap)
    rgb, dep = tap.by_seq("oak_rgb", 2, run=RUN), tap.by_seq("oak_depth", 2, run=RUN)
    box.head_pins.put(hv.Pin(RUN, 2, rgb, dep, None, time.time()))
    now = time.time()
    for seq in range(5, 27):
        t = now - 0.1 * (27 - seq)
        if seq % 2 == 0:
            tap.offer(_oak_depth(seq, RUN, t + 0.004, w=64, h=40), now=t)
        tap.offer(_oak_rgb(seq, RUN, t, seq % 2 == 0), now=t)
    assert tap.by_seq("oak_rgb", 2, run=RUN) is None and tap.by_seq("oak_depth", 2) is None
    client = _oak_client(box)

    r = client.get("/raw/oak?seq=2")
    assert r.status_code == 200 and r.content == wires[2][2]
    assert (r.headers["x-oak-seq"], r.headers["x-oak-pinned"]) == ("2", "true")
    assert float(r.headers["x-oak-age-s"]) > 2.5  # served however old: it was asked for by name
    assert json.loads(r.headers["x-oak-meta"])["depth"] is True

    r = client.get("/raw/oak_depth?seq=2")
    assert r.status_code == 200 and r.headers["content-type"] == "application/octet-stream"
    z = np.load(io.BytesIO(r.content), allow_pickle=False)  # plain arrays only
    assert z["depth_mm"].dtype == np.uint16 and z["depth_mm"].shape == (800, 1280)
    assert np.array_equal(z["depth_mm"], _depth_img(2))
    assert (int(z["seq"]), str(z["run"]), str(z["geometry"])) == (2, RUN, "raw")
    assert np.array_equal(z["K"], np.asarray(K_D)) and np.array_equal(z["dist"], OAK14)
    assert float(z["t_cap"]) == pytest.approx(t0 + 0.2) and bool(z["pinned"])
    assert float(z["baseline_m"]) == pytest.approx(0.0751) and str(z["aligned_to"]) == "CAM_A"
    assert "to_depth_pixel" in str(z["note"])

    # a frame still in the ring, not pinned, is served by seq too
    r = client.get("/raw/oak?seq=25")
    assert r.status_code == 200 and r.headers["x-oak-pinned"] == "false"
    assert json.loads(r.headers["x-oak-meta"])["depth"] is False
    r = client.get("/raw/oak_depth?seq=25")  # an odd seq: the unit sent no depth with it
    assert r.status_code == 404 and "has no depth frame" in r.json()["message"]

    # the client: the newest depth, then the colour frame of the same (run, seq)
    robot = _robot(client, monkeypatch)
    d = robot.raw_oak_depth()
    assert (d["seq"], d["run"], d["pinned"]) == (26, RUN, False)
    assert d["depth_mm"].shape == (40, 64) and np.array_equal(d["depth_mm"], _depth_img(26, 64, 40))
    c = robot.raw_oak(seq=d["seq"], run=d["run"])
    assert (c["seq"], c["depth"]) == (26, True)
    assert robot.raw_oak_depth(seq=2)["depth_mm"].shape == (800, 1280)

    # the camera restarts: seq 2 of the new run is another frame. While the ring holds it beside
    # the pinned one, seq=2 alone names two pictures; the run names each
    later = time.time()
    tap.offer(_oak_rgb(2, RUN2, later, False), now=later)
    r = client.get("/raw/oak?seq=2")
    assert r.status_code == 409 and r.json()["runs"] == [RUN, RUN2]
    r = client.get(f"/raw/oak?seq=2&run={RUN2}")
    assert r.status_code == 200 and r.headers["x-oak-run"] == RUN2
    assert r.headers["x-oak-pinned"] == "false"
    tap.offer(_oak_rgb(3, RUN2, later + 0.1, False), now=later + 0.1)
    for _ in range(8):  # the new run's frame 2 leaves the ring
        later += 0.1
        tap.offer(_oak_rgb(9, RUN2, later, False), now=later)
    r = client.get("/raw/oak?seq=2")
    assert r.status_code == 404 and "from before the camera restarted" in r.json()["message"]
    r = client.get(f"/raw/oak?seq=2&run={RUN}")
    assert r.status_code == 200 and r.content == wires[2][2] and r.headers["x-oak-run"] == RUN
    old = robot.raw_oak(seq=2, run=RUN)
    assert (old["jpeg"], old["run"], old["pinned"]) == (wires[2][2], RUN, True)
    assert np.array_equal(robot.raw_oak_depth(seq=2, run=RUN)["depth_mm"], _depth_img(2))
    with pytest.raises(DeviceError, match="from before the camera restarted"):
        robot.raw_oak_depth(seq=2)


def test_a_seq_pinned_in_two_camera_runs_needs_its_run(tmp_path, monkeypatch):
    """The endpoint's half: two looks pinned (RUN, 12) and,
    after a restart, (RUN2, 12). seq=12 alone is 409 naming both runs, colour and depth alike,
    never the newer served in silence (the rule is head_view.PinStore.lookup's, which the head
    tools follow too); a run named selects its frame; once the old pin lapses, seq=12 is the new
    run's frame again."""
    t0 = time.time()
    tap = _oak_tap()
    box = _raw_box(tmp_path, tap)
    wires = {}
    for run, t in ((RUN, t0 - 5.0), (RUN2, t0 - 1.0)):
        tap.offer(_oak_depth(12, run, t), now=t)
        wires[run] = _oak_rgb(12, run, t, True)
        tap.offer(wires[run], now=t)
        rgb, dep = tap.by_seq("oak_rgb", 12, run=run), tap.by_seq("oak_depth", 12, run=run)
        box.head_pins.put(hv.Pin(run, 12, rgb, dep, None, t))
    for seq in range(13, 30):  # the new run moves on: its frame 12 leaves the ring
        tap.offer(_oak_rgb(seq, RUN2, t0 - 1.0 + 0.01 * seq, False), now=t0)
    client = _oak_client(box)

    for what in ("oak", "oak_depth"):
        r = client.get(f"/raw/{what}?seq=12")
        assert r.status_code == 409, (what, r.text)
        assert r.json()["message"] == (
            f"frame 12 is held from 2 camera runs ({RUN}, {RUN2}): the camera restarted between "
            "them, so seq alone does not name one picture; add run= for the one you mean (each "
            "look and each reply here reports its frame's run)"
        )
        assert r.json()["runs"] == [RUN, RUN2] and r.json()["seq"] == 12
    for run in (RUN, RUN2):
        r = client.get(f"/raw/oak?seq=12&run={run}")
        assert r.status_code == 200 and r.content == wires[run][2]
        assert (r.headers["x-oak-run"], r.headers["x-oak-pinned"]) == (run, "true")
        r = client.get(f"/raw/oak_depth?seq=12&run={run}")
        z = np.load(io.BytesIO(r.content), allow_pickle=False)
        assert r.status_code == 200 and str(z["run"]) == run
    robot = _robot(client, monkeypatch)
    with pytest.raises(DeviceError, match="add run= for the one you mean"):
        robot.raw_oak(seq=12)
    assert robot.raw_oak(seq=12, run=RUN)["jpeg"] == wires[RUN][2]

    # the old run's pin lapses: seq=12 alone is the new run's frame
    old = box.head_pins.get(12, run=RUN)[0]
    box.head_pins.put(dataclasses.replace(old, t_pin=time.time() - 601.0))
    r = client.get("/raw/oak?seq=12")
    assert r.status_code == 200 and r.content == wires[RUN2][2]
    assert (r.headers["x-oak-run"], r.headers["x-oak-pinned"]) == (RUN2, "true")


def test_unknown_or_expired_seq_is_404(tmp_path, monkeypatch):
    now = time.time()
    tap = _oak_tap()
    for seq in range(1, 4):
        tap.offer(_oak_rgb(seq, RUN, now - 0.1 * (4 - seq), False), now=now)
    box = _raw_box(tmp_path, tap)
    client = _oak_client(box)

    r = client.get("/raw/oak?seq=99")
    assert r.status_code == 404
    assert r.json()["message"] == (
        "frame 99 is not held: only the camera's newest 8 frames are kept, and the frames a look "
        "pinned (for 10 min)"
    )
    assert client.get("/raw/oak_depth?seq=99").status_code == 404
    assert client.get(f"/raw/oak?seq=3&run={RUN2}").status_code == 404  # another run's seq 3

    # a pin past its time: said as expired, not as unknown
    old = tap.by_seq("oak_rgb", 1, run=RUN)
    box.head_pins.put(
        hv.Pin(RUN, 41, ({**old[0], "seq": 41}, old[1], old[2]), None, None, now - 601)
    )
    r = client.get("/raw/oak?seq=41")
    assert r.status_code == 404
    assert r.json()["message"] == "frame 41 expired (pins last 10 min); look again"
    assert client.get("/raw/oak_depth?seq=41").status_code == 404
    # a pin dropped for newer looks: said as dropped
    for seq in range(50, 59):
        box.head_pins.put(
            hv.Pin(RUN, seq, ({**old[0], "seq": seq}, old[1], old[2]), None, None, now)
        )
    r = client.get("/raw/oak?seq=50")
    assert r.status_code == 404 and "was dropped: only your last 8 looks are kept" in r.text
    assert client.get("/raw/oak?seq=58").status_code == 200

    r = client.get("/raw/oak?seq=twelve")
    assert r.status_code == 400 and "frame number" in r.json()["message"]
    with pytest.raises(DeviceError, match="frame 99 is not held"):
        _robot(client, monkeypatch).raw_oak(seq=99)


def test_depth_of_unknown_geometry_is_said_never_guessed(tmp_path):
    """WIRE.md: a depth frame whose own transformation says nothing carries geometry 'unknown'
    and null K and dist. The npz says 'unknown' with NaN intrinsics, never zeros (a pinhole
    guess) and never an object array; a 'raw' frame that lost its K is 'unknown' too."""
    now = time.time()
    tap = _oak_tap()
    client = _oak_client(_raw_box(tmp_path, tap))
    for seq, over in (
        (2, {"geometry": "unknown", "K": None, "dist": None}),
        (4, {"geometry": "raw", "K": None}),
        (6, {"geometry": "pinhole", "dist": []}),
        (8, {"geometry": None, "baseline_m": None, "fx_mono": None}),
    ):
        tap.offer(_oak_depth(seq, RUN, now, w=8, h=5, **over), now=now)
        z = np.load(io.BytesIO(client.get("/raw/oak_depth").content), allow_pickle=False)
        assert int(z["seq"]) == seq and str(z["geometry"]) == "unknown", over
        assert z["K"].shape == (3, 3) and np.isnan(z["K"]).all()
        assert z["dist"].shape == (14,) and np.isnan(z["dist"]).all()
        assert z["depth_mm"].shape == (5, 8)
    assert np.isnan(z["baseline_m"]) and np.isnan(z["fx_mono"])
    # a pinhole-aligned depth keeps its own K and zero coefficients: it is known
    tap.offer(_oak_depth(10, RUN, now, w=8, h=5, geometry="pinhole", dist=[0.0] * 14), now=now)
    z = np.load(io.BytesIO(client.get("/raw/oak_depth").content), allow_pickle=False)
    assert str(z["geometry"]) == "pinhole" and np.array_equal(z["K"], np.asarray(K_D))
    # a payload that is not h x w u16 is refused, not reshaped into something else
    bad = _oak_depth(12, RUN, now, w=8, h=5)
    tap.offer([bad[0], bad[1], bad[2][:-2]], now=now)
    r = client.get("/raw/oak_depth")
    assert r.status_code == 503 and "malformed" in r.json()["message"]


def test_raw_oak_calib_503_until_installed_then_serves_it(tmp_path, monkeypatch, _calib_cache):
    box = _raw_box(tmp_path, _oak_tap())
    client = _oak_client(box)
    robot = _robot(client, monkeypatch)
    r = client.get("/raw/oak_calib")
    assert r.status_code == 503 and r.json()["error"] == "not_calibrated"
    assert r.json()["message"] == (
        "not calibrated: no head-camera calibration is installed on this robot"
    )
    with pytest.raises(DeviceError, match="not calibrated: no head-camera calibration"):
        robot.raw_oak_calib()
    # an untrustworthy solve is refused like a missing one (there is no "load it anyway")
    _install(tmp_path, trustworthy=False)
    r = client.get("/raw/oak_calib")
    assert r.status_code == 503 and r.json()["error"] == "not_calibrated"
    assert "not trustworthy" in r.json()["message"]

    path = _install(tmp_path)
    r = client.get("/raw/oak_calib")
    assert r.status_code == 200 and r.json() == json.loads(path.read_text())
    calib, _ = hoc.load_head_calib(path)
    assert r.headers["x-oak-calib-id"] == calib.calib_id
    doc = robot.raw_oak_calib()
    assert doc["schema"] == hoc.SCHEMA and doc["camera"]["device_id"] == DEVICE
    assert doc["T_torso_cam_optical"] == T_STOCK

    # an empty path is "not installed", never the default file (installed here, under a
    # stand-in home)
    home = tmp_path / "home"
    (home / ".capra").mkdir(parents=True)
    _install(home / ".capra")
    monkeypatch.setenv("HOME", str(home))
    assert Path(DeviceConfig.head_calib_path).expanduser().exists()
    box.head_calib_path = ""
    assert client.get("/raw/oak_calib").json()["error"] == "not_calibrated"
    del box.head_calib_path  # a box built without one reads the default path
    assert client.get("/raw/oak_calib").status_code == 200


def test_main_passes_the_head_camera_flags_to_the_config_and_the_tap(tmp_path, monkeypatch):
    """--oak-wire, --oak-depth-wire and --head-calib reach DeviceConfig, and the tap starts with
    both head-camera wires, also when they are the only wires given."""
    import logging

    from capra.device import server as srv
    from capra.device import tap as tapmod

    seen: dict = {}

    def build_toolbox(cfg):
        seen["cfg"] = cfg
        return SimpleNamespace(toolset_name="raw")

    class Tap:
        def __init__(self, *wires, **kw):
            seen["wires"] = wires
            seen["kw"] = kw  # the gripper telemetry wires

        def start(self):
            return self

    monkeypatch.setattr(srv, "build_toolbox", build_toolbox)
    monkeypatch.setattr(srv, "build_app", lambda box: None)
    # the beacon's thread would call set_lane on the stub box every 30 s for the rest of the run
    monkeypatch.setattr(srv, "start_lane_beacon", lambda box, lane: seen.update(lane=lane))
    monkeypatch.setattr(tapmod, "WireTap", Tap)
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: None)
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **kw: None))

    def run(*argv):
        seen.clear()
        monkeypatch.setattr(sys, "argv", ["capra.device.server", *argv])
        srv.main()
        return seen.get("cfg"), seen.get("wires")

    cfg, wires = run()
    assert seen["lane"] == "coding_agent"  # every device server keeps the lane beacon fresh
    assert wires == (
        "tcp://127.0.0.1:5561",
        "tcp://127.0.0.1:5573",
        "tcp://127.0.0.1:5571",
        "tcp://127.0.0.1:5583",
        "tcp://127.0.0.1:5585",
    )
    assert cfg.head_calib_path == "~/.capra/head_oak_calib.json"
    assert seen["kw"] == {"gripper_wires": dict(cfg.gripper_wires)}
    calib = str(tmp_path / "calib.json")
    no_other = ("--lidar-wire", "", "--body-wire", "", "--camera-wire", "")
    cfg, wires = run(
        *no_other, "--oak-wire", "tcp://h:6583", "--oak-depth-wire", "", "--head-calib", calib
    )
    assert (cfg.oak_wire, cfg.oak_depth_wire, cfg.head_calib_path) == ("tcp://h:6583", "", calib)
    assert wires == ("", "", "", "tcp://h:6583", "")  # the head camera alone still starts the tap
    cfg, wires = run(*no_other, "--oak-wire", "", "--oak-depth-wire", "tcp://h:6585")
    assert wires == ("", "", "", "", "tcp://h:6585")
    cfg, wires = run(*no_other, "--oak-wire", "", "--oak-depth-wire", "")
    assert cfg.oak_wire == "" and wires is None  # no wire at all: no tap
