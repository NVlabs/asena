"""The deck: the head camera on a grasp card.

- The viewer serves ``/frame/oak``: a 640x400 JPEG of the newest ``oak_rgb`` (the head OAK's
  topic on :5583, merged in by ``--oak-pub``); a "waiting" PNG when there is no frame or it is
  more than 2 s old. ``/api/frame`` reports the head camera's age.
- The supervisor's deck unit and the Mac's ``groot-deck`` both pass ``--oak-pub …:5583``.
- The agent deck shows a HEAD CAM pane only on a grasp card, in the SAFETY PLAN's place and
  request slot, and draws the record's preview block over it with the canvas API; an
  upper_body card never draws a goal at the map origin; ``?demo=grasp`` shows the pane.

The deck's own JavaScript runs under node against a stub DOM — the exact functions from the
page.
"""

# ruff: noqa: E501  — the embedded JavaScript harness keeps its own line lengths
from __future__ import annotations

import importlib.util
import io
import json
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
zmq = pytest.importorskip("zmq")
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DECK = (REPO / "asena/web/static/g1_agent_deck.html").read_text()


# ---- the viewer: /frame/oak ------------------------------------------------------------------


def _jpeg(w: int, h: int, rgb=(200, 30, 30), right=None) -> bytes:
    im = Image.new("RGB", (w, h), rgb)
    if right is not None:  # a right half of another colour, to prove the whole frame came through
        im.paste(Image.new("RGB", (w // 2, h), right), (w // 2, 0))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    return b.getvalue()


class _Tap:
    """The surface build_app reads, with frames and ages the test sets."""

    def __init__(self, latest=None, ages=None, rtt_ms=1.0, offset_s=0.0, body_ring=()):
        from asena.web.g1_real_viewer import DecisionLog

        self.decisions = DecisionLog()
        self.latest = dict(latest or {})
        self._ages = dict(ages or {})
        self.rtt_ms, self.offset_s = rtt_ms, offset_s  # the ping loop's answer: a verified clock
        self.body_ring = list(body_ring)

    def get_latest(self, topic):
        return self.latest.get(topic)

    def snapshot(self):
        return (dict(self.latest), [], {})

    def ages(self):
        return dict(self._ages)

    def stats(self):
        return {}


def _client(tap):
    from fastapi.testclient import TestClient

    from asena.web.g1_real_viewer import build_app

    return TestClient(build_app(tap))


def _image(r):
    return Image.open(io.BytesIO(r.content))


from asena.sensors import oak_geometry as og  # noqa: E402
from asena.sensors.oak import OAK_DIST  # noqa: E402

#: the OAK's native intrinsics, its coefficients padded to depthai's 14, a device (as the unit
#: publishes them: what head_oak_calib.calib_matches reads)
K = [[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]]
OAK14 = og.pad_dist(OAK_DIST).tolist()
DEVICE = "1844301011D5F12E00"
META = {
    "seq": 7,
    "run": "a1",
    "t": 1.0,
    "t_cap": 1.0,
    "t_pub": 1.0,
    "w": 1280,
    "h": 800,
    "format": "jpeg",
    "socket": "CAM_A",
    "device_id": DEVICE,
    "geometry": "raw",
    "K": K,
    "dist": OAK14,
    "model": "CameraModel.Perspective",
    "frame_geometry": None,
}


def _meta(age_s: float = 0.1, **over) -> dict:
    """A frame captured age_s ago on the robot's clock (the fake tap's offset is 0)."""
    t = time.time() - age_s
    m = dict(META, t=t, t_cap=t, t_pub=t + 0.01)
    m.update(over)
    return m


def _install(folder: Path, device: str = DEVICE) -> Path:
    """A calibration file as `just groot-headcalib-install` writes it (the stock slot's pose)."""
    from asena.sensors import head_oak_calib as hoc

    t_stock = [
        [0.0, -0.738455, 0.674302, 0.057624],
        [-1.0, 0.0, 0.0, 0.01753],
        [0.0, -0.674302, -0.738455, 0.42987],
        [0.0, 0.0, 0.0, 1.0],
    ]
    result = {
        "frame": hoc.FRAME,
        "T_torso_cam_optical": t_stock,
        "rms_px": 0.61,
        "trustworthy": True,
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
        "device_id": device,
        "depthai": "3.8.0",
    }
    path = folder / "head_oak_calib.json"
    path.write_text(json.dumps(hoc.make_doc(result, intr, {"chosen": "test"})))
    return path


def _body(t: float, waist=(-0.0136, 0.0262, 0.1345), quat=(1.0, 0.0, 0.0, 0.0)) -> dict:
    q = [0.0] * 29
    q[12:15] = list(waist)
    return {"t": t, "q": q, "quat_wxyz": list(quat)}


def test_frame_oak_is_a_waiting_png_without_a_frame_or_when_stale():
    from asena.device import head_view
    from asena.web import g1_real_viewer as v

    assert v.OAK_FRAME_STALE_S == head_view.OAK_STALE_S == 2.0, (
        "the deck and head_look agree on stale"
    )
    none = _client(_Tap()).get("/frame/oak")
    assert none.status_code == 200 and none.headers["content-type"] == "image/png"
    assert _image(none).size == (240, 240), "the square 'waiting' image, not a frame"
    assert none.headers["cache-control"].startswith("no-store")

    jpeg = _jpeg(1280, 800)
    stale = _client(_Tap({"oak_rgb": (_meta(2.5), jpeg)}, {"oak_rgb": 0.01})).get("/frame/oak")
    assert stale.headers["content-type"] == "image/png" and _image(stale).size == (240, 240)
    assert stale.content != none.content, "stale says how old; no-frame says waiting"
    no_clock = _client(_Tap({"oak_rgb": (_meta(0.1), jpeg)}, {"oak_rgb": 0.1}, rtt_ms=None)).get(
        "/frame/oak"
    )
    assert no_clock.headers["content-type"] == "image/png", "no verified clock: not a live frame"
    torn = _client(_Tap({"oak_rgb": (_meta(0.1), b"\xff\xd8 not a jpeg")}, {"oak_rgb": 0.1})).get(
        "/frame/oak"
    )
    assert torn.status_code == 200 and torn.headers["content-type"] == "image/png"

    at_edge = _client(_Tap({"oak_rgb": (_meta(1.9), jpeg)}, {"oak_rgb": 1.9})).get("/frame/oak")
    assert at_edge.headers["content-type"] == "image/jpeg", "stale is MORE than 2 s"
    assert _client(_Tap()).get("/frame/nope").status_code == 404


def test_frame_oak_is_stale_by_capture_time_and_reports_pose_and_calibration(tmp_path, monkeypatch):
    """Receipt age read a frame captured 9 s ago but
    delivered just now as live, and (t_pub - t_cap) + receipt age still missed a delayed
    delivery. The capture age is now on the robot's clock, through the ping loop's offset. A live
    frame says the body's pose at its capture (from the samples around it: none when the body
    moved through it) and the installed calibration's id, only when that calibration was solved
    in this frame's image."""
    from asena.web import g1_real_viewer as v

    jpeg = _jpeg(1280, 800)
    # delayed publication, and delayed DELIVERY (published at once, queued 9 s): both stale
    late_pub = _meta(9.0, t_pub=time.time() - 0.01)
    r = _client(_Tap({"oak_rgb": (late_pub, jpeg)}, {"oak_rgb": 0.01})).get("/frame/oak")
    assert r.headers["content-type"] == "image/png" and "X-Oak-Live" not in r.headers
    late_rx = _meta(9.0, t_pub=time.time() - 8.99)
    r = _client(_Tap({"oak_rgb": (late_rx, jpeg)}, {"oak_rgb": 0.01})).get("/frame/oak")
    assert r.headers["content-type"] == "image/png" and "X-Oak-Live" not in r.headers
    # the robot's clock is what counts: a frame 0.1 s old on a robot 5 s ahead of this host
    ahead = _Tap(
        {"oak_rgb": (dict(_meta(0.1), t_cap=time.time() + 4.9), jpeg)},
        {"oak_rgb": 0.1},
        offset_s=5.0,
    )
    assert _client(ahead).get("/frame/oak").headers["X-Oak-Live"] == "1"
    no_stamp = {k: x for k, x in _meta(0.1).items() if k not in ("t_cap",)}
    r = _client(_Tap({"oak_rgb": (no_stamp, jpeg)}, {"oak_rgb": 0.01})).get("/frame/oak")
    assert r.headers["content-type"] == "image/png", "no capture time: not live"
    assert v._oak_capture_age(_meta(0.3), _Tap())[0] == pytest.approx(0.3, abs=0.05)
    assert v._oak_capture_age(_meta(0.3), _Tap(rtt_ms=900.0)) == (None, "clock unverified")

    # a live frame: the body samples within OAK_POSE_TOL_S of its capture give its pose
    fresh = _meta(0.05)
    t_cap = fresh["t_cap"]
    still = [_body(t_cap + dt) for dt in (-0.1, -0.05, 0.02, 0.07)]
    monkeypatch.setattr(v, "HEAD_CALIB_PATH", str(tmp_path / "none.json"))
    tap = _Tap({"oak_rgb": (fresh, jpeg)}, {"oak_rgb": 0.01}, body_ring=still)
    r = _client(tap).get("/frame/oak")
    assert r.headers["content-type"] == "image/jpeg" and r.headers["X-Oak-Live"] == "1"
    assert r.headers["X-Oak-Seq"] == "7" and r.headers["X-Oak-Run"] == "a1"
    assert r.headers["X-Oak-Waist"] == "-0.0136,0.0262,0.1345"
    assert r.headers["X-Oak-Quat"] == "1.00000,0.00000,0.00000,0.00000"
    assert r.headers["X-Oak-Size"] == "1280x800" and r.headers["X-Oak-Device"] == DEVICE
    assert "X-Oak-Calib-Id" not in r.headers, "no calibration installed on this host"
    assert "not calibrated" in r.headers["X-Oak-Calib-Why"]
    # the body moved THROUGH the capture (a waist turn, then back within 100 ms): no one pose —
    # the newest sample alone certified the card's pose for a frame taken turned
    moving = [_body(t_cap - 0.05, waist=(-0.1136, 0.0262, 0.1345)), _body(t_cap + 0.1)]
    tap.body_ring = moving
    r = _client(tap).get("/frame/oak")
    assert r.headers["X-Oak-Live"] == "1" and "X-Oak-Waist" not in r.headers
    tap.body_ring = [_body(t_cap - 0.05, quat=(0.9998, 0.0, 0.0175, 0.0)), _body(t_cap + 0.1)]
    assert "X-Oak-Waist" not in _client(tap).get("/frame/oak").headers, "a 2° pelvis turn"
    # samples too far from the capture describe other moments: no pose
    tap.body_ring = [_body(t_cap - 0.6), _body(t_cap + 0.4)]
    assert "X-Oak-Waist" not in _client(tap).get("/frame/oak").headers
    # the installed calibration's id, the one the card's preview names — for THIS frame's image
    calib = _install(tmp_path)
    monkeypatch.setattr(v, "HEAD_CALIB_PATH", str(calib))
    tap.body_ring = still
    r = _client(tap).get("/frame/oak")
    from asena.sensors import head_oak_calib as hoc

    assert r.headers["X-Oak-Calib-Id"] == hoc.load_head_calib(calib)[0].calib_id
    # the same file over another camera's frame, or a scaled one: no id
    other = _Tap({"oak_rgb": (dict(fresh, device_id="other"), jpeg)}, {"oak_rgb": 0.01})
    r = _client(other).get("/frame/oak")
    assert "X-Oak-Calib-Id" not in r.headers and "camera other" in r.headers["X-Oak-Calib-Why"]
    scaled = _Tap({"oak_rgb": (dict(fresh, w=640, h=400), jpeg)}, {"oak_rgb": 0.01})
    assert "X-Oak-Calib-Id" not in _client(scaled).get("/frame/oak").headers
    # a reinstall is seen
    _install(tmp_path, device="other")
    r2 = _client(tap).get("/frame/oak")
    assert "X-Oak-Calib-Id" not in r2.headers, "the reinstalled file is another camera's"


def test_the_deck_keeps_time_by_the_oak_units_clock_not_the_stream_servers():
    """The SLAM topology of `groot-up` has no stream-server REP on :5560, so
    the tap's ping never answers and a clock gate on it would never let a frame be live. The
    deck pings the head OAK unit's own REP (:5584), up whenever the head camera is; the body
    samples come from their own SUB (_BodyRing), not the merged tap."""
    from fastapi.testclient import TestClient

    from asena.web import g1_real_viewer as v
    from asena.web.g1_real_viewer import build_app

    jpeg = _jpeg(1280, 800)
    fresh = _meta(0.05)
    still = [_body(fresh["t_cap"] + dt) for dt in (-0.05, 0.05)]
    tap = _Tap({"oak_rgb": (fresh, jpeg)}, {"oak_rgb": 0.01}, rtt_ms=None)  # :5560 silent
    ring = types.SimpleNamespace(samples=lambda: list(still))
    clock = types.SimpleNamespace(rtt_ms=1.0, offset_s=0.0)
    r = TestClient(build_app(tap, body_ring=ring, oak_clock=clock)).get("/frame/oak")
    assert r.headers["X-Oak-Live"] == "1" and r.headers["X-Oak-Waist"] == "-0.0136,0.0262,0.1345"
    clock.rtt_ms = None  # the unit stopped answering: nothing is live, however fresh the tap
    tap.rtt_ms = 1.0
    r = TestClient(build_app(tap, body_ring=ring, oak_clock=clock)).get("/frame/oak")
    assert r.headers["content-type"] == "image/png" and "X-Oak-Live" not in r.headers

    # the two live objects against real sockets on loopback
    import zmq

    ctx = zmq.Context.instance()
    rep = ctx.socket(zmq.REP)
    rep_port = rep.bind_to_random_port("tcp://127.0.0.1")
    pub = ctx.socket(zmq.PUB)
    pub_port = pub.bind_to_random_port("tcp://127.0.0.1")
    stop = threading.Event()

    def serve():
        rep.setsockopt(zmq.RCVTIMEO, 200)
        while not stop.is_set():
            try:
                q = rep.recv_json()
            except zmq.Again:
                continue
            rep.send_json(
                {"status": "ok", "t_server": time.time() + 2.0, "t_client": q.get("t_client")}
            )

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    try:
        clk = v._OakClock(f"127.0.0.1:{rep_port}")
        ring = v._BodyRing(f"127.0.0.1:{pub_port}")
        end = time.time() + 5.0
        while (clk.rtt_ms is None or len(ring.samples()) < 3) and time.time() < end:
            pub.send_multipart([b"state", json.dumps(_body(time.time())).encode(), b""])
            pub.send_multipart([b"sonic", b"{}", b""])  # not a body sample: never in the ring
            time.sleep(0.05)
        assert clk.rtt_ms is not None and clk.rtt_ms < 500
        assert clk.offset_s == pytest.approx(2.0, abs=0.1), "the robot's clock runs 2 s ahead"
        assert len(ring.samples()) >= 3 and all("q" in m for m in ring.samples())
    finally:
        stop.set()
        th.join(1)
        rep.close(linger=0)
        pub.close(linger=0)


def test_frame_oak_serves_a_640x400_jpeg_of_the_newest_oak_rgb():
    from asena.web import g1_real_viewer as v

    tap = _Tap(
        {"oak_rgb": (_meta(0.2), _jpeg(1280, 800, (200, 30, 30), right=(30, 30, 200)))},
        {"oak_rgb": 0.2},
    )
    c = _client(tap)
    r = c.get("/frame/oak")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    im = _image(r).convert("RGB")
    assert im.size == (640, 400)
    left, right = im.getpixel((100, 200)), im.getpixel((540, 200))
    assert left[0] > 150 and left[2] < 80 and right[2] > 150 and right[0] < 80
    assert len(r.content) < len(tap.latest["oak_rgb"][1]), "the pane polls a smaller copy"

    tap.latest["oak_rgb"] = (_meta(0.1, seq=8), _jpeg(1280, 800, (30, 190, 40)))
    g = _image(c.get("/frame/oak")).convert("RGB").getpixel((320, 200))
    assert g[1] > 150 and g[0] < 80, "the newest frame, not a cached one"

    # a larger sensor mode still fits the pane; a torn frame is None, never a raise
    assert Image.open(io.BytesIO(v._oak_snapshot(_jpeg(1920, 1200)))).size == (640, 400)
    assert v._oak_snapshot(b"junk") is None


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_the_oak_pub_merges_into_the_stream_tap_and_reaches_the_pane():
    """--oak-pub end to end: a real PUB speaking the :5583 wire ([b'oak_rgb', meta, jpeg])
    merged into StreamTap's one SUB, then /frame/oak off that tap."""
    from asena.web.g1_real_viewer import StreamTap

    port = _free_port()
    pub = zmq.Context.instance().socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(f"tcp://127.0.0.1:{port}")
    stop, colour = threading.Event(), {"rgb": (200, 30, 30)}

    def _serve():
        seq = 0
        while not stop.is_set():
            seq += 1
            meta = dict(META, seq=seq, t=time.time(), t_cap=time.time(), t_pub=time.time())
            pub.send_multipart(
                [b"oak_rgb", json.dumps(meta).encode(), _jpeg(1280, 800, colour["rgb"])]
            )
            time.sleep(0.03)

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    try:
        tap = StreamTap("127.0.0.1", _free_port(), _free_port(), extra_pubs=(f"127.0.0.1:{port}",))
        # no ping server here: stand in for the ping loop's verified clock (offset 0, rtt 1 ms)
        tap.rtt_ms, tap.offset_s = 1.0, 0.0
        end = time.time() + 5.0
        while tap.get_latest("oak_rgb") is None and time.time() < end:
            time.sleep(0.02)
        assert tap.get_latest("oak_rgb") is not None, "no oak_rgb frame reached the tap"
        c = _client(tap)
        assert _image(c.get("/frame/oak")).convert("RGB").getpixel((320, 200))[0] > 150
        colour["rgb"] = (30, 190, 40)
        time.sleep(0.3)
        assert _image(c.get("/frame/oak")).convert("RGB").getpixel((320, 200))[1] > 150
        assert "oak" not in tap.snapshot()[0], "the topic stays oak_rgb"
    finally:
        stop.set()
        th.join(timeout=2)
        pub.close(linger=0)


def test_api_frame_reports_the_head_camera_age():
    frame = (META, _jpeg(1280, 800))
    rgb = _client(_Tap({"oak_rgb": frame}, {"oak_rgb": 0.1})).get("/api/frame").json()
    assert rgb["ages"]["oak_rgb"] == 0.1, "the head camera's age shows"


# ---- the supervisor's deck unit and the Mac's groot-deck ------------------------------------


def _supervisor():
    spec = importlib.util.spec_from_file_location(
        "stack_supervisor_adr122", REPO / "backends/g1_real/stack_supervisor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _viewer_main_taps(monkeypatch, argv) -> dict:
    """Run the viewer's real main() on argv with every socket stubbed; return StreamTap's kwargs."""
    from asena.web import g1_real_viewer as v

    seen: dict = {}

    class _RecTap:
        def __init__(self, host, pub_port, rep_port, extra_pubs=()):
            seen.update(host=host, pub_port=pub_port, extra_pubs=tuple(extra_pubs))

    monkeypatch.setattr(v, "StreamTap", _RecTap)
    monkeypatch.setattr(v, "_BodyRing", lambda addr: seen.update(body_pub=addr))
    monkeypatch.setattr(v, "_OakClock", lambda addr: seen.update(oak_rep=addr))
    for name in ("DriveClient", "StackClient"):
        monkeypatch.setattr(v, name, lambda *a, **k: None)
    monkeypatch.setattr(v, "build_app", lambda *a, **k: None)
    monkeypatch.setattr(v, "_Telemetry", lambda app: app)
    monkeypatch.setitem(
        sys.modules,
        "uvicorn",
        types.SimpleNamespace(run=lambda *a, **k: seen.update(bind=(k["host"], k["port"]))),
    )
    monkeypatch.setattr(sys, "argv", ["g1_real_viewer", *argv])
    v.main()
    return seen


def test_deck_argv_and_groot_deck_carry_oak_pub_5583(monkeypatch):
    sup = _supervisor()
    argv = sup.DECK_ARGV
    assert argv[argv.index("--oak-pub") + 1] == "127.0.0.1:5583"
    assert argv[argv.index("--body-pub") + 1] == "127.0.0.1:5573", "the frame's pose"
    assert argv[argv.index("--oak-rep") + 1] == "127.0.0.1:5584", "the robot's clock"
    assert sup._units()["deck"]["argv"] is argv
    # the real parser takes the unit's whole argv and the tap gets:5583
    i = argv.index("asena.web.g1_real_viewer") + 1
    taps = _viewer_main_taps(monkeypatch, argv[i:])
    assert "127.0.0.1:5583" in taps["extra_pubs"]
    # the robot's deck answers on the robot network; the viewer alone binds loopback
    assert taps["bind"] == ("0.0.0.0", 8092)
    # the body wire is NOT merged into the tap: the stream server's own 'state' topic has another
    # schema and was overwritten under the deck
    assert "127.0.0.1:5573" not in taps["extra_pubs"]
    assert taps["body_pub"] == "127.0.0.1:5573" and taps["oak_rep"] == "127.0.0.1:5584"
    assert {"127.0.0.1:5571", "127.0.0.1:5561", "127.0.0.1:5565"} <= set(taps["extra_pubs"])
    # without the flag nothing new is connected
    bare = _viewer_main_taps(monkeypatch, ["--port", "1"])
    assert len(bare["extra_pubs"]) == 0 and "body_pub" not in bare and "oak_rep" not in bare
    assert bare["bind"] == ("127.0.0.1", 1)

    just = (REPO / "just/g1-real.just").read_text()
    m = re.search(r"^groot-deck port=\"8092\" \*args=\"\":\n((?:    .*\n)+)", just, re.M)
    assert m, "groot-deck recipe not found"
    assert (
        "--oak-pub {{groot_host_ip}}:5583 --body-pub {{groot_host_ip}}:5573 "
        "--oak-rep {{groot_host_ip}}:5584" in m.group(1)
    )
    if shutil.which("just"):
        out = subprocess.run(
            ["just", "--dry-run", "groot-deck"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert re.search(r"--oak-pub \S+:5583 ", out.stderr + out.stdout), out.stderr[-400:]


# ---- the agent deck's JavaScript, executed ---------------------------------------------------


def _fn(name: str) -> str:
    """The exact function text from the page, by brace matching."""
    i = DECK.index(f"function {name}(")
    j = DECK.index("{", i)
    depth = 0
    for k in range(j, len(DECK)):
        if DECK[k] == "{":
            depth += 1
        elif DECK[k] == "}":
            depth -= 1
            if depth == 0:
                return DECK[i : k + 1]
    raise AssertionError(name)


def _line(prefix: str) -> str:
    m = re.search(r"^" + re.escape(prefix) + r".*$", DECK, re.M)
    assert m, prefix
    return m.group(0)


def _demo_prop() -> str:
    i = DECK.index("const demoGraspProp = () => ({")
    return DECK[i : DECK.index("}});\n", i) + 4]


_HARNESS = r"""
const html = [];
function Ctx() {
  const calls = [];
  return {calls, font: '', lineWidth: 1, strokeStyle: '', fillStyle: '',
    clearRect() { calls.push(['clear']); }, beginPath() { calls.push(['begin']); }, stroke() { calls.push(['stroke', this.strokeStyle]); },
    arc(x, y, r) { calls.push(['arc', x, y, r, this.strokeStyle]); }, moveTo(x, y) { calls.push(['moveTo', x, y]); },
    lineTo(x, y) { calls.push(['lineTo', x, y]); }, fill() {}, fillRect() {}, strokeRect() {}, setLineDash() {},
    fillText(s) { calls.push(['fillText', s]); }, measureText(s) { return {width: s.length * 23}; },
    createLinearGradient() { return {addColorStop() {}}; }};
}
class El {
  constructor(id) { this.id = id; this.style = {}; this.textContent = ''; this.src = ''; this.width = 300; this.height = 150;
    this.complete = true; this.naturalWidth = 0; this.naturalHeight = 0; this._ctx = null; this._html = ''; }
  set innerHTML(v) { html.push(String(v)); this._html = v; }  get innerHTML() { return this._html; }
  removeAttribute(a) { if (a === 'src') this.src = ''; }
  getContext() { return this._ctx || (this._ctx = Ctx()); }
  toDataURL() { return 'data:image/jpeg;base64,DEMO'; }
}
const els = {};
const $ = id => els[id] || (els[id] = new El(id));
const document = {createElement() { return new El(''); }};
$('prevov').width = 480; $('prevov').height = 480; $('prevheadov').width = 1280; $('prevheadov').height = 800;
let DEMO = false, driveSt = null;
const setInterval = () => 1, clearInterval = () => {};
// the HEAD CAM snapshot is fetched for its headers: the stub queues a real Promise the test
// answers (respond) or fails (fail), so the page's own chain runs: a stub that never ran the
// callback let `_headMeta = null` pass every test
const fetched = [], pending = [], revoked = [];
const fetch = (u, opts) => { fetched.push(u); return new Promise((res, rej) => {
  const p = {res, rej, signal: opts && opts.signal}; pending.push(p);
  if (p.signal) p.signal.addEventListener('abort', () => { const i = pending.indexOf(p); if (i >= 0) pending.splice(i, 1); rej(new Error('AbortError')); });
}); };
// the page's timers, driven by the test (advance); tick() flushes promises on the real ones
const realSetTimeout = globalThis.setTimeout, timers = [];
const setTimeout = (fn, ms) => timers.push({fn, ms}) && timers.length, clearTimeout = id => { if (timers[id - 1]) timers[id - 1].fn = null; };
const advance = ms => { timers.forEach(t => { if (t.fn && t.ms <= ms) { const f = t.fn; t.fn = null; f(); } }); };
const respond = (headers, status) => { const f = pending.shift(); const h = headers || {};
  f.res({status: status || 200, ok: true, headers: {get: k => (k in h ? h[k] : null)}, blob: async () => ({size: 1})}); };
const fail = () => { const f = pending.shift(); f.rej(new Error('aborted')); };
const URL = {createObjectURL: () => 'blob:head', revokeObjectURL: u => revoked.push(u)};
const tick = () => new Promise(r => realSetTimeout(r, 0)).then(() => new Promise(r => realSetTimeout(r, 0)));
const LIVE = p => ({'X-Oak-Live': '1', 'X-Oak-Size': '1280x800', 'X-Oak-Calib-Id': p.preview.calib_id,
  'X-Oak-Waist': p.preview.cam.waist.join(','), 'X-Oak-Quat': p.preview.cam.quat.join(',')});
"""


def _run(main: str, more: list[str] | None = None) -> dict:
    """The page's functions under node; the source pins before a call still run without node.
    `more`: further pieces of the page (tests/test_deck_grasp_cards.py adds the card's own functions)."""
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    js = "\n".join(
        [
            _HARNESS,
            *(more or []),
            _line("let _mapPose = null, _prevOn = false;"),
            _line("const BEV_PX = 480"),
            _fn("mapToBev"),
            _line("let _prevTimer = null;"),
            _fn("prevTick"),
            _line("let _headBusy = false, _headMeta = null, _headUrl = null;"),
            _line("const HEAD_FETCH_TIMEOUT_MS = "),
            _line("const _nums = "),
            _fn("headFetch"),
            _fn("quatAngleDeg"),
            _fn("headMismatch"),
            _fn("renderPreview"),
            _line("let _headP = null, _headFit = null;"),
            _line("const isGrasp = "),
            # renderPreview asks wantsHead, drawHead reads the jaw side and the frame's liveness
            _line("const isJawCard = "),
            _line("const wantsHead = "),
            _line("const jawSide = "),
            _line("const frameLive = "),
            _line("$('prevhead').onload = "),
            _line("$('prevhead').onerror = "),
            # jawCaption reads the drive through driveFresh() — the
            # snapshot's receipt on the browser's monotonic clock. The tests here assign driveSt as a poll
            # that just answered, so the harness stamps its receipt now; the gate itself (a failed poll,
            # a snapshot past DRIVE_STALE_MS) is tests/test_deck_grasp_cards.py's
            _line("let _driveAtMs = "),
            _line("const DRIVE_STALE_MS = "),
            _line("const driveFresh = "),
            "_driveAtMs = performance.now();",
            _fn("jawCaption"),
            _fn("drawHead"),
            _fn("demoHeadFrame"),
            _demo_prop(),
            "const out = {};",
            "(async () => {",
            main,
            "console.log(JSON.stringify(out)); })().catch(e => { console.error(e); process.exit(1); });",
        ]
    )
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout.strip().splitlines()[-1])


_CARDS = r"""
const walk = {state: 'proposed', t: 1, x: 1.8, y: 0.3, route: {status: 'planned'}};
const arm = {state: 'proposed', t: 2, x: 0, y: 0, route: {status: 'upper_body'}};
const grasp = {...demoGraspProp(), t: 3};
const shown = id => $(id).style.display !== 'none';
const load = (w, h) => { const im = $('prevhead'); im.naturalWidth = w; im.naturalHeight = h; im.onload(); };
// what /frame/oak's headers say about the frame the pane shows: here, the card's own pose and calibration
const meta = (p, over) => { _headMeta = {live: true, calib: p.preview.calib_id, waist: p.preview.cam.waist, quat: p.preview.cam.quat, size: '1280x800', at: Date.now(), ...(over || {})}; };
"""


def test_head_cam_pane_only_on_grasp_cards_and_it_replaces_plan():
    assert "p.preview.kind === 'grasp'" in DECK
    assert '<canvas id="prevheadov" width="1280" height="800">' in DECK
    assert "#prop .prev .pv.pvhead{flex:0 0 320px;width:320px;height:200px;" in DECK, "16:10"
    out = _run(
        _CARDS
        + r"""
renderPreview(walk); prevTick();
out.walk = {head: shown('pvhead'), plan: shown('pvplan'), planSrc: $('prevplan').src, headSrc: $('prevhead').src};
renderPreview(arm); out.armHead = shown('pvhead');
renderPreview({...arm, preview: {kind: 'other'}}); out.otherHead = shown('pvhead');
$('prevplan').src = ''; $('prevbev').src = '';
renderPreview(grasp); prevTick();
out.grasp = {head: shown('pvhead'), plan: shown('pvplan'), bev: shown('pvbev'), planSrc: $('prevplan').src,
  headReq: fetched[fetched.length - 1], bevSrc: $('prevbev').src, pendingReqs: pending.length};
respond(LIVE(grasp)); await tick(); out.grasp.headSrc = $('prevhead').src;
renderPreview({...grasp, state: 'approved'}); out.approvedHead = shown('pvhead');
renderPreview({...grasp, state: 'done_arrived'}); out.doneBox = shown('propprev'); out.doneSrc = $('prevhead').src;
renderPreview(walk); prevTick(); out.back = {head: shown('pvhead'), plan: shown('pvplan'), planSrc: $('prevplan').src};
"""
    )
    assert out["walk"] == {
        "head": False,
        "plan": True,
        "planSrc": out["walk"]["planSrc"],
        "headSrc": "",
    }
    assert out["walk"]["planSrc"].startswith("/frame/plan?t=")
    assert out["armHead"] is False and out["otherHead"] is False, (
        "an arm card without a grasp preview"
    )
    g = out["grasp"]
    assert g["head"] and not g["plan"] and g["bev"]
    assert g["headReq"].startswith("/frame/oak?t=") and g["bevSrc"].startswith("/frame/bev?t=")
    assert g["pendingReqs"] == 1, "one snapshot request in flight, never a second while it waits"
    assert g["headSrc"] == "blob:head", "the answered fetch puts its image on the pane"
    assert g["planSrc"] == "", "the HEAD CAM took the PLAN's request: two per tick, not three"
    assert out["approvedHead"] is True, "the pane stays while the arm moves"
    assert out["doneBox"] is False and out["doneSrc"] == ""
    assert out["back"] == {"head": False, "plan": True, "planSrc": out["back"]["planSrc"]}
    assert out["back"]["planSrc"].startswith("/frame/plan?t=")


def test_upper_body_cards_draw_no_goal_at_the_map_origin():
    assert "rt.status !== 'upper_body' && (p.goal_world" in DECK
    out = _run(
        _CARDS
        + r"""
_mapPose = {x: 0.0, y: 0.0, h: 0.0};
const green = () => $('prevov')._ctx.calls.filter(c => c[0] === 'stroke' && String(c[1]).startsWith('rgba(80,220,120'));
renderPreview(arm); out.arm = green().length;
renderPreview(grasp); out.grasp = green().length;
renderPreview(walk); out.walk = green().length;
"""
    )
    assert out["arm"] == 0 and out["grasp"] == 0, "no green goal ring at the map origin"
    assert out["walk"] == 1, "control: a walk leg still draws its goal"


def test_preview_text_never_goes_through_innerHTML():
    i = DECK.index("function jawCaption(")
    j = DECK.index("function demoHeadFrame(")
    body = DECK[i:j]
    assert "innerHTML" not in body and "fillText(" in body and ".textContent = " in body
    out = _run(
        _CARDS
        + r"""
const evil = '<img src=x onerror="globalThis.pwned=1"> grasp right';
const card = {...grasp, preview: {...grasp.preview, text: evil, waist_moved_deg: 3.2}};
renderPreview(card); respond(LIVE(card)); await tick(); load(640, 400);
const ctx = $('prevheadov')._ctx;
out.texts = ctx.calls.filter(c => c[0] === 'fillText').map(c => c[1]);
out.html = html; out.cap = $('prevheadcap').textContent;
"""
    )
    assert any("<img" in t for t in out["texts"]), "the agent's words are drawn as text"
    assert any("waist moves 3.2°" in t for t in out["texts"])
    assert not any("<img" in h for h in out["html"]), "and never parsed as markup"
    assert out["cap"].startswith("HEAD CAM · card jaws")


def test_the_overlay_is_drawn_only_on_a_frame_of_the_cards_aspect_and_captions_the_live_jaw():
    out = _run(
        _CARDS
        + r"""
const marks = () => $('prevheadov')._ctx.calls.filter(c => c[0] === 'arc' || c[0] === 'fillText').length;
renderPreview(grasp); respond(LIVE(grasp)); await tick();
load(240, 240); out.waiting = {n: marks(), cap: $('prevheadcap').textContent};
load(533, 400); out.gr00t = marks();
driveSt = {grippers: {right: {side: 'right', width_mm: 41.6, stale: false, age_s: 0.1}}};
load(640, 400); out.frame = {n: marks(), cap: $('prevheadcap').textContent};
// the next snapshot says the calibration no longer fits the frame: the jaws come off
prevTick(); respond({...LIVE(grasp), 'X-Oak-Calib-Id': null, 'X-Oak-Calib-Why': 'device'}); await tick();
load(640, 400);   // the browser fires onload once the new object URL is up
out.nofit = {cap: $('prevheadcap').textContent, src: $('prevhead').src, revoked: revoked.length};
// the frame's pose and calibration must be the card's
const before = marks();
meta(grasp, {waist: [-0.0136, 0.0262, 0.2345]}); drawHead(); out.moved = {n: marks() - before, cap: $('prevheadcap').textContent};
meta(grasp, {quat: [0.9998, 0, 0.0175, 0]}); drawHead(); out.turned = $('prevheadcap').textContent;
meta(grasp, {quat: [0.99999, 0, 0.004, 0]}); drawHead(); out.tinyTurn = $('prevheadcap').textContent;
meta(grasp, {calib: 'other'}); drawHead(); out.recal = $('prevheadcap').textContent;
meta(grasp, {calib: ''}); drawHead(); out.nocal = $('prevheadcap').textContent;
meta(grasp, {waist: null}); drawHead(); out.nopose = $('prevheadcap').textContent;
meta(grasp, {live: false}); drawHead(); out.notlive = $('prevheadcap').textContent;
_headMeta = null; drawHead(); out.nometa = $('prevheadcap').textContent;
out.fetched = fetched;
driveSt = {grippers: {right: {side: 'right', width_mm: null, stale: false, age_s: 0.1}}}; drawHead(); out.unhomed = $('prevheadcap').textContent;
driveSt = {grippers: {right: {side: 'right', state: 'UNKNOWN', stale: true, age_s: null}}}; drawHead(); out.silent = $('prevheadcap').textContent;
driveSt = {grippers: {}}; drawHead(); out.absent = $('prevheadcap').textContent;
"""
    )
    assert out["waiting"]["n"] == 0 and "HEAD CAM · no frame" in out["waiting"]["cap"]
    assert out["gr00t"] == 0, "another camera's aspect: the card's pixels are not its pixels"
    assert out["frame"]["n"] >= 4 and out["frame"]["cap"].endswith("right jaw 42 mm")
    assert "calibration unverified: jaws not drawn" in out["nofit"]["cap"]
    assert out["nofit"]["src"] == "blob:head" and out["nofit"]["revoked"] == 1, "old object URLs go"
    assert (
        out["moved"]["n"] == 0
        and "the body moved since the card: jaws not drawn" in out["moved"]["cap"]
    )
    assert "the body moved since the card: jaws not drawn" in out["turned"], "a 2° turn"
    assert "card jaws" in out["tinyTurn"], "0.5° is within the 1° gate"
    assert "calibration changed: jaws not drawn" in out["recal"]
    assert "calibration unverified: jaws not drawn" in out["nocal"]
    assert "pose unverified: jaws not drawn" in out["nopose"]
    assert "frame not live: jaws not drawn" in out["notlive"] and "frame not live" in out["nometa"]
    assert out["fetched"] and all(u.startswith("/frame/oak?t=") for u in out["fetched"])
    assert out["unhomed"].endswith("right jaw: not homed")
    assert out["silent"].endswith("right jaw: no telemetry")
    assert out["absent"].endswith("right jaw: not on drive")


def test_a_stalled_snapshot_expires_what_the_pane_showed():
    """One good snapshot then a request that never answers left 'card
    jaws' standing for as long as the request hung, because the busy flag blocked retries and the
    shown metadata never aged. Now what a snapshot said expires after HEAD_META_TTL_MS, a request
    is aborted after HEAD_FETCH_TIMEOUT_MS, and a failed one clears the pane."""
    assert "const HEAD_FETCH_TIMEOUT_MS = 1500, HEAD_META_TTL_MS = 3000;" in DECK
    assert "new AbortController()" in DECK and "ctl.abort()" in DECK
    out = _run(
        _CARDS
        + r"""
const marks = () => $('prevheadov')._ctx.calls.filter(c => c[0] === 'arc').length;
let now = 1e12; Date.now = () => now;
renderPreview(grasp); respond(LIVE(grasp)); await tick(); load(640, 400);
out.drawn = marks() > 0 && $('prevheadcap').textContent.includes('card jaws');
prevTick();                       // the next request hangs
out.hanging = pending.length;
now += 3500; const before = marks(); drawHead();
out.expired = {n: marks() - before, cap: $('prevheadcap').textContent, busy: _headBusy};
prevTick(); out.stillOne = pending.length;   // busy: no second request piles up
advance(1500); await tick();      // the page's own timeout aborts the hung request
out.after = {busy: _headBusy, meta: _headMeta === null, cap: $('prevheadcap').textContent, hung: pending.length};
prevTick(); out.retried = pending.length;
"""
    )
    assert out["drawn"] is True and out["hanging"] == 1
    assert out["expired"]["n"] == 0 and "frame not live: jaws not drawn" in out["expired"]["cap"]
    assert out["expired"]["busy"] is True and out["stillOne"] == 1
    assert out["after"] == {"busy": False, "meta": True, "cap": out["after"]["cap"], "hung": 0}
    assert "no frame: jaws not drawn" in out["after"]["cap"], "a failed fetch clears the pane"
    assert out["retried"] == 1, "a fresh request goes"


# the facade's contract for the block (plan.wire "Facade proposal record")
_PREVIEW_KEYS = {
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


def test_demo_grasp_card_exists():
    # ?demo= names a kind (grasp, or a stage/jaw/sidestep card — tests/test_deck_grasp_cards.py)
    assert "const DEMO_KIND = new URLSearchParams(location.search).get('demo');" in DECK
    assert "demoProp = DEMO_KIND === 'grasp' ? demoGraspProp() :" in DECK
    out = _run(
        _CARDS
        + r"""
DEMO = true;
renderPreview(walk); out.walkBox = shown('propprev');
renderPreview(grasp); out.box = shown('propprev'); out.head = shown('pvhead'); out.bev = shown('pvbev');
out.src = $('prevhead').src; out.bevSrc = $('prevbev').src;
load(640, 400);
out.n = $('prevheadov')._ctx.calls.filter(c => c[0] === 'arc').length;
out.preview = demoGraspProp().preview;
"""
    )
    assert out["walkBox"] is False, "DEMO still hides the BEV and PLAN (no /frame/* from file://)"
    assert out["box"] and out["head"] and not out["bev"]
    assert out["src"].startswith("data:image/jpeg"), "a placeholder frame drawn by the page"
    assert out["bevSrc"] == ""
    assert out["n"] >= 3, "the demo card's jaws are drawn on it"
    # the demo block is one the facade would store
    pv = out["preview"]
    assert set(pv) == _PREVIEW_KEYS and pv["kind"] == "grasp" and len(pv["text"]) <= 120
    assert set(pv["cam"]) == {"t", "waist", "quat"}
    assert len(json.dumps(pv).encode()) <= 4096
    for k in ("jaw_open", "jaw_closed", "approach"):
        assert 2 <= len(pv[k]) <= 16
    pts = [pv[k] for k in ("target_px", "grip_px", "tip_px", "wrist_px")]
    pts += [q for k in ("jaw_open", "jaw_closed", "approach") for q in pv[k]]
    w, h = pv["w"], pv["h"]
    assert all(-w <= u <= 2 * w and -h <= v <= 2 * h for u, v in pts)
