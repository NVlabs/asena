"""Flight recorder round-trip: fake the stack's ZMQ wires, record,
read the MCAP back through asena.nav.offline.flightbag.

The property under test: the recorder is a pure SUBSCRIBER that survives a
partially-up stack (real sessions always are one), and every lane round-trips
byte-exactly — the cloud back to the same float32 array, the JPEG to the same
bytes — because a flight log that re-encodes is a flight log you cannot trust
against the live wire.

The head OAK adds a colour lane that keeps every Nth frame by seq, byte-exact; a depth
lane that stores zlib of the wire's uint16 bytes and reads back bit for bit; the two keep the
same exposures, so a recorded depth frame has its colour frame beside it; and /session/meta
carries the calibration in force, by the loader's calib_id and the file's sha256.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import socket
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import zmq

pytest.importorskip("mcap", reason="bags extra not installed")

from asena.nav.offline import flightbag  # noqa: E402
from asena.sensors import head_oak_calib as hoc  # noqa: E402

_SRC = Path("scripts/g1/flight_recorder.py")

# ---- the head OAK's fake wires (docs/WIRE.md:5583 /:5585) ------------------------------------

DW, DH = 64, 40  # a small depth frame: the property is the bytes, not the size
DEPTH_EVERY = 2  # the unit's --depth-every: depth for even seqs, as head_oak_server does
RUN = "5eed0a4c"
DEVICE = "1844301011D5F12E00"
K = [[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]]
K_D = [[283.59, 0.0, 319.5], [0.0, 283.53, 193.9], [0.0, 0.0, 1.0]]
DIST14 = [-4.07, 13.18, -6e-4, 1.3e-3, 14.0, -4.15, 13.45, 13.84, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _oak_jpeg(seq: int) -> bytes:
    """Every byte value, so a text or re-encoding step anywhere would show."""
    return b"\xff\xd8" + bytes((seq + i) % 256 for i in range(512)) + b"\xff\xd9"


def _oak_depth(seq: int) -> np.ndarray:
    a = (np.arange(DW * DH, dtype=np.uint64) * 40503 + seq * 7919) % 65536
    a = a.astype(np.uint16).reshape(DH, DW)
    a[0, :3] = (0, 65535, 32768)  # invalid, the top of the range, the sign bit of an int16
    return a


class _OakPump:
    """The oak / oak_stereo units' PUBs, by seq from 1: depth first on its own port for every
    DEPTH_EVERY-th seq, then the colour frame, and oak_status now and then. Remembers what it
    sent, so a test compares the bag with the wire."""

    def __init__(self, ctx, extra=None):
        self.rgb = ctx.socket(zmq.PUB)
        self.rgb_port = self.rgb.bind_to_random_port("tcp://127.0.0.1")
        self.depth = ctx.socket(zmq.PUB)
        self.depth_port = self.depth.bind_to_random_port("tcp://127.0.0.1")
        self.sent_rgb: dict[int, tuple[bytes, dict]] = {}
        self.sent_depth: dict[int, tuple[np.ndarray, dict]] = {}
        self._extra = extra
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        seq = 0
        while not self._stop.is_set():
            seq += 1
            if self._extra is not None:
                self._extra()
            t = time.time()
            has_depth = seq % DEPTH_EVERY == 0
            if has_depth:
                depth = _oak_depth(seq)
                dmeta = {
                    "seq": seq,
                    "run": RUN,
                    "t": t + 0.0015,
                    "t_cap": t + 0.0015,
                    "t_pub": t + 0.004,
                    "w": DW,
                    "h": DH,
                    "fmt": "u16",
                    "units": "mm",
                    "invalid": 0,
                    "aligned_to": "CAM_A",
                    "geometry": "raw",
                    "K": K_D,
                    "dist": DIST14,
                    "baseline_m": 0.075,
                    "fx_mono": 283.59,
                    "stereo": {
                        "mono": [640, 400],
                        "preset": "DEFAULT",
                        "lr_check": True,
                        "subpixel": False,
                        "extended": False,
                        "align": "imagealign",
                        "depth_every": DEPTH_EVERY,
                    },
                    "dt_rgb_ms": 1.5,
                }
                self.sent_depth[seq] = (depth, dmeta)
                self.depth.send_multipart(
                    [b"oak_depth", json.dumps(dmeta).encode(), depth.astype("<u2").tobytes()]
                )
            jpeg = _oak_jpeg(seq)
            meta = {
                "seq": seq,
                "run": RUN,
                "t": t,
                "t_cap": t,
                "t_pub": t + 0.004,
                "w": 1280,
                "h": 800,
                "format": "jpeg",
                "socket": "CAM_A",
                "geometry": "raw",
                "device_id": DEVICE,
                "K": K,
                "dist": DIST14,
                "model": "CameraModel.Perspective",
                "fps": 10.0,
                "quality": 90,
                "dev_seq": seq + 100,
                "depth": has_depth,
                "frame_geometry": None,
            }
            self.sent_rgb[seq] = (jpeg, meta)
            self.rgb.send_multipart([b"oak_rgb", json.dumps(meta).encode(), jpeg])
            if seq % 20 == 1:
                status = {"t": t, "run": RUN, "state": "up", "device_id": DEVICE}
                self.rgb.send_multipart([b"oak_status", json.dumps(status).encode(), b""])
            time.sleep(0.05)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.rgb.close(linger=0)
        self.depth.close(linger=0)


def _install_calib(path: Path) -> Path:
    """A calibration file as `just groot-headcalib-install` writes it; the loader accepts it."""
    result = {
        "frame": hoc.FRAME,
        # optical z forward -> torso x, x right -> -y, y down -> -z; 0.43 m up the torso
        "T_torso_cam_optical": [
            [0.0, 0.0, 1.0, 0.06],
            [-1.0, 0.0, 0.0, 0.02],
            [0.0, -1.0, 0.0, 0.43],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "rms_px": 0.61,
        "trustworthy": True,
        "camera_position_std_mm": [1.2, 0.9, 1.6],
        "camera_rotation_std_deg": [0.11, 0.08, 0.14],
        "frames_used": 19,
    }
    intr = {
        "K": K,
        "dist": DIST14,
        "width": 1280,
        "height": 800,
        "model": "CameraModel.Perspective",
        "socket": "CAM_A",
        "device_id": DEVICE,
        "depthai": "3.8.0",
    }
    path.write_text(json.dumps(hoc.make_doc(result, intr, {"chosen": "test"}), indent=2))
    return path


def _load_recorder():
    spec = importlib.util.spec_from_file_location("flight_recorder", _SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flight_recorder"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """One recording session against fake pubs; every test reads the file."""
    rec = _load_recorder()
    ctx = zmq.Context.instance()
    oak = _OakPump(ctx)
    calib = _install_calib(tmp_path_factory.mktemp("home") / "head_oak_calib.json")

    def bind(sock_type=zmq.PUB):
        s = ctx.socket(sock_type)
        port = s.bind_to_random_port("tcp://127.0.0.1")
        return s, port

    stream, stream_port = bind()   # plays :5561 AND :5571 roles (same format)
    plan, plan_port = bind()
    # the facade's read-only probe (a ROUTER): the /nav/proposal lane asks it for the cards
    probe, probe_port = bind(zmq.ROUTER)
    proposal = {"status": "ok", "proposal": {"id": 7, "kind": "goto", "state": "proposed"},
                "lane": "coding_agent"}
    asked: list = []

    cloud = np.arange(32, dtype=np.float32).reshape(-1, 4)
    jpeg = b"\xff\xd8fakejpeg\xff\xd9"
    stop = threading.Event()

    slam_scan = np.arange(9, dtype=np.float32).reshape(-1, 3)

    def pump():
        while not stop.is_set():
            stream.send_multipart([b"lidar",
                                   json.dumps({"frame": "flu"}).encode(),
                                   cloud.tobytes()])
            stream.send_multipart([b"slam_pose",
                                   json.dumps({"t": 1.0, "position": [1, 2, 0],
                                               "quat_xyzw": [0, 0, 0, 1]}).encode(),
                                   b""])
            stream.send_multipart([b"slam_scan",
                                   json.dumps({"fmt": "f32x3"}).encode(),
                                   slam_scan.tobytes()])
            stream.send_multipart([b"rgb360",
                                   json.dumps({"w": 1920}).encode(), jpeg])
            stream.send_multipart([b"state",
                                   json.dumps({"rpy": [0, 0, 0.5]}).encode(),
                                   b""])
            plan.send_multipart([b"plan",
                                 json.dumps({"verdict": "go"}).encode(),
                                 b"\x01\x02"])
            time.sleep(0.05)

    def answer():
        while not stop.is_set():
            if not probe.poll(50):
                continue
            ident, _, msg = probe.recv_multipart()
            action = json.loads(msg).get("action")
            asked.append(action)
            reply = proposal if action == "pixel_proposal" else {"status": "error"}
            probe.send_multipart([ident, b"", json.dumps(reply).encode()])

    pumper = threading.Thread(target=pump, daemon=True)
    pumper.start()
    answerer = threading.Thread(target=answer, daemon=True)
    answerer.start()

    out = tmp_path_factory.mktemp("flight") / "flight"
    # camera on the SAME port as lidar (the router keys on topic, not port);
    # drive lane points at a dead port — the partially-up-stack case.
    rc = rec.main([
        "--host", "127.0.0.1",
        "--lidar-port", str(stream_port), "--camera-port", str(stream_port),
        "--plan-port", str(plan_port), "--probe-port", str(probe_port),
        "--drive-port", "1",              # nothing listens: lane must stay quiet
        "--camera-every", "1", "--planes",
        # the head OAK at the default cadence (every 5th seq), and a
        # calibration named explicitly so the Mac's own home never leaks in
        "--oak-port", str(oak.rgb_port), "--oak-depth-port", str(oak.depth_port),
        "--head-calib", str(calib),
        "--seconds", "2", "--out", str(out),
    ])
    stop.set()
    pumper.join(timeout=2)
    answerer.join(timeout=2)
    oak.close()
    for s in (stream, plan, probe):
        s.close(linger=0)

    files = list(out.parent.glob("flight-*.mcap"))
    assert rc == 0 and len(files) == 1
    return types.SimpleNamespace(
        path=files[0], cloud=cloud, jpeg=jpeg, oak=oak, calib=calib, rec=rec,
        proposal=proposal, asked=asked,
    )


@pytest.fixture(scope="module")
def recorded(session):
    return session.path, session.cloud, session.jpeg


def test_all_live_lanes_present(recorded):
    path, _, _ = recorded
    t = flightbag.topics(path)
    for topic in ("/lidar/points", "/camera/rgb360", "/robot/lowstate",
                  "/nav/plan", "/nav/proposal", "/slam/pose", "/slam/scan"):
        assert t.get(topic, 0) > 0, f"{topic} missing: {t}"
    # dead drive port must not fabricate messages
    assert t.get("/drive/state", 0) == 0


def test_cloud_roundtrips_byte_exact(recorded):
    path, cloud, _ = recorded
    t_ns, got = next(iter(flightbag.iter_clouds(path)))
    assert got.dtype == np.float32 and got.shape == cloud.shape
    np.testing.assert_array_equal(got, cloud)
    assert t_ns > 0


def test_jpeg_roundtrips_byte_exact(recorded):
    path, _, jpeg = recorded
    _, got, meta = next(iter(flightbag.iter_jpegs(path)))
    assert got == jpeg
    assert meta.get("w") == 1920


def test_json_lanes_carry_the_payload(recorded):
    path, _, _ = recorded
    _, plan = next(iter(flightbag.iter_channel(path, "/nav/plan")))
    assert plan["meta"]["verdict"] == "go"
    assert plan["planes_b64"]      # --planes kept the binary
    _, low = next(iter(flightbag.iter_channel(path, "/robot/lowstate")))
    assert low["rpy"][2] == 0.5


def test_the_proposal_lane_records_the_cards_on_change_from_the_probe_port(session):
    """The agent's goto and chain cards are not on any PUB: the recorder asks the facade's
    read-only probe (--probe-port) with pixel_proposal and writes the reply, less its status,
    only when it changed."""
    _, prop = next(iter(flightbag.iter_channel(session.path, "/nav/proposal")))
    want = {k: v for k, v in session.proposal.items() if k != "status"}
    assert prop == want
    assert flightbag.topics(session.path)["/nav/proposal"] == 1, "on change, not on poll"
    assert session.asked and set(session.asked) == {"pixel_proposal"}, "a read, nothing else"


def test_no_errors_were_logged(recorded):
    path, _, _ = recorded
    assert flightbag.topics(path).get("/recorder/errors", 0) == 0


# ---- the head OAK and the calibration in force ----------------------------------------


def test_oak_lane_records_every_nth_colour_frame_byte_exact(session):
    got = list(flightbag.iter_jpegs(session.path, flightbag.OAK_TOPIC))
    assert len(got) >= 5, f"too few head frames recorded: {len(got)}"
    seqs = [meta["seq"] for _, _, meta in got]
    # every 5th seq (--oak-every's default), none skipped between the first and the last
    assert seqs == list(range(seqs[0], seqs[-1] + 1, 5)), seqs
    for _, jpeg, meta in got:
        wire_jpeg, wire_meta = session.oak.sent_rgb[meta["seq"]]
        assert jpeg == wire_jpeg  # the device's bytes, never decoded or re-encoded
        assert meta == wire_meta  # seq, run, t_cap, K, the 14 dist, device_id, all of it
    assert got[0][2]["dist"] == DIST14 and got[0][2]["device_id"] == DEVICE
    t = flightbag.topics(session.path)
    # the explicit branches: no 10 Hz frame falls through to the verbatim lane as base64
    assert "/stream/oak_rgb" not in t and "/stream/oak_depth" not in t
    assert t.get("/stream/oak_status", 0) > 0  # the unit's heartbeat is kept verbatim


def test_oak_depth_lane_zlib_round_trips_uint16_exactly(session):
    got = list(flightbag.iter_depth(session.path))
    assert len(got) >= 2, f"too few depth frames recorded: {len(got)}"
    for _, meta, depth in got:
        wire_depth, wire_meta = session.oak.sent_depth[meta["seq"]]
        assert depth.dtype == np.uint16 and depth.shape == (DH, DW)
        np.testing.assert_array_equal(depth, wire_depth)
        assert meta == wire_meta
        assert depth[0, 0] == 0 and depth[0, 1] == 65535 and depth[0, 2] == 32768
    _, raw = next(iter(flightbag.iter_channel(session.path, flightbag.OAK_DEPTH_TOPIC)))
    assert (raw["encoding"], raw["dtype"], raw["w"], raw["h"]) == ("zlib", "u16", DW, DH)
    # one depth frame in 5 (the unit's 5 Hz -> 1 Hz), chosen by seq: each lands on a seq the
    # colour lane kept too, so the bag holds the pair a replay needs
    dseqs = [meta["seq"] for _, meta, _ in got]
    assert all(s % (5 * DEPTH_EVERY) == 0 for s in dseqs), dseqs
    cseqs = {m["seq"] for _, _, m in flightbag.iter_jpegs(session.path, flightbag.OAK_TOPIC)}
    inside = [s for s in dseqs if min(cseqs) <= s <= max(cseqs)]
    assert inside and set(inside) <= cseqs


def test_session_meta_carries_the_installed_head_calibration_and_its_sha(session):
    _, meta = next(iter(flightbag.iter_channel(session.path, "/session/meta")))
    data = session.calib.read_bytes()
    loaded, why = hoc.load_head_calib(session.calib)
    assert loaded is not None, why
    rec = meta["head_calib"]
    assert rec["sha256"] == hashlib.sha256(data).hexdigest()
    assert rec["calib_id"] == loaded.calib_id == rec["sha256"][:12]  # the id the tools report
    assert rec["doc"] == json.loads(data)
    assert rec["path"] == str(session.calib) and rec["read_on"] == socket.gethostname()
    assert "head_calib_why" not in meta


def test_head_calib_is_recorded_from_the_robot_or_when_named(tmp_path):
    rec = _load_recorder()
    calib = _install_calib(tmp_path / "head_oak_calib.json")
    # from the Mac, this home is not the robot's: the default is not read
    off = rec._head_calib_meta(None, "192.168.123.166")
    assert off["head_calib"] is None and "off the robot" in off["head_calib_why"]
    # named explicitly, a copy is recorded wherever the recorder runs
    named = rec._head_calib_meta(str(calib), "192.168.123.166")
    assert named["head_calib"]["calib_id"] == hoc.load_head_calib(calib)[0].calib_id
    missing = rec._head_calib_meta(str(tmp_path / "none.json"), "127.0.0.1")
    assert missing["head_calib"] is None
    assert "no head camera calibration installed" in missing["head_calib_why"]
    assert rec._head_calib_meta("", "127.0.0.1")["head_calib"] is None
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\x00not json")
    kept = rec._head_calib_meta(str(bad), "localhost")
    assert kept["head_calib"]["doc"] is None and kept["head_calib"]["sha256"]
    assert kept["head_calib_why"] == "the file is not valid JSON"


def test_frames_without_a_seq_are_kept_by_count():
    rec = _load_recorder()
    writes: list = []
    mc = types.SimpleNamespace(write=lambda topic, schema, msg, t: writes.append(topic))
    route = rec._route_stream(mc, camera_every=1, oak_every=3, oak_depth_every=2)
    for i in range(9):
        route([b"oak_rgb", b"{}", b"\xff\xd8\xff\xd9"], i)
        route([b"oak_depth", json.dumps({"w": 1, "h": 1}).encode(), b"\x00\x00"], i)
    assert writes.count("/camera/oak") == 3 and writes.count("/camera/oak_depth") == 5


def test_iter_depth_refuses_a_frame_it_cannot_decode(tmp_path):
    rec = _load_recorder()
    path = tmp_path / "bad.mcap"
    mc = rec.Mcap(path)
    mc.write("/camera/oak_depth", "json", {"encoding": "png16", "dtype": "u16"}, 1)
    mc.close()
    with pytest.raises(ValueError, match="png16"):
        list(flightbag.iter_depth(path))


def _record_oak_off(tmp_path, monkeypatch, *flags: str, endpoints=False) -> dict[str, int]:
    """A short recording with the head OAK's PUBs live and the Theta lane as the proof of life;
    everything else off (the proposal lane, which has no switch, asks a dead port), and the
    session meta stubbed (its git and mode probes cost seconds)."""
    rec = _load_recorder()
    monkeypatch.setattr(rec, "_session_meta", lambda *a, **k: {"stub": True})
    ctx = zmq.Context.instance()
    cam = ctx.socket(zmq.PUB)
    cam_port = cam.bind_to_random_port("tcp://127.0.0.1")
    oak = _OakPump(
        ctx, extra=lambda: cam.send_multipart([b"rgb360", b'{"w": 1920}', b"\xff\xd8\xff\xd9"])
    )
    out = tmp_path / "flight"
    oak_args = (["--oak-port", "1", "--oak-depth-port", "1",
                 "--oak-pub", f"127.0.0.1:{oak.rgb_port}",
                 "--oak-depth-pub", f"tcp://127.0.0.1:{oak.depth_port}"]
                if endpoints else ["--oak-port", str(oak.rgb_port),
                                   "--oak-depth-port", str(oak.depth_port)])
    try:
        rc = rec.main(
            [
                "--host", "127.0.0.1", "--camera-port", str(cam_port), "--camera-every", "1",
                *oak_args,
                "--no-lidar", "--no-plan", "--no-drive", "--probe-port", "1",
                "--no-operator", "--no-body", "--no-mode",
                *flags, "--seconds", "1", "--out", str(out),
            ]
        )  # fmt: skip
    finally:
        oak.close()
        cam.close(linger=0)
    files = list(tmp_path.glob("flight-*.mcap"))
    assert rc == 0 and len(files) == 1
    t = flightbag.topics(files[0])
    assert t.get("/camera/rgb360", 0) > 0, f"the recorder was not recording: {t}"
    return t


def test_no_oak_disables_both_lanes(tmp_path, monkeypatch):
    t = _record_oak_off(tmp_path, monkeypatch, "--no-oak")
    assert not [k for k in t if k.startswith(("/camera/oak", "/stream/oak"))], t


def test_no_oak_depth_keeps_the_colour_lane(tmp_path, monkeypatch):
    t = _record_oak_off(tmp_path, monkeypatch, "--no-oak-depth", "--oak-every", "1")
    assert t.get("/camera/oak", 0) > 0 and "/camera/oak_depth" not in t, t


def test_explicit_oak_endpoints_record_rgb_and_depth_overriding_ports(tmp_path, monkeypatch):
    t = _record_oak_off(tmp_path, monkeypatch, "--oak-every", "1", endpoints=True)
    assert t.get("/camera/oak", 0) > 0 and t.get("/camera/oak_depth", 0) > 0, t
    path = next(tmp_path.glob("flight-*.mcap"))
    frames = list(flightbag.iter_jpegs(path, flightbag.OAK_TOPIC))
    seqs = {meta["seq"] for _, _, meta in frames}
    for _, jpeg, meta in frames:
        assert jpeg == _oak_jpeg(meta["seq"])
    for _, meta, depth in flightbag.iter_depth(path):
        assert meta["seq"] in seqs
        np.testing.assert_array_equal(depth, _oak_depth(meta["seq"]))


@pytest.mark.parametrize("flags", [("--no-oak",), ("--no-oak-depth",)])
def test_explicit_oak_endpoints_respect_disable_flags(tmp_path, monkeypatch, flags):
    t = _record_oak_off(tmp_path, monkeypatch, *flags, endpoints=True)
    assert "/camera/oak_depth" not in t
    assert (t.get("/camera/oak", 0) > 0) == (flags != ("--no-oak",))


# ---- the colour and depth lanes keep the same exposures -------------


def _pair_route(oak_every: int, oak_depth_every: int):
    rec = _load_recorder()
    writes: list = []
    mc = types.SimpleNamespace(write=lambda topic, schema, msg, t: writes.append((topic, msg)))
    route = rec._route_stream(mc, camera_every=1, oak_every=oak_every,
                              oak_depth_every=oak_depth_every)

    def rgb(seq: int, run: str = "r1", depth: bool | None = None) -> None:
        d = (seq % 2 == 0) if depth is None else depth   # the unit sends depth every second seq
        route([b"oak_rgb", json.dumps({"seq": seq, "run": run, "depth": d}).encode(),
               b"\xff\xd8\xff\xd9"], seq)

    def dep(seq: int, run: str = "r1") -> None:
        route([b"oak_depth", json.dumps({"seq": seq, "run": run, "w": 1, "h": 1,
                                         "stereo": {"depth_every": 2}}).encode(),
               b"\x00\x00"], seq)

    def seqs(topic: str) -> list[int]:
        return [m["meta"]["seq"] for t, m in writes if t == topic]

    return rgb, dep, seqs


def test_depth_is_kept_only_beside_its_recorded_colour_frame_whatever_the_cadences():
    """--oak-every 4 with the unit's depth on even seqs: thinning depth by seq alone kept 10 and 30
    without a colour frame. The colour lane decides."""
    rgb, dep, seqs = _pair_route(oak_every=4, oak_depth_every=1)
    for s in range(1, 41):
        rgb(s)
        if s % 2 == 0:
            dep(s)
    assert seqs("/camera/oak") == [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
    assert seqs("/camera/oak_depth") == [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
    # every N-th recorded colour frame that carries depth
    rgb, dep, seqs = _pair_route(oak_every=5, oak_depth_every=2)
    for s in range(1, 61):
        rgb(s)
        if s % 2 == 0:
            dep(s)
    assert seqs("/camera/oak") == list(range(5, 61, 5))
    assert seqs("/camera/oak_depth") == [10, 30, 50], "the 1st, 3rd, 5th kept frame with depth"


def test_a_depth_frame_waits_for_its_colour_frame_and_is_dropped_once_the_lane_passed_it():
    rgb, dep, seqs = _pair_route(oak_every=2, oak_depth_every=1)
    # two SUB sockets on two threads: depth 4 lands before colour 4
    for s in (1, 2):
        rgb(s)
    dep(2)
    rgb(3)
    dep(4)
    assert seqs("/camera/oak_depth") == [2]
    rgb(4)
    assert seqs("/camera/oak_depth") == [2, 4] and seqs("/camera/oak") == [2, 4]
    # colour 6 never arrives (dropped on the wire); its depth is not kept once the lane passed it
    dep(6)
    rgb(7)
    rgb(8)
    dep(8)
    assert seqs("/camera/oak") == [2, 4, 8] and seqs("/camera/oak_depth") == [2, 4, 8]
    # depth 10 waits, then colour 10 comes with the lane already past 10: still paired (recorded)
    dep(10)
    rgb(9)
    rgb(10)
    assert seqs("/camera/oak_depth") == [2, 4, 8, 10]
    # a restart reuses seq numbers: the pairing is by (run, seq)
    rgb(2, run="r2")
    dep(2, run="r1")  # the OLD run's depth 2 again: not r2's colour 2
    assert seqs("/camera/oak_depth") == [2, 4, 8, 10]
    dep(2, run="r2")
    assert seqs("/camera/oak_depth") == [2, 4, 8, 10, 2]
    # the waiting room is bounded
    rec = _load_recorder()
    assert rec.OAK_PENDING_MAX == 8 and rec.OAK_RECORDED_MAX == 64


def test_iter_depth_names_a_corrupt_or_incomplete_depth_message(tmp_path):
    """A corrupt payload raised zlib.error bare, a missing field
    KeyError — neither named the message. One ValueError names topic and time for every case."""
    rec = _load_recorder()
    good = {"encoding": "zlib", "dtype": "u16", "w": 2, "h": 1}
    cases = [
        ({**good, "data": "AAAA"}, "undecodable"),            # base64 of zeros: not zlib
        ({**good}, "no data"),
        ({**good, "w": 0, "data": "AAAA"}, "not a frame size"),
        ({**good, "data": "@@@@"}, "undecodable"),            # not base64
    ]
    for i, (msg, says) in enumerate(cases):
        path = tmp_path / f"bad{i}.mcap"
        mc = rec.Mcap(path)
        mc.write("/camera/oak_depth", "json", msg, 100 + i)
        mc.close()
        with pytest.raises(ValueError, match=rf"/camera/oak_depth at {100 + i}: .*{says}"):
            list(flightbag.iter_depth(path))
