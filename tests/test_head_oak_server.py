"""The head OAK unit (stream/head_oak_server.py) and the one CAM_A construction it shares
with the calibration capture (head_calib/cam_a.py).

The wire is pinned on the unit's --source fake, run as a real subprocess on loopback ports this
test allocates. The depthai side is pinned with a fake `depthai` module that records every node,
every call and every link, so the construction (native size, NV12, undistortion OFF, the ONE
CAM_A output feeding both the encoder and the aligner) is checked without a camera.
"""

from __future__ import annotations

import ast
import datetime
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

zmq = pytest.importorskip("zmq")
pytest.importorskip("PIL")

REPO = Path(__file__).resolve().parents[1]
STREAM = REPO / "backends/g1_real/stream"
HEAD_CALIB = REPO / "backends/g1_real/head_calib"
SERVER = STREAM / "head_oak_server.py"
sys.path.insert(0, str(STREAM))
sys.path.insert(0, str(HEAD_CALIB))
import cam_a  # noqa: E402
import head_oak_server as hos  # noqa: E402

# docs/WIRE.md:5583 /:5585 /:5584
RGB_KEYS = set(
    "seq run t t_cap t_pub w h format socket geometry device_id K dist model fps quality "
    "dev_seq depth".split()
)
DEPTH_KEYS = set(
    "seq run t t_cap t_pub w h fmt units invalid aligned_to geometry K dist baseline_m fx_mono "
    "stereo dt_rgb_ms".split()
)
STATUS_KEYS = set(
    "t run state device_id usb_speed chip_temp_c fps_rgb fps_depth mbps drops reconnects "
    "err".split()
)
INFO_KEYS = set(
    "device_id depthai usb_speed K dist model w h sensor_resolution stereo depth baseline_m run "
    "t_start counters".split()
)


def _free_ports(n: int) -> list[int]:
    socks, ports = [], []
    for _ in range(n):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        socks.append(s)
        ports.append(s.getsockname()[1])
    for s in socks:
        s.close()
    return ports


def _env() -> dict:
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


class Unit:
    """The fake unit as a subprocess on loopback ports, with a SUB on its PUBs."""

    def __init__(self, *extra: str, fps: int = 20):
        self.port, self.rep_port, self.depth_port = _free_ports(3)
        argv = [sys.executable, "-u", str(SERVER), "--source", "fake", "--bind", "127.0.0.1"]
        argv += ["--port", str(self.port), "--rep-port", str(self.rep_port)]
        argv += ["--depth-port", str(self.depth_port), "--fps", str(fps), "--stats-every", "0"]
        self.proc = subprocess.Popen(
            [*argv, *extra],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=_env(),
            cwd=STREAM,
        )
        self.ctx = zmq.Context.instance()

    def sub(self, *topics: bytes, depth: bool = False):
        s = self.ctx.socket(zmq.SUB)
        s.setsockopt(zmq.LINGER, 0)
        for t in topics:
            s.setsockopt(zmq.SUBSCRIBE, t)
        s.connect(f"tcp://127.0.0.1:{self.port}")
        if depth:
            s.connect(f"tcp://127.0.0.1:{self.depth_port}")
        return s

    def req(self, payload, raw: bool = False) -> dict:
        r = self.ctx.socket(zmq.REQ)
        r.setsockopt(zmq.LINGER, 0)
        r.setsockopt(zmq.RCVTIMEO, 5000)
        r.connect(f"tcp://127.0.0.1:{self.rep_port}")
        try:
            r.send(payload) if raw else r.send_json(payload)
            return r.recv_json()
        finally:
            r.close()

    def stop(self, sig=signal.SIGINT) -> tuple[int, str]:
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
        out, _ = self.proc.communicate(timeout=15)
        return self.proc.returncode, out


def _recv(sock, timeout_s: float):
    if not sock.poll(int(timeout_s * 1000)):
        return None
    parts = sock.recv_multipart()
    return parts[0], json.loads(parts[1]), parts[2:]


@pytest.fixture(scope="module")
def colour():
    u = Unit()
    yield u
    u.stop()


@pytest.fixture(scope="module")
def stereo():
    """20 consecutive oak_rgb frames of a --depth unit and every oak_depth frame of their seqs."""
    u = Unit("--depth", "--depth-every", "2")
    s = u.sub(b"oak_rgb", b"oak_depth", depth=True)
    # The two ports are two TCP connections that come up at different moments: count rgb only
    # from after the first depth frame, when both are known to be connected.
    rgb, depth, d0, t_end = [], {}, None, None
    deadline = time.monotonic() + 30
    while (t_end is None or time.monotonic() < t_end) and time.monotonic() < deadline:
        got = _recv(s, 0.5)
        if got is None:
            continue
        topic, meta, payload = got
        if topic == b"oak_depth":
            depth[(meta["run"], meta["seq"])] = (meta, payload)
            d0 = meta["seq"] if d0 is None else d0
        elif d0 is not None and meta["seq"] > d0 and len(rgb) < 20:
            rgb.append((meta, payload))
            if len(rgb) == 20:
                t_end = time.monotonic() + 1.0  # late depth frames of the last seqs
    s.close()
    assert len(rgb) == 20, "the fake stereo unit did not publish 20 rgb frames"
    lo, hi = rgb[0][0]["seq"], rgb[-1][0]["seq"]
    depth = {k: v for k, v in depth.items() if lo <= k[1] <= hi}
    yield {"unit": u, "rgb": rgb, "depth": depth}
    u.stop()


# ---- the wire, on the fake -----------------------------------------------------------------


def test_fake_publishes_oak_rgb_as_three_part_multipart_with_run_seq_t_cap_K_dist(colour):
    s = colour.sub(b"oak_rgb")
    frames = []
    deadline = time.monotonic() + 20
    while len(frames) < 5 and time.monotonic() < deadline:
        parts = s.recv_multipart() if s.poll(500) else None
        if parts:
            frames.append(parts)
    s.close()
    assert len(frames) == 5
    metas = []
    for parts in frames:
        assert len(parts) == 3 and parts[0] == b"oak_rgb"
        meta, jpeg = json.loads(parts[1]), parts[2]
        assert RGB_KEYS <= set(meta)
        assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
        assert meta["t"] == meta["t_cap"] <= meta["t_pub"] and abs(meta["t_cap"] - time.time()) < 30
        assert (meta["w"], meta["h"], meta["format"], meta["socket"]) == (
            1280,
            800,
            "jpeg",
            "CAM_A",
        )
        assert np.asarray(meta["K"]).shape == (3, 3) and len(meta["dist"]) == 14
        # the fake is a pinhole scene: it must never look like the calibrated raw image
        assert meta["geometry"] == "pinhole" and meta["device_id"] == "FAKE"
        assert meta["depth"] is False and meta["quality"] == 90
        metas.append(meta)
    assert len({m["run"] for m in metas}) == 1 and all(
        c in "0123456789abcdef" for c in metas[0]["run"]
    )
    seqs = [m["seq"] for m in metas]
    assert seqs == list(range(seqs[0], seqs[0] + 5))


def test_stereo_fake_pairs_depth_by_seq_every_second_frame(stereo):
    rgb, depth = stereo["rgb"], stereo["depth"]
    assert len(rgb) == 20
    seqs = [m["seq"] for m, _ in rgb]
    assert seqs == list(range(seqs[0], seqs[0] + 20))
    flagged = [(m["run"], m["seq"]) for m, _ in rgb if m["depth"]]
    assert len(flagged) == 10 and all(seq % 2 == 0 for _, seq in flagged)
    assert len(depth) == 10
    paired = [k for k in flagged if k in depth]
    assert len(paired) == 10
    for key in paired:
        meta, payload = depth[key]
        assert DEPTH_KEYS <= set(meta) and len(payload) == 1
        assert (meta["fmt"], meta["units"], meta["invalid"], meta["aligned_to"]) == (
            "u16",
            "mm",
            0,
            "CAM_A",
        )
        assert len(payload[0]) == meta["w"] * meta["h"] * 2
        assert meta["stereo"]["mono"] == [640, 400] and meta["stereo"]["preset"] == "DEFAULT"


def _true_surfaces(K, w, h):
    """The test's own ray cast of the fake world: (bag mask, up, fwd) from the scene constants."""
    th = np.radians(hos.FAKE_PITCH_DEG)
    up = np.array([0.0, -np.cos(th), -np.sin(th)])
    fwd = np.array([0.0, -np.sin(th), np.cos(th)])
    D, bw, bh = hos.FAKE_BOX_M
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    t_box = D / (rays @ fwd)
    t_plane = -hos.FAKE_CAM_H_M / (rays @ up)
    P = rays * t_box[..., None]
    rise = P @ up + hos.FAKE_CAM_H_M
    bag = (rise >= 0) & (rise <= bh) & (np.abs(P[..., 0]) <= bw / 2) & (t_box < t_plane)
    return bag, up, fwd, rays


def test_fake_depth_back_projects_within_1_mm(stereo):
    meta, payload = next(iter(stereo["depth"].values()))
    w, h = meta["w"], meta["h"]
    d = np.frombuffer(payload[0], "<u2").reshape(h, w)
    K = np.asarray(meta["K"], float)
    assert meta["geometry"] == "pinhole" and not any(meta["dist"])
    bag, up, fwd, rays = _true_surfaces(K, w, h)
    X = rays * (d / 1000.0)[..., None]
    valid = d > 0
    res = np.where(bag, np.abs(X @ fwd - hos.FAKE_BOX_M[0]), np.abs(X @ up + hos.FAKE_CAM_H_M))
    assert valid.mean() > 0.99 and bag[valid].sum() > 10_000
    worst_mm = float(res[valid].max() * 1000.0)
    print(f"max back-projection residual {worst_mm:.3f} mm over {int(valid.sum())} px")
    assert worst_mm < 1.0


def test_status_topic_is_oak_status(colour):
    s = colour.sub(b"")
    topics, status = set(), None
    deadline = time.monotonic() + 8
    while status is None and time.monotonic() < deadline:
        got = _recv(s, 0.5)
        if got:
            topics.add(got[0])
            if got[0] == b"oak_status":
                status = got
    s.close()
    assert status is not None, "no oak_status within 8 s (it is every 2 s)"
    _, meta, payload = status
    assert payload == [b""] and STATUS_KEYS <= set(meta)
    assert meta["state"] in ("starting", "up", "down") and meta["device_id"] == "FAKE"
    # never 'status': the deck's StreamTap keys by topic across:5561 /:5571 / this port
    assert topics <= {b"oak_rgb", b"oak_status"}


def test_rep_ping_and_get_info_are_read_only(colour):
    pong = colour.req({"action": "ping", "t_client": 123.5})
    assert pong["status"] == "ok" and pong["t_client"] == 123.5 and pong["t_server"] > 0
    info = colour.req({"action": "get_info"})
    assert info["status"] == "ok"
    assert INFO_KEYS <= set(info), INFO_KEYS - set(info)
    assert (info["w"], info["h"], info["sensor_resolution"]) == (1280, 800, [1280, 800])
    assert info["stereo"] is None and info["depth"] is None  # the colour unit
    assert info["counters"]["rgb"] > 0
    for bad in ({"action": "start"}, {"action": "set_exposure", "us": 100}, {"t_client": 1}):
        out = colour.req(bad)
        assert out["status"] == "error" and "read-only" in out["error"]
    assert colour.req(b"not json", raw=True)["status"] == "error"
    assert colour.req({"action": "ping"})["status"] == "ok"  # the REP still answers after errors


def test_stereo_get_info_carries_the_depth_geometry(stereo):
    info = stereo["unit"].req({"action": "get_info"})
    assert info["stereo"]["subpixel"] is False and info["stereo"]["depth_every"] == 2
    assert info["depth"]["geometry"] == "pinhole" and info["depth"]["w"] == 1280
    assert info["baseline_m"] == hos.FAKE_BASELINE_M


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_sigint_closes_the_source(sig):
    u = Unit()
    s = u.sub(b"oak_rgb")
    assert _recv(s, 20) is not None, "the fake unit never published"
    s.close()
    rc, out = u.stop(sig)
    assert rc == 0, out
    assert "closed" in out and "Traceback" not in out, out


# ---- preflight: exit 2 inside the supervisor's survival window -------------------------------


def _fake_dai_devices(devices):
    mod = types.ModuleType("depthai")
    mod.Device = type("Device", (), {"getAllConnectedDevices": staticmethod(lambda: devices)})
    return mod


def test_preflight_exits_2_when_another_holder_exists(monkeypatch, capsys):
    seen = {}

    def holders(exclude_pids=()):
        seen["exclude"] = tuple(exclude_pids)
        return ["4242 python -u stream/oak_server.py --port 5555"]

    monkeypatch.setattr(hos.cam_a, "oak_holders", holders)
    monkeypatch.setitem(sys.modules, "depthai", _fake_dai_devices([object()]))
    port, rep = _free_ports(2)
    t = time.monotonic()
    rc = hos.main(["--port", str(port), "--rep-port", str(rep), "--bind", "127.0.0.1"])
    assert rc == 2 and time.monotonic() - t < 1.0
    assert seen["exclude"] == (os.getpid(), os.getppid())
    out = capsys.readouterr().out
    assert "4242" in out and "groot-oak-stop" in out


def test_preflight_exits_2_when_no_oak_is_on_the_bus(monkeypatch, capsys):
    monkeypatch.setattr(hos.cam_a, "oak_holders", lambda exclude_pids=(): [])
    monkeypatch.setattr(hos, "USB_SYSFS", Path("/nonexistent/sysfs"))  # depthai enumerates
    monkeypatch.setitem(sys.modules, "depthai", _fake_dai_devices([]))
    port, rep = _free_ports(2)
    t = time.monotonic()
    rc = hos.main(["--port", str(port), "--rep-port", str(rep), "--bind", "127.0.0.1"])
    assert rc == 2 and time.monotonic() - t < 1.0
    assert "no OAK" in capsys.readouterr().out


def test_preflight_reads_the_usb_bus_from_sysfs_without_depthai(monkeypatch, tmp_path):
    for name, vendor in (("1-1", "8086"), ("2-3", "03e7"), ("2-3:1.0", None)):
        (tmp_path / name).mkdir()
        if vendor:
            (tmp_path / name / "idVendor").write_text(vendor + "\n")
    monkeypatch.setattr(hos.cam_a, "oak_holders", lambda exclude_pids=(): [])
    monkeypatch.setattr(hos, "USB_SYSFS", tmp_path)
    monkeypatch.setitem(sys.modules, "depthai", None)  # an import would fail loudly
    a = hos.parse_args([])
    assert hos.usb_oaks() == 1 and hos.preflight(a, time.monotonic()) is None
    (tmp_path / "2-3" / "idVendor").write_text("0bda\n")  # the OAK is gone
    t = time.monotonic()
    why = hos.preflight(a, t)
    assert why.startswith("no OAK on the USB bus") and time.monotonic() - t < 1.0
    # a named device needs depthai's ids: sysfs cannot tell two OAKs apart
    assert "depthai is not importable" in hos.preflight(hos.parse_args(["--device-id", "X"]), t)


def test_the_preflight_budget_counts_from_the_process_start(monkeypatch, tmp_path, capsys):
    """The supervisor's 1.5 s runs from its Popen, so the unit's budget includes the interpreter
    and its imports: the script passes t0 = the process's start, read from /proc."""
    stat, uptime = tmp_path / "stat", tmp_path / "uptime"
    # starttime (field 22) = 1000 ticks; a command name with ') ' in it must not shift the fields
    stat.write_text("4242 (py) thon) S " + " ".join(["0"] * 18 + ["1000"] + ["0"] * 30) + "\n")
    uptime.write_text("12.34 99.0\n")
    monkeypatch.setattr(hos, "PROC_STAT", stat)
    monkeypatch.setattr(hos, "PROC_UPTIME", uptime)
    assert hos.process_age_s() == pytest.approx(12.34 - 1000 / os.sysconf("SC_CLK_TCK"))
    monkeypatch.setattr(hos, "PROC_STAT", tmp_path / "none")  # no /proc (the Mac): no age
    assert hos.process_age_s() == 0.0
    # a process that already spent its budget importing asks the bus once, then exits 2 at once
    monkeypatch.setattr(hos.cam_a, "oak_holders", lambda exclude_pids=(): [])
    monkeypatch.setattr(hos, "USB_SYSFS", Path("/nonexistent/sysfs"))
    asked = []
    dai = _fake_dai_devices([])
    dai.Device.getAllConnectedDevices = staticmethod(lambda: asked.append(1) or [])
    monkeypatch.setitem(sys.modules, "depthai", dai)
    port, rep = _free_ports(2)
    t = time.monotonic()
    argv = ["--port", str(port), "--rep-port", str(rep), "--bind", "127.0.0.1"]
    assert hos.main(argv, t0=t - hos.PREFLIGHT_S) == 2
    assert time.monotonic() - t < 0.2 and asked == [1]
    assert "no OAK" in capsys.readouterr().out
    assert "main(t0=time.monotonic() - process_age_s())" in Path(hos.__file__).read_text()


def test_oak_holders_skips_this_process_and_its_parent(monkeypatch, tmp_path):
    """Where there is no /proc (the Mac), the HOLDERS regex on the command line decides."""
    me, parent = os.getpid(), os.getppid()
    lines = "\n".join(
        [
            f"{me} python head_oak_server.py --depth",
            f"{parent} bash -c python head_oak_server.py --depth",
            "4242 /x/venv/bin/python -u /x/stream/head_oak_server.py --fps 10 --port 5583",
            "4343 /x/venv/bin/python /x/head_calib/capture.py --side left",
            "4444 pgrep -af oak_server|composed_camera",
        ]
    )
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return types.SimpleNamespace(stdout=lines + "\n", returncode=0)

    monkeypatch.setattr(cam_a.subprocess, "run", run)
    held = cam_a.oak_holders(exclude_pids=cam_a.own_pids(), proc_root=tmp_path / "no-proc")
    assert [line.split()[0] for line in held] == ["4242", "4343"]
    assert calls[0] == ["pgrep", "-af", cam_a.HOLDERS]


HC = "/home/unitree/asena/backends/g1_real/head_calib"
# (argv, cwd or None for an unreadable one, holds the OAK)
PROCS = [
    (["python3", "capture.py", "--side", "left"], HC, True),  # run from head_calib/
    (["/x/venv/bin/python", "./capture.py", "--side", "right"], HC, True),  # its shebang
    (["/x/venv/bin/python", "-m", "capture", "--side", "left"], HC, True),
    (["python", "-um", "capture", "--snap", "3"], HC, True),  # a combined flag
    (["python", "-X", "importtime", "-m", "capture"], HC, True),  # -X takes the next token
    (["python", "-Xfrozen_modules=off", "-m", "capture"], HC, True),  # ... or its own rest
    (["python", "-m", "head_calib.capture"], HC.rsplit("/", 1)[0], True),
    (["python", "-u", "-m", "backends.g1_real.head_calib.capture"], "/home/unitree/asena", True),
    (["python", "../head_calib/capture.py"], HC.replace("head_calib", "stream"), True),
    (["/x/venv/bin/python", f"{HC}/capture.py", "--side", "left"], "/home/unitree", True),
    (["python", "-m", "pdb", "capture.py"], HC, True),  # a runner executes the script it is given
    (["python", "-m", "cProfile", "-o", "x.prof", "capture.py"], HC, True),
    (["/g/.venv/bin/python", "-u", "/g/stream/oak_server.py", "--port", "5555"], "/g", True),
    (["/x/venv/bin/python", "-u", "/x/stream/head_oak_server.py", "--fps", "10"], "/x", True),
    (["/usr/bin/python3", "-m", "groot.control.sensor.composed_camera", "--server"], "/g", True),
    (["python3 /x/stream/oak_server.py --port 5555"], "/x", True),  # a rewritten title
    (["python3", "capture.py"], None, True),  # cwd unreadable: cannot rule it out
    # not holders: another capture.py, 'capture' as an argument, the script's own -m, an
    # editor on capture.py, a pgrep
    (["python3", "capture.py", "--side", "left"], "/home/unitree/other", False),
    (["python3", "/opt/grab.py", "--mode", "capture", "--out", "capture.png"], HC, False),
    (["python", "tool.py", "-m", "capture"], "/tmp", False),  # the script's own -m
    (["vim", "capture.py"], HC, False),
    # a module or script that only READS capture.py holds nothing
    (["python3", "-m", "py_compile", "capture.py"], HC, False),
    (["python3", "-m", "ruff", "check", "capture.py"], HC, False),
    (["python3", "/x/lint.py", "capture.py"], HC, False),
    (["python3", "-c", "print(1)", "capture.py"], HC, False),
    (["pgrep", "-af", cam_a.CANDIDATES], HC, False),
]


def _fake_proc(root: Path, pid: int, argv: list[str], cwd: str | None) -> str:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "cmdline").write_bytes(b"".join(a.encode() + b"\0" for a in argv))
    if cwd is not None:
        os.symlink(cwd, d / "cwd")  # dangling is fine: readlink only
    return f"{pid} {' '.join(argv)}"


def test_oak_holders_reads_what_each_process_runs_from_proc(monkeypatch, tmp_path):
    """A capture launched from head_calib/ or as a module holds the OAK
    too. Each candidate the broad pgrep lists is decided from /proc: its script arguments
    against its cwd, and its -m module."""
    proc = tmp_path / "proc"
    me, parent = cam_a.own_pids()
    pids = [p for p in range(90001, 90101) if p not in (me, parent)]
    lines, want = [], []
    for pid, (argv, cwd, holds) in zip(pids, PROCS):
        lines.append(_fake_proc(proc, pid, argv, cwd))
        want += [str(pid)] if holds else []
    # this process and its parent run a unit, and are not holders of their own OAK
    unit = ["/x/venv/bin/python", "-u", "/x/stream/head_oak_server.py", "--depth"]
    lines += [_fake_proc(proc, me, unit, "/x"), _fake_proc(proc, parent, unit, "/x")]
    lines.append(f"{pids[-1]} python /x/stream/oak_server.py")  # gone since the pgrep
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return types.SimpleNamespace(stdout="\n".join(lines) + "\n", returncode=0)

    monkeypatch.setattr(cam_a.subprocess, "run", run)
    held = cam_a.oak_holders(exclude_pids=(me, parent), proc_root=proc)
    assert [line.split()[0] for line in held] == want
    assert calls == [["pgrep", "-af", cam_a.CANDIDATES]]
    # the broad pgrep lists every holder (pgrep -f matches the space-joined cmdline)
    for (argv, _, holds), line in zip(PROCS, lines):
        assert not holds or re.search(cam_a.CANDIDATES, " ".join(argv)), line
    # without the exclusion the unit's own pid is a holder: the check is by what it runs
    held = cam_a.oak_holders(proc_root=proc)
    assert str(me) in [line.split()[0] for line in held]


def test_subpixel_and_extended_are_refused_together():
    with pytest.raises(SystemExit) as e:
        hos.parse_args(["--depth", "--subpixel", "--extended"])
    assert e.value.code == 2
    a = hos.parse_args([])
    assert (a.port, a.rep_port, a.depth_port, a.fps, a.jpeg_quality) == (5583, 5584, 5585, 10, 90)
    assert (a.bind, a.depth_every, a.mono_size, a.depth_size) == (
        "0.0.0.0",
        2,
        [640, 400],
        [1280, 800],
    )


def test_the_unit_imports_no_asena(tmp_path):
    # statically: no asena or cv2 import anywhere in the unit or cam_a, lazy imports included
    for path in (SERVER, HEAD_CALIB / "cam_a.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for n in names:
                assert n.split(".")[0] not in ("asena", "cv2"), (path.name, n)
    # and at run time, from a foreign cwd with no PYTHONPATH and asena / cv2 made unimportable
    code = f"""
import sys
for m in ("asena", "cv2", "scipy", "mujoco"):
    sys.modules[m] = None
sys.path.insert(0, {str(STREAM)!r})
import head_oak_server as h
src = h.FakeSource(h.parse_args(["--source", "fake", "--depth", "--depth-size", "64", "40"]))
fr = src.read(2.0)
assert fr["jpeg"][:2] == b"\\xff\\xd8" and len(fr["depth"]) == 64 * 40 * 2
print("imported", sorted(m for m in sys.modules if m.split(".")[0] in ("asena", "cv2")
                         and sys.modules[m] is not None))
"""
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "imported []"


# ---- the depthai construction, on a recording fake ---------------------------------------------

LENS = [-2.1, 4.3, 1e-4, -2e-4, 1.2, -1.8, 3.9, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
K_NATIVE = [[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]]


class _In:
    def __init__(self, node, name):
        self.node, self.name, self.sources = node, name, []


class _Out:
    def __init__(self, node, name):
        self.node, self.name, self.targets, self.queue = node, name, [], None

    def link(self, inp):
        self.targets.append(inp)
        inp.sources.append(self)

    def createOutputQueue(self, maxSize=None, blocking=None):
        self.queue = _Queue(self)
        return self.queue


class _Queue:
    messages: list = []

    def __init__(self, out):
        self.out = out
        self.pending = list(_Queue.messages)

    def tryGet(self):
        return self.pending.pop(0) if self.pending else None


class _Node:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("set") or name == "enableDistortionCorrection":
            return lambda *a, **k: self.calls.append((name, a, k))
        raise AttributeError(name)


class _Camera(_Node):
    def build(self, socket=None, sensorResolution=None, sensorFps=None):
        self.calls.append(("build", (socket,), {"sensorResolution": sensorResolution}))
        self.socket, self.outputs = socket, []
        return self

    def requestOutput(self, size, type=None, resizeMode=None, fps=None, enableUndistortion=None):
        kw = {"type": type, "fps": fps, "enableUndistortion": enableUndistortion}
        self.calls.append(("requestOutput", (tuple(size),), kw))
        out = _Out(self, "out")
        self.outputs.append(out)
        return out


class _Encoder(_Node):
    def __init__(self):
        super().__init__()
        self.input, self.out = _In(self, "input"), _Out(self, "out")


class _Stereo(_Node):
    PresetMode = types.SimpleNamespace(DEFAULT="DEFAULT", ROBOTICS="ROBOTICS")

    def __init__(self):
        super().__init__()
        self.left, self.right = _In(self, "left"), _In(self, "right")
        self.inputAlignTo, self.depth = _In(self, "inputAlignTo"), _Out(self, "depth")


class _Align(_Node):
    def __init__(self):
        super().__init__()
        self.input, self.inputAlignTo = _In(self, "input"), _In(self, "inputAlignTo")
        self.outputAligned = _Out(self, "outputAligned")


class _Sync(_Node):
    def __init__(self):
        super().__init__()
        self.inputs = {"rgb": _In(self, "rgb"), "depth": _In(self, "depth")}
        self.out = _Out(self, "out")


class _Tr:
    def __init__(self, K, dist, size):
        self.K, self.dist, self.size = K, dist, size

    def getSize(self):
        return self.size

    def getIntrinsicMatrix(self):
        return self.K

    def getDistortionCoefficients(self):
        return self.dist

    def getDistortionModel(self):
        return "CameraModel.Perspective"


class _Frame:
    def __init__(self, data: bytes, seq, ts_s, tr, w=1280, h=800, bgr=None):
        self.data, self.seq, self.ts, self.tr, self.w, self.h, self.bgr = (
            data,
            seq,
            ts_s,
            tr,
            w,
            h,
            bgr,
        )

    def getData(self):
        return np.frombuffer(self.data, np.uint8)

    def getSequenceNum(self):
        return self.seq

    def getTimestamp(self):
        return datetime.timedelta(seconds=self.ts)

    def getTransformation(self):
        return self.tr

    def getWidth(self):
        return self.w

    def getHeight(self):
        return self.h

    def getCvFrame(self):
        return self.bgr


class _Calib:
    def getCameraIntrinsics(self, S, W=-1, H=-1):
        s = W / 1280.0
        return [[567.18 * s, 0.0, 639.5 * s], [0.0, 567.06 * s, 388.3 * s], [0.0, 0.0, 1.0]]

    def getDistortionCoefficients(self, S):
        return list(LENS)

    def getDistortionModel(self, S):
        return "CameraModel.Perspective"

    def getBaselineDistance(self, a, b, spec=True):
        return 7.504  # cm, as depthai reports it


class _Device:
    closed = False

    def __init__(self, info=None):
        self.info = info

    def getConnectedCameraFeatures(self):
        return [types.SimpleNamespace(socket=s, width=1280, height=800) for s in "ABC"]

    def readCalibration(self):
        return _Calib()

    def getDeviceId(self):
        return "19443010FAKE"

    def isClosed(self):
        return self.closed

    def close(self):
        self.closed = True

    def getUsbSpeed(self):
        return types.SimpleNamespace(name="SUPER")

    def getChipTemperature(self):
        return types.SimpleNamespace(average=47.3)


class _Pipeline:
    def __init__(self, dev=None):
        self.dev, self.nodes, self.started = dev, [], False

    def create(self, cls):
        n = cls()
        self.nodes.append(n)
        return n

    def start(self):
        self.started = True

    def stop(self):
        self.started = False


def fake_dai() -> types.ModuleType:
    dai = types.ModuleType("depthai")
    dai.__version__ = "3.8.0"
    dai.CameraBoardSocket = types.SimpleNamespace(CAM_A="A", CAM_B="B", CAM_C="C")
    dai.ImgFrame = types.SimpleNamespace(Type=types.SimpleNamespace(NV12="NV12", BGR888i="BGR"))
    dai.VideoEncoderProperties = types.SimpleNamespace(Profile=types.SimpleNamespace(MJPEG="MJPEG"))
    dai.node = types.SimpleNamespace(
        Camera=_Camera, VideoEncoder=_Encoder, StereoDepth=_Stereo, ImageAlign=_Align, Sync=_Sync
    )
    dai.Pipeline, dai.Device = _Pipeline, _Device
    dai.DeviceInfo = lambda device_id: ("info", device_id)
    dai.Clock = types.SimpleNamespace(now=lambda: datetime.timedelta(seconds=100.0))
    return dai


def _nodes(pipe, cls):
    return [n for n in pipe.nodes if type(n) is cls]


def test_cam_a_requests_native_nv12_without_undistortion():
    dai = fake_dai()
    dev = cam_a.open_device(dai)
    W, H = cam_a.native_size(dev, dai)
    assert (W, H) == (1280, 800)
    pipe = dai.Pipeline(dev)
    cam, out = cam_a.cam_a_output(pipe, dai, W, H, 10)
    assert cam.calls == [
        ("build", ("A",), {"sensorResolution": (1280, 800)}),
        ("requestOutput", ((1280, 800),), {"type": "NV12", "fps": 10, "enableUndistortion": False}),
    ]
    intr = cam_a.intrinsics(dev, dai, W, H)
    assert intr["K"] == K_NATIVE and intr["dist"] == LENS and len(intr["dist"]) == 14
    assert (intr["width"], intr["height"], intr["socket"]) == (1280, 800, "CAM_A")
    assert (intr["device_id"], intr["depthai"]) == ("19443010FAKE", "3.8.0")
    assert cam_a.open_device(dai, "1944X").info == ("info", "1944X")
    msg = _Frame(b"", 1, 99.75, _Tr(K_NATIVE, LENS, (1280, 800)))
    assert abs(cam_a.t_cap(dai, msg) - (time.time() - 0.25)) < 0.05
    fg = cam_a.frame_geometry(msg)
    assert fg["K"] == K_NATIVE and fg["dist"] == LENS and (fg["width"], fg["height"]) == (1280, 800)
    assert cam_a.frame_geometry(object()) is None
    # a distorted lens whose frame claims no distortion was undistorted: not the calibrated image
    assert cam_a.geometry_label(fg, LENS) == "raw"
    assert cam_a.geometry_label({**fg, "dist": [0.0] * 14}, LENS) == "pinhole"
    assert cam_a.geometry_label(None, LENS) == "raw"  # nothing said: the construction's raw


def test_capture_uses_cam_a(monkeypatch):
    capture = pytest.importorskip("capture")
    assert capture.cam_a is cam_a
    dai = fake_dai()
    made = {}
    real_pipeline = dai.Pipeline

    def pipeline(dev):
        made["pipe"] = real_pipeline(dev)
        return made["pipe"]

    dai.Pipeline = pipeline
    bgr = np.zeros((800, 1280, 3), np.uint8)
    bgr[..., 0] = 200  # blue in BGR
    _Queue.messages = [
        _Frame(b"", n, 99.9, _Tr(K_NATIVE, LENS, (1280, 800)), bgr=bgr) for n in range(3)
    ]
    monkeypatch.setitem(sys.modules, "depthai", dai)
    oak = capture.Oak()
    try:
        (cam,) = _nodes(made["pipe"], _Camera)
        assert cam.calls[0] == ("build", ("A",), {"sensorResolution": (1280, 800)})
        assert cam.calls[1][2]["enableUndistortion"] is False and cam.calls[1][2]["type"] == "NV12"
        intr = oak.intrinsics()
        assert intr["dist"] == LENS and intr["frame_geometry"]["dist"] == LENS
        assert (oak.W, oak.H, oak.device_id) == (1280, 800, "19443010FAKE")
        t, rgb = oak.latest(not_before=0.0)
        assert abs(t - (time.time() - 0.1)) < 0.05 and rgb[0, 0].tolist() == [0, 0, 200]
    finally:
        oak.close()
        _Queue.messages = []
    assert oak.dev.closed
    # capture's holder check is cam_a's, minus this process and its parent
    got = {}

    def holders(exclude_pids=()):
        got["exclude"] = tuple(exclude_pids)
        return []

    monkeypatch.setattr(cam_a, "oak_holders", holders)
    assert capture.oak_holders() == [] and got["exclude"] == (os.getpid(), os.getppid())


def _source(monkeypatch, *argv):
    dai = fake_dai()
    made = {}
    real_pipeline = dai.Pipeline

    def pipeline(dev):
        made["pipe"] = real_pipeline(dev)
        return made["pipe"]

    dai.Pipeline = pipeline
    monkeypatch.setitem(sys.modules, "depthai", dai)
    src = hos.OakSource(hos.parse_args(list(argv)))
    return src, made["pipe"]


def test_stereo_pipeline_aligns_depth_to_the_encoded_output(monkeypatch):
    jpeg = b"\xff\xd8JPEG\xff\xd9"
    depth = np.arange(1280 * 800, dtype="<u2").reshape(800, 1280) % 1500
    _Queue.messages = [
        {
            "rgb": _Frame(jpeg, 41, 99.9, _Tr(K_NATIVE, LENS, (1280, 800))),
            "depth": _Frame(depth.tobytes(), 17, 99.89, _Tr(K_NATIVE, [0.0] * 14, (1280, 800))),
        }
    ]
    try:
        src, pipe = _source(monkeypatch, "--depth", "--subpixel", "--align", "imagealign")
    finally:
        _Queue.messages = []
    assert pipe.started
    cams = {c.socket: c for c in _nodes(pipe, _Camera)}
    (enc,), (st,), (al,), (sync,) = (_nodes(pipe, c) for c in (_Encoder, _Stereo, _Align, _Sync))
    (out,) = cams["A"].outputs  # ONE CAM_A output ...
    assert enc.input.sources == [out] and al.inputAlignTo.sources == [out]  # ... feeds both
    assert cams["A"].calls[1][2]["enableUndistortion"] is False
    for s in ("B", "C"):
        assert cams[s].calls[1][:2] == ("requestOutput", ((640, 400),))
    assert ("setDefaultProfilePreset", (10, "MJPEG"), {}) in enc.calls
    assert ("setQuality", (90,), {}) in enc.calls
    assert ("setDefaultProfilePreset", ("DEFAULT",), {}) in st.calls
    for call in (("setLeftRightCheck", (True,), {}), ("setSubpixel", (True,), {})):
        assert call in st.calls
    assert ("setExtendedDisparity", (False,), {}) in st.calls
    assert st.left.sources == [cams["B"].outputs[0]] and st.right.sources == [cams["C"].outputs[0]]
    assert al.input.sources == [st.depth] and ("setOutputSize", (1280, 800), {}) in al.calls
    assert sync.inputs["rgb"].sources == [enc.out]
    assert sync.inputs["depth"].sources == [al.outputAligned]
    assert ("setSyncThreshold", (datetime.timedelta(milliseconds=50),), {}) in sync.calls
    assert sync.out.queue is not None and enc.out.queue is None

    fr = src.read(0.5)
    assert fr["jpeg"] == jpeg and fr["dev_seq"] == 41
    assert np.array_equal(np.frombuffer(fr["depth"], "<u2").reshape(800, 1280), depth)
    assert src.info["geometry"] == "raw" and src.info["frame_geometry"]["dist"] == LENS
    assert src.depth_info["geometry"] == "pinhole" and src.depth_info["K"] == K_NATIVE
    assert src.depth_info["baseline_m"] == pytest.approx(0.07504)
    assert src.depth_info["fx_mono"] == pytest.approx(567.18 / 2)
    assert src.health() == {"usb_speed": "SUPER", "chip_temp_c": 47.3}
    src.close()
    assert not pipe.started and src.dev.closed and not src.alive()


def test_align_stereo_and_colour_only_pipelines(monkeypatch):
    src, pipe = _source(monkeypatch, "--depth", "--subpixel", "--align", "stereo")
    (st,) = _nodes(pipe, _Stereo)
    assert not _nodes(pipe, _Align)
    assert ("setDepthAlign", ("A",), {}) in st.calls and (
        "setOutputSize",
        (1280, 800),
        {},
    ) in st.calls
    (sync,) = _nodes(pipe, _Sync)
    assert sync.inputs["depth"].sources == [st.depth]
    src.close()
    src, pipe = _source(monkeypatch)
    (enc,) = _nodes(pipe, _Encoder)
    assert not _nodes(pipe, _Stereo) and not _nodes(pipe, _Sync)
    assert enc.out.queue is not None and src.depth_info is None
    src.close()


def test_a_depth_frame_that_does_not_say_its_geometry_is_unknown(monkeypatch):
    class Mute(_Frame):
        def getTransformation(self):
            raise RuntimeError("no transformation on this message")

    _Queue.messages = [
        {
            "rgb": _Frame(b"\xff\xd8\xff\xd9", 1, 99.9, _Tr(K_NATIVE, [0.0] * 14, (1280, 800))),
            "depth": Mute(bytes(1280 * 800 * 2), 1, 99.9, None),
        }
    ]
    try:
        src, _ = _source(monkeypatch, "--depth", "--subpixel")
    finally:
        _Queue.messages = []
    src.read(0.5)
    # consumers refuse an unknown depth geometry rather than assume raw or pinhole
    assert src.depth_info["geometry"] == "unknown" and src.depth_info["dist"] is None
    # an rgb frame that claims zero distortion on a distorted lens was undistorted by depthai
    assert src.info["geometry"] == "pinhole"
    src.close()


# ---- healing: the frame loop reopens a failed source ------------------------------------------


class _Flaky:
    """A source that dies after two frames, the first time it is opened."""

    opened = 0

    def __init__(self, a):
        _Flaky.opened += 1
        self.n, self.life = 0, 2 if _Flaky.opened == 1 else 10**9
        self.info = dict(device_id="FLAKY", K=K_NATIVE, dist=LENS, model="Perspective")
        self.info.update(width=1280, height=800, geometry="raw")
        self.depth_info = None

    def read(self, timeout_s=0.1):
        time.sleep(0.01)
        self.n += 1
        if self.n > self.life:
            raise RuntimeError("X_LINK_ERROR")
        return {"jpeg": b"\xff\xd8\xff\xd9", "t_cap": time.time(), "dev_seq": self.n}

    def alive(self):
        return True

    def health(self):
        return {"usb_speed": "SUPER", "chip_temp_c": 40.0}

    def close(self):
        pass


def test_a_failed_source_is_closed_and_reopened_with_backoff(monkeypatch):
    monkeypatch.setattr(hos, "BACKOFF_S", (0.05,))
    _Flaky.opened = 0
    port, rep, dport = _free_ports(3)
    argv = f"--port {port} --rep-port {rep} --depth-port {dport} --bind 127.0.0.1"
    a = hos.parse_args([*argv.split(), "--stats-every", "0"])
    srv = hos.Server(a, _Flaky, ctx=zmq.Context())
    stop = threading.Event()
    th = threading.Thread(target=srv.serve, args=(stop,), daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 5
        while (
            srv.state != "up" or _Flaky.opened < 2 or srv.seq < 6
        ) and time.monotonic() < deadline:
            time.sleep(0.02)
        info = srv.answer(json.dumps({"action": "get_info"}).encode())
        assert _Flaky.opened == 2 and info["state"] == "up" and info["err"] == ""
        assert info["counters"]["reconnects"] == 1
        assert srv.seq >= 6  # the host seq runs on across the reopen: (run, seq) stays unique
    finally:
        stop.set()
        th.join(timeout=2)
        srv.close()


def test_a_silent_source_is_reopened(monkeypatch):
    class Silent(_Flaky):
        def read(self, timeout_s=0.1):
            time.sleep(0.01)
            return None

    monkeypatch.setattr(hos, "BACKOFF_S", (0.05,))
    monkeypatch.setattr(hos, "NO_FRAME_S", 0.1)
    port, rep = _free_ports(2)
    a = hos.parse_args(f"--port {port} --rep-port {rep} --bind 127.0.0.1 --stats-every 0".split())
    srv = hos.Server(a, Silent, ctx=zmq.Context())
    stop = threading.Event()
    th = threading.Thread(target=srv.serve, args=(stop,), daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 3
        while srv.reconnects < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert srv.reconnects >= 2 and "no frame" in srv.err
    finally:
        stop.set()
        th.join(timeout=2)
        srv.close()
