"""The head OAK as two on-demand supervisor units, the recipes around them, and WIRE.md.

`oak` (colour) and `oak_stereo` (colour + depth aligned to it) run the same
stream/head_oak_server.py with different argv, so the pins here are about telling them apart
(argv flags, pgrep lines), keeping them apart (mutual excludes, one OAK), keeping them OUT of
bring-up (not in groot-up, groot-mode or the deck's mode door), and keeping the doors that
stop them going through the supervisor first. The wire itself is pinned on the unit's fake
source in test_head_oak_server.py; here WIRE.md is checked against what the unit publishes.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import socket
import sys
import types
from pathlib import Path

import pytest

zmq = pytest.importorskip("zmq")

REPO = Path(__file__).resolve().parents[1]
JUST = (REPO / "just/g1-real.just").read_text()
WIRE = (REPO / "docs/WIRE.md").read_text()
STREAM = REPO / "backends/g1_real/stream"
HEAD_CALIB = REPO / "backends/g1_real/head_calib"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sup_mod = _load(REPO / "backends/g1_real/stack_supervisor.py", "stack_supervisor_adr122")
UNITS = sup_mod._units()
OAK_UNITS = ("oak", "oak_stereo")


def _recipe(name: str, must: bool = True) -> str:
    """A recipe's header and body: every line up to the next one that starts at column 0."""
    m = re.search(rf"^{re.escape(name)}(\s[^\n]*)?:[^\n]*\n", JUST, re.M)
    if not m and not must:
        return ""
    assert m, f"recipe {name} not found"
    lines = [m.group(0)]
    for line in JUST[m.end() :].splitlines(keepends=True):
        if line.strip() and not line[0].isspace():
            break
        lines.append(line)
    return "".join(lines)


def _server():
    sys.path.insert(0, str(STREAM))
    sys.path.insert(0, str(HEAD_CALIB))
    import head_oak_server  # noqa: PLC0415

    return head_oak_server


# ---- the unit table ------------------------------------------------------------------------


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_oak_units_argv_ports_and_mutual_excludes():
    oak, st = UNITS["oak"], UNITS["oak_stereo"]
    for u in (oak, st):
        a = u["argv"]
        assert a[0] == str(sup_mod.G1 / "venv/bin/python") and a[1] == "-u"
        assert a[2] == str(sup_mod.G1 / "stream/head_oak_server.py")
        # the argv names a file that exists in this tree (the robot runs the synced copy)
        assert (REPO / Path(a[2]).relative_to(sup_mod.ROOT)).is_file()
        assert u["cwd"] == str(sup_mod.G1 / "stream")
        assert u["match"] == "head_oak_server.py"
        assert _flag(a, "--port") == "5583" and _flag(a, "--rep-port") == "5584"
        assert _flag(a, "--fps") == "10" and _flag(a, "--jpeg-quality") == "90"
        assert u["stop_grace_s"] == 8.0, "a SIGKILL mid-close knocks the Myriad X off the bus"
        # platform units: not guarded (test_mode_units), no env (no capra import)
        assert "guarded" not in u and "env" not in u
        assert "on demand, not in groot-up" in u["about"]
    assert oak["excludes"] == ["oak_stereo"] and st["excludes"] == ["oak"]
    assert oak["match_not"] == "--depth" and st["match_extra"] == "--depth"
    assert "match_extra" not in oak and "match_not" not in st
    # match_not is a SUBSTRING test: one --depth* flag in `oak` would hide it from its own pgrep
    assert not any("--depth" in x for x in oak["argv"])
    for flag in ("--mono-size", "--subpixel", "--extended", "--align", "--depth-size"):
        assert flag not in oak["argv"], f"{flag} is a stereo flag"
    assert _flag(st["argv"], "--depth-port") == "5585" and _flag(st["argv"], "--depth-every") == "2"
    assert st["argv"][: len(oak["argv"])] == oak["argv"], "stereo = colour + the depth flags"
    # nothing else claims the unit's script, and every excludes target in the table exists
    others = [n for n, u in UNITS.items() if n not in OAK_UNITS]
    assert not any("head_oak_server" in " ".join(UNITS[n]["argv"]) for n in others)
    for name, unit in UNITS.items():
        for o in unit.get("excludes", []):
            assert o in UNITS, f"{name} excludes unknown unit {o}"


def test_the_unit_argv_is_what_head_oak_server_accepts():
    """The supervisor's argv is parsed by the server's own parser: a renamed flag fails here, not
    as an 'exited immediately (code 2)' on the robot."""
    hos = _server()
    a = hos.parse_args(UNITS["oak"]["argv"][3:])
    assert (a.source, a.port, a.rep_port, a.bind) == ("oak", 5583, 5584, "0.0.0.0")
    assert (a.fps, a.jpeg_quality, a.depth) == (10.0, 90, False)
    s = hos.parse_args(UNITS["oak_stereo"]["argv"][3:])
    assert (s.port, s.rep_port, s.depth, s.depth_port, s.depth_every) == (5583, 5584, True, 5585, 2)
    # 1280x800 monos since the depth check against the board
    assert s.mono_size == [1280, 800] and s.depth_size == [1280, 800]
    assert (s.subpixel, s.extended, s.align) == (True, False, "imagealign")
    assert (hos.PORT, hos.REP_PORT, hos.DEPTH_PORT) == (5583, 5584, 5585), "defaults = the units"


def test_external_pid_maps_stereo_colour_and_gr00t_lines(monkeypatch, tmp_path):
    stereo = "4242 " + " ".join(UNITS["oak_stereo"]["argv"])
    colour = "4343 " + " ".join(UNITS["oak"]["argv"])
    groot = (
        "4444 /home/unitree/x/venv/bin/python -u /home/unitree/x/stream/oak_server.py --port 5555"
    )
    wrapper = "4545 bash -c /home/unitree/x/venv/bin/python -u /home/unitree/x/stream/oak_server.py"
    lines: list[str] = []

    def pgrep(argv, **kw):
        # a real pgrep -af: only the lines the pattern matches
        out = "".join(line + "\n" for line in lines if re.search(argv[2], line))
        return types.SimpleNamespace(stdout=out, returncode=0)

    monkeypatch.setattr(sup_mod.subprocess, "run", pgrep)
    s = sup_mod.Supervisor(log_dir=tmp_path)
    lines[:] = [stereo]
    assert (s._external_pid("oak_stereo"), s._external_pid("oak")) == (4242, None)
    lines[:] = [colour]
    assert (s._external_pid("oak_stereo"), s._external_pid("oak")) == (None, 4343)
    lines[:] = [groot, wrapper]
    assert (s._external_pid("oak_stereo"), s._external_pid("oak")) == (None, None), (
        "the gr00t :5555 server is neither unit"
    )
    lines[:] = [groot, stereo, wrapper, colour]
    assert (s._external_pid("oak_stereo"), s._external_pid("oak")) == (4242, 4343)


class _FakeProc:
    pid = 9001

    def poll(self):
        return None


class _StartSup(sup_mod.Supervisor):
    """The real _start over the real oak units; ownership and _stop are faked (as
    test_stack_supervisor_stop's _StartSup)."""

    units = {n: UNITS[n] for n in OAK_UNITS}
    _SURVIVE_S = 0.05

    def __init__(self, log_dir, owned=None, external=None):
        self.procs = {}
        self.log_dir = log_dir
        self._owned = dict(owned or {})
        self._extmap = dict(external or {})
        self.stopped = []

    def _owned_pid(self, name):
        return self._owned.get(name)

    def _external_pid(self, name):
        return self._extmap.get(name)

    def _stop(self, name, force=False, _swap=False):
        self.stopped.append(name)
        self._owned.pop(name, None)
        self.procs.pop(name, None)
        return {"status": "ok"}


def _spawns(monkeypatch) -> list[tuple[list, dict]]:
    spawned = []

    def popen(argv, **kw):
        spawned.append((argv, kw))
        return _FakeProc()

    monkeypatch.setattr(sup_mod.subprocess, "Popen", popen)
    monkeypatch.setattr(sup_mod.time, "sleep", lambda s: None)
    return spawned


@pytest.mark.parametrize("start,sibling", [("oak", "oak_stereo"), ("oak_stereo", "oak")])
def test_starting_oak_stops_oak_stereo_first(monkeypatch, tmp_path, start, sibling):
    """One OAK, one holder: the sibling (pidfile-owned, from a previous supervisor life) is
    stopped before the new unit spawns, and the answer says so."""
    spawned = _spawns(monkeypatch)
    sup = _StartSup(tmp_path, owned={sibling: 4321})
    out = sup._start(start)
    assert sup.stopped == [sibling]
    assert out["status"] == "ok" and out["stopped"] == [sibling], out
    assert [argv for argv, _ in spawned] == [UNITS[start]["argv"]]
    kw = spawned[0][1]
    assert kw["cwd"] == UNITS[start]["cwd"] and kw["start_new_session"] is True


def test_a_hand_launched_sibling_is_refused_by_name_not_killed(monkeypatch, tmp_path):
    spawned = _spawns(monkeypatch)
    sup = _StartSup(tmp_path, external={"oak_stereo": 7777})
    out = sup._start("oak")
    assert out["status"] == "error" and "oak_stereo" in out["message"] and "7777" in out["message"]
    assert not sup.stopped and not spawned


# ---- bring-up never starts them --------------------------------------------------------


def _just_calls(body: str) -> set[str]:
    return set(re.findall(r"\bjust ([A-Za-z_][\w-]*)", body))


def test_groot_up_and_groot_mode_never_name_the_oak_units():
    """A unit stays out of bring-up only by not being named there (there is no autostart field),
    so this is a test, not a comment. groot-up is followed through every recipe it calls."""
    seen, todo = set(), ["groot-up", "groot-mode"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        body = _recipe(name, must=name in ("groot-up", "groot-mode"))
        assert not re.search(r"\boak(_stereo)?\b", body), f"{name} names an OAK unit"
        assert "head_oak_server" not in body and "groot-oak-up" not in body, name
        todo += sorted(_just_calls(body))
    assert {"groot-up", "groot-mode", "groot-svc-stack", "_groot-up-wire-verify"} <= seen


# ---- the doors that stop them ------------------------------------------------------------------


def test_groot_oak_stop_goes_through_the_supervisor_first():
    body = _recipe("groot-oak-stop")
    ping = "-if uv run python scripts/g1/stack_ctl.py --timeout 5 ping > /dev/null; then"
    sup = "uv run python scripts/g1/stack_ctl.py stop oak_stereo oak --timeout "
    assert ping in body, "errors ignored so the pkill runs; no supervisor fails in 5 s, not 50"
    assert sup in body, "the units stop through the supervisor"
    assert body.index(ping) < body.index(sup) < body.index("pkill"), "pkill is only the fallback"
    stop_timeout = float(re.search(re.escape(sup) + r"(\d+)", body).group(1))
    assert stop_timeout > max(UNITS[n]["stop_grace_s"] for n in OAK_UNITS) + 2.0, (
        "a supervised stop waits out stop_grace_s; a shorter timeout reads as 'not answering'"
    )
    pat = re.search(r'pkill -f "([^"]+)"', body).group(1)
    for cmdline in ("python oak_server.py --port 5555", "python -u stream/head_oak_server.py"):
        assert re.search(pat, cmdline), f"the fallback misses {cmdline}"
    assert not re.search(pat, f'pkill -f "{pat}"'), "the pkill would match its own shell"
    caps = _recipe("groot-oak-caps")
    assert "just groot-oak-stop" in caps and "pkill" not in caps
    assert caps.index("just groot-oak-stop") < caps.index("oak_caps.py")
    up = _recipe("groot-oak-up")
    assert up.startswith('groot-oak-up mode="color":') and "set -euo pipefail" in up
    assert "color)  unit=oak ;;" in up and "stereo) unit=oak_stereo ;;" in up
    assert "stack_ctl.py start $unit" in up
    assert "--port 5583 --topic oak_rgb" in up and "--port 5585 --topic oak_depth" in up
    assert up.index("stack_ctl.py start") < up.index("wire_check.py"), "started, then streaming"
    for name in ("groot-oak-stop", "groot-oak-caps", "groot-oak-up"):
        assert "rsync" not in _recipe(name)


def test_capture_holders_pattern_matches_the_unit_cmdline(monkeypatch, tmp_path):
    """A calibration capture refuses to start while either unit holds the OAK, and the unit's own
    preflight refuses while a capture (or the gr00t server) does — on both paths: the Mac's
    regex, and the Thor's /proc (what each pid runs: with the real /proc this test once passed
    only on the Mac, and would have failed on the Thor)."""
    sys.path.insert(0, str(HEAD_CALIB))
    import cam_a  # noqa: PLC0415

    capture = pytest.importorskip("capture")
    cmdlines = {n: " ".join(UNITS[n]["argv"]) for n in OAK_UNITS}
    for n, cmd in cmdlines.items():
        assert re.search(cam_a.HOLDERS, cmd), n
    assert re.search(cam_a.HOLDERS, "python /x/stream/oak_server.py --port 5555")
    assert re.search(cam_a.HOLDERS, "python /x/head_calib/capture.py --side left")
    me = os.getpid()
    out = f"4242 {cmdlines['oak_stereo']}\n{me} python /x/head_calib/capture.py --side left\n"
    monkeypatch.setattr(
        cam_a.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=out, returncode=0)
    )
    proc = tmp_path / "proc"
    (proc / "4242").mkdir(parents=True)
    argv = UNITS["oak_stereo"]["argv"]
    (proc / "4242" / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    (proc / "4242" / "cwd").symlink_to(UNITS["oak_stereo"]["cwd"])
    orig = cam_a.oak_holders
    for root in (tmp_path / "no-proc", proc):  # the regex, then /proc
        monkeypatch.setattr(
            cam_a, "oak_holders", lambda exclude_pids=(), r=root: orig(exclude_pids, proc_root=r)
        )
        held = capture.oak_holders()
        assert [line.split()[0] for line in held] == ["4242"], f"{root.name}: the unit holds it"


# ---- oak_caps: all 14 coefficients ------------------------------------------------------------


def _fake_depthai(dist) -> types.ModuleType:
    ns = types.SimpleNamespace
    dai = types.ModuleType("depthai")
    dai.CameraBoardSocket = ns(CAM_A=ns(name="CAM_A"))

    class Calib:
        def getCameraIntrinsics(self, s, w, h):
            fx, fy = 567.18 * w / 1280, 567.06 * h / 800
            return [[fx, 0, 639.5 * w / 1280], [0, fy, 388.3 * h / 800], [0, 0, 1]]

        def getFov(self, s):
            return 127.0

        def getDistortionCoefficients(self, s):
            return list(dist)

        def getDistortionModel(self, s):
            return "CameraModel.Perspective"

    class Device:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def getDeviceName(self):
            return "OAK-D-W"

        def getUsbSpeed(self):
            return ns(name="SUPER")

        def getConnectedCameraFeatures(self):
            cfg = [ns(width=1280, height=800), ns(width=640, height=400)]
            cam = ns(socket=ns(name="CAM_A"), sensorName="OV9782", configs=cfg)
            cam.supportedTypes = [ns(name="COLOR")]
            return [cam]

        def readCalibration(self):
            return Calib()

    dai.Device = Device
    return dai


def test_oak_caps_prints_all_14_coefficients(monkeypatch, capsys):
    dist = [-3.5, 12.1, 4e-4, -2e-4, 5.0, -3.2, 12.4, 5.3, 1e-3, -5e-4, 7e-4, 1e-4, 2e-6, -1e-6]
    monkeypatch.setitem(sys.modules, "depthai", _fake_depthai(dist))
    _load(STREAM / "oak_caps.py", "oak_caps_adr122").main()
    out = capsys.readouterr().out
    assert "coeffs (14):" in out
    for name, c in zip("k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tauX tauY".split(), dist):
        assert f"{name}={c:.6g}" in out, name
    assert "tauY=-1e-06" in out, "a 1e-6 tilt is printed, not rounded to zero"


# ---- WIRE.md is the unit's wire --------------------------------------------------------------


def _split_top(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch in "{[") - (ch in "}]")
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return [*parts, cur]


def _doc_keys(text: str) -> set[str]:
    """The top-level keys of a `{a, b:"x", c:{...}}` literal in the doc."""
    inner = text.strip()
    assert inner.startswith("{") and inner.endswith("}"), inner[:40]
    return {p.split(":")[0].strip() for p in _split_top(inner[1:-1]) if p.strip()}


def _row_meta(topic: str) -> set[str]:
    m = re.search(rf"^\| `{topic}` \| [^`|]*`(\{{.*?\}})`", WIRE, re.M)
    assert m, f"WIRE.md has no table row for {topic}"
    return _doc_keys(m.group(1))


def _free_ports(n: int) -> list[str]:
    socks = [socket.socket() for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [str(s.getsockname()[1]) for s in socks]
    for s in socks:
        s.close()
    return ports


def test_wire_md_lists_the_meta_the_unit_publishes(monkeypatch):
    """WIRE.md says: change a format here first, then both sides. So the doc's key lists are
    compared with what the unit (its fake source, stereo) actually sends."""
    pytest.importorskip("PIL")
    hos = _server()
    port, rep, dport = _free_ports(3)
    argv = ["--source", "fake", "--bind", "127.0.0.1", "--port", port, "--rep-port", rep]
    a = hos.parse_args(
        [*argv, "--depth", "--depth-port", dport, "--subpixel", "--stats-every", "0"]
    )
    sent: list[list[bytes]] = []
    monkeypatch.setattr(
        hos.Server, "_send", staticmethod(lambda sock, parts: sent.append(parts) or 0)
    )
    srv = hos.Server(a, hos.FakeSource)
    try:
        srv.src = hos.FakeSource(a)
        srv._adopt()
        fr = None
        while fr is None:
            fr = srv.src.read(1.0)
        srv.seq = 1  # the next frame is seq 2: a depth seq
        srv.publish(fr)
        srv.publish_status()
        info = srv.answer(b'{"action": "get_info"}')
    finally:
        srv.close()
    got = {p[0].decode(): set(json.loads(p[1])) for p in sent}
    assert set(got) == {"oak_depth", "oak_rgb", "oak_status"}
    for topic, keys in got.items():
        assert _row_meta(topic) == keys, topic
    m = re.search(r'`\{action:"get_info"\}` → `(\{.*?\})`\n- ', WIRE, re.S)
    assert m, "WIRE.md lost the get_info reply"
    assert _doc_keys(m.group(1).replace("\n", " ")) == set(info)


def test_wire_md_documents_the_head_camera_and_the_two_part_gripper_frames():
    for heading in ("## :5583", "## :5585", "## :5584", "## :5576 / :5578"):
        assert heading in WIRE, heading
    # the gripper telemetry is the one PUB that is not three-part, and the doc says so up front
    assert "The one exception is" in WIRE and "two-part `[topic, json]`" in WIRE
    assert "## :5555" not in WIRE  # no gr00t OAK wire in this repo
    sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))
    import gripper_core  # noqa: PLC0415

    snap = set(gripper_core.GripperCore("right").snapshot(0.0)) | {"t_wall"}
    assert _row_meta("gripper") == snap, "the gripper_server snapshot (plus t_wall)"
