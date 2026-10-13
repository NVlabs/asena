"""The gripper SERVICE — its token boundary, the enable checks, the wire (only allow-listed
frames, never above the ceiling), the telemetry lane, the watchdog, the calibration file — and the
link the drive uses to reach it. A simulated gripper answers on a fake CAN bus, on a simulated
clock; the sockets are real zmq (inproc)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

zmq = pytest.importorskip("zmq")
REPO = Path(__file__).resolve().parents[1]
GRIP = REPO / "backends/g1_real/grippers"
sys.path.insert(0, str(GRIP))
import dmcan  # noqa: E402
import gripper_core as gc  # noqa: E402
import gripper_server as gs  # noqa: E402
import link as gl  # noqa: E402
from test_gripper_core import SN, Plant  # noqa: E402

TOKEN = "s3cret"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class CanPlant:
    """The simulated gripper behind a CAN bus: register reads, ENABLE/DISABLE, torque frames."""

    def __init__(self, plant: Plant, clock: Clock, regs: dict | None = None):
        self.p, self.clock = plant, clock
        self.q: list = []
        self.sent: list = []
        self.regs = {21: 12.5, 22: 30.0, 23: 10.0, 9: 8000, 15: SN, 80: 0.0}
        self.regs.update(regs or {})
        self.fault_at_enable = None

    def _fb(self):
        fb = self.p.fb(self.clock())
        s = fb["status"]
        p = dmcan.f2u(fb["pos"], -12.5, 12.5, 16)
        v = dmcan.f2u(fb["vel"], -30, 30, 12)
        t = dmcan.f2u(fb["torque"], -10, 10, 12)
        return dmcan.Frame(
            0x17,
            [
                (s << 4) | 7,
                p >> 8,
                p & 0xFF,
                v >> 4,
                ((v & 0xF) << 4) | (t >> 8),
                t & 0xFF,
                fb["t_mos"],
                fb["t_rotor"],
            ],
            timestamp=self.clock(),
        )

    def send(self, f, timeout=0.02):
        d = f.data
        assert dmcan.allowed(f.arbitration_id, d), (hex(f.arbitration_id), d.hex())
        self.sent.append((f.arbitration_id, d))
        if f.arbitration_id == dmcan.REGISTER_ID:
            rid = d[3]
            val = self.p.theta if rid == 80 else self.regs.get(rid, 7.0)
            is_uint = next(u for r, u in dmcan.REGISTERS.values() if r == rid)
            payload = struct.pack("<I", int(val)) if is_uint else struct.pack("<f", float(val))
            self.q.append(
                dmcan.Frame(0x17, bytes([7, 0, 0x33, rid]) + payload, timestamp=self.clock())
            )
        elif d == dmcan.ENABLE:
            if self.fault_at_enable is None:
                self.p.enabled = True
            else:
                self.p.status_override = self.fault_at_enable
            self.q.append(self._fb())
        elif d == dmcan.DISABLE:
            self.p.enabled = False
            self.q.append(self._fb())
        else:
            self.p.step(dmcan.frame_torque(d), gc.PERIOD_S)
            self.q.append(self._fb())

    def recv(self, timeout):
        return self.q.pop(0) if self.q else None

    def torques(self):
        return [
            dmcan.frame_torque(d)
            for a, d in self.sent
            if a == dmcan.MOTOR_ID and d not in (dmcan.ENABLE, dmcan.DISABLE)
        ]

    def close(self):
        pass


class FakeWatchdog:
    def __init__(self):
        self.arms = []

    def arm(self, s):
        self.arms.append(s)


class Rig:
    def __init__(
        self, monkeypatch, plant=None, allow_motion=True, regs=None, cal=None, token=TOKEN
    ):
        self.clock = Clock()
        monkeypatch.setattr(
            dmcan,
            "time",
            types.SimpleNamespace(monotonic=self.clock, sleep=lambda s: None, time=time.time),
        )
        self.plant = plant or Plant()
        self.bus = CanPlant(self.plant, self.clock, regs)
        self.motor = dmcan.DamiaoMotor(self.bus)
        self.saved = []
        self.core = gc.GripperCore(
            "right", allow_motion=allow_motion, calibration=cal, on_calibrated=self.saved.append
        )
        self.ctx = zmq.Context()
        n = id(self)
        self.rep = self.ctx.socket(zmq.REP)
        self.rep.bind(f"inproc://rep{n}")
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.bind(f"inproc://pub{n}")
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.connect(f"inproc://pub{n}")
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.req = self.ctx.socket(zmq.REQ)
        self.req.connect(f"inproc://rep{n}")
        self.wd = FakeWatchdog()
        self.server = gs.GripperServer(
            "right",
            self.motor,
            self.core,
            self.rep,
            self.pub,
            token,
            watchdog=self.wd,
            clock=self.clock,
            log=lambda *a: None,
        )

    def tick(self, n=1):
        for _ in range(n):
            self.server.tick_once(self.clock())
            self.clock.t += gc.PERIOD_S
            if self.clock.t - (self.core.last_client_t or 0) >= 1.0:
                self.core.request("ping", {}, self.clock())  # the drive's link pings every second

    def ask(self, action, token=None, **params):
        if token:
            params["token"] = token
        self.req.send_json({"action": action, "params": params})
        self.tick()
        return self.req.recv_json()

    def until(self, state, seconds=20.0):
        for _ in range(int(seconds / gc.PERIOD_S)):
            self.tick()
            if self.core.state == state and self.core.job is None:
                return
        raise AssertionError((self.core.state, self.core.reason))

    def close(self):
        for s in (self.rep, self.pub, self.sub, self.req):
            s.close(linger=0)
        self.ctx.term()


@pytest.fixture
def rig(monkeypatch):
    rigs = []

    def make(**kw):
        r = Rig(monkeypatch, **kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        assert all(abs(t) <= dmcan.TORQUE_CEILING_NM + 1e-9 for t in r.bus.torques())
        r.close()


def test_motion_verbs_need_the_token_and_the_stop_tiers_never_do(rig):
    r = rig()
    for action in ("home", "open", "close", "calibrate", "reset"):
        resp = r.ask(action)
        assert resp["status"] == "error" and resp["error"] == "auth", action
        assert r.ask(action, token="wrong")["error"] == "auth"
    for action in ("get_state", "ping", "stop", "halt", "kill", "release"):
        assert r.ask(action)["status"] == "ok", action
    assert r.bus.torques() == [] and dmcan.ENABLE not in [d for _, d in r.bus.sent]


def test_home_checks_the_encoding_and_watchdog_then_enables_and_opens(rig):
    r = rig()
    assert r.ask("home", token=TOKEN)["status"] == "ok"
    r.until("READY")
    rids = [d[3] for a, d in r.bus.sent if a == dmcan.REGISTER_ID]
    assert {21, 22, 23, 9, 15} <= set(rids)  # PMAX VMAX TMAX TIMEOUT SN, before the ENABLE
    first_enable = next(i for i, (a, d) in enumerate(r.bus.sent) if d == dmcan.ENABLE)
    assert all(a == dmcan.REGISTER_ID or d == dmcan.DISABLE for a, d in r.bus.sent[:first_enable])
    assert r.core.homed and r.core.sn == SN
    assert r.core.width_mm() == pytest.approx(gc.W_STROKE_PRIOR_MM, abs=1.0)


@pytest.mark.parametrize(
    "regs, why", [({21: 10.0}, "PMAX"), ({9: 0}, "watchdog"), ({9: 40000}, "watchdog")]
)
def test_a_wrong_encoding_or_watchdog_refuses_the_enable_and_nothing_moves(rig, regs, why):
    r = rig(regs=regs)
    r.ask("home", token=TOKEN)
    r.tick(5)
    assert r.core.state == "OFF" and why in r.core.reason
    assert dmcan.ENABLE not in [d for _, d in r.bus.sent] and r.bus.torques() == []


def test_a_motor_fault_at_enable_latches_and_recovers_only_through_reset_then_home(rig):
    """Codex: this used to leave an OFF state no reset could clear (the fault record stayed)."""
    r = rig()
    r.bus.fault_at_enable = 0xB
    r.ask("home", token=TOKEN)
    r.tick(5)
    assert r.core.state == "FAULT" and "over-temp" in r.core.fault_reason
    assert r.bus.torques() == []
    refused = r.ask("home", token=TOKEN)
    assert refused["status"] == "refused" and "reset" in refused["reason"]
    r.bus.fault_at_enable = None  # the motor cooled down
    r.plant.status_override = None
    assert r.ask("reset", token=TOKEN)["status"] == "ok" and r.motor.faults == []
    assert r.ask("home", token=TOKEN)["status"] == "ok"
    r.until("READY")


def test_a_telemetry_only_service_never_enables_and_only_reads_registers(rig):
    r = rig(allow_motion=False)
    resp = r.ask("home", token=TOKEN)
    assert resp["status"] == "refused" and "telemetry-only" in resp["reason"]
    r.tick(100)
    assert r.bus.sent and all(a == dmcan.REGISTER_ID for a, _ in r.bus.sent)
    assert r.core.p_m is not None


def test_telemetry_at_fifty_hertz_and_every_state_change_at_once(rig):
    r = rig()
    r.ask("home", token=TOKEN)
    r.until("READY")
    r.tick(gs.PUB_EVERY)  # the next snapshot after the change
    got = []
    while True:
        try:
            got.append(r.sub.recv_multipart(flags=zmq.NOBLOCK))
        except zmq.Again:
            break
    snaps = [json.loads(b) for t, b in got if t == b"gripper"]
    events = [json.loads(b) for t, b in got if t == b"event"]
    assert snaps and snaps[-1]["state"] == "READY" and snaps[-1]["side"] == "right"
    assert len(snaps) == pytest.approx(r.server.n / gs.PUB_EVERY, abs=2)
    assert any(e["event"] == "homed" for e in events)
    assert [e["to"] for e in events if e["event"] == "state"][-1] == "READY"


def test_the_watchdog_is_rearmed_every_tick_and_longer_around_enable(rig):
    r = rig()
    r.ask("home", token=TOKEN)
    r.until("READY")
    assert r.wd.arms.count(gs.WATCHDOG_S) >= r.server.n
    assert gs.BLOCKING_WATCHDOG_S in r.wd.arms  # the enable


def test_the_real_watchdog_hard_exits_a_stalled_process():
    code = (
        f"import sys, time; sys.path.insert(0, {str(GRIP)!r}); import gripper_server as gs; "
        "gs.Watchdog().arm(0.2); time.sleep(3); print('survived')"
    )
    t0 = time.monotonic()
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert out.returncode == 5 and "survived" not in out.stdout
    assert time.monotonic() - t0 < 2.5


def test_kill_disables_confirmed_and_shutdown_leaves_it_limp(rig):
    r = rig(plant=Plant(obj_mm=40.0), cal=gc.Calibration(6.6, 92.5, 1.0, measured=True, sn=SN))
    r.ask("home", token=TOKEN)
    r.until("READY")
    r.ask("close", token=TOKEN)
    r.until("HOLDING")
    assert r.ask("kill")["tier"] == "limp"
    r.tick(2)
    assert r.core.state == "OFF" and not r.plant.enabled and "confirmed" in r.core.reason
    r.ask("home", token=TOKEN)
    r.until("READY")
    r.server.shutdown()
    assert not r.plant.enabled and r.core.state == "OFF"


def test_many_requests_in_one_tick_are_all_answered(rig):
    r = rig()
    socks = []
    for _ in range(5):
        s = r.ctx.socket(zmq.REQ)
        s.connect(f"inproc://rep{id(r)}")
        s.send_json({"action": "get_state", "params": {}})
        socks.append(s)
    r.tick()
    for s in socks:
        assert s.poll(0) and s.recv_json()["status"] == "ok"
        s.close(linger=0)


def test_the_calibration_file_is_keyed_by_the_motor_serial(tmp_path):
    cal = gc.Calibration(6.31, 91.0, 1.2, measured=True, sn=SN, stroke_measured=True)
    p = gs.save_calibration("right", cal, tmp_path)
    back = gs.load_calibration("right", tmp_path)
    assert back.sn == SN and back.span_rad == pytest.approx(6.31) and back.measured
    assert json.loads(p.read_text())["sn"] == SN
    p.write_text(json.dumps({"span_rad": 1.0, "w_stroke_mm": 91.0}))
    assert gs.load_calibration("right", tmp_path) is None  # implausible: ignored, not trusted
    assert gs.load_calibration("left", tmp_path) is None


def test_the_service_saves_a_calibration_it_measured(rig):
    r = rig()
    assert r.ask("calibrate", token=TOKEN, confirm_clear=True, w_stroke_mm=92.0)["status"] == "ok"
    r.until("READY", 60.0)
    assert r.saved and r.saved[0].sn == SN and r.saved[0].stroke_measured


def test_the_cli_refuses_motion_without_a_token_file():
    out = subprocess.run(
        [sys.executable, str(GRIP / "gripper_server.py"), "right", "--allow-motion"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert out.returncode == 2 and "needs --auth-token-file" in out.stdout


# ---- the link


class FakeService:
    """A stand-in service: answers every request (after `delay_s`) and publishes a snapshot."""

    def __init__(self, ctx, n, delay_s=0.0, answer=True):
        self.rep = ctx.socket(zmq.REP)
        self.rep.bind(f"inproc://lrep{n}")
        self.pub = ctx.socket(zmq.PUB)
        self.pub.bind(f"inproc://lpub{n}")
        self.got = []
        self.delay_s, self.answer = delay_s, answer
        self.stop = threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        poller = zmq.Poller()
        poller.register(self.rep, zmq.POLLIN)
        while not self.stop.is_set():
            self.pub.send_multipart(
                [b"gripper", json.dumps({"side": "right", "state": "READY"}).encode()]
            )
            if poller.poll(20):
                req = self.rep.recv_json()
                self.got.append(req)
                time.sleep(self.delay_s)
                self.rep.send_json({"status": "ok"} if self.answer else {"status": "refused"})
        self.rep.close(linger=0)
        self.pub.close(linger=0)


def test_a_fault_in_the_drained_samples_stops_the_torque_that_tick(rig):
    """Codex: a fault read while draining still let one more torque frame out."""
    r = rig()
    r.ask("home", token=TOKEN)
    r.until("READY")
    n = len(r.bus.torques())
    r.plant.t_rotor = 85
    r.bus.q.append(r.bus._fb())  # the hot sample waits in the receive queue
    r.tick()
    assert r.core.state == "FAULT" and "rotor" in r.core.fault_reason
    assert len(r.bus.torques()) == n  # not one more torque
    assert r.bus.sent[-1][1] == dmcan.DISABLE and not r.plant.enabled


def test_a_multipart_request_gets_one_error_reply_and_the_service_goes_on(rig):
    r = rig()
    r.req.send_multipart([json.dumps({"action": "ping", "params": {}}).encode(), b"extra"])
    r.tick()
    resp = r.req.recv_json()
    assert resp["status"] == "error" and "one JSON frame" in resp["reason"]
    r.req.send(b"not json")
    r.tick()
    assert r.req.recv_json()["status"] == "error"
    assert r.ask("get_state")["status"] == "ok"


def test_an_unexpected_loop_error_still_leaves_the_motor_limp(rig):
    r = rig()
    r.ask("home", token=TOKEN)
    r.until("READY")
    assert r.plant.enabled
    calls = {"n": 0}

    def boom(now=None):
        calls["n"] += 1
        raise RuntimeError("a bug")

    r.server.tick_once = boom
    r.server.clock = time.monotonic
    with pytest.raises(RuntimeError):
        r.server.run()
    assert calls["n"] == 1 and not r.plant.enabled and r.core.state == "OFF"


def test_the_link_calls_reads_telemetry_and_passes_the_token_only_when_asked():
    ctx = zmq.Context()
    svc = FakeService(ctx, 1)
    link = gl.GripperLink(
        "right", token=TOKEN, endpoints=("inproc://lrep1", "inproc://lpub1"), ctx=ctx
    )
    link.start()
    try:
        assert link.call("get_state")["status"] == "ok"
        link.call("close", {"hold_nm": 0.4}, token=True)
        mine = [r for r in svc.got if r["action"] != "ping"]  # the pinger runs beside us
        assert "token" not in mine[0]["params"] and mine[1]["params"]["token"] == TOKEN
        deadline = time.monotonic() + 2
        while link.state()["stale"] and time.monotonic() < deadline:
            time.sleep(0.02)
        st = link.state()
        assert st["state"] == "READY" and not st["stale"]
        deadline = time.monotonic() + 2.5
        while not any(r["action"] == "ping" for r in svc.got) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert any(r["action"] == "ping" for r in svc.got)  # the deadman ping
    finally:
        link.close()
        svc.stop.set()
        svc.t.join(2)
        ctx.term()


def test_the_link_never_raises_and_a_stop_tier_is_retried_through_a_busy_second():
    ctx = zmq.Context()
    link = gl.GripperLink("right", endpoints=("inproc://nobody", "inproc://nobody2"), ctx=ctx)
    r = link.call("halt", timeout_s=0.05)
    assert r["status"] == "error" and "not answering" in r["reason"]
    assert link.state()["stale"] and link.state()["state"] == "UNKNOWN"
    svc = FakeService(ctx, 2, delay_s=0.4)  # a service busy enabling the motor
    link2 = gl.GripperLink("right", endpoints=("inproc://lrep2", "inproc://lpub2"), ctx=ctx)
    t0 = time.monotonic()
    th = link2.fire("halt")
    assert time.monotonic() - t0 < 0.05  # fire never blocks
    th.join(3)
    assert any(r["action"] == "halt" for r in svc.got)
    svc.stop.set()
    svc.t.join(2)
    ctx.term()


def test_a_stop_tier_reaches_a_service_that_was_down_when_it_was_fired():
    """Codex: the retry was untested — a single attempt passed the old test."""
    ctx = zmq.Context()
    link = gl.GripperLink("right", endpoints=("inproc://lrep5", "inproc://lpub5"), ctx=ctx)
    th = link.fire("halt", {"seq": 3})
    time.sleep(0.4)  # the first attempts find nobody
    svc = FakeService(ctx, 5)
    th.join(3)
    halts = [r for r in svc.got if r["action"] == "halt"]
    assert halts and halts[0]["params"] == {"seq": 3}
    svc.stop.set()
    svc.t.join(2)
    ctx.term()


def test_submitted_commands_go_in_order_off_the_callers_thread_with_their_outcome():
    ctx = zmq.Context()
    svc = FakeService(ctx, 6, delay_s=0.1)
    link = gl.GripperLink(
        "right", token=TOKEN, endpoints=("inproc://lrep6", "inproc://lpub6"), ctx=ctx
    )
    t0 = time.monotonic()
    link.submit("close", {"epoch": 1}, token=True)
    link.submit("open", {"epoch": 1, "width_mm": 60}, token=True)
    assert time.monotonic() - t0 < 0.05  # the caller (the drive's REP thread) never waits
    deadline = time.monotonic() + 3
    while (link.last_command or {}).get("action") != "open" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert [r["action"] for r in svc.got if r["action"] != "ping"] == ["close", "open"]
    assert link.last_command["status"] == "ok" and link.last_command["epoch"] == 1
    assert link.state()["last_command"]["action"] == "open"
    link.close()
    svc.stop.set()
    svc.t.join(2)
    ctx.term()


def test_the_link_drops_a_queued_motion_that_a_stop_overtook():
    """Codex: a service restart forgets its stops; the link must not deliver pre-stop work."""
    ctx = zmq.Context()
    svc = FakeService(ctx, 7)
    link = gl.GripperLink("right", endpoints=("inproc://lrep7", "inproc://lpub7"), ctx=ctx)
    link.fire("kill", {"seq": 100}).join(3)
    link.submit("home", {"epoch": 99}, token=True)
    deadline = time.monotonic() + 3
    while link.last_command is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert link.last_command["status"] == "refused" and "not sent" in link.last_command["reason"]
    assert not any(r["action"] == "home" for r in svc.got)
    link.close()
    svc.stop.set()
    svc.t.join(2)
    ctx.term()
