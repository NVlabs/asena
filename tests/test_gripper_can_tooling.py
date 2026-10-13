"""YAM gripper CAN tooling — frame encoding, the send allow-list, the
read-only probe, and every exit path of the gentle-move test (fake CAN bus)."""

import ast
import math
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GRIPPERS_DIR = REPO / "backends/g1_real/grippers"
sys.path.insert(0, str(GRIPPERS_DIR))
import dmcan  # noqa: E402
import gentle_move  # noqa: E402
import probe  # noqa: E402

# Produced by yam_gripper_server's reference encoder (utils.float_to_uint, DM4310 ranges)
# for pos=vel=kp=kd=0 and these torques.
GOLDEN = {-0.49: "7fff7ff00000079b", -0.25: "7fff7ff0000007cc", 0.0: "7fff7ff0000007ff",
          0.1: "7fff7ff000000813", 0.49: "7fff7ff000000863"}


def test_torque_frames_match_the_reference_encoder():
    for t, hexed in GOLDEN.items():
        assert dmcan.torque_frame(t).hex() == hexed


@pytest.mark.parametrize("t", [-0.5, 0.5, -5.0, 5.0, float("nan"), float("inf"), float("-inf")])
def test_torque_never_exceeds_the_ceiling_on_the_wire(t):
    d = dmcan.torque_frame(t)
    assert abs(dmcan.frame_torque(d)) <= dmcan.TORQUE_CEILING_NM
    assert dmcan.is_torque_only(d)


@pytest.mark.parametrize("arb, data", [
    (0x07, bytes([0xFF] * 7 + [0xFB])),                     # clear error
    (0x07, bytes([0xFF] * 7 + [0xFE])),                     # set zero
    (0x07, bytes.fromhex("7fff7ff0000008b3")),              # torque above the ceiling
    (0x07, bytes.fromhex("7fff7ff0100007ff")),              # nonzero kp
    (0x7FF, bytes([7, 0, 0x55, 10, 1, 0, 0, 0])),           # register write
    (0x7FF, bytes([7, 0, 0xAA, 0, 0, 0, 0, 0])),            # save to flash
    (0x7FF, bytes([7, 0, 0xCC, 0, 0, 0, 0, 0])),            # refresh
    (0x7FF, bytes([7, 0, 0x33, 99, 0, 0, 0, 0])),           # unknown register
    (0x7FF, bytes([9, 0, 0x33, 8, 0, 0, 0, 0])),            # another motor id
    (0x100, dmcan.torque_frame(0.1)),                       # another control mode id
])
def test_allow_list_refuses(arb, data):
    assert not dmcan.allowed(arb, data)
    with pytest.raises(ValueError):
        dmcan.DamiaoMotor(FakeBus({})).send(arb, data)


def test_allow_list_admits_the_intended_frames():
    assert dmcan.allowed(0x07, dmcan.ENABLE) and dmcan.allowed(0x07, dmcan.DISABLE)
    assert dmcan.allowed(0x07, dmcan.torque_frame(0.3))
    assert all(dmcan.allowed(0x7FF, dmcan.register_read(rid)) for rid, _ in dmcan.REGISTERS.values())


def test_register_reply_is_never_mistaken_for_feedback():
    late_tmax = dmcan.Frame(0x17, bytes([7, 0, 0x33, 23, 0, 0, 0x20, 0x41]))
    assert dmcan.parse_feedback(late_tmax) is None
    assert dmcan.parse_register_reply(late_tmax, 23) == pytest.approx(10.0)
    fb = dmcan.parse_feedback(dmcan.Frame(0x17, bytes([0x17, 0x81, 0x23, 0x80, 0x57, 0xFF, 30, 31])))
    assert fb["status"] == dmcan.STATUS_ENABLED and fb["t_mos"] == 30


# The dongle serials are this robot's, so the code reads them from the environment (or
# ~/.capra/grippers.json). The tests give each side the serial it had when the rules were
# first generated, so every generated text below is the one the Thor has installed.
SERIALS = {"right": "003C005C594E501820313332", "left": "00510031594E501820313332"}


@pytest.fixture(autouse=True)
def _dongle_serials(monkeypatch):
    for side, serial in SERIALS.items():
        monkeypatch.setenv(f"CAPRA_GRIPPER_SERIAL_{side.upper()}", serial)


def test_the_serial_comes_from_the_environment_then_the_file(monkeypatch, tmp_path):
    f = tmp_path / "grippers.json"
    f.write_text('{"right": "FILE0001", "left": "FILE0002"}')
    assert dmcan.gripper_serial("right", path=f) == SERIALS["right"]
    monkeypatch.delenv("CAPRA_GRIPPER_SERIAL_RIGHT")
    assert dmcan.gripper_serial("right", path=f) == "FILE0001"
    assert dmcan.gripper_serial("left", env={}, path=f) == "FILE0002"


def test_an_unset_serial_is_a_clear_refusal_not_a_guess(monkeypatch, tmp_path):
    with pytest.raises(dmcan.SerialUnset) as e:
        dmcan.gripper_serial("left", env={}, path=tmp_path / "absent.json")
    assert "CAPRA_GRIPPER_SERIAL_LEFT" in str(e.value) and "absent.json" in str(e.value)
    for bad in ('x"; rm -rf /', "abc", "a" * 65):
        with pytest.raises(ValueError):
            dmcan.gripper_serial("right", env={"CAPRA_GRIPPER_SERIAL_RIGHT": bad})
    with pytest.raises(KeyError):
        dmcan.gripper_serial("middle", env={})
    # the generators refuse rather than write a rule that pins no dongle
    monkeypatch.delenv("CAPRA_GRIPPER_SERIAL_RIGHT")
    monkeypatch.setattr(dmcan, "SERIALS_FILE", tmp_path / "absent.json")
    for gen in (dmcan.udev_rules, dmcan.can_up_helper):
        with pytest.raises(dmcan.SerialUnset):
            gen()


def test_udev_rules_pin_serials_and_avoid_the_foreign_names():
    rules = dmcan.udev_rules()
    for side, g in dmcan.GRIPPERS.items():
        serial = dmcan.gripper_serial(side)
        assert f'ATTRS{{serial}}=="{serial}"' in rules and f'NAME="{g["iface"]}"' in rules
        assert len(g["iface"]) <= 15 and "gripper" not in g["iface"]


def test_udev_rules_keep_the_raw_usb_nodes_root_only():
    """The first Thor run: the jail blocked every CAN socket, yet the self-test found
    the dongles' /dev/bus/usb nodes world-writable — a stray 80-gs_usb.rules gives every 1d50:606f
    MODE 0666, raw USB to the dongle. Our rule file sorts after it and sets each pinned dongle's
    usb_device node to 0600 root; the service uses SocketCAN and needs no usbfs access."""
    rules = dmcan.udev_rules()
    usb = [ln for ln in rules.splitlines() if ln.startswith('SUBSYSTEM=="usb"')]
    assert len(usb) == len(dmcan.GRIPPERS)
    for side, ln in zip(dmcan.GRIPPERS, usb):
        assert f'ATTRS{{serial}}=="{dmcan.gripper_serial(side)}"' in ln
        assert 'ENV{DEVTYPE}=="usb_device"' in ln and 'ATTRS{idProduct}=="606f"' in ln
        assert 'MODE="0600"' in ln and 'GROUP="root"' in ln
    # the net rules come first; nothing in the file opens a node
    assert rules.index('SUBSYSTEM=="net"') < rules.index('SUBSYSTEM=="usb"')
    assert "0666" not in rules and "0660" not in rules


def test_usb_node_of_walks_sysfs_to_the_usb_device(tmp_path):
    """/sys/class/net/<iface>/device is the USB interface; its parent, the USB device, carries
    busnum/devnum → /dev/bus/usb/BBB/DDD (zero-padded, as the kernel names them)."""
    usb_dev = tmp_path / "devices" / "1-2.1"
    intf = usb_dev / "1-2.1:1.0"
    intf.mkdir(parents=True)
    (usb_dev / "busnum").write_text("1\n")
    (usb_dev / "devnum").write_text("8\n")
    net = tmp_path / "class" / "net" / "can_right"
    net.mkdir(parents=True)
    (net / "device").symlink_to(intf)
    net_root = str(tmp_path / "class" / "net")
    assert dmcan.usb_node_of("can_right", sys_class_net=net_root) == "/dev/bus/usb/001/008"
    assert dmcan.usb_node_of("can_nope", sys_class_net=net_root) is None
    (usb_dev / "devnum").write_text("x\n")
    assert dmcan.usb_node_of("can_right", sys_class_net=net_root) is None


@pytest.fixture(autouse=True)
def _lock_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(dmcan, "LOCK_DIR", str(tmp_path))


@pytest.mark.parametrize("limit", [0.05, 0.2, 0.3, 0.5, 0.7])
def test_requested_torque_limit_holds_on_the_wire(limit):
    cap = min(limit, dmcan.TORQUE_CEILING_NM)
    for i in range(-400, 401):
        d = dmcan.torque_frame(i / 400.0, limit)
        assert abs(dmcan.frame_torque(d)) <= cap + 1e-12


def test_side_lock_is_exclusive():
    fd = dmcan.side_lock("left")
    try:
        with pytest.raises(dmcan.Busy):
            dmcan.side_lock("left")
        os.close(dmcan.side_lock("right"))
    finally:
        os.close(fd)


# --- fake hardware -------------------------------------------------------------

class FakeBus:
    """A DM4310 + gripper: first-order position response to torque."""

    def __init__(self, sc):
        self.sc = sc
        self.pos, self.vel = sc.get("start", -0.1), 0.0
        self.enabled = False
        self.q = []
        self.late = []  # frames that arrive after the reply (seen by the next drain)
        self.sent = []
        self.max_t = 0.0
        self.closed = False

    def fb(self, status, pos=None, vel_override=None, stamp=None):
        vel = self.vel if vel_override is None else vel_override
        if self.sc.get("oscillate_after") and len(self.sent) > self.sc["oscillate_after"]:
            vel = 3.0 if len(self.sent) % 2 else -3.0
        if self.sc.get("vel_spike_at") and len(self.sent) >= self.sc["vel_spike_at"]:
            vel = 9.0
        p = dmcan.f2u(self.pos if pos is None else pos, -12.5, 12.5, 16)
        v = dmcan.f2u(vel, -30, 30, 12)
        t = dmcan.f2u(0.0, -10, 10, 12)
        return dmcan.Frame(0x17, [(status << 4) | 7, p >> 8, p & 0xFF, v >> 4, ((v & 0xF) << 4) | (t >> 8),
                                  t & 0xFF, 30, 31], timestamp=stamp)

    def send(self, f, timeout=0.02):
        d = f.data
        assert dmcan.allowed(f.arbitration_id, d), (hex(f.arbitration_id), d.hex())
        sc = self.sc
        self.sent.append((f.arbitration_id, d))  # every attempt, including ones that fail below
        if sc.get("sends_fail_in_cleanup") and d == dmcan.DISABLE:
            if sc.pop("stale_disabled_on_first_disable", None):
                self.q.extend(self.fb(0) for _ in range(130))
            raise OSError("simulated ENOBUFS")
        if sc.get("stale_burst_at") == len(self.sent):
            self.q.extend(self.fb(1) for _ in range(sc.get("stale_burst", 600)))
        if sc.get("edge_fault_at") == len(self.sent):
            self.late.append(self.fb(0x9, pos=sc["edge_pos"]))
        if sc.get("far_sample_at") == len(self.sent):
            self.q.append(self.fb(1, pos=self.pos - 1.5))
        if sc.get("fault_during_register") and f.arbitration_id == 0x7FF:
            self.q.append(self.fb(0x9))
        if sc.get("fast_before_enable") and f.arbitration_id == 0x7FF:
            self.q.append(self.fb(0, vel_override=9.0))
        if sc.get("inject_fast_after") and len(self.sent) > sc["inject_fast_after"] and f.arbitration_id == 0x07 \
                and d not in (dmcan.ENABLE, dmcan.DISABLE):
            self.late.append(self.fb(1, vel_override=3.0))
        if sc.get("stop_at") == len(self.sent):
            os.kill(os.getpid(), signal.SIGINT)
        if sc.get("silent_after") is not None and len(self.sent) > sc["silent_after"]:
            return
        if f.arbitration_id == 0x7FF:
            rid = d[3]
            val = sc.get("reg_value", {21: 12.5, 22: 30.0, 23: 10.0, 7: 0x17, 9: 8000, 10: 1}.get(rid, 7.0))
            val = sc.get("reg_overrides", {}).get(rid, val)
            is_uint = next(u for r, u in dmcan.REGISTERS.values() if r == rid)
            payload = struct.pack("<I", int(val)) if is_uint and math.isfinite(val) else struct.pack("<f", val)
            self.q.append(dmcan.Frame(0x17, bytes([7, 0, 0x33, rid]) + payload))
        elif d == dmcan.ENABLE:
            if sc.get("fault_at_enable") is not None:
                self.q.append(self.fb(sc["fault_at_enable"]))
            else:
                self.enabled = True
                self.q.append(self.fb(1))
        elif d == dmcan.DISABLE:
            if sc.get("old_disabled_on_disable"):
                old = time.monotonic() - 60.0
                self.late.extend([self.fb(0, stamp=old), self.fb(0, stamp=old)])
                return  # the motor itself never answers
            if sc.get("drain_errors_in_cleanup"):
                if not sc.get("_stale_queued"):
                    sc["_stale_queued"] = True
                    self.q.extend([self.fb(0), self.fb(0)])
                return  # the motor never answers; only the stale frames exist
            self.enabled = False
            self.q.append(dmcan.Frame(0x17, bytes([7, 0, 0x33, 23, 0, 0, 0x20, 0x41]))
                          if sc.get("late_register_on_disable") else self.fb(0))
        else:
            tq = dmcan.frame_torque(d)
            self.max_t = max(self.max_t, abs(tq))
            if self.enabled and not sc.get("blocked"):
                self.vel = tq * 8.0
                self.pos += self.vel / gentle_move.LOOP_HZ
            if self.enabled and sc.get("drift_after") and len(self.sent) > sc["drift_after"]:
                self.pos += 0.02
            if sc.get("pause_at") == len(self.sent):
                time.sleep(0.2)
            self.q.append(self.fb(1 if self.enabled else 0))

    def recv(self, timeout):
        sc = self.sc
        if sc.get("drain_errors_in_cleanup") and any(d == dmcan.DISABLE for _, d in self.sent) and not timeout:
            raise OSError("simulated receive failure while draining")
        if sc.get("recv_raises_in_cleanup") and any(d == dmcan.DISABLE for _, d in self.sent):
            raise OSError("simulated receive failure")
        if sc.get("flood"):
            return dmcan.Frame(0x123, bytes(8))
        if sc.get("queued_fault"):
            sc["queued_fault"] = False
            return self.fb(0x9)
        if self.q:
            return self.q.pop(0)
        if self.late and (timeout or not self.sc.get("old_disabled_on_disable")):
            return self.late.pop(0)
        if timeout:
            time.sleep(min(timeout, 0.001))
        return None

    def close(self):
        self.closed = True


class _Exit(BaseException):
    def __init__(self, code):
        self.code = code


def run_move(monkeypatch, sc, args=("right", "--delta-rad", "-1.0", "--speed", "1.0", "--hold-s", "0.2")):
    bus = FakeBus(sc)
    ready = {"operstate": "UP", "state": "ERROR-ACTIVE", "bitrate": 1_000_000, "ctrlmode": []}

    def fake_exit(code):
        raise _Exit(code)
    monkeypatch.setattr(gentle_move.os, "_exit", fake_exit)
    saved = {s: signal.getsignal(s) for s in (*gentle_move.STOP_SIGNALS, signal.SIGALRM)}
    try:
        with pytest.raises(_Exit) as e:
            gentle_move.main(list(args), bus_factory=lambda iface: bus,
                             find_iface=lambda side: "can_right", iface_state=lambda iface: ready)
    finally:
        signal.alarm(0)
        for s, h in saved.items():
            signal.signal(s, h)
    assert bus.max_t <= dmcan.TORQUE_CEILING_NM
    assert bus.closed or not bus.sent  # a bus that was opened is always closed
    return e.value.code, sum(1 for _, d in bus.sent if d == dmcan.DISABLE), bus


def test_move_normal_returns_to_start_and_confirms_disable(monkeypatch):
    code, n_disable, bus = run_move(monkeypatch, {})
    assert code == 0 and n_disable >= 2 and abs(bus.pos + 0.1) < 0.15


# took = the run sent ENABLE (then it must try to disable); before that it must send no DISABLE at all.
@pytest.mark.parametrize("label, sc, args, want, took", [
    ("fault at enable", {"fault_at_enable": 0x9}, None, 1, True),
    ("fault queued before enable (bus not idle)", {"queued_fault": True}, None, 1, False),
    ("blocked small move", {"blocked": True}, ("right", "--delta-rad", "-0.5"), 1, True),
    ("blocked fast, no hold", {"blocked": True}, ("right", "--delta-rad", "-1", "--speed", "2", "--hold-s", "0"), 1, True),
    ("real SIGINT mid-motion", {"stop_at": 120}, None, 1, True),
    ("NaN registers", {"reg_value": float("nan")}, None, 1, False),
    ("drift", {"drift_after": 150}, None, 1, True),
    ("200 ms scheduling pause", {"pause_at": 150}, None, 1, True),
    ("motor goes silent", {"silent_after": 60}, None, 3, True),
    ("receive failures in cleanup", {"stop_at": 100, "recv_raises_in_cleanup": True}, None, 3, True),
    ("foreign traffic flood (another controller?)", {"flood": True}, None, 1, False),
    ("late register reply instead of disable feedback", {"late_register_on_disable": True}, None, 3, True),
    ("stale-frame backlog mid-run", {"stale_burst_at": 120}, None, 1, True),
    ("old disabled frames + failing disable sends", {"stop_at": 100, "sends_fail_in_cleanup": True,
                                                     "stale_disabled_on_first_disable": True}, None, 3, True),
    ("far sample consumed while draining", {"far_sample_at": 120}, None, 1, True),
    ("fault during register read", {"fault_during_register": True}, None, 1, False),
    ("blocked tiny move -0.05", {"blocked": True}, ("right", "--delta-rad", "-0.05"), 1, True),
    ("blocked tiny move -0.10", {"blocked": True}, ("right", "--delta-rad", "-0.10"), 1, True),
    ("oscillates, never settles", {"oscillate_after": 200}, None, 1, True),
    ("velocity spike", {"vel_spike_at": 150}, None, 1, True),
    ("receive errors while draining in cleanup", {"stop_at": 100, "drain_errors_in_cleanup": True}, None, 3, True),
    ("fast samples before enable", {"fast_before_enable": True}, None, 1, False),
    ("oscillation seen only in drained frames", {"inject_fast_after": 150}, None, 1, True),
    ("watchdog off (TIMEOUT 0)", {"reg_overrides": {9: 0}}, None, 1, False),
    ("watchdog lengthened (TIMEOUT 20000)", {"reg_overrides": {9: 20000}}, None, 1, False),
    ("old disabled samples answer the disable", {"stop_at": 100, "old_disabled_on_disable": True}, None, 3, True),
    ("fault frame at +12.25 rad mid-motion", {"edge_fault_at": 120, "edge_pos": 12.25}, None, 1, True),
    ("fault frame at -12.25 rad mid-motion", {"edge_fault_at": 120, "edge_pos": -12.25}, None, 1, True),
])
def test_move_failure_paths_never_report_success(monkeypatch, label, sc, args, want, took):
    code, n_disable, bus = run_move(monkeypatch, sc, args or ("right", "--delta-rad", "-1.0", "--speed", "1.0",
                                                              "--hold-s", "0.2"))
    assert code == want, label
    sent_enable = any(d == dmcan.ENABLE for _, d in bus.sent)
    assert sent_enable is took, label
    if took:
        assert n_disable >= 1, label
    else:
        assert n_disable == 0, label  # never stop a motor we did not start


# --- read-only probe ---------------------------------------------------------------

def run_probe(monkeypatch, sc, acked=True):
    bus = FakeBus(sc)
    counter = {"n": 0}

    def tx_completed(iface):
        counter["n"] += 1 if acked else 0
        return counter["n"]
    monkeypatch.setattr(probe, "tx_completed", tx_completed)
    monkeypatch.setattr(probe.dmcan, "find_iface", lambda side: "can_right")
    monkeypatch.setattr(probe.dmcan, "iface_state", lambda iface: {
        "operstate": "UP", "state": "ERROR-ACTIVE", "bitrate": 1_000_000, "ctrlmode": []})
    monkeypatch.setattr(probe, "ACK_WAIT_S", 0.0)
    return probe.probe_side("right", probe.SUMMARY, bus_factory=lambda iface: bus), bus


def test_probe_sends_only_register_reads(monkeypatch):
    v, bus = run_probe(monkeypatch, {})
    assert v["ESC_ID"] == 7 and v["PMAX"] == pytest.approx(12.5)
    assert bus.sent and all(arb == 0x7FF and d[2] == 0x33 for arb, d in bus.sent)
    assert "ok" in probe.summary_line("right", v)


def test_probe_refuses_a_busy_bus(monkeypatch):
    with pytest.raises(probe.Skip, match="busy"):
        run_probe(monkeypatch, {"flood": True})


def test_probe_stops_when_nothing_acks(monkeypatch):
    with pytest.raises(probe.Skip, match="never ACKed"):
        run_probe(monkeypatch, {}, acked=False)


def test_can_up_helper_only_touches_the_pinned_gripper_dongles():
    h = dmcan.can_up_helper()
    for side, g in dmcan.GRIPPERS.items():
        assert f'{g["iface"]}) want="{dmcan.gripper_serial(side)}"' in h
    assert "refusing" in h and "1d50:606f" in h and '"280"' in h
    assert "can0" not in h and "can_gripper" not in h


@pytest.mark.parametrize("mode, ok", [([], True), (["CC-LEN8-DLC"], True), (["LOOPBACK"], False),
                                      (["LISTEN-ONLY"], False), (["ONE-SHOT"], False), (["FD"], False)])
def test_ready_problems_accepts_only_normal_classic_mode(mode, ok):
    state = {"operstate": "UP", "state": "ERROR-ACTIVE", "bitrate": 1_000_000, "ctrlmode": mode}
    assert (dmcan.ready_problems(state) == []) is ok


@pytest.mark.parametrize("frame", [dmcan.Frame(0x7FF, bytes(8), is_remote_frame=True),
                                   dmcan.Frame(0x800, bytes(8)),
                                   dmcan.Frame(0x07, bytes(9))])
def test_socketcan_bus_refuses_unsupported_frames(frame):
    bus = dmcan.SocketCanBus.__new__(dmcan.SocketCanBus)
    with pytest.raises(ValueError):
        bus.send(frame)


def test_probe_stops_when_acks_stop_midway(monkeypatch):
    bus = FakeBus({"silent_after": 3})
    counter = {"n": 0}

    def tx_completed(iface):
        if len(bus.sent) <= 3:
            counter["n"] += 1
        return counter["n"]
    monkeypatch.setattr(probe, "tx_completed", tx_completed)
    monkeypatch.setattr(probe.dmcan, "find_iface", lambda side: "can_right")
    monkeypatch.setattr(probe.dmcan, "iface_state", lambda iface: {
        "operstate": "UP", "state": "ERROR-ACTIVE", "bitrate": 1_000_000, "ctrlmode": []})
    monkeypatch.setattr(probe, "ACK_WAIT_S", 0.0)
    with pytest.raises(probe.Skip, match="stopped being ACKed"):
        probe.probe_side("right", probe.SUMMARY, bus_factory=lambda iface: bus)
    assert len(bus.sent) <= 4  # at most one unacknowledged read after the loss



def test_move_refuses_when_the_gripper_is_locked(monkeypatch):
    fd = dmcan.side_lock("right")
    try:
        code, n_disable, bus = run_move(monkeypatch, {})
    finally:
        os.close(fd)
    assert code == 1 and bus.sent == []


def test_fast_samples_before_enable_prevent_enable(monkeypatch):
    code, _, bus = run_move(monkeypatch, {"fast_before_enable": True})
    assert code == 1 and not any(d == dmcan.ENABLE for _, d in bus.sent)


def test_unrepresentable_torque_limits_are_rejected():
    with pytest.raises(ValueError):
        dmcan.torque_code_bounds(0.0)
    with pytest.raises(ValueError):
        dmcan.torque_code_bounds(0.001)


def test_probe_summary_flags_non_finite_limits():
    v = {"iface": "can_right", "MST_ID": 0x17, "CTRL_MODE": 1, "TIMEOUT": 8000,
         "PMAX": float("nan"), "VMAX": 30.0, "TMAX": 10.0}
    assert "***" in probe.summary_line("right", v) and "PMAX" in probe.summary_line("right", v)


def test_disabled_feedback_is_still_parsed_but_register_replies_are_not():
    fb = dmcan.parse_feedback(dmcan.Frame(0x17, bytes([0x97, 0xFE, 0x00, 0x80, 0x07, 0xFF, 30, 31])))
    assert fb is not None and fb["status"] == 0x9 and fb["pos"] > 12.0
    assert dmcan.parse_feedback(dmcan.Frame(0x17, dmcan.register_read(14)[:4] + bytes(4))) is None


# --- the per-session coexistence check ----------------------
# Another gripper service, yam_gripper_server, auto-calibrates any can_gripper_l/_r link; the
# installer refuses a foreign udev rule only when it runs. The probe now re-checks every session.

NOT_FOUND = "LoadState=not-found\nActiveState=inactive\nUnitFileState=\n"


class FakeSystemctl:
    """`systemctl show -p LoadState,ActiveState,UnitFileState <unit>` from a table
    {unit: (ActiveState, UnitFileState)}; a unit missing from the table is not installed."""

    def __init__(self, units):
        self.units, self.calls = units, []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        assert argv[:2] == ["systemctl", "show"] and kw.get("timeout")  # a hung dbus must not hang
        st = self.units.get(argv[-1])
        out = NOT_FOUND if st is None else \
            f"LoadState=loaded\nActiveState={st[0]}\nUnitFileState={st[1]}\n"
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")


def coexistence(monkeypatch, tmp_path, units=None, rules=None, ifaces=None, systemctl=None):
    """probe.coexistence_report against a fake systemctl (both units inactive unless `units`
    says otherwise), a fake rules directory (ours installed unless `rules` says otherwise) and
    the dongles found under `ifaces` (their installed names unless said otherwise)."""
    rules_dir = tmp_path / "rules.d"
    rules_dir.mkdir(exist_ok=True)
    for name, text in ({probe.OUR_RULES: dmcan.udev_rules()} if rules is None else rules).items():
        (rules_dir / name).write_text(text)
    monkeypatch.setattr(probe, "UDEV_RULES_DIRS", (str(rules_dir),))
    quiet = {u: ("inactive", "enabled") for u in probe.FOREIGN_UNITS}
    fake = systemctl or FakeSystemctl(quiet if units is None else units)
    monkeypatch.setattr(probe.subprocess, "run", fake)
    found = {s: g["iface"] for s, g in dmcan.GRIPPERS.items()} if ifaces is None else ifaces
    monkeypatch.setattr(probe.dmcan, "find_iface", lambda side: found.get(side))
    return probe.coexistence_report(list(dmcan.GRIPPERS))


def stars(lines):
    return [ln for ln in lines if ln.startswith("***")]


def test_usbfs_lines_flag_a_writable_node_and_stay_quiet_when_root_only(monkeypatch, tmp_path):
    """(d) the raw USB node of each plugged dongle: 0666 (the stray 80-gs_usb.rules) is a `***`
    naming the fix; 0600 is one quiet line; an unplugged side says nothing here."""
    right = tmp_path / "001-008"
    right.write_bytes(b"")
    found = {"right": "can_right", "left": None}
    nodes = {"can_right": str(right)}
    monkeypatch.setattr(probe.dmcan, "find_iface", lambda side: found.get(side))
    monkeypatch.setattr(probe.dmcan, "usb_node_of", lambda iface: nodes.get(iface))
    right.chmod(0o666)
    bad = probe.usbfs_lines(["right", "left"])
    assert len(bad) == 1 and bad[0].startswith("*** right: raw USB node") and "666" in bad[0]
    assert "groot-grippers-install" in bad[0] and "over USB" in bad[0]
    right.chmod(0o600)
    good = probe.usbfs_lines(["right", "left"])
    assert good == [f"usbfs can_right {right} 600 (root-only, as the jail needs)"]
    assert not stars(good)
    nodes["can_right"] = str(tmp_path / "gone")
    gone = probe.usbfs_lines(["right"])[0]
    assert gone.startswith("*** right: raw USB node") and "unreadable" in gone


def test_coexistence_is_quiet_when_clean(monkeypatch, tmp_path):
    lines = coexistence(monkeypatch, tmp_path)
    assert lines and not stars(lines) and not any("***" in ln for ln in lines)
    assert any(".service inactive (enabled)" in ln and ".timer inactive (enabled)" in ln
               for ln in lines)
    assert any(probe.OUR_RULES in ln and "no other rule" in ln for ln in lines)


def test_coexistence_reports_absent_foreign_units_quietly(monkeypatch, tmp_path):
    lines = coexistence(monkeypatch, tmp_path, units={})
    assert not stars(lines)
    assert any(".service not installed" in ln and ".timer not installed" in ln for ln in lines)


@pytest.mark.parametrize("units", [
    {"yam_gripper_server.service": ("active", "enabled"),
     "yam_gripper_server.timer": ("inactive", "enabled")},
    {"yam_gripper_server.service": ("activating", "enabled")},  # crash-looping between retries
    {"yam_gripper_server.service": ("failed", "enabled"),
     "yam_gripper_server.timer": ("active", "enabled")},  # the timer alone brings it back
])
def test_coexistence_flags_a_live_foreign_service(monkeypatch, tmp_path, units):
    lines = coexistence(monkeypatch, tmp_path, units=units)
    hits = stars(lines)
    assert len(hits) == 1 and "another gripper service, yam_gripper_server, is ACTIVE" in hits[0]
    assert ("it will auto-calibrate any can_gripper_l/_r link: stop and disable it before "
            "powering the grippers") in hits[0]
    assert all(u in hits[0] for u, st in units.items() if st[0] not in ("inactive", "failed"))


def test_coexistence_warns_when_systemctl_cannot_answer(monkeypatch, tmp_path):
    def missing(argv, **kw):
        raise FileNotFoundError(argv[0])

    def hung(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw.get("timeout", 0))

    for fake in (missing, hung):
        hits = stars(coexistence(monkeypatch, tmp_path, systemctl=fake))
        assert len(hits) == 1 and "cannot tell" in hits[0], fake.__name__
        assert "systemctl is-active yam_gripper_server.service yam_gripper_server.timer" in hits[0]


def test_coexistence_flags_a_foreign_rule_naming_a_dongle(monkeypatch, tmp_path):
    right = dmcan.gripper_serial("right")
    foreign = ('SUBSYSTEM=="net", ACTION=="add", ATTRS{idVendor}=="1d50", '
               f'ATTRS{{idProduct}}=="606f", ATTRS{{serial}}=="{right}", NAME="can_gripper_r"\n')
    lines = coexistence(monkeypatch, tmp_path, rules={probe.OUR_RULES: dmcan.udev_rules(),
                                                      "99-yam-gripper-can.rules": foreign})
    hits = stars(lines)
    assert len(hits) == 1 and "99-yam-gripper-can.rules" in hits[0]
    assert f"also names dongle {right} (right)" in hits[0]
    assert "can_gripper_l/_r" in hits[0] and "groot-grippers-install" in hits[0]
    assert not any("no other rule" in ln for ln in lines)


def test_coexistence_flags_a_foreign_rule_taking_our_name(monkeypatch, tmp_path):
    lines = coexistence(monkeypatch, tmp_path, rules={
        probe.OUR_RULES: dmcan.udev_rules(),
        "70-other.rules": 'SUBSYSTEM=="net", ATTRS{serial}=="deadbeef", NAME="can_left"\n'})
    hits = stars(lines)
    assert len(hits) == 1 and 'NAME="can_left"' in hits[0] and "70-other.rules" in hits[0]


def test_coexistence_flags_a_stale_copy_of_our_rules(monkeypatch, tmp_path):
    stale = dmcan.udev_rules().replace("can_left", "can_l")
    hits = stars(coexistence(monkeypatch, tmp_path, rules={probe.OUR_RULES: stale}))
    assert len(hits) == 1 and "not what dmcan.py generates" in hits[0]


def test_coexistence_notes_a_missing_install_without_alarm(monkeypatch, tmp_path):
    lines = coexistence(monkeypatch, tmp_path, rules={}, ifaces={"right": None, "left": None})
    assert not stars(lines)
    assert any(f"{probe.OUR_RULES} not installed" in ln for ln in lines)


@pytest.mark.parametrize("ifaces, text", [
    ({"right": "can_gripper_r", "left": "can_left"}, "another service's name"),
    ({"right": "can_right", "left": "can5"}, "renamed by another rule"),
])
def test_coexistence_flags_a_dongle_without_its_name(monkeypatch, tmp_path, ifaces, text):
    hits = stars(coexistence(monkeypatch, tmp_path, ifaces=ifaces))
    side = next(s for s, i in ifaces.items() if i != dmcan.GRIPPERS[s]["iface"])
    g = dmcan.GRIPPERS[side]
    assert len(hits) == 1 and text in hits[0]
    assert hits[0].startswith(f"*** {side}: dongle {dmcan.gripper_serial(side)} is "
                              f"{ifaces[side]}, not {g['iface']}")


def test_without_serials_the_rules_are_checked_by_name_and_it_says_so(monkeypatch, tmp_path):
    for side in SERIALS:
        monkeypatch.delenv(f"CAPRA_GRIPPER_SERIAL_{side.upper()}")
    monkeypatch.setattr(dmcan, "SERIALS_FILE", tmp_path / "absent.json")
    ours = 'SUBSYSTEM=="net", ATTRS{serial}=="whatever", NAME="can_right"\n'
    hits = stars(coexistence(monkeypatch, tmp_path, rules={
        probe.OUR_RULES: ours,
        "70-other.rules": 'SUBSYSTEM=="net", ATTRS{serial}=="deadbeef", NAME="can_left"\n'}))
    assert any("no dongle serial configured for right, left" in h and "by name only" in h
               for h in hits), hits
    assert any('70-other.rules also assigns NAME="can_left"' in h for h in hits), "names still"
    assert not any("not what dmcan.py generates" in h for h in hits), "no rule text to compare"


def test_coexistence_before_the_install_blames_the_install_not_a_rule(monkeypatch, tmp_path):
    hits = stars(coexistence(monkeypatch, tmp_path, rules={},
                             ifaces={"right": "can4", "left": "can5"}))
    assert len(hits) == 2 and all("names are not installed" in ln for ln in hits)
    assert not any("renamed" in ln for ln in hits)


def test_coexistence_skips_unplugged_dongles(monkeypatch, tmp_path):
    assert not stars(coexistence(monkeypatch, tmp_path, ifaces={"right": None, "left": None}))


ANSWERED = {"ESC_ID": 7, "MST_ID": 0x17, "hw_ver": 1, "sw_ver": 2, "sub_ver": 0, "SN": 1,
            "CTRL_MODE": 1, "TIMEOUT": 8000, "can_br": 4, "PMAX": 12.5, "VMAX": 30.0, "TMAX": 10.0,
            "p_m": -0.1}


def test_main_prints_coexistence_first_and_keeps_the_exit_code(monkeypatch, tmp_path, capsys):
    """A `***` in the coexistence section is a warning, like a register warning on a row: the
    exit code still says only whether every requested gripper answered."""
    coexistence(monkeypatch, tmp_path, units={"yam_gripper_server.timer": ("active", "enabled")},
                ifaces={"right": "can_gripper_r", "left": "can_left"})
    answered = {"iface": "can_gripper_r", **ANSWERED}
    monkeypatch.setattr(probe, "probe_side", lambda side, names, bus_factory=None: answered)
    monkeypatch.setattr(sys, "argv", ["probe.py", "right"])
    assert probe.main() == 0
    out = capsys.readouterr().out.splitlines()
    assert out and all(ln.startswith("[grippers] ") for ln in out)
    warned = [i for i, ln in enumerate(out) if "***" in ln]
    row = next(i for i, ln in enumerate(out) if ln.startswith("[grippers] right can_gripper_r"))
    assert warned and max(warned) < row  # the section comes before the per-side rows
    assert any("is ACTIVE" in ln for ln in out) and any("not can_right" in ln for ln in out)
    assert out[row].endswith("  ok")  # the row itself is unchanged


def test_main_still_exits_1_when_a_gripper_does_not_answer(monkeypatch, tmp_path, capsys):
    coexistence(monkeypatch, tmp_path)

    def skip(side, names, bus_factory=None):
        raise probe.Skip("no interface: dongle unplugged")
    monkeypatch.setattr(probe, "probe_side", skip)
    monkeypatch.setattr(sys, "argv", ["probe.py"])
    assert probe.main() == 1
    out = capsys.readouterr().out.splitlines()
    assert not any("***" in ln for ln in out[:2]) and all("***" in ln for ln in out[2:])


def test_the_probe_names_the_installer_s_rule_file_and_dirs():
    sh = (GRIPPERS_DIR / "install_grippers.sh").read_text()
    assert f"RULES={probe.UDEV_RULES_DIRS[0]}/{probe.OUR_RULES}" in sh
    for d in probe.UDEV_RULES_DIRS:
        assert f"{d}/*.rules" in sh  # the installer's step-1 scan covers the same directories
    readme = (GRIPPERS_DIR / "README.md").read_text()
    assert "yam_gripper_server" in readme and "groot-up step 4b" in readme


def test_the_probe_imports_only_the_standard_library_and_dmcan():
    """It runs on the Thor under the operator's python3, outside every venv."""
    tree = ast.parse((GRIPPERS_DIR / "probe.py").read_text())
    mods = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module.split(".")[0])
    assert mods - sys.stdlib_module_names == {"dmcan"}
