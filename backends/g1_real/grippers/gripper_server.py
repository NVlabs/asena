#!/usr/bin/env python3
"""The YAM gripper service: one process per side, one thread, 200 Hz.

It owns the side's CAN bus for its whole life (the side lock), and every 5 ms:
  - re-arms a 0.3 s hard-exit timer: a stalled loop exits, the motor's own comm-loss watchdog
    (400 ms) then puts it in damping mode — a hold never outlives the process that keeps it;
  - answers what is waiting on its REP socket (never blocking: requests only change the core);
  - asks the core what to send (one torque frame, never above the ceiling, or enable / disable /
    a register read) and does it, feeding every motor sample back;
  - publishes telemetry at 50 Hz and every state change at once on its PUB socket.

    REP  right tcp://127.0.0.1:5575  left :5577   {"action": ..., "params": {..., "token"}}
    PUB  right tcp://127.0.0.1:5576  left :5578   b"gripper" <json snapshot> | b"event" <json>

Tokenless, for everyone, always: get_state, ping, stop, halt (freeze), kill (limp), release (open).
Token-gated (~/.asena/gate_token, the drive's): home, calibrate, open, close, reset. Without
--allow-motion the service never enables the motor: telemetry only.

    python3 gripper_server.py right [--allow-motion] [--auth-token-file ~/.asena/gate_token]
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dmcan  # noqa: E402
import gripper_core as gc  # noqa: E402

PORTS = {"right": (5575, 5576), "left": (5577, 5578)}
TOKEN_REQUIRED = frozenset({"home", "calibrate", "open", "close", "reset"})
WATCHDOG_S = 0.3  # the loop re-arms it every tick
BLOCKING_WATCHDOG_S = 3.0  # around enable / disable, which wait on the motor for up to ~1 s
FEEDBACK_WAIT_S = 0.004
PUB_EVERY = 4  # 200 Hz / 4 = 50 Hz telemetry
MAX_REQUESTS_PER_TICK = 8
CAL_DIR = Path("~/.asena/grippers").expanduser()


def _hard_exit(signum, frame):
    os._exit(5)


class Watchdog:
    """The last resort: SIGALRM after `seconds` without a re-arm hard-exits the process."""

    def __init__(self):
        signal.signal(signal.SIGALRM, _hard_exit)

    def arm(self, seconds: float) -> None:
        signal.setitimer(signal.ITIMER_REAL, seconds)

    def disarm(self) -> None:
        signal.setitimer(signal.ITIMER_REAL, 0)


def load_calibration(side: str, cal_dir: Path = CAL_DIR):
    p = cal_dir / f"{side}.json"
    try:
        return gc.Calibration.from_dict(json.loads(p.read_text()))
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError) as e:
        print(f"[gripper {side}] ignoring {p}: {e}", flush=True)
        return None


def save_calibration(side: str, cal: gc.Calibration, cal_dir: Path = CAL_DIR) -> Path:
    cal_dir.mkdir(parents=True, exist_ok=True)
    p = cal_dir / f"{side}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**cal.as_dict(), "saved": time.strftime("%Y-%m-%dT%H:%M:%S")},
                              indent=1) + "\n")
    os.replace(tmp, p)
    return p


class GripperServer:
    def __init__(self, side: str, motor: dmcan.DamiaoMotor, core: gc.GripperCore, rep, pub,
                 token: str | None, watchdog=None, clock=time.monotonic, log=print):
        self.side, self.m, self.c = side, motor, core
        self.rep, self.pub = rep, pub
        self.token = token
        self.watchdog = watchdog
        self.clock = clock
        self.log = log
        self.n = 0
        self.m.on_feedback = self.c.on_feedback
        self.stopping = False

    # ---- requests
    def _authorized(self, action: str, params: dict) -> bool:
        supplied = str(params.pop("token", "") or "")
        if action not in TOKEN_REQUIRED or self.token is None:
            return True
        return bool(supplied) and hmac.compare_digest(supplied, self.token)

    def handle(self, req: dict, now: float) -> dict:
        action = str(req.get("action", ""))
        params = dict(req.get("params") or {})
        if not self._authorized(action, params):
            return {"status": "error", "error": "auth",
                    "reason": f"token required for '{action}' — stop, halt, kill, release and "
                              "reads stay open"}
        resp = self.c.request(action, params, now)
        if action == "reset" and resp.get("status") == "ok":
            # a person cleared the latch: forget the fault we recorded; the motor's own status is
            # read again at the next enable, and a motor still in fault refuses it there
            self.m.faults.clear()
        return resp

    def serve_requests(self, now: float) -> None:
        import zmq

        for _ in range(MAX_REQUESTS_PER_TICK):
            try:
                frames = self.rep.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            # the whole request is consumed first, so exactly one reply always follows
            try:
                if len(frames) != 1:
                    raise ValueError(f"one JSON frame expected, got {len(frames)}")
                req = json.loads(frames[0])
                if not isinstance(req, dict):
                    raise ValueError("a JSON object expected")
                resp = self.handle(req, now)
            except ValueError as e:
                resp = {"status": "error", "reason": f"bad request: {e}"}
            except Exception as e:  # noqa: BLE001 — never leave the REP socket un-replied
                resp = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
            self.rep.send_json(resp)

    # ---- the motor
    def _enable(self, now: float) -> None:
        self.m.on_feedback = None  # the core's guards run once it knows it is enabled
        try:
            why = dmcan.encoding_problem(self.m)
            sn = self.m.read_register(dmcan.REGISTERS["SN"][0]) if why is None else None
            fb = None
            if why is None:
                for _ in range(3):
                    if not self.m.drain():
                        why = "CAN receive backlog before enable"
                        break
                    if self.m.faults:
                        why = f"motor reported {self.m.faults[0]}; not clearing it"
                        break
                    self.m.send(dmcan.MOTOR_ID, dmcan.ENABLE)
                    fb = self.m.await_feedback(0.1)
                    if fb is not None and fb["status"] not in (dmcan.STATUS_DISABLED,
                                                               dmcan.STATUS_ENABLED):
                        why = f"motor reports {dmcan.STATUS_NAMES.get(fb['status'])} at enable"
                        break
                    if fb is not None and fb["status"] == dmcan.STATUS_ENABLED:
                        break
                else:
                    why = f"motor did not report enabled (last feedback {fb})"
        except (OSError, dmcan.Backlog) as e:
            why = f"{type(e).__name__}: {e}"
        if why is None and fb is not None and fb["status"] == dmcan.STATUS_ENABLED:
            self.c.enabled_ok(fb, sn, self.clock())
            self.m.on_feedback = self.c.on_feedback
        else:
            # the motor may have accepted an ENABLE we never saw answered: make sure it is off
            if self.m.frames_sent:
                dmcan.disable_confirmed(self.m, None)
            self.m.on_feedback = self.c.on_feedback
            motor_fault = bool(self.m.faults) or (
                fb is not None and fb["status"] not in (dmcan.STATUS_DISABLED, dmcan.STATUS_ENABLED))
            self.c.enable_failed(why or "no enabled feedback", self.clock(), fault=motor_fault)

    def _disable(self, now: float) -> None:
        raw = self.c.fb["pos"] if self.c.fb else None
        confirmed = dmcan.disable_confirmed(self.m, raw)
        self.m.on_feedback = self.c.on_feedback
        self.c.disabled(confirmed, self.clock())

    def _torque(self, tau: float, limit: float, now: float) -> None:
        if self.c.pending == "disable" or self.c.state == "FAULT":
            return  # a fault latched since the decision: not one more torque frame
        try:
            self.m.send(dmcan.MOTOR_ID, dmcan.torque_frame(tau, min(limit, dmcan.TORQUE_CEILING_NM)))
            self.m.await_feedback(FEEDBACK_WAIT_S)
        except (OSError, ValueError) as e:
            self.c._fault(f"CAN send failed: {e}")

    def tick_once(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        if self.watchdog is not None:
            self.watchdog.arm(WATCHDOG_S)
        self.serve_requests(now)
        # every waiting sample reaches the core BEFORE it decides: a fault in them (temperature,
        # status, velocity) is acted on this tick, never after one more torque
        try:
            if not self.m.drain() and self.c.enabled:
                self.c._fault("CAN receive backlog: replies could not be told from old frames")
        except OSError as e:
            if self.c.enabled:
                self.c._fault(f"CAN receive failed: {e}")
        cmd = self.c.tick(now)
        kind = cmd[0]
        if kind == "torque":
            self._torque(cmd[1], cmd[2], now)
        elif kind in ("enable", "disable"):
            if self.watchdog is not None:
                self.watchdog.arm(BLOCKING_WATCHDOG_S)
            (self._enable if kind == "enable" else self._disable)(now)
        elif kind == "read_registers":
            try:
                self.c.registers(self.m.read_register(dmcan.REGISTERS["p_m"][0], attempts=1), now)
            except (OSError, dmcan.Backlog):
                self.c.registers(None, now)
        self.publish(now)
        self.n += 1

    def publish(self, now: float) -> None:
        for ev in self.c.events:
            self.pub.send_multipart([b"event", json.dumps(ev).encode()])
        self.c.events.clear()
        if self.n % PUB_EVERY == 0:
            snap = self.c.snapshot(now)
            snap["t_wall"] = round(time.time(), 3)
            self.pub.send_multipart([b"gripper", json.dumps(snap).encode()])

    def shutdown(self) -> None:
        """A requested exit: the motor goes limp (confirmed) before the process ends."""
        if self.c.enabled:
            if self.watchdog is not None:
                self.watchdog.arm(BLOCKING_WATCHDOG_S)
            self._disable(self.clock())

    def run(self) -> None:
        import zmq

        poller = zmq.Poller()
        poller.register(self.rep, zmq.POLLIN)
        t_next = self.clock()
        try:
            while not self.stopping:
                now = self.clock()
                if now >= t_next:
                    self.tick_once(now)
                    t_next += gc.PERIOD_S
                    if self.clock() - t_next > gc.FEEDBACK_MAX_AGE_S:
                        t_next = self.clock()  # fell behind (the freshness guard judges it)
                elif poller.poll(timeout=(t_next - now) * 1000.0):
                    self.serve_requests(self.clock())  # answer now; the tick keeps its schedule
        finally:
            # a requested stop or an unexpected error: the motor goes limp, confirmed, before
            # the process ends (the watchdog covers only a stall or a kill -9)
            self.shutdown()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("side", choices=sorted(dmcan.GRIPPERS))
    ap.add_argument("--allow-motion", action="store_true")
    ap.add_argument("--auth-token-file", default="")
    ap.add_argument("--bind", default="127.0.0.1")
    a = ap.parse_args(argv)
    import zmq

    token = None
    if a.auth_token_file:
        try:
            token = Path(a.auth_token_file).expanduser().read_text().strip() or None
        except OSError as e:
            print(f"[gripper {a.side}] cannot read {a.auth_token_file}: {e}", flush=True)
            return 2
        if token is None:
            print(f"[gripper {a.side}] {a.auth_token_file} is empty", flush=True)
            return 2
    elif a.allow_motion:
        print(f"[gripper {a.side}] --allow-motion needs --auth-token-file", flush=True)
        return 2
    try:
        dmcan.side_lock(a.side)  # held until the process ends
    except dmcan.Busy as e:
        print(f"[gripper {a.side}] {e}", flush=True)
        return 3
    iface = dmcan.named_iface(a.side)  # the udev rule's name: it carries the side's serial
    if iface is None:
        print(f"[gripper {a.side}] no interface: dongle unplugged or gs_usb not loaded "
              "(just groot-grippers-install)", flush=True)
        return 3
    problems = dmcan.ready_problems(dmcan.iface_state(iface))
    if problems:
        print(f"[gripper {a.side}] {iface}: {', '.join(problems)}", flush=True)
        return 3
    bus = dmcan.SocketCanBus(iface)
    motor = dmcan.DamiaoMotor(bus)
    end = time.monotonic() + 0.3
    while (remaining := end - time.monotonic()) > 0:  # nobody else may be driving this motor
        f = motor.recv(min(remaining, 0.05))
        if f is not None and not f.is_error_frame:
            print(f"[gripper {a.side}] {iface}: bus not idle (saw 0x{f.arbitration_id:03X}) — "
                  "something else drives this gripper", flush=True)
            return 3
    core = gc.GripperCore(a.side, allow_motion=a.allow_motion, calibration=load_calibration(a.side),
                          on_calibrated=lambda cal: print(
                              f"[gripper {a.side}] calibration saved: "
                              f"{save_calibration(a.side, cal)}", flush=True))
    rep_port, pub_port = PORTS[a.side]
    ctx = zmq.Context.instance()
    rep = ctx.socket(zmq.REP)
    rep.setsockopt(zmq.LINGER, 0)
    rep.bind(f"tcp://{a.bind}:{rep_port}")
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    pub.setsockopt(zmq.SNDHWM, 100)
    pub.bind(f"tcp://{a.bind}:{pub_port}")
    server = GripperServer(a.side, motor, core, rep, pub, token, watchdog=Watchdog())

    def _stop(signum, frame):
        server.stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _stop)
    print(f"[gripper {a.side}] {iface}: REP :{rep_port} PUB :{pub_port} "
          f"{'MOTION PERMITTED (token-gated)' if a.allow_motion else 'telemetry only'}; "
          f"calibration {'measured' if core.cal.measured else 'prior'}", flush=True)
    try:
        server.run()
    finally:
        try:
            bus.close()
        finally:
            os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
