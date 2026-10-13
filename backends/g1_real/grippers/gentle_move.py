#!/usr/bin/env python3
"""MOVES a YAM gripper: gentle open-and-return, single-threaded.

enable -> zero torque while reading the start position -> ramp the position
setpoint by --delta-rad at --speed rad/s under a host-side PD whose torque is
clipped at the wire-code level to 0.5 Nm -> hold -> require the target was
reached -> ramp back and require the start was reached -> zero torque ->
disable, confirmed by two plausible status-0 feedback frames.

- Signal handlers only record a stop request; the loop checks it and a time
  budget every iteration, so cleanup cannot be interrupted. A last-resort
  SIGALRM hard-exits a hung process; the motor's comm-loss watchdog (TIMEOUT
  register) then disables it.
- Frames go through dmcan's exact allow-list only.
- Exit 0 only if the motion completed AND the disable was confirmed; 3 if the
  disable was not confirmed; 1 otherwise.

Negative delta opens (verified on both grippers).

    python3 gentle_move.py right --delta-rad -0.5
"""

import argparse
import math
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dmcan  # noqa: E402

KP, KD = 6.0, 0.08               # softer than the package's 20 / 0.3, which limit-cycled
KP_MAX, KD_MAX = 20.0, 0.5
LOOP_HZ = 200
FEEDBACK_TIMEOUT_S = 0.05
MAX_FEEDBACK_AGE_S = 0.05
POS_GUARD_RAD = 11.0
TRAVEL_MARGIN_RAD = 0.3
TARGET_TOL_RAD = 0.15             # scaled down to 25 % of small moves
SETTLE_S = 0.15                  # on target and nearly still for this long = reached
SETTLE_VEL_RAD_S = 1.0
SETTLE_EXTRA_S = 1.5             # beyond --hold-s, before "did not settle"
VEL_ABORT_RAD_S = 8.0
# The comm-loss watchdog is the fallback for a hung or killed process (see _hard_exit).
WATCHDOG_MAX = dmcan.WATCHDOG_MAX
MAX_DELTA_RAD = 3.0
MAX_SPEED_RAD_S = 2.0
BUDGET_CAP_S = 30.0
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class Abort(BaseException):
    pass


class Stop:
    reason = None
    deadline = None


def _request_stop(signum, frame):
    if Stop.reason is None:
        Stop.reason = f"signal {signal.Signals(signum).name}"


def _hard_exit(signum, frame):
    os._exit(4)


def check_stop() -> None:
    if Stop.reason is not None:
        raise Abort(Stop.reason)
    if Stop.deadline is not None and time.monotonic() > Stop.deadline:
        raise Abort("time budget exceeded")


def status_name(s: int) -> str:
    return dmcan.STATUS_NAMES.get(s, hex(s))


class Controller:
    def __init__(self, motor: dmcan.DamiaoMotor, delta: float, speed: float, hold_s: float, log,
                 kp: float = KP, kd: float = KD, max_torque: float = dmcan.TORQUE_CEILING_NM):
        self.m, self.delta, self.speed, self.hold_s, self.log = motor, delta, speed, hold_s, log
        self.kp, self.kd, self.max_torque = kp, kd, min(max_torque, dmcan.TORQUE_CEILING_NM)
        self.tol = min(TARGET_TOL_RAD, 0.25 * abs(delta))
        self.baseline = None
        self.fb = None
        self.off_since = None
        self.tracking_limit = min(0.6, max(0.2, 0.5 * abs(delta)))
        self.period = 1.0 / LOOP_HZ
        self.t_next = None
        self.settle_target = None
        self.last_violation = None
        self.took_control = False  # set just before our first ENABLE; cleanup disables only then

    def pre_guard(self, fb) -> None:
        """Samples seen before our ENABLE (a disabled motor should be at rest)."""
        if abs(fb["vel"]) > VEL_ABORT_RAD_S:
            raise Abort(f"velocity {fb['vel']:+.2f} rad/s before enable")
        if abs(fb["pos"]) > POS_GUARD_RAD:
            raise Abort(f"position {fb['pos']:+.3f} rad outside guard before enable")

    def guard(self, fb) -> None:
        if fb["status"] != dmcan.STATUS_ENABLED:
            raise Abort(f"motor status {status_name(fb['status'])}")
        if abs(fb["pos"]) > POS_GUARD_RAD:
            raise Abort(f"position {fb['pos']:+.3f} rad outside guard")
        if self.baseline is not None and abs(fb["pos"] - self.baseline) > abs(self.delta) + TRAVEL_MARGIN_RAD:
            raise Abort(f"travelled {fb['pos'] - self.baseline:+.3f} rad from start, beyond commanded {self.delta:+.3f}")
        if abs(fb["vel"]) > VEL_ABORT_RAD_S:
            raise Abort(f"velocity {fb['vel']:+.2f} rad/s beyond {VEL_ABORT_RAD_S}")
        if self.m.faults:
            raise Abort(f"motor reported {self.m.faults[0]}")
        if self.settle_target is not None and (abs(fb["pos"] - self.settle_target) > self.tol
                                               or abs(fb["vel"]) > SETTLE_VEL_RAD_S):
            self.last_violation = time.monotonic()

    def step(self, torque: float):
        if not self.m.drain():
            raise Abort("CAN receive backlog; replies could not be told from old frames")
        check_stop()
        if self.m.faults:
            raise Abort(f"motor reported {self.m.faults[0]}")
        now = time.monotonic()
        if self.fb is not None and now - self.fb["t"] > MAX_FEEDBACK_AGE_S:
            raise Abort(f"feedback is {now - self.fb['t']:.3f} s old; not commanding from stale state")
        if now - self.t_next > MAX_FEEDBACK_AGE_S:
            raise Abort(f"control loop fell {now - self.t_next:.3f} s behind")
        self.m.send(dmcan.MOTOR_ID, dmcan.torque_frame(torque, self.max_torque))
        fb = self.m.await_feedback(FEEDBACK_TIMEOUT_S)
        if fb is None:
            raise Abort("no feedback within 50 ms")
        self.fb = fb
        self.t_next += self.period
        time.sleep(max(0.0, self.t_next - time.monotonic()))
        return fb

    def zero_torque(self, seconds: float, label: str) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.step(0.0)
        self.log(label, self.fb)

    def ramp(self, p_from: float, p_to: float, label: str) -> None:
        duration = abs(p_to - p_from) / self.speed
        t0 = time.monotonic()
        last_print = -1.0
        self.settle_target = None
        while True:
            t = time.monotonic() - t0
            if t > duration:
                if self.settle_target is None:
                    # From here on every sample (replies and drained frames, via guard)
                    # that is off target or moving restarts the settle interval.
                    self.settle_target = p_to
                    self.last_violation = time.monotonic()
                if (time.monotonic() - self.last_violation >= SETTLE_S
                        and t >= duration + self.hold_s):
                    break
                if t > duration + self.hold_s + SETTLE_EXTRA_S:
                    raise Abort(f"did not settle at {p_to:+.3f} rad (at {self.fb['pos']:+.3f}, "
                                f"vel {self.fb['vel']:+.2f}): blocked, or gains oscillating")
            a = min(1.0, t / duration)
            p_des = p_from + (p_to - p_from) * a
            v_des = (p_to - p_from) / duration if a < 1.0 else 0.0
            fb = self.fb
            self.step(self.kp * (p_des - fb["pos"]) + self.kd * (v_des - fb["vel"]))
            if abs(p_des - self.fb["pos"]) > self.tracking_limit:
                self.off_since = self.off_since or time.monotonic()
                if time.monotonic() - self.off_since > 0.5:
                    raise Abort(f"not following (setpoint {p_des:+.3f}, position {self.fb['pos']:+.3f}): "
                                "blocked or wrong direction")
            else:
                self.off_since = None
            if t - last_print >= 0.2:
                last_print = t
                self.log(f"{label} setpoint {p_des:+.3f}", self.fb)
        self.settle_target = None
        self.log(f"{label} reached", self.fb)

    def run(self) -> None:
        self.m.on_feedback = self.pre_guard
        end = time.monotonic() + 0.3
        while (remaining := end - time.monotonic()) > 0:
            check_stop()
            f = self.m.recv(min(remaining, 0.05))
            if f is not None and not f.is_error_frame:
                raise Abort(f"bus not idle (saw 0x{f.arbitration_id:03X})")

        check_stop()
        why = dmcan.encoding_problem(self.m)
        if why:
            raise Abort(why)

        fb = None
        for _ in range(3):
            check_stop()
            if not self.m.drain():
                raise Abort("CAN receive backlog before enable")
            if self.m.faults:
                raise Abort(f"motor reported {self.m.faults[0]} before enable; not clearing it")
            self.took_control = True
            self.m.send(dmcan.MOTOR_ID, dmcan.ENABLE)
            fb = self.m.await_feedback(0.1)
            if self.m.faults:
                raise Abort(f"motor reported {self.m.faults[0]} before enable; not clearing it")
            if fb is not None and fb["status"] not in (dmcan.STATUS_DISABLED, dmcan.STATUS_ENABLED):
                raise Abort(f"motor reports {status_name(fb['status'])} at enable; not clearing it")
            if fb is not None and fb["status"] == dmcan.STATUS_ENABLED:
                break
        if fb is None or fb["status"] != dmcan.STATUS_ENABLED:
            raise Abort(f"motor did not report enabled (last feedback {fb})")
        self.baseline = fb["pos"]
        self.guard(fb)
        self.m.on_feedback = self.guard
        self.fb = fb
        self.t_next = time.monotonic()
        self.log("enabled", fb)

        self.zero_torque(0.3, "start (zero torque)")
        p0 = self.fb["pos"]
        self.ramp(p0, p0 + self.delta, "out")
        self.ramp(p0 + self.delta, p0, "back")
        self.zero_torque(0.3, "zero torque")


# shared with the gripper service
disable_confirmed = dmcan.disable_confirmed


def main(argv=None, bus_factory=dmcan.SocketCanBus, find_iface=dmcan.named_iface,
         iface_state=dmcan.iface_state) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("side", choices=sorted(dmcan.GRIPPERS))
    p.add_argument("--delta-rad", type=float, default=-0.5, help="negative opens")
    p.add_argument("--speed", type=float, default=0.5, help="rad/s")
    p.add_argument("--hold-s", type=float, default=0.5)
    p.add_argument("--kp", type=float, default=KP, help="Nm/rad")
    p.add_argument("--kd", type=float, default=KD, help="Nm*s/rad")
    p.add_argument("--max-torque", type=float, default=dmcan.TORQUE_CEILING_NM, help="Nm, at most 0.5")
    a = p.parse_args(argv)
    for name, val, lo, hi in (("--delta-rad", abs(a.delta_rad), 0.05, MAX_DELTA_RAD),
                              ("--speed", a.speed, 0.05, MAX_SPEED_RAD_S),
                              ("--hold-s", a.hold_s, 0.0, 5.0),
                              ("--kp", a.kp, 0.5, KP_MAX),
                              ("--kd", a.kd, 0.0, KD_MAX),
                              ("--max-torque", a.max_torque, 0.05, dmcan.TORQUE_CEILING_NM)):
        if not (math.isfinite(val) and lo <= val <= hi):
            print(f"{name} out of range [{lo}, {hi}]")
            sys.exit(2)

    def log(label, fb):
        print(f"  {label:<26} status {status_name(fb['status']):<9} pos {fb['pos']:+.3f} rad  "
              f"vel {fb['vel']:+.2f}  torque {fb['torque']:+.3f} Nm  T {fb['t_mos']}/{fb['t_rotor']} C", flush=True)

    budget = min(BUDGET_CAP_S, 3.0 + 2 * (abs(a.delta_rad) / a.speed + a.hold_s + SETTLE_EXTRA_S) + 1.0)
    Stop.reason = None
    Stop.deadline = time.monotonic() + budget
    for sig in STOP_SIGNALS:
        signal.signal(sig, _request_stop)
    signal.signal(signal.SIGALRM, _hard_exit)
    signal.alarm(int(budget) + 10)

    motion_completed = False
    confirmed = False
    motor = None
    bus = None
    controller = None
    try:
        try:
            dmcan.side_lock(a.side)  # the lock fd stays open until os._exit
        except dmcan.Busy as e:
            raise Abort(str(e))
        iface = find_iface(a.side)
        if iface is None:
            raise Abort(f"{a.side}: no interface (dongle unplugged or gs_usb not loaded)")
        problems = dmcan.ready_problems(iface_state(iface))
        if problems:
            raise Abort(f"{iface}: {', '.join(problems)}")
        print(f"[grippers] {a.side} on {iface}: delta {a.delta_rad:+.2f} rad at {a.speed} rad/s, "
              f"kp {a.kp} kd {a.kd}, torque <= {a.max_torque} Nm", flush=True)
        bus = bus_factory(iface)
        motor = dmcan.DamiaoMotor(bus)
        controller = Controller(motor, a.delta_rad, a.speed, a.hold_s, log, a.kp, a.kd, a.max_torque)
        controller.run()
        motion_completed = True
    except BaseException as e:
        try:
            print(f"ABORT: {type(e).__name__}: {e}", flush=True)
        except BaseException:
            pass
    finally:
        if motor is not None and controller is not None and controller.took_control:
            last_pos = controller.fb["pos"] if controller.fb else None
            confirmed = disable_confirmed(motor, last_pos)
        elif motor is not None:
            confirmed = True  # never sent ENABLE: nothing of ours to disable, and another controller is not ours to stop
        if bus is not None:
            try:
                bus.close()
            except BaseException:
                pass
        code = 0 if (motion_completed and confirmed) else (3 if motor is not None and not confirmed else 1)
        took = controller is not None and controller.took_control
        disable_note = ("CONFIRMED by motor feedback" if confirmed else "NOT confirmed") if took \
            else "not needed (no motor command was sent)"
        try:
            print(f"motion {'completed' if motion_completed else 'NOT completed'}; disable {disable_note}; "
                  f"exit {code}", flush=True)
        except BaseException:
            pass
        os._exit(code)


if __name__ == "__main__":
    main()
