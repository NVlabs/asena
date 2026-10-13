"""The YAM gripper's brain: states, homing and the calibration sweep, the width, the grasp
signal and the stop tiers — pure logic, no I/O, time passed in.

The service (gripper_server.py) owns the CAN bus and the sockets. Every 5 ms it asks `tick(now)`
what to do — send one torque (never more than the ceiling), enable, disable, read a register,
or nothing — does it, and feeds every motor sample back through `on_feedback(fb)`. Requests
arrive through `request(action, params, now)` and never block. Tests drive the same object with a
simulated gripper (tests/test_gripper_core.py).

Conventions (measured on both grippers): negative torque and negative motion OPEN; the
motor angle `theta` is unwrapped here (the wire position wraps at +-12.5 rad), and the width is
W_stroke - (theta - theta_open) * k with k = W_stroke / span in mm/rad.

    OFF ──home──▶ HOMING ──open stop──▶ READY ──close──▶ GRASPING ──stall──▶ HOLDING | EMPTY
     ▲                                    │  ◀──settle── MOVING ◀──open/width──┘         │
     │                                    └─calibrate─▶ CALIBRATING ──▶ READY           │
     └──── kill (confirmed disable) ◀── any ;  FAULT (latched, confirmed disable) ◀── any guard
    stop / halt: a motion in progress FREEZES (zero torque, damped: the jaws can be pushed open by
    hand); a HOLD keeps holding (never tighter, never dropped); release opens (tokenless).
"""

from __future__ import annotations

import math
import time
from collections import deque

import dmcan

LOOP_HZ = 200
PERIOD_S = 1.0 / LOOP_HZ
OPEN_SIGN = -1  # negative torque / negative theta = opening
P_WRAP = 2 * dmcan.P_MAX  # the wire position's period

KP, KD = 6.0, 0.08  # the gentle_move gains that tracked on both grippers
KD_IDLE = 0.02  # damping while idle or frozen (host-side torque, -KD_IDLE * vel)
KD_HOLD = 0.05
CEILING_NM = dmcan.TORQUE_CEILING_NM
#: the end-stop sweep's torque: enough to beat friction (0.2-0.4 Nm expected, bench-measured before
#: first use), low enough that the stop, not the mechanism, ends the travel
SWEEP_TORQUE_NM = 0.3
MOVE_TORQUE_NM = CEILING_NM
HOLD_TORQUE_NM = CEILING_NM  # the default squeeze; a request may ask for less, never more
LIGHT_HOLD_NM = 0.1  # EMPTY / LOST: keeps closed jaws closed, below friction on anything held
SPEED_RAD_S = 1.0  # sweep and moves: ~14 mm/s at the jaws
CLOSE_SPEED_RAD_S = 1.0
LEAD_MAX_RAD = 0.3  # a setpoint never runs further ahead of the jaws than this
#: Catching up after an obstruction must not run away. Two
#: rules: once the jaws move faster than commanded, the setpoint keeps at most CATCHUP_LEAD_RAD of
#: lead (a stall needs the full lead to saturate the torque; a moving jaw needs none); and above
#: GOV_START x the commanded speed nothing pushes in the direction of motion (the jaws coast —
#: never a reverse brake, which chattered at +-3 rad/s against a one-tick-late measurement)
CATCHUP_LEAD_RAD = 0.02
GOV_START = 1.2

FEEDBACK_MAX_AGE_S = 0.05
VEL_ABORT_RAD_S = 8.0
T_ROTOR_MAX_C = 80
STALL_VEL_RAD_S = 0.2
STALL_WINDOW_S = 0.3  # < STALL_DPOS_RAD over this = under ~0.07 rad/s: a creep is not a stop
STALL_DPOS_RAD = 0.02
STALL_TORQUE_FRAC = 0.9  # a stall counts only while the command pushes at >= 90 % of its limit
TRAVEL_CAP_RAD = 7.5  # no single sweep direction travels further
SWEEP_MARGIN_S = 2.0  # per-direction deadline = travel cap / speed + this
STROKE_MARGIN_RAD = 0.5  # homed: theta must stay within [open - m, open + span + m]
SETTLE_S = 0.15
SETTLE_TOL_RAD = 0.05
SETTLE_EXTRA_S = 1.5
BLOCKED_S = 0.5

SPAN_MIN_RAD, SPAN_MAX_RAD = 5.5, 7.2
SPAN_REPEAT_FRAC = 0.03
SPAN_PRIOR_RAD = 6.57  # I2RT linear_4310 (utils.py): the stroke in motor radians
W_STROKE_PRIOR_MM = 92.5  # the rail's travel (the YAM model: 2 x 46.25 mm)
W_CLOSED_PRIOR_MM = 2.0
EMPTY_MARGIN_MM = 4.0
LOST_DROP_MM = 5.0
FRICTION_PRIOR_NM = 0.25
SQUEEZE_S = 0.5  # calibration: close on nothing at the hold torque this long
DEADMAN_S = 3.0  # a motion (not a hold) freezes after this much client silence
REG_POLL_S = 0.2  # OFF: register telemetry rate

MOTION_STATES = ("HOMING", "CALIBRATING", "MOVING", "GRASPING", "RELEASING")
ENABLED_STATES = MOTION_STATES + ("READY", "HOLDING", "EMPTY", "FROZEN")
STATES = ("OFF",) + ENABLED_STATES + ("FAULT",)


def _fin(*vals) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


class Refused(Exception):
    """A request the core will not carry out; str() is the reason for the caller."""


class Calibration:
    """Where the stroke is, in motor radians, and how many millimetres a radian is."""

    def __init__(self, span_rad: float = SPAN_PRIOR_RAD, w_stroke_mm: float = W_STROKE_PRIOR_MM,
                 w_closed_at_hold_mm: float = W_CLOSED_PRIOR_MM, measured: bool = False,
                 sn=None, stroke_measured: bool = False):
        self.span_rad = float(span_rad)
        self.w_stroke_mm = float(w_stroke_mm)
        self.w_closed_at_hold_mm = float(w_closed_at_hold_mm)
        self.measured = bool(measured)
        self.stroke_measured = bool(stroke_measured)
        self.sn = sn

    @property
    def mm_per_rad(self) -> float:
        return self.w_stroke_mm / self.span_rad

    def as_dict(self) -> dict:
        return {"sn": self.sn, "span_rad": round(self.span_rad, 5),
                "w_stroke_mm": round(self.w_stroke_mm, 3),
                "w_closed_at_hold_mm": round(self.w_closed_at_hold_mm, 3),
                "mm_per_rad": round(self.mm_per_rad, 4), "measured": self.measured,
                "stroke_measured": self.stroke_measured}

    @classmethod
    def from_dict(cls, d: dict) -> Calibration:
        c = cls(d["span_rad"], d["w_stroke_mm"], d.get("w_closed_at_hold_mm", W_CLOSED_PRIOR_MM),
                bool(d.get("measured", False)), d.get("sn"), bool(d.get("stroke_measured", False)))
        if not (_fin(c.span_rad, c.w_stroke_mm, c.w_closed_at_hold_mm)
                and SPAN_MIN_RAD <= c.span_rad <= SPAN_MAX_RAD and 50.0 <= c.w_stroke_mm <= 120.0):
            raise ValueError(f"implausible calibration {d}")
        return c


class Stall:
    """Fresh-feedback stall: the jaws barely moved over STALL_WINDOW_S (position window), are
    slow now, and every sample in the window is fresh. Slow continuous motion is not a stall
    (the window catches it); a velocity that never drops never stalls (the deadline catches it)."""

    def __init__(self):
        self.win: deque = deque()

    def reset(self) -> None:
        self.win.clear()

    def add(self, t: float, theta: float) -> None:
        self.win.append((t, theta))
        while self.win and t - self.win[0][0] > STALL_WINDOW_S * 1.5:
            self.win.popleft()

    def stalled(self, now: float, vel: float) -> bool:
        if len(self.win) < 3 or abs(vel) >= STALL_VEL_RAD_S:
            return False
        if now - self.win[-1][0] > FEEDBACK_MAX_AGE_S:
            return False
        recent = [(t, th) for t, th in self.win if now - t <= STALL_WINDOW_S]
        if not recent or now - recent[0][0] < STALL_WINDOW_S * 0.9:
            return False  # not a full window of samples yet
        ths = [th for _, th in recent]
        return max(ths) - min(ths) < STALL_DPOS_RAD


class Job:
    """One motion. `torque(core, now)` returns the torque for this tick and may finish the job by
    calling core._finish / core._fault / core._freeze."""

    state = "MOVING"
    limit = MOVE_TORQUE_NM

    def __init__(self, now: float):
        self.t0 = now


def governed(tau: float, direction: int, speed: float, vel: float) -> float:
    """`tau` with no push along `direction` once the jaws move faster than GOV_START x speed
    that way: they coast (friction and damping slow them); nothing reverses."""
    if direction * vel > GOV_START * speed:
        return direction * min(direction * tau, 0.0)
    return tau


class Drive(Job):
    """A setpoint that ADVANCES at `speed` in `direction` and never leads the jaws by more than
    LEAD_MAX_RAD: in free travel the jaws move at `speed` (a pinch closes at ~14 mm/s, not at
    whatever the torque would reach); at a stop or on an object the lead caps, so the command
    saturates at `limit` and no more."""

    def __init__(self, now: float, theta0: float, direction: int, speed: float, limit: float):
        super().__init__(now)
        self.dir, self.speed, self.limit = direction, speed, limit
        self.sp = theta0
        self.t_last = now
        self.tau = 0.0

    def drive_torque(self, c: GripperCore, now: float, stop_at: float | None = None) -> float:
        """The torque this tick; the setpoint stops at `stop_at` (a move's target) if given."""
        dt = max(0.0, min(now - self.t_last, 4 * PERIOD_S))
        self.t_last = now
        th = c.theta
        self.sp += self.dir * self.speed * dt
        if stop_at is not None and self.dir * (self.sp - stop_at) > 0:
            self.sp = stop_at
        lead = LEAD_MAX_RAD if self.dir * c.vel <= self.speed else CATCHUP_LEAD_RAD
        if self.dir * (self.sp - th) > lead:
            self.sp = th + self.dir * lead
        v_des = self.dir * self.speed if stop_at is None or self.sp != stop_at else 0.0
        tau = KP * (self.sp - th) + KD * (v_des - c.vel)
        tau = governed(tau, self.dir, self.speed, c.vel)
        self.tau = max(-self.limit, min(self.limit, tau))
        return self.tau

    def saturated(self) -> bool:
        return self.dir * self.tau >= STALL_TORQUE_FRAC * self.limit


class Ramp(Drive):
    """A move to `target` (theta) at `speed`: the Drive setpoint, stopped at the target, tracked
    by a PD clipped at MOVE_TORQUE_NM. Settled at the target = done. The lead saturated with the
    jaws not advancing for BLOCKED_S = blocked, frozen. `open_only` (a release): never a closing
    torque, and "at least this open" counts as arrived."""

    def __init__(self, now: float, theta0: float, target: float, state: str = "MOVING",
                 speed: float = SPEED_RAD_S, then: str = "READY", why: str = "",
                 open_only: bool = False):
        super().__init__(now, theta0, 1 if target >= theta0 else -1, speed, MOVE_TORQUE_NM)
        self.state, self.target, self.then, self.why = state, target, then, why
        self.open_only = open_only
        self.deadline = now + abs(target - theta0) / speed + SETTLE_EXTRA_S + BLOCKED_S
        self.blocked_since = None
        self.settle_since = None

    def _at_target(self, th: float) -> bool:
        if self.open_only:
            return th <= self.target + SETTLE_TOL_RAD
        return abs(th - self.target) <= SETTLE_TOL_RAD

    def torque(self, c: GripperCore, now: float) -> float:
        th, vel = c.theta, c.vel
        if self._at_target(th) and abs(vel) < 1.0 and self.sp == self.target:
            self.settle_since = self.settle_since if self.settle_since is not None else now
            if now - self.settle_since >= SETTLE_S:
                c._finish(self.then, self.why or f"reached {c.width_text()}")
                return 0.0
        else:
            self.settle_since = None
        if now > self.deadline:
            c._freeze(f"did not reach the target (at {c.width_text()})")
            return 0.0
        if self.dir * (self.sp - th) >= LEAD_MAX_RAD - 1e-9 and self.dir * vel < 0.1:
            self.blocked_since = self.blocked_since if self.blocked_since is not None else now
            if now - self.blocked_since > BLOCKED_S:
                c._freeze(f"blocked at {c.width_text()}: the jaws stopped following the command")
                return 0.0
        else:
            self.blocked_since = None
        tau = self.drive_torque(c, now, stop_at=self.target)
        if self.open_only:
            tau = min(tau, 0.0)  # opening (negative) or nothing — a release never squeezes
        return tau


class Sweep(Drive):
    """Drive toward one end stop (direction -1 opens, +1 closes) at `limit` until a stall with the
    command saturated. Refuses: travel beyond TRAVEL_CAP_RAD, the per-direction deadline, a
    non-finite sample. `on_stop(core, theta, now)` receives the stop's angle."""

    def __init__(self, now: float, theta0: float, direction: int, limit: float, on_stop,
                 state: str = "HOMING"):
        super().__init__(now, theta0, direction, SPEED_RAD_S, limit)
        self.state, self.on_stop = state, on_stop
        self.p0 = theta0
        self.deadline = now + TRAVEL_CAP_RAD / SPEED_RAD_S + SWEEP_MARGIN_S

    def torque(self, c: GripperCore, now: float) -> float:
        th, vel = c.theta, c.vel
        if not _fin(th, vel):
            c._fault("non-finite position or velocity during the sweep")
            return 0.0
        if abs(th - self.p0) > TRAVEL_CAP_RAD:
            c._fault(f"travelled {th - self.p0:+.2f} rad without reaching a stop "
                     f"(cap {TRAVEL_CAP_RAD}): wrong direction or no stop")
            return 0.0
        if now > self.deadline:
            c._fault(f"no end stop within {self.deadline - self.t0:.1f} s "
                     f"(at {th - self.p0:+.2f} rad, vel {vel:+.2f}): moving, but never stopping")
            return 0.0
        if self.saturated() and c.stall.stalled(now, vel):
            self.on_stop(c, th, now)
            return 0.0
        return self.drive_torque(c, now)


class Squeeze(Job):
    """Calibration: close on nothing at the hold torque for SQUEEZE_S; record where the jaws end."""

    def __init__(self, now: float, on_done, state: str = "CALIBRATING"):
        super().__init__(now)
        self.state, self.on_done, self.limit = state, on_done, HOLD_TORQUE_NM

    def torque(self, c: GripperCore, now: float) -> float:
        if now - self.t0 >= SQUEEZE_S:
            self.on_done(c, c.theta, now)
            return 0.0
        return HOLD_TORQUE_NM - KD_HOLD * c.vel


class Close(Drive):
    """GRASPING: close at CLOSE_SPEED_RAD_S, the command capped at `hold`, until the jaws stall
    with the command saturated; then HOLDING (width above the empty threshold) or EMPTY."""

    state = "GRASPING"

    def __init__(self, now: float, theta0: float, hold: float, expect_mm=None):
        super().__init__(now, theta0, -OPEN_SIGN, CLOSE_SPEED_RAD_S, hold)
        self.hold, self.expect_mm = hold, expect_mm
        self.deadline = now + TRAVEL_CAP_RAD / CLOSE_SPEED_RAD_S + SWEEP_MARGIN_S

    def torque(self, c: GripperCore, now: float) -> float:
        if now > self.deadline:
            c._freeze(f"close did not stall within {self.deadline - self.t0:.1f} s "
                      f"(at {c.width_text()})")
            return 0.0
        if self.saturated() and c.stall.stalled(now, c.vel):
            c._classify(self.hold, self.expect_mm, now)
            return c._hold_torque(now)
        return self.drive_torque(c, now)


class GripperCore:
    def __init__(self, side: str, allow_motion: bool = False, calibration: Calibration | None = None,
                 on_calibrated=None):
        self.side = side
        self.allow_motion = bool(allow_motion)
        # the stored calibration is only a candidate until the motor's serial confirms it
        self.cal = Calibration()
        self.stored_cal = calibration
        self.on_calibrated = on_calibrated
        self.state = "OFF"
        self.reason = "not enabled"
        self.enabled = False
        self.homed = False
        self.theta_open = None
        self.frozen = False
        self.job: Job | None = None
        self.pending: str | None = None  # "enable" | "disable"
        self.after_enable = None  # the job factory to start once enabled
        self.after_disable_state = "OFF"
        self.fault_reason = None
        self.sn = None
        # feedback
        self.fb = None
        self.theta = None
        self.vel = 0.0
        self._raw_last = None
        self._turns = 0
        self.theta_enable = None
        self.stall = Stall()
        self.tau_cmd = 0.0
        self.limit_cmd = 0.0
        self.last_client_t = None
        self.last_reg_t = -1e9
        self.p_m = None
        self.events: list[dict] = []
        self._now = 0.0
        self.hold_nm = 0.0
        self.held_width_mm = None
        self.expect_mm = None
        self.calibrating: dict | None = None
        #: ordering across sockets: the drive stamps every stop tier and
        #: release (`seq`) and every motion it authorizes (`epoch`) on the Thor's monotonic clock,
        #: strictly ordered under its lock — so a restarted drive's stamps still come later. A
        #: motion authorized before the latest stop that has arrived is refused; a release that a
        #: newer stop superseded, or that already ran (a retry), is acknowledged, not re-run
        self.stop_seq = 0
        self._released: deque = deque(maxlen=64)
        #: this service's run: a motion authorized against an earlier run (it restarted since, and
        #: forgot its stops) is refused
        self.instance = time.monotonic_ns()

    # ---------------------------------------------------------------- feedback and guards
    def on_feedback(self, fb: dict) -> None:
        """Every MIT sample the motor sends. Unwraps the position; runs the guards while enabled.
        Never raises: a violation latches a FAULT that the next tick acts on."""
        raw = fb.get("pos")
        if not _fin(raw, fb.get("vel")):
            self._fault("non-finite feedback")
            return
        if self._raw_last is not None:
            d = raw - self._raw_last
            if d > P_WRAP / 2:
                self._turns -= 1
            elif d < -P_WRAP / 2:
                self._turns += 1
        self._raw_last = raw
        self.fb = fb
        self.theta = raw + self._turns * P_WRAP
        self.vel = fb["vel"]
        self.stall.add(fb["t"], self.theta)
        if not self.enabled or self.state == "FAULT":
            return
        status = fb["status"]
        if status != dmcan.STATUS_ENABLED:
            self._fault(f"motor reports {dmcan.STATUS_NAMES.get(status, hex(status))}")
        elif abs(fb["vel"]) > VEL_ABORT_RAD_S:
            self._fault(f"velocity {fb['vel']:+.2f} rad/s beyond {VEL_ABORT_RAD_S}")
        elif fb.get("t_rotor", 0) >= T_ROTOR_MAX_C:
            self._fault(f"rotor at {fb['t_rotor']} C (limit {T_ROTOR_MAX_C})")
        elif (self.homed and self.state != "CALIBRATING"
              and not (self.theta_open - STROKE_MARGIN_RAD <= self.theta
                       <= self.theta_open + self.stroke_max_rad() + STROKE_MARGIN_RAD)):
            self._fault(f"position {self.theta - self.theta_open:+.2f} rad from the open stop is "
                        f"outside the stroke (0..{self.stroke_max_rad():.2f}): home or calibration "
                        "wrong")
        elif (not self.homed and self.theta_enable is not None
              and abs(self.theta - self.theta_enable) > TRAVEL_CAP_RAD + STROKE_MARGIN_RAD):
            self._fault("travelled beyond the stroke before homing")

    def stroke_max_rad(self) -> float:
        """The farthest the closed stop can be from the open one: the measured span, or while
        uncalibrated the largest span a calibration would accept."""
        return self.cal.span_rad if self.cal.measured else SPAN_MAX_RAD

    # ---------------------------------------------------------------- the width
    def width_mm(self):
        if not self.homed or self.theta is None:
            return None
        return self.cal.w_stroke_mm - (self.theta - self.theta_open) * self.cal.mm_per_rad

    def width_text(self) -> str:
        w = self.width_mm()
        return f"{w:.0f} mm" if w is not None else "an unknown width (not homed)"

    def empty_below_mm(self) -> float:
        return self.cal.w_closed_at_hold_mm + EMPTY_MARGIN_MM

    def theta_at(self, width_mm: float) -> float:
        return self.theta_open + (self.cal.w_stroke_mm - width_mm) / self.cal.mm_per_rad

    def force_est_n(self):
        """The squeeze on a held object: (tau - friction) x 1000 / k (N), friction a prior until
        the bench measures it; None unless holding."""
        if self.state != "HOLDING":
            return None
        return round(max(0.0, self.hold_nm - FRICTION_PRIOR_NM) * 1000.0 / self.cal.mm_per_rad, 1)

    # ---------------------------------------------------------------- transitions
    def _event(self, now: float, event: str, **detail) -> None:
        self.events.append({"t": round(now, 3), "side": self.side, "event": event, **detail})

    def _set(self, state: str, reason: str, now: float | None = None) -> None:
        if state != self.state and now is not None:
            self._event(now, "state", **{"from": self.state, "to": state, "reason": reason})
        self.state, self.reason = state, reason

    def _finish(self, state: str, reason: str) -> None:
        self.job = None
        self.stall.reset()
        self._set(state, reason, self._now)

    def _freeze(self, reason: str) -> None:
        self.job = None
        self.frozen = True
        self._set("FROZEN", reason, self._now)

    def _fault(self, reason: str) -> None:
        if self.state == "FAULT" and self.pending != "disable":
            return
        self.job = None
        self.fault_reason = reason
        self.homed = False
        self.after_enable = None
        self._set("FAULT", reason, getattr(self, "_now", None))
        self.pending = "disable" if self.enabled else None
        self.after_disable_state = "FAULT"

    def _classify(self, hold: float, expect_mm, now: float) -> None:
        w = self.width_mm()
        self.job = None
        self.hold_nm = hold
        self.expect_mm = expect_mm
        if w is not None and w > self.empty_below_mm():
            self.held_width_mm = w
            note = f"holding {w:.0f} mm at {hold:.2f} Nm"
            if expect_mm is not None:
                note += f" (expected ~{expect_mm:.0f} mm)"
            self._set("HOLDING", note, now)
        else:
            self.held_width_mm = None
            self._set("EMPTY", f"closed to {self.width_text()}: nothing between the jaws", now)

    def _hold_torque(self, now: float) -> float:
        if self.state == "HOLDING":
            w = self.width_mm()
            if w is not None and (w < self.held_width_mm - LOST_DROP_MM or w <= self.empty_below_mm()):
                self._event(now, "lost", width_mm=round(w, 1), held_mm=round(self.held_width_mm, 1))
                self.held_width_mm = None
                self._set("EMPTY", f"LOST: the jaws closed from the held width to {w:.0f} mm — the "
                                   "object slipped or was pulled out; holding the jaws closed", now)
                return LIGHT_HOLD_NM - KD_HOLD * self.vel
            return self.hold_nm - KD_HOLD * self.vel
        return LIGHT_HOLD_NM - KD_HOLD * self.vel  # EMPTY

    # ---------------------------------------------------------------- the service's side
    def tick(self, now: float):
        """What the service does this tick: ("torque", tau, limit) | ("enable",) | ("disable",) |
        ("read_registers",) | ("none",)."""
        self._now = now
        if self.pending == "disable":
            return ("disable",)
        if self.pending == "enable":
            return ("enable",)
        if not self.enabled:
            if now - self.last_reg_t >= REG_POLL_S:
                self.last_reg_t = now
                return ("read_registers",)
            return ("none",)
        if self.fb is None or now - self.fb["t"] > FEEDBACK_MAX_AGE_S:
            age = "none" if self.fb is None else f"{now - self.fb['t']:.3f} s old"
            self._fault(f"feedback lost ({age}): not commanding from stale state")
            return ("disable",)
        if (self.state in MOTION_STATES and self.last_client_t is not None
                and now - self.last_client_t > DEADMAN_S):
            self._freeze(f"client silent {now - self.last_client_t:.1f} s during a motion")
        tau, limit = 0.0, CEILING_NM
        job = self.job
        if job is not None:
            tau = job.torque(self, now)
            limit = job.limit
            if self.pending == "disable":  # the job faulted: nothing more goes out as torque
                return ("disable",)
        if self.state in ("HOLDING", "EMPTY") and self.job is None:
            tau = self._hold_torque(now)
            limit = self.hold_nm if self.state == "HOLDING" else LIGHT_HOLD_NM
        elif self.state in ("READY", "FROZEN"):
            tau, limit = -KD_IDLE * self.vel, CEILING_NM
        elif self.state == "FAULT":
            return ("disable",) if self.pending == "disable" else ("none",)
        limit = min(limit, CEILING_NM)
        self.tau_cmd = max(-limit, min(limit, tau if _fin(tau) else 0.0))
        self.limit_cmd = limit
        return ("torque", self.tau_cmd, limit)

    def enabled_ok(self, fb: dict, sn, now: float) -> None:
        """The service enabled the motor (encoding and watchdog checked, status enabled)."""
        self._now = now
        self.pending = None
        self.enabled = True
        self._raw_last = None
        self._turns = 0
        self.on_feedback(fb)
        self.theta_enable = self.theta
        self.stall.reset()
        self.sn = sn
        if self.stored_cal is not None and sn is not None and self.stored_cal.sn == sn:
            self.cal = self.stored_cal
        else:
            if not (self.cal.measured and sn is not None and self.cal.sn == sn):
                self.cal = Calibration()
            if self.stored_cal is not None:
                self._event(now, "calibration_mismatch", file_sn=self.stored_cal.sn, motor_sn=sn)
        self._set("READY", "enabled", now)
        start, self.after_enable = self.after_enable, None
        if start is not None:
            start(now)

    def enable_failed(self, why: str, now: float, fault: bool = False) -> None:
        """The enable did not happen. `fault` = the motor reported a fault: that latches (a
        person resets it); anything else leaves it OFF with the reason."""
        self._now = now
        self.pending = None
        self.after_enable = None
        if fault:
            self.fault_reason = f"at enable: {why}"
            self._set("FAULT", self.fault_reason, now)
        else:
            self._set("OFF", f"enable refused: {why}", now)

    def disabled(self, confirmed: bool, now: float) -> None:
        self._now = now
        self.pending = None
        self.enabled = False
        self.job = None
        self.homed = False  # the angle is only tracked while enabled: re-home after any disable
        self.frozen = False
        self.hold_nm = 0.0
        target = self.after_disable_state
        note = "disable confirmed" if confirmed else "disable NOT confirmed (the motor watchdog releases it)"
        if target == "FAULT":
            self._set("FAULT", f"{self.fault_reason} — {note}", now)
        else:
            self._set("OFF", f"{self.reason} — {note}", now)
        self.after_disable_state = "OFF"

    def registers(self, p_m, now: float) -> None:
        self.p_m = p_m if _fin(p_m) else None

    # ---------------------------------------------------------------- requests
    def request(self, action: str, p: dict, now: float) -> dict:
        self._now = now
        self.last_client_t = now
        try:
            out = self._request(action, p or {}, now)
        except Refused as e:
            return {"status": "refused", "reason": str(e), "state": self.state}
        return {"status": "ok", "state": self.state, **(out or {})}

    def _need_motion(self) -> None:
        if not self.allow_motion:
            raise Refused("telemetry-only service (started without --allow-motion): the jaws are "
                          "not driven")
        if self.state == "FAULT":
            raise Refused(f"FAULT: {self.fault_reason} — a person resets it (reset), then home")

    def _start(self, now: float, factory) -> None:
        """Run `factory(now)` now if enabled, else enable first."""
        self.frozen = False
        if self.enabled:
            factory(now)
        else:
            self.after_enable = factory
            self.after_disable_state = "OFF"
            self.pending = "enable"
            self._set("OFF", "enabling", now)

    def _begin(self, job: Job, reason: str, now: float) -> None:
        self.job = job
        self.stall.reset()
        self._set(job.state, reason, now)

    def _home_job(self, now: float, state: str = "HOMING", then=None) -> None:
        def at_open(c: GripperCore, th: float, t: float) -> None:
            c.theta_open = th
            c.homed = True
            c._event(t, "homed", theta_open=round(th, 4))
            if then is not None:
                then(c, t)
            else:
                c._finish("READY", "homed at the open stop")

        self._begin(Sweep(now, self.theta, OPEN_SIGN, SWEEP_TORQUE_NM, at_open, state), "homing", now)

    def _request(self, action: str, p: dict, now: float):
        if action == "ping":
            return {}
        if action == "get_state":
            return {"snapshot": self.snapshot(now)}
        seq = p.get("seq")
        if action == "release" and isinstance(seq, int) and (seq < self.stop_seq
                                                             or seq in self._released):
            return {"superseded": True,
                    "note": "a newer stop or command came after this release, or it already ran"}
        if action in ("stop", "halt", "kill", "release") and isinstance(seq, int):
            # halt, stop and kill always act (they only ever take motion away)
            self.stop_seq = max(self.stop_seq, seq)
            if action == "release":
                self._released.append(seq)
        if action in ("stop", "halt"):
            if self.state in MOTION_STATES:
                self._freeze(f"{action}: the motion was stopped; jaws damped, not holding")
            elif self.state == "HOLDING":
                self.frozen = True  # keeps holding; never tighter
            if self.pending == "enable":
                self.pending, self.after_enable = None, None
                self._set("OFF", f"{action} before the motor was enabled", now)
            return {"tier": "freeze"}
        if action == "kill":
            self.job = None
            self.after_enable = None
            if self.enabled or self.pending == "enable":
                if self.pending == "enable":
                    self.pending = None
                    self._set("OFF", "kill", now)
                    return {"tier": "limp"}
                self.pending = "disable"
                self.after_disable_state = "FAULT" if self.state == "FAULT" else "OFF"
                self.reason = "kill"
            return {"tier": "limp"}
        if action == "release":
            if self.pending == "enable":  # a close waiting on the enable never starts
                self.pending, self.after_enable = None, None
                self._set("OFF", "release before the motor was enabled", now)
            if self.state == "FAULT" or not self.enabled:
                return {"note": "the motor is not enabled: the jaws are already limp"}
            if not self.allow_motion:
                raise Refused("telemetry-only service: nothing to release")
            self.frozen = False
            if self.homed:
                target = self.theta_at(self.cal.w_stroke_mm - 1.0)
                if self.theta <= target + SETTLE_TOL_RAD:
                    # already at least that open: nothing to do — never a closing correction
                    self.job = None
                    self._set("READY", "released: the jaws are open", now)
                    return {}
                self._begin(Ramp(now, self.theta, target, "RELEASING", then="READY",
                                 why="released: jaws open", open_only=True), "releasing", now)
            else:
                self._home_job(now, "RELEASING")
            return {}
        if action == "reset":
            if self.state != "FAULT":
                raise Refused(f"nothing to reset (state {self.state})")
            if self.pending == "disable":
                raise Refused("the disable is still in progress")
            self.fault_reason = None
            self._set("OFF", "reset by a person", now)
            return {}
        # ---- motion
        inst = p.get("instance")
        if inst is not None and inst != self.instance:
            raise Refused("the gripper service restarted after this motion was authorized: ask "
                          "again")
        epoch = p.get("epoch")
        if isinstance(epoch, int) and epoch < self.stop_seq:
            raise Refused(f"stale: a stop (seq {self.stop_seq}) arrived after this motion was "
                          f"authorized (epoch {epoch})")
        self._need_motion()
        if self.pending is not None:
            raise Refused(f"busy: {self.pending} in progress")
        if self.state in MOTION_STATES:
            raise Refused(f"busy: {self.state.lower()}")
        if action == "home":
            if self.state == "HOLDING":
                raise Refused("holding something: release first")
            self._start(now, lambda t: self._home_job(t))
            return {}
        if action == "calibrate":
            if p.get("confirm_clear") is not True:
                raise Refused("calibration sweeps both jaws end to end: pass confirm_clear=true once "
                              "you have checked nothing is between or around them")
            if self.state == "HOLDING":
                raise Refused("holding something: release first")
            w_stroke = p.get("w_stroke_mm")
            if w_stroke is not None and not (_fin(w_stroke) and 50.0 <= w_stroke <= 120.0):
                raise Refused("w_stroke_mm (callipers, fully open) must be 50..120")
            self._start(now, lambda t: self._calibrate(t, w_stroke))
            return {}
        if not self.enabled or not self.homed:
            raise Refused("not homed: home first (it opens the jaws to the open stop)")
        if action == "open":
            w = p.get("width_mm")
            w = self.cal.w_stroke_mm - 1.0 if w is None else w
            lo, hi = self.cal.w_closed_at_hold_mm + 1.0, self.cal.w_stroke_mm - 1.0
            if not _fin(w) or not lo <= w <= hi:
                raise Refused(f"width_mm must be {lo:.0f}..{hi:.0f}")
            cur = self.width_mm()
            if self.state == "HOLDING" and w < cur:
                raise Refused("holding: an open that closes further would squeeze harder; use close")
            state = "RELEASING" if self.state == "HOLDING" else "MOVING"
            self.frozen = False
            target = self.theta_at(w)
            self._begin(Ramp(now, self.theta, target, state, then="READY",
                             open_only=state == "RELEASING" or target < self.theta),
                        f"to {w:.0f} mm", now)
            return {}
        if action == "close":
            hold = p.get("hold_nm", HOLD_TORQUE_NM)
            if not _fin(hold) or not 0.05 <= hold <= CEILING_NM:
                raise Refused(f"hold_nm must be 0.05..{CEILING_NM}")
            if self.state == "HOLDING":
                raise Refused("already holding")
            expect = p.get("expect_width_mm")
            if expect is not None and not _fin(expect):
                raise Refused("expect_width_mm must be a number")
            self.frozen = False
            self._begin(Close(now, self.theta, float(hold), expect), f"closing at {hold:.2f} Nm", now)
            return {}
        raise Refused(f"unknown action {action!r}")

    # ---------------------------------------------------------------- calibration
    def _calibrate(self, now: float, w_stroke) -> None:
        self.calibrating = {"w_stroke_mm": w_stroke, "t0": now}

        def at_open(c: GripperCore, th: float, t: float) -> None:
            c.calibrating["theta_open"] = th
            c.theta_open, c.homed = th, True
            c._event(t, "calibration_open", theta=round(th, 4))
            c._begin(Sweep(t, th, -OPEN_SIGN, SWEEP_TORQUE_NM, at_closed, "CALIBRATING"),
                     "calibrating: to the closed stop", t)

        def at_closed(c: GripperCore, th: float, t: float) -> None:
            c.calibrating["theta_closed"] = th
            c._event(t, "calibration_closed", theta=round(th, 4))
            why, fatal = c._calibration_problem()
            if why is not None:
                # checked BEFORE any squeeze: something between the jaws is not clamped harder.
                # The open reference is not trusted either (friction may have faked it).
                c.calibrating["refused"] = why
                c._event(t, "calibration_refused", reason=why)
                c.homed = False
                if fatal:
                    c._fault(f"calibration: {why}")
                else:
                    c._freeze(f"calibration REFUSED: {why} — not homed; release opens the jaws")
                return
            c._begin(Squeeze(t, squeezed), "calibrating: squeeze on nothing", t)

        def squeezed(c: GripperCore, th: float, t: float) -> None:
            c.calibrating["theta_squeezed"] = th
            c.calibrating["refused"] = None
            c._commit_calibration(t)
            back = c.theta_at(c.cal.w_stroke_mm - 1.0)
            c._begin(Ramp(t, th, back, "CALIBRATING", then="READY", why="calibrated"),
                     "calibrating: reopening", t)

        self._home_job(now, "CALIBRATING", then=lambda c, t: at_open(c, c.theta, t))

    def _calibration_problem(self) -> tuple[str | None, bool]:
        """(why, fatal): why the sweep is not a calibration, or None; fatal = a fault, not a
        refusal (the motor turns the other way: every PD loop here would run away)."""
        k = self.calibrating
        span = k["theta_closed"] - k["theta_open"]
        if not _fin(span):
            return "non-finite span", True
        if abs(span) < SPAN_MIN_RAD:
            return (f"span {span:+.3f} rad is shorter than {SPAN_MIN_RAD}: something between the "
                    "jaws, a stop missed, or friction beat the sweep torque"), False
        if span < 0:
            return (f"the closed stop is on the open side ({span:+.3f} rad): the motor turns the "
                    "other way — wrong direction"), True
        if span > SPAN_MAX_RAD:
            return f"span {span:.3f} rad is longer than {SPAN_MAX_RAD}: a stop was missed", False
        base = self.cal  # only this motor's validated calibration is a baseline
        if base.measured and base.sn is not None and base.sn == self.sn \
                and abs(span - base.span_rad) > SPAN_REPEAT_FRAC * base.span_rad:
            return (f"span {span:.3f} rad differs from the stored {base.span_rad:.3f} "
                    f"by more than {SPAN_REPEAT_FRAC:.0%}"), False
        return None, False

    def _commit_calibration(self, now: float) -> None:
        k = self.calibrating
        span = k["theta_closed"] - k["theta_open"]
        w_stroke = k["w_stroke_mm"] if k["w_stroke_mm"] is not None else self.cal.w_stroke_mm
        mm_per_rad = w_stroke / span
        w_closed = max(0.0, w_stroke - (k["theta_squeezed"] - k["theta_open"]) * mm_per_rad)
        self.cal = Calibration(span, w_stroke, w_closed, measured=True, sn=self.sn,
                               stroke_measured=k["w_stroke_mm"] is not None)
        self._event(now, "calibrated", **self.cal.as_dict())
        if self.sn is None:
            # no serial, no key: it serves this session and is never stored for another motor
            self._event(now, "calibration_not_saved", reason="the motor serial was unreadable")
            return
        self.stored_cal = self.cal
        if self.on_calibrated is not None:
            self.on_calibrated(self.cal)

    # ---------------------------------------------------------------- telemetry
    def snapshot(self, now: float) -> dict:
        w = self.width_mm()
        fb = self.fb or {}
        return {
            "side": self.side, "state": self.state, "reason": self.reason,
            "enabled": self.enabled, "homed": self.homed, "frozen": self.frozen,
            "allow_motion": self.allow_motion,
            "width_mm": None if w is None else round(w, 1),
            "held_width_mm": None if self.held_width_mm is None else round(self.held_width_mm, 1),
            "expect_mm": self.expect_mm,
            "force_est_n": self.force_est_n(),
            "hold_nm": round(self.hold_nm, 3),
            "tau_cmd": round(self.tau_cmd, 3),
            "tau_fb": None if not fb else round(fb.get("torque", 0.0), 3),
            "vel": None if not fb else round(self.vel, 3),
            "theta": None if self.theta is None else round(self.theta, 4),
            "t_mos": fb.get("t_mos"), "t_rotor": fb.get("t_rotor"),
            "feedback_age_s": None if not fb else round(now - fb["t"], 3),
            "p_m": self.p_m,
            "fault": self.fault_reason,
            "calibration": self.cal.as_dict(),
            "sn": self.sn,
            "instance": self.instance,
        }
