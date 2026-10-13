"""The YAM gripper's core — states, homing and the calibration sweep, the grasp signal,
the stop tiers — against a simulated gripper with end stops, Coulomb friction, a compliant object,
a wrapping encoder and injected faults. Every run asserts the torque never exceeds its limit."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))
import dmcan  # noqa: E402
import gripper_core as gc  # noqa: E402

DT = gc.PERIOD_S
SN = 0x1234ABCD


class Plant:
    """The gripper: theta in true motor radians, the open stop at `open_at`, the closed stop
    `span` further. Net torque beyond friction drives it toward `gain` rad/s per Nm, with a `lag_s`
    velocity lag (the rotor's inertia); an object of
    `obj_mm` pushes back with `k_obj` Nm/rad once the jaws reach it. `sign` = -1 mounts the motor
    backwards."""

    def __init__(
        self,
        open_at=-3.0,
        span=6.6,
        w_mm=92.5,
        start=None,
        friction=0.1,
        gain=8.0,
        obj_mm=None,
        k_obj=5.0,
        sign=1,
        stops=True,
        lag_s=0.01,
    ):
        self.open_at, self.span, self.w_mm = open_at, span, w_mm
        self.theta = open_at + span / 2 if start is None else start
        self.vel = 0.0
        self.friction, self.gain, self.obj_mm, self.k_obj = friction, gain, obj_mm, k_obj
        self.sign, self.stops, self.lag_s = sign, stops, lag_s
        self.enabled = False
        self.tau = 0.0
        self.status_override = None
        self.vel_override = None
        self.t_rotor = 30
        self.nan = False
        self.vibrate = False
        self.extra_friction = 0.0  # a hand or an edge holding the jaws for a while

    @property
    def k(self):  # mm per rad
        return self.w_mm / self.span

    def width(self):
        return self.w_mm - (self.theta - self.open_at) * self.k

    def step(self, tau, dt):
        self.tau = tau
        if not self.enabled:
            self.vel = 0.0
            return
        net = self.sign * tau
        if self.obj_mm is not None:
            contact = self.open_at + (self.w_mm - self.obj_mm) / self.k
            if self.theta > contact:
                net -= self.k_obj * (self.theta - contact)
        friction = self.friction + self.extra_friction
        if abs(net) <= friction:
            target = 0.0
        else:
            target = (net - math.copysign(friction, net)) * self.gain
        self.vel += (target - self.vel) * min(1.0, dt / self.lag_s)
        self.theta += self.vel * dt
        if self.stops:
            lo, hi = self.open_at, self.open_at + self.span
            if self.theta < lo or self.theta > hi:
                self.theta = min(max(self.theta, lo), hi)
                self.vel = 0.0

    def fb(self, t):
        raw = ((self.theta + dmcan.P_MAX) % (2 * dmcan.P_MAX)) - dmcan.P_MAX
        vel = self.vel
        if self.vibrate:
            vel = 1.0 if int(t / DT) % 2 else -1.0
            raw += 0.004 if int(t / DT) % 2 else -0.004
        if self.vel_override is not None:
            vel = self.vel_override
        status = dmcan.STATUS_ENABLED if self.enabled else dmcan.STATUS_DISABLED
        if self.status_override is not None:
            status = self.status_override
        return {
            "status": status,
            "pos": float("nan") if self.nan else raw,
            "vel": vel,
            "torque": self.tau,
            "t_mos": 30,
            "t_rotor": self.t_rotor,
            "t": t,
        }


class Sim:
    """Runs a core against a plant the way the service would, tick by tick, on a simulated clock."""

    def __init__(self, plant=None, allow_motion=True, cal=None, on_cal=None):
        self.p = plant or Plant()
        self.c = gc.GripperCore(
            "right", allow_motion=allow_motion, calibration=cal, on_calibrated=on_cal
        )
        self.t = 100.0
        self.max_abs_tau = 0.0
        self.over_limit = []
        self.enables = 0
        self.disables = 0
        self.confirm_disable = True
        self.enable_fails = None
        self.enable_fault = False
        self.max_open_vel = 0.0
        self.max_release_tau = -1.0
        self.fast_run = 0  # consecutive ticks moving faster than 1.5x the commanded speed
        self.max_fast_run = 0
        self.fast_travel = 0.0  # radians covered while faster than that
        self.feedback = True
        self.max_close_vel = 0.0
        self.states = []
        self.client_alive = True  # a live commander pings every second, as the drive's link does
        self._last_ping = self.t

    def req(self, action, **p):
        return self.c.request(action, p, self.t)

    def step(self):
        if self.client_alive and self.t - self._last_ping >= 1.0:
            self._last_ping = self.t
            self.c.request("ping", {}, self.t)
        cmd = self.c.tick(self.t)
        kind = cmd[0]
        if kind == "torque":
            tau, limit = cmd[1], cmd[2]
            self.max_abs_tau = max(self.max_abs_tau, abs(tau))
            if abs(tau) > min(limit, dmcan.TORQUE_CEILING_NM) + 1e-9:
                self.over_limit.append((self.t, tau, limit))
            self.p.step(tau, DT)
            if self.c.state == "GRASPING":
                self.max_close_vel = max(self.max_close_vel, self.p.vel)
            if self.c.state in ("MOVING", "RELEASING"):
                self.max_open_vel = max(self.max_open_vel, abs(self.p.vel))
            if abs(self.p.vel) > 1.5 * gc.SPEED_RAD_S:
                self.fast_run += 1
                self.fast_travel += abs(self.p.vel) * DT
                self.max_fast_run = max(self.max_fast_run, self.fast_run)
            else:
                self.fast_run = 0
            if self.c.state == "RELEASING":
                self.max_release_tau = max(self.max_release_tau, tau)
            self.t += DT
            if self.feedback:
                self.c.on_feedback(self.p.fb(self.t))
        elif kind == "enable":
            self.enables += 1
            if self.enable_fails:
                self.c.enable_failed(self.enable_fails, self.t, fault=self.enable_fault)
            else:
                self.p.enabled = True
                self.c.enabled_ok(self.p.fb(self.t), SN, self.t)
            self.t += DT
        elif kind == "disable":
            self.disables += 1
            self.p.enabled = False
            self.c.disabled(self.confirm_disable, self.t)
            self.t += DT
        elif kind == "read_registers":
            self.c.registers(self.p.theta, self.t)
            self.t += DT
        else:
            self.t += DT
        if not self.states or self.states[-1] != self.c.state:
            self.states.append(self.c.state)

    def run(self, seconds, until=None):
        end = self.t + seconds
        while self.t < end:
            self.step()
            if until is not None and until(self.c):
                return True
        return False

    def settle(self, state, seconds=20.0):
        ok = self.run(seconds, until=lambda c: c.state == state and c.job is None)
        assert ok, (self.c.state, self.c.reason, self.states)
        return self.c

    def homed(self, plant=None):
        assert self.req("home")["status"] == "ok"
        self.settle("READY")
        assert self.c.homed
        return self


@pytest.fixture(autouse=True)
def _torque_never_exceeds_its_limit(request):
    sims = []
    orig = Sim.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        sims.append(self)

    Sim.__init__ = init
    yield
    Sim.__init__ = orig
    for s in sims:
        assert not s.over_limit, s.over_limit[:3]
        assert s.max_abs_tau <= dmcan.TORQUE_CEILING_NM + 1e-9


# ---- authority


def test_a_telemetry_only_service_refuses_every_motion_and_answers_the_rest():
    s = Sim(allow_motion=False)
    for action in ("home", "open", "close"):
        r = s.req(action)
        assert r["status"] == "refused" and "telemetry-only" in r["reason"], action
    for action in ("get_state", "ping", "stop", "halt", "kill", "release"):
        assert s.req(action)["status"] == "ok", action
    s.run(1.0)
    assert s.enables == 0 and s.c.state == "OFF" and s.max_abs_tau == 0.0


def test_motion_before_homing_is_refused():
    s = Sim()
    for action in ("open", "close"):
        r = s.req(action)
        assert r["status"] == "refused" and "not homed" in r["reason"]


# ---- homing


@pytest.mark.parametrize("start", [None, -3.0, 3.5])  # mid-stroke, at the open stop, near closed
def test_home_finds_the_open_stop_from_anywhere(start):
    p = Plant(start=start)
    s = Sim(p).homed()
    assert s.c.theta_open == pytest.approx(p.open_at, abs=0.03)
    assert s.c.width_mm() == pytest.approx(gc.W_STROKE_PRIOR_MM, abs=1.0)
    assert s.enables == 1 and s.c.state == "READY"


def test_a_slow_creep_is_not_taken_for_the_stop():
    """Another gripper service's calibration took 1 rad/s of continuous motion for a hard stop."""
    p = Plant(start=-3.0 + 0.5, gain=0.5)  # (0.3 - 0.1) * 0.5 = 0.1 rad/s
    s = Sim(p).homed()
    assert s.c.theta_open == pytest.approx(p.open_at, abs=0.03)


def test_a_velocity_that_never_drops_ends_at_the_deadline_not_in_a_false_stop():
    p = Plant(start=-3.0)
    s = Sim(p)
    p.vibrate = True
    s.req("home")
    s.run(
        gc.TRAVEL_CAP_RAD / gc.SPEED_RAD_S + gc.SWEEP_MARGIN_S + 1.0,
        until=lambda c: c.state == "FAULT",
    )
    assert s.c.state == "FAULT" and "never stopping" in s.c.fault_reason and not s.c.homed


def test_no_stop_at_all_is_a_travel_cap_fault():
    s = Sim(Plant(stops=False, friction=0.0))
    s.req("home")
    s.run(15.0, until=lambda c: c.state == "FAULT")
    assert "without reaching a stop" in s.c.fault_reason
    s.run(0.1)
    assert s.disables == 1 and not s.p.enabled


def test_the_stroke_straddling_the_encoder_wrap_is_unwrapped():
    p = Plant(open_at=10.0, span=6.6)  # the stroke runs through +12.5 -> -12.5
    s = Sim(p).homed()
    assert s.c.width_mm() == pytest.approx(92.5, abs=1.0)
    s.req("close")
    s.settle("EMPTY")
    # the core's unwrapped frame may sit whole encoder turns from the plant's; only the width counts
    turns = (s.c.theta - p.theta) / (2 * dmcan.P_MAX)
    assert p.theta > 12.5 and abs(turns - round(turns)) < 1e-3
    assert s.c.width_mm() == pytest.approx(p.width(), abs=0.5) and s.c.width_mm() < 8.0


# ---- the calibration sweep


def _calibrate(s, **p):
    r = s.req("calibrate", confirm_clear=True, **p)
    assert r["status"] == "ok", r
    s.settle("READY", 40.0)
    return s.c


def test_calibration_needs_the_person_to_confirm_the_jaws_are_clear():
    r = Sim().req("calibrate")
    assert r["status"] == "refused" and "confirm_clear" in r["reason"]


def test_a_full_sweep_measures_the_span_and_stores_it_by_serial():
    saved = []
    p = Plant(span=6.3)
    s = Sim(p, on_cal=saved.append)
    c = _calibrate(s, w_stroke_mm=91.0)
    assert c.cal.measured and c.cal.span_rad == pytest.approx(6.3, abs=0.05)
    assert c.cal.w_stroke_mm == 91.0 and c.cal.stroke_measured and c.cal.sn == SN
    assert 0.0 <= c.cal.w_closed_at_hold_mm < 3.0
    assert saved and saved[0].as_dict()["sn"] == SN
    assert c.width_mm() > 85.0  # reopened
    assert "calibrated" in c.reason


@pytest.mark.parametrize(
    "plant, why, end",
    [
        (Plant(obj_mm=40.0, k_obj=50.0), "shorter than", "FROZEN"),  # something between the jaws
        (Plant(sign=-1), "wrong direction", "FAULT"),  # the motor turns the other way
        (Plant(friction=0.35), "shorter than", "FROZEN"),  # friction beats the sweep torque
    ],
)
def test_a_bad_sweep_is_refused_before_any_squeeze_and_nothing_is_committed(plant, why, end):
    saved = []
    s = Sim(plant, on_cal=saved.append)
    s.req("calibrate", confirm_clear=True)
    s.run(
        40.0,
        until=lambda c: (
            c.calibrating is not None
            and c.calibrating.get("refused")
            and c.job is None
            and c.pending is None
        ),
    )
    assert saved == [] and not s.c.cal.measured and not s.c.homed
    assert why in s.c.calibrating["refused"] and s.c.state == end, s.c.calibrating
    assert "theta_squeezed" not in s.c.calibrating  # never squeezed what was in the way
    if end == "FROZEN":
        assert abs(s.c.tau_cmd) <= gc.KD_IDLE * 2  # the jaws are left un-clamped
    else:
        assert not s.p.enabled


def test_a_span_that_moved_more_than_three_percent_is_refused():
    stored = gc.Calibration(6.0, 92.5, 2.0, measured=True, sn=SN)
    saved = []
    s = Sim(Plant(span=6.6), cal=stored, on_cal=saved.append)
    s.req("calibrate", confirm_clear=True)
    s.run(40.0, until=lambda c: c.calibrating and c.calibrating.get("refused") and c.job is None)
    assert saved == [] and "differs from the stored" in s.c.calibrating["refused"]


def test_a_stored_calibration_applies_only_to_the_motor_it_was_measured_on():
    s = Sim(cal=gc.Calibration(6.2, 90.0, 2.0, measured=True, sn=SN))
    s.homed()
    assert s.c.cal.span_rad == 6.2
    other = Sim(cal=gc.Calibration(6.2, 90.0, 2.0, measured=True, sn=0x999))
    other.homed()
    assert not other.c.cal.measured
    assert any(e["event"] == "calibration_mismatch" for e in other.c.events)


# ---- the grasp


def _homed_cal(plant):
    return Sim(plant, cal=gc.Calibration(plant.span, plant.w_mm, 1.0, measured=True, sn=SN)).homed()


def test_a_grasp_on_an_object_holds_it_at_its_width():
    p = Plant(obj_mm=40.0)
    s = _homed_cal(p)
    s.req("close", expect_width_mm=40)
    s.settle("HOLDING")
    assert s.c.width_mm() == pytest.approx(40.0, abs=3.0)
    assert s.c.tau_cmd == pytest.approx(gc.HOLD_TORQUE_NM, abs=0.02)
    snap = s.c.snapshot(s.t)
    assert snap["force_est_n"] > 0 and snap["held_width_mm"] == pytest.approx(40.0, abs=3.0)
    assert "holding 40 mm" in s.c.reason or "holding 3" in s.c.reason or "holding 4" in s.c.reason


def test_a_grasp_on_nothing_reports_empty():
    s = _homed_cal(Plant())
    s.req("close")
    s.settle("EMPTY")
    assert s.c.width_mm() < s.c.empty_below_mm()
    assert "nothing between the jaws" in s.c.reason


def test_the_jaws_close_at_the_commanded_speed_not_at_the_torque_limit():
    """A pinch closes at ~1 rad/s (~14 mm/s) even on a mechanism that could go much faster."""
    # free-running this mechanism would close at (0.5 - 0.05) * 20 = 9 rad/s
    s = _homed_cal(Plant(gain=20.0, friction=0.05))
    s.req("close")
    s.settle("EMPTY")
    assert s.max_close_vel <= gc.CLOSE_SPEED_RAD_S * 1.3


def test_a_requested_hold_is_never_exceeded():
    s = _homed_cal(Plant(obj_mm=30.0))
    s.req("close", hold_nm=0.3)
    s.settle("HOLDING")
    s.run(1.0)
    assert s.c.tau_cmd <= 0.3 + 1e-9 and s.max_abs_tau <= 0.5


@pytest.mark.parametrize("hold", [0.6, 0.01, float("nan"), float("inf")])
def test_an_out_of_range_hold_is_refused(hold):
    s = _homed_cal(Plant())
    r = s.req("close", hold_nm=hold)
    assert r["status"] == "refused" and "hold_nm" in r["reason"]


def test_an_object_pulled_out_is_lost_and_the_jaws_stay_closed_never_open():
    p = Plant(obj_mm=40.0)
    s = _homed_cal(p)
    s.req("close")
    s.settle("HOLDING")
    p.obj_mm = None  # pulled out
    s.run(3.0)
    assert s.c.state == "EMPTY" and "LOST" in s.c.reason
    assert any(e["event"] == "lost" for e in s.c.events)
    assert 0.0 <= s.c.tau_cmd <= gc.LIGHT_HOLD_NM + 0.01  # a light CLOSING torque, never opening


# ---- stop tiers


def test_halt_during_a_close_freezes_the_jaws_damped_not_squeezing():
    p = Plant()
    s = _homed_cal(p)
    s.req("close")
    s.run(0.8)
    assert s.c.state == "GRASPING"
    assert s.req("halt")["tier"] == "freeze"
    s.run(0.3)
    assert s.c.state == "FROZEN" and s.c.frozen
    assert abs(s.c.tau_cmd) <= gc.KD_IDLE * 1.0 + 1e-6  # damping only


def test_halt_while_holding_keeps_holding_never_tighter():
    s = _homed_cal(Plant(obj_mm=40.0))
    s.req("close", hold_nm=0.4)
    s.settle("HOLDING")
    s.req("halt")
    s.run(1.0)
    assert s.c.state == "HOLDING" and s.c.frozen and s.c.tau_cmd <= 0.4 + 1e-9
    assert s.c.tau_cmd == pytest.approx(0.4, abs=0.02)


def test_kill_goes_limp_and_forgets_home():
    s = _homed_cal(Plant(obj_mm=40.0))
    s.req("close")
    s.settle("HOLDING")
    assert s.req("kill")["tier"] == "limp"
    s.run(0.05)
    assert s.c.state == "OFF" and not s.p.enabled and not s.c.homed
    assert "kill" in s.c.reason and "confirmed" in s.c.reason


def test_release_from_a_hold_opens_fully():
    s = _homed_cal(Plant(obj_mm=40.0))
    s.req("close")
    s.settle("HOLDING")
    assert s.req("release")["status"] == "ok"
    assert s.c.state == "RELEASING"
    s.settle("READY")
    assert s.c.width_mm() > 88.0


def test_release_when_not_homed_opens_to_the_stop():
    s = Sim()
    s.req("home")
    s.run(0.02)  # enabled, homing just begun
    s.req("halt")
    s.run(0.1)
    s.c.homed = False
    assert s.req("release")["status"] == "ok"
    s.settle("READY")
    assert s.c.homed and s.c.width_mm() == pytest.approx(92.5, abs=1.5)


def test_release_never_enables_a_limp_motor_and_cancels_a_pending_close():
    s = Sim()
    r = s.req("release")
    assert r["status"] == "ok" and "already limp" in r["note"]
    s.req("home")  # would enable on the next tick
    s.req("release")
    s.run(0.5)
    assert s.enables == 0 and s.c.state == "OFF"


def test_open_to_a_width_and_a_blocked_open_freezes():
    p = Plant()
    s = _homed_cal(p)
    s.req("close")
    s.settle("EMPTY")
    s.req("open", width_mm=50)
    s.settle("READY")
    assert s.c.width_mm() == pytest.approx(50.0, abs=1.5)
    p.friction = 0.6  # something holds the jaws
    s.req("open", width_mm=80)
    s.run(5.0, until=lambda c: c.state == "FROZEN")
    assert s.c.state == "FROZEN" and "blocked" in s.c.reason


def test_an_open_that_would_squeeze_a_held_object_is_refused():
    s = _homed_cal(Plant(obj_mm=40.0))
    s.req("close")
    s.settle("HOLDING")
    r = s.req("open", width_mm=20)
    assert r["status"] == "refused" and "squeeze" in r["reason"]
    assert s.req("open", width_mm=70)["status"] == "ok" and s.c.state == "RELEASING"


# ---- faults: latched, disabled, never auto-cleared


@pytest.mark.parametrize(
    "inject, why",
    [
        (lambda p: setattr(p, "status_override", 0xB), "MOS over-temp"),
        (lambda p: setattr(p, "vel_override", 9.0), "velocity"),
        (lambda p: setattr(p, "t_rotor", 85), "rotor"),
        (lambda p: setattr(p, "nan", True), "non-finite"),
    ],
)
def test_a_guard_violation_faults_disables_and_stays_latched(inject, why):
    s = _homed_cal(Plant())
    inject(s.p)
    s.run(0.2)
    assert s.c.state == "FAULT" and why in s.c.fault_reason and not s.p.enabled
    assert s.disables == 1
    s.p.status_override = s.p.vel_override = None
    s.p.t_rotor, s.p.nan = 30, False
    s.run(2.0)
    assert s.enables == 1 and s.c.state == "FAULT"  # never re-enabled on its own
    r = s.req("home")
    assert r["status"] == "refused" and "reset" in r["reason"]
    assert s.req("reset")["status"] == "ok" and s.c.state == "OFF"
    s.homed()
    assert s.enables == 2


def test_lost_feedback_faults_before_another_torque_goes_out():
    s = _homed_cal(Plant())
    s.feedback = False
    s.run(0.2)
    assert s.c.state == "FAULT" and "feedback lost" in s.c.fault_reason


def test_a_jump_outside_the_stroke_faults():
    p = Plant()
    s = _homed_cal(p)
    p.theta += 3.0 + p.span  # a slipped tooth / a wrong home
    p.stops = False
    s.run(0.1)
    assert s.c.state == "FAULT" and "outside the stroke" in s.c.fault_reason


def test_an_unconfirmed_disable_says_the_motor_watchdog_releases_it():
    s = _homed_cal(Plant())
    s.confirm_disable = False
    s.req("kill")
    s.run(0.05)
    assert s.c.state == "OFF" and "NOT confirmed" in s.c.reason and "watchdog" in s.c.reason


def test_a_refused_enable_leaves_it_off_and_drops_the_queued_motion():
    s = Sim()
    s.enable_fails = "PMAX register is 10.0, expected 12.5"
    s.req("home")
    s.run(0.2)
    assert s.c.state == "OFF" and "enable refused: PMAX" in s.c.reason and s.c.after_enable is None
    assert s.max_abs_tau == 0.0


# ---- the client deadman: a motion stops when its commander goes quiet; a hold does not


def test_a_motion_freezes_after_client_silence_but_a_hold_keeps_holding():
    s = _homed_cal(Plant(gain=0.6, start=-2.8))  # a slow close: (0.5 - 0.1) * 0.6 = 0.24 rad/s
    s.req("close")
    s.client_alive = False
    s.run(gc.DEADMAN_S + 0.5)
    assert s.c.state == "FROZEN" and "client silent" in s.c.reason
    s2 = _homed_cal(Plant(obj_mm=40.0))
    s2.req("close")
    s2.settle("HOLDING")
    s2.client_alive = False
    s2.run(gc.DEADMAN_S * 3)
    assert s2.c.state == "HOLDING"


def test_busy_motions_are_refused_not_stacked():
    s = _homed_cal(Plant(gain=0.6, start=-2.8))
    s.req("close")
    s.run(0.2)
    for action in ("home", "close", "open"):
        r = s.req(action, confirm_clear=True)
        assert r["status"] == "refused" and "busy" in r["reason"], action


def test_the_snapshot_is_plain_data_with_the_width_and_state():
    import json

    s = _homed_cal(Plant(obj_mm=40.0))
    s.req("close")
    s.settle("HOLDING")
    snap = json.loads(json.dumps(s.c.snapshot(s.t)))
    assert snap["state"] == "HOLDING" and snap["homed"] and snap["width_mm"] > 30
    assert snap["calibration"]["measured"] and snap["side"] == "right"


# ---- the catch-up after an obstruction, release, low holds, ordering


def _fast_bursts_are_brief(s, bursts):
    """Let go from a hold-up, an aggressive mechanism may spike for a tick or two (the governor
    reacts one tick late), but never sustains it: the lead cap bounds the extra travel."""
    assert s.max_fast_run <= 3, s.max_fast_run  # <= 15 ms above 1.5x the commanded speed
    assert s.fast_travel <= bursts * (gc.LEAD_MAX_RAD + 0.05), s.fast_travel


def test_a_close_held_back_then_let_go_does_not_run_away():
    """Released after a hold-up, the jaws must not catch up the lost ground at full torque."""
    p = Plant(gain=20.0, friction=0.05)  # free-running this could close at ~9 rad/s
    s = _homed_cal(p)
    s.req("close")
    s.run(0.6)
    for held_s in (0.05, 0.2):  # shorter and longer than the stall window's evidence
        p.extra_friction = 1.0
        s.run(held_s)
        p.extra_friction = 0.0
        s.run(0.4)
    _fast_bursts_are_brief(s, 2)


def test_an_open_held_back_then_let_go_does_not_run_away():
    p = Plant(gain=20.0, friction=0.05)
    s = _homed_cal(p)
    s.req("close")
    s.settle("EMPTY")
    s.req("open", width_mm=85)
    s.run(0.5)
    p.extra_friction = 1.0
    s.run(0.7)  # the ramp runs 0.7 rad ahead (Codex: 8.4 rad/s on the catch-up without a cap)
    p.extra_friction = 0.0
    s.run(3.0)
    _fast_bursts_are_brief(s, 1)


def test_release_only_ever_opens_even_after_a_false_home():
    """Friction faked the open stop mid-stroke; later the jaws were pushed wider than that.
    A tokenless release must not close them back to the false 'open' position."""
    p = Plant(start=0.0, friction=0.35)
    s = Sim(p)
    s.homed()  # a false home: friction beat the 0.3 Nm sweep where the jaws stood
    false_open = s.c.theta_open
    assert false_open == pytest.approx(0.0, abs=0.05)
    p.friction = 0.05
    p.theta -= 0.3  # someone opened the jaws by hand, past the false stop (within the margin)
    s.run(0.2)
    s.req("release")
    s.run(1.0)
    assert s.c.state == "READY" and s.max_release_tau <= 0.0
    assert p.theta <= false_open - 0.29  # not dragged back toward the false stop
    # and at the false stop itself: done at once, no 1 mm closing correction
    p.theta = false_open
    s.run(0.2)
    s.req("release")
    s.run(0.5)
    assert s.c.state == "READY" and p.theta <= false_open + 1e-6


def test_release_at_the_open_stop_is_done_at_once_without_a_correction():
    s = _homed_cal(Plant())
    s.req("release")
    assert s.c.state == "READY" and s.c.job is None and "open" in s.c.reason


def test_a_low_hold_is_never_raised_by_the_empty_hold():
    """Codex: a 0.05 Nm hold went out as 0.1 (the EMPTY hold's cap) while pulled open."""
    p = Plant(obj_mm=40.0, friction=0.02, gain=40.0)  # 0.03 Nm net still closes at 1.2 rad/s
    s = _homed_cal(p)
    s.req("close", hold_nm=0.05)
    s.settle("HOLDING")
    p.vel_override = -1.0  # something pulls the jaws open: the damping term adds torque
    s.run(0.2)
    assert s.c.state == "HOLDING" and s.c.limit_cmd == 0.05
    assert s.c.tau_cmd <= 0.05 + 1e-9


def test_a_motion_authorized_before_the_latest_stop_is_refused():
    s = _homed_cal(Plant())
    assert s.req("halt", seq=4)["status"] == "ok"
    r = s.req("close", epoch=3)
    assert r["status"] == "refused" and "stale" in r["reason"]
    assert s.req("close", epoch=4)["status"] == "ok"  # authorized after that stop
    s.req("kill", seq=9)
    s.run(0.05)
    assert s.req("home", epoch=8)["status"] == "refused"
    assert s.req("release", seq=2)["status"] == "ok" and s.c.stop_seq == 9  # never lowered


def test_a_stored_calibration_needs_a_readable_matching_serial():
    cal = gc.Calibration(6.2, 90.0, 2.0, measured=True, sn=SN)
    s = Sim(cal=cal)
    assert not s.c.cal.measured  # a candidate until the motor confirms it
    s.c.enabled_ok(s.p.fb(s.t), None, s.t)  # the serial could not be read
    assert not s.c.cal.measured


def test_a_calibration_without_a_serial_serves_the_session_but_is_never_stored():
    saved = []
    s = Sim(Plant(span=6.3), on_cal=saved.append)
    s.c.request("home", {}, s.t)
    s.step()  # the enable
    s.c.sn = None
    s.c.request("stop", {}, s.t)
    s.c.request("calibrate", {"confirm_clear": True}, s.t)
    s.settle("READY", 40.0)
    assert s.c.cal.measured and saved == []
    assert any(e["event"] == "calibration_not_saved" for e in s.c.events)


def test_a_motor_fault_at_enable_latches_and_resets_through_the_public_path():
    s = Sim()
    s.enable_fails, s.enable_fault = "motor reports MOS over-temp at enable", True
    s.req("home")
    s.run(0.1)
    assert s.c.state == "FAULT" and "at enable" in s.c.fault_reason
    assert s.req("home")["status"] == "refused"
    assert s.req("reset")["status"] == "ok" and s.c.state == "OFF"
    s.enable_fails, s.enable_fault = None, False
    s.homed()


def test_a_superseded_or_repeated_release_is_acknowledged_not_rerun():
    """Codex: a retried release delivered after a newer halt reopened frozen jaws."""
    s = _homed_cal(Plant(obj_mm=40.0))
    s.req("close")
    s.settle("HOLDING")
    s.req("halt", seq=20)
    r = s.req("release", seq=10)  # fired before the halt, delivered after it
    assert r["superseded"] and s.c.state == "HOLDING"
    assert s.req("release", seq=30)["status"] == "ok" and s.c.state == "RELEASING"
    s.settle("READY")
    s.req("close", epoch=31)
    s.run(0.2)
    assert s.req("release", seq=30)["superseded"]  # a retry of the same tap
    assert s.c.state == "GRASPING"


def test_halt_and_kill_always_act_whatever_their_stamp():
    s = _homed_cal(Plant(obj_mm=40.0))
    s.req("release", seq=50)
    s.req("close", epoch=51)
    s.settle("HOLDING")
    s.req("kill", seq=5)  # an old stamp: still limp
    s.run(0.05)
    assert s.c.state == "OFF" and not s.p.enabled


def test_a_motion_authorized_against_an_earlier_run_of_the_service_is_refused():
    s = _homed_cal(Plant())
    r = s.req("close", instance=s.c.instance + 1)
    assert r["status"] == "refused" and "restarted" in r["reason"]
    assert s.req("close", instance=s.c.instance)["status"] == "ok"
