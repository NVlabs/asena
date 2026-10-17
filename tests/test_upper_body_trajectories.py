"""Agent-authored upper-body trajectories — proposed through the facade like any motion,
played by the drive while standing, held on later walking frames when asked, released by HALT."""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
sys.path.insert(0, str(REPO / "backends/g1_real/sonic"))
sys.path.insert(0, str(REPO / "tests/device"))
os.environ.setdefault("ASENA_TEST", "1")

ROWS = [
    [0.0] + [0.0, 0.0, 0.0, 0.2, 0.2, 0.2, -0.2, 0.0, 0.0, 0.9, 0.9, 0, 0, 0, 0, 0, 0],
    [2.0] + [0.0, 0.0, 0.0, 0.35, 0.35, 0.12, -0.12, 0.0, 0.0, 1.55, 1.55, 0, 0, 0, 0, 0, 0],
]
BACK = [ROWS[1][:1] + ROWS[1][1:], [2.0] + ROWS[0][1:]]     # tucked -> neutral
BACK[0][0] = 0.0


class FakeDrive:
    def __init__(self):
        self.calls = []
        self.active = 0

    refuse = None
    result = {"status": "done", "tag": "upper_body", "held": True}

    def call(self, action, params=None, **kw):
        self.calls.append((action, dict(params or {})))
        if action == "upper_body_traj":
            if self.refuse:
                return {"status": "error", "message": self.refuse}
            self.active = time.time() + 0.6  # the fake job "plays" for 0.6 s
            return {"status": "ok", "accepted": {"rows": len(params["rows"]), "duration_s": 2.0}}
        return {"status": "ok"}

    def state(self):
        active = time.time() < self.active
        return {"status": "ok", "job_active": active,
                "last_result": None if active else self.result}


def _facade():
    nav_facade = importlib.import_module("nav_facade")
    f = nav_facade.NavFacade.__new__(nav_facade.NavFacade)
    f._pixel_proposal = {}
    f._go_lock = threading.Lock()
    f._halt_seq = 0
    f.drive = FakeDrive()
    f._announce = lambda *a, **k: None
    f._wait_still = lambda *a, **k: None
    f._stop_campaign = lambda why: None
    return f


def test_facade_proposes_then_plays_on_go_and_stamps_done():
    f = _facade()
    r = f.dispatch("nav_upper_body", {"rows": ROWS, "hold": True, "summary": "tuck the arms"})
    assert r["result"] == "proposed" and r["route"]["status"] == "upper_body"
    p = f._pixel_proposal
    assert p["src"] == "upper_body" and p["state"] == "proposed" and p["hold"] is True
    assert "tuck the arms" in p["route"]["reason"] and "hold the final pose" in p["route"]["reason"]
    assert "largest joint move 37°" in p["route"]["reason"]
    # a second proposal while one waits re-attaches instead of overwriting
    assert f.dispatch("nav_upper_body", {"rows": ROWS})["result"] == "pending"
    # the deck's GO: nav_leg with x=y=0, stamp — routed by the proposal's src
    go = f.dispatch(
        "nav_leg",
        {
            "x": 0.0,
            "y": 0.0,
            "turn_deg": 0,
            "execute": True,
            "stamp": True,
            "approved_by": "deck_human",
        },
    )
    assert go["status"] == "ok" and go["execute"]["status"] == "ok"
    assert f.drive.calls[0][0] == "upper_body_traj" and f.drive.calls[0][1]["hold"] is True
    assert f._pixel_proposal["state"] == "approved"
    t0 = time.time()
    while f._pixel_proposal["state"] != "done_arrived" and time.time() - t0 < 5:
        time.sleep(0.05)
    assert f._pixel_proposal["state"] == "done_arrived"
    assert "pose armed" in f._pixel_proposal["outcome"]


def test_facade_refuses_malformed_rows():
    f = _facade()
    assert f.dispatch("nav_upper_body", {"rows": [[0.0] * 18]})["status"] == "error"
    assert f.dispatch("nav_upper_body", {"rows": [[0.0] * 3, [1.0] * 3]})["status"] == "error"
    nan_rows = [list(ROWS[0]), [2.0, float("nan")] + ROWS[1][2:]]
    assert f.dispatch("nav_upper_body", {"rows": nan_rows})["status"] == "error"
    wild = [list(ROWS[0]), [2.0, 6.0] + ROWS[1][2:]]
    assert f.dispatch("nav_upper_body", {"rows": wild})["status"] == "error"
    nav_facade = importlib.import_module("nav_facade")
    assert "nav_upper_body" in nav_facade.PROBE_OK and "nav_upper_body_pose" in nav_facade.PROBE_OK


def test_go_ignores_a_denied_or_finished_upper_body_slot_and_refuses_a_walk_over_a_pending_one():
    f = _facade()
    f.dispatch("nav_upper_body", {"rows": ROWS})
    # a walk GO while the arm card is pending is refused, not hijacked
    r = f.dispatch("nav_leg", {"x": 1.8, "y": 0.3, "turn_deg": 0, "execute": True, "stamp": True})
    assert r["status"] == "error" and "DISMISS" in r["message"] and not f.drive.calls
    # denied: the slot keeps src/rows, but GO must not replay them (the stub facade cannot plan a
    # real leg, so the fall-through may raise — what matters is that no arm motion is sent)
    f._pixel_proposal = {**f._pixel_proposal, "state": "denied", "denied_by": "deck_human"}
    try:
        f.dispatch("nav_leg", {"x": 0.0, "y": 0.0, "turn_deg": 0, "execute": True, "stamp": True})
    except Exception:  # noqa: BLE001
        pass
    assert all(c[0] != "upper_body_traj" for c in f.drive.calls)


def test_drive_refusal_denies_the_card_with_the_drive_reason():
    f = _facade()
    f.drive.refuse = "upper-body motion only while standing still"
    f.dispatch("nav_upper_body", {"rows": ROWS})
    r = f.dispatch("nav_leg", {"x": 0.0, "y": 0.0, "turn_deg": 0, "execute": True, "stamp": True,
                               "approved_by": "deck_human"})
    assert r["execute"]["status"] == "error"
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "drive"
    assert p["deny_reason"] == "drive refused: upper-body motion only while standing still"


def test_watcher_stamps_stopped_when_the_drive_did_not_finish_and_only_its_own_slot():
    f = _facade()
    f.drive.result = {"status": "halt", "source": "deck"}
    f.dispatch("nav_upper_body", {"rows": ROWS, "hold": True})
    f.dispatch("nav_leg", {"x": 0.0, "y": 0.0, "turn_deg": 0, "execute": True, "stamp": True})
    t0 = time.time()
    while f._pixel_proposal["state"] == "approved" and time.time() - t0 < 5:
        time.sleep(0.05)
    assert f._pixel_proposal["state"] == "done_stopped"
    assert "NOT held" in f._pixel_proposal["outcome"]
    # a slot that moved on (a new proposal) is never stamped by an old watcher
    f2 = _facade()
    f2.dispatch("nav_upper_body", {"rows": ROWS})
    f2.dispatch("nav_leg", {"x": 0.0, "y": 0.0, "turn_deg": 0, "execute": True, "stamp": True})
    f2._pixel_proposal = {"state": "proposed", "t": 12345.0, "src": "goto"}
    time.sleep(1.2)
    assert f2._pixel_proposal == {"state": "proposed", "t": 12345.0, "src": "goto"}


@pytest.fixture(autouse=True)
def _regrab_state(monkeypatch):
    """Each test starts on the robot's policy (defer, never jump), no held pose blocked, and fresh
    lowstate with the arms at the pinned pose, as on the robot; a test replaces the reader to
    exercise stale or missing joints."""
    ds = importlib.import_module("drive_server")
    monkeypatch.setitem(ds.UB_SEED_POLICY, "unslewed_fallback", False)
    for k, v in (("why", ""), ("last_log", 0.0), ("hold_blocked_since", None)):
        monkeypatch.setitem(ds.UB_REGRAB, k, v)
    pinned = list(ds.UPPER_BODY_POSE)
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: _lowstate_body(pinned, time.time()))


def _lowstate_body(ub17, t):
    """A body sample exactly as the drive's remote monitor makes one from rt/lowstate, with the
    17 upper-body joints at `ub17` (35 wire slots, legs at 0)."""
    ds = importlib.import_module("drive_server")
    remote = importlib.import_module("remote")
    q = [0.0] * 35
    for i, v in zip(ds.UB_FROM_BODY, ub17):
        q[i] = float(v)
    msg = types.SimpleNamespace(motor_state=[types.SimpleNamespace(q=v, dq=0.0) for v in q],
                                imu_state=None, mode_machine=0)
    return remote.body_from_lowstate(msg, t=t)


def _walk_frame_ub(ds):
    frame = ds._frame(ds.wire.MODE_SLOW_WALK, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    return ds.wire.decode_packed(frame)[1]["upper_body_position"]


def test_drive_job_interpolates_holds_and_halt_releases(monkeypatch):
    ds = importlib.import_module("drive_server")
    ds.UB_HOLD["pose"] = None
    odom = {"yaw": 0.3, "velocity": [0.0, 0.0, 0.0], "position": [0, 0, 0.73]}
    job = ds.UpperBodyJob(odom, ROWS, hold=True)
    f0 = job.tick(odom, 0.0)
    assert f0 is not None and job.result is None
    job.t_start -= 1.0  # halfway through the 2 s motion (clock moved 1 s)
    job._t_prev -= 1.0
    job.tick(odom, 0.0)
    elbow = job._last[9]
    assert 0.9 < elbow < 1.55  # moving toward the tucked target, rate-limited
    job.t_start -= 5.0  # past the end and the tail
    job._t_prev -= 5.0
    assert job.tick(odom, 0.0) is None and job.result["status"] == "done" and job.result["held"]
    assert ds.UB_HOLD["pose"] is not None and ds.UB_HOLD["pose"][9] == pytest.approx(1.55, abs=0.05)
    # the hold rides every later frame; with no slew reference (a gap: SONIC relaxed the arms) the
    # first send starts from the MEASURED arms and ramps to the hold at UB_SLEW_RAD_S...
    relaxed = list(ds.UPPER_BODY_POSE)
    t_sample = time.time() - 0.1
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: _lowstate_body(relaxed, t_sample))
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
    first = _walk_frame_ub(ds)
    dt = time.time() - t_sample
    assert max(abs(a - b) for a, b in zip(first, relaxed)) <= ds.UB_SLEW_RAD_S * dt + 1e-5
    assert first[9] > relaxed[9] + 0.2           # moving toward the tuck, not parked at idle
    for _ in range(5):
        ds.UB_SENT["t"] -= 0.1
        last = _walk_frame_ub(ds)
    assert last[9] == pytest.approx(1.55, abs=0.05)
    # ...until HALT
    s = ds.DriveServer.__new__(ds.DriveServer)
    s._lock = threading.Lock()
    s.job = None
    s.armed = True
    s._halt("test")
    assert ds.UB_HOLD["pose"] is None and s.armed is False


def test_arm_verbs_need_the_token_and_neutral_matches_the_drive_pose():
    ds = importlib.import_module("drive_server")
    from asena.device import upper_body as ub
    assert {"upper_body_traj", "upper_body_release"} <= set(ds.DRIVE_TOKEN_REQUIRED)
    assert list(ds.UPPER_BODY_POSE) == list(ub.NEUTRAL)
    assert ds.check_drive_auth("upper_body_traj", {}, "secret") is not None


def test_hold_is_released_by_a_later_motion_by_stop_and_never_written_when_cancelled():
    ds = importlib.import_module("drive_server")
    ds.UB_HOLD["pose"] = None
    odom = {"yaw": 0.0, "velocity": [0.0, 0.0, 0.0], "position": [0, 0, 0.73]}

    def play(job):
        job.tick(odom, 0.0)
        job.t_start -= 20.0
        job._t_prev -= 20.0
        return job.tick(odom, 0.0)

    assert play(ds.UpperBodyJob(odom, ROWS, hold=True)) is None and ds.UB_HOLD["pose"] is not None
    assert play(ds.UpperBodyJob(odom, BACK, hold=False)) is None and ds.UB_HOLD["pose"] is None
    play(ds.UpperBodyJob(odom, ROWS, hold=True))
    cancelled = ds.UpperBodyJob(odom, BACK, hold=True)
    cancelled.cancelled = True
    ds.UB_HOLD["pose"] = None
    assert play(cancelled) is None and ds.UB_HOLD["pose"] is None and not cancelled.result["held"]
    # the agent's halt lands on the drive as 'stop': the hold goes with it
    s = _server(ds)
    s.job = ds.UpperBodyJob(odom, ROWS, hold=True)
    ds.UB_HOLD["pose"] = list(ds.UPPER_BODY_POSE)
    r = s.handle("stop", {})
    assert r["status"] == "ok" and ds.UB_HOLD["pose"] is None and (s.job is None or s.job.recover)


def test_every_sent_upper_body_vector_is_slewed_against_the_last_one(monkeypatch):
    ds = importlib.import_module("drive_server")
    clock = [1000.0]
    monkeypatch.setattr(ds.time, "monotonic", lambda: clock[0])
    monkeypatch.setitem(ds.UB_MEASURED, "read", None)
    monkeypatch.setitem(ds.UB_SEED_POLICY, "unslewed_fallback", True)   # the sim's first send
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
    a = [0.0] * 17
    b = [1.0] * 17
    ds._slew_ub(a)
    clock[0] += 0.1                              # 100 ms later: at most 0.25 rad of change
    out = ds._slew_ub(b)
    assert all(abs(v - 0.25) < 1e-3 for v in out)
    assert ds._slew_ub(None) is None and ds.UB_SENT["pose"] is None


class Odom:
    def __init__(self, v):
        self.v = v

    def snapshot(self):
        return {
            "fresh": True,
            "yaw": 0.0,
            "velocity": [self.v, 0.0, 0.0],
            "position": [0, 0, 0.7],
        }


def _server(ds):
    s = ds.DriveServer.__new__(ds.DriveServer)
    s._lock = threading.Lock()
    s.job = None
    s._battery_floor = False
    s.allow_motion = True
    s.armed = True
    s.sonic_started = True
    s.anchor_suspect = False
    s._ensure_planner = lambda: None
    s.odom = Odom(0.0)
    return s


def test_drive_action_refuses_bad_rows_and_motion_while_moving():
    ds = importlib.import_module("drive_server")
    s = _server(ds)
    ds.UB_HOLD["pose"] = None
    bad = s.handle("upper_body_traj", {"rows": [[0.0] * 18]})
    assert bad["status"] == "error" and "rows" in bad["message"]
    nan_rows = [list(ROWS[0]), [2.0, float("nan")] + ROWS[1][2:]]
    assert "NaN" in s.handle("upper_body_traj", {"rows": nan_rows})["message"]
    nan_t = [list(ROWS[0]), [float("nan")] + ROWS[1][1:]]
    assert s.handle("upper_body_traj", {"rows": nan_t})["status"] == "error"
    wild = [list(ROWS[0]), [2.0, 6.0] + ROWS[1][2:]]
    assert "±π" in s.handle("upper_body_traj", {"rows": wild})["message"]
    # without a hold the drive trusts the device validator (which saw the measured joints)
    far = [[0.0] + [1.0] * 17, [2.0] + [1.0] * 17]
    assert s.handle("upper_body_traj", {"rows": far})["status"] == "ok"
    s.job = None
    ds.UB_HOLD["pose"] = list(ds.UPPER_BODY_POSE)
    r = s.handle("upper_body_traj", {"rows": far})
    assert r["status"] == "error" and "held pose" in r["message"]
    ds.UB_HOLD["pose"] = None
    s.odom = Odom(0.3)
    moving = s.handle("upper_body_traj", {"rows": ROWS})
    assert moving["status"] == "error" and "standing still" in moving["message"]
    s.odom = Odom(0.0)
    ok = s.handle("upper_body_traj", {"rows": ROWS, "hold": False})
    assert ok["status"] == "ok" and isinstance(s.job, ds.UpperBodyJob)
    assert s.handle("upper_body_release", {})["status"] == "ok"


class _Link:
    codec = "thor"

    def __init__(self):
        self.sent = []
        self.silenced = 0

    def send(self, msg):
        self.sent.append(msg)

    def silence(self):
        self.silenced += 1


class _Tick(Exception):
    pass


def _one_executor_tick(s, monkeypatch):
    """Run the drive's real executor loop for exactly one tick (its end-of-tick sleep raises)."""
    ds = importlib.import_module("drive_server")

    def stop(_s):
        raise _Tick

    with monkeypatch.context() as mp:
        mp.setattr(ds.time, "sleep", stop)
        with pytest.raises(_Tick):
            s._executor()


def _exec_server(ds):
    s = _server(ds)
    s.link = _Link()
    s._went_silent = False
    s._planner_restart_midjob = False
    s._floor_check_t = float("inf")
    return s


def test_a_silence_clears_the_slew_and_the_next_leg_ramps_from_the_measured_arms(monkeypatch):
    ds = importlib.import_module("drive_server")
    tucked = ROWS[1][1:]
    relaxed = list(ds.UPPER_BODY_POSE)
    # a job was streaming the held tuck: the slew reference IS the tuck
    monkeypatch.setitem(ds.UB_HOLD, "pose", list(tucked))
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = list(tucked), time.monotonic()
    s = _exec_server(ds)
    _one_executor_tick(s, monkeypatch)             # no job: the drive goes silent
    assert s.link.silenced == 1 and s._went_silent and not s.link.sent
    assert ds.UB_SENT["pose"] is None and ds.UB_SENT["t"] is None
    # meanwhile SONIC relaxed the arms; the next leg's first frame carries the hold
    t_sample = time.time() - 0.1
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: _lowstate_body(relaxed, t_sample))
    first = _walk_frame_ub(ds)
    dt = time.time() - t_sample
    assert max(abs(a - b) for a, b in zip(first, relaxed)) <= ds.UB_SLEW_RAD_S * dt + 1e-5
    assert first[9] > relaxed[9] + 0.2 and first[9] < tucked[9] - 0.2


def test_nothing_streams_before_start_so_the_slew_reference_is_dropped_there_too(monkeypatch):
    ds = importlib.import_module("drive_server")
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = [0.5] * 17, time.monotonic()
    s = _exec_server(ds)
    s.sonic_started = False
    _one_executor_tick(s, monkeypatch)
    assert ds.UB_SENT["pose"] is None
    assert s.link.silenced == 0 and not s.link.sent and not s._went_silent


_BAD_READERS = {
    "no lowstate reader": None,
    "no lowstate body": lambda: None,
    "old (max": lambda: _lowstate_body(list(ROWS[0][1:]), time.time() - 5.0),
    "not 29": lambda: {"t": time.time(), "q": [0.0] * 12},
    "not finite": lambda: _lowstate_body([float("nan")] * 17, time.time()),
    "dds gone": lambda: (_ for _ in ()).throw(RuntimeError("dds gone")),
}


def test_on_the_robot_stale_or_missing_joints_defer_the_regrab(monkeypatch, capsys):
    ds = importlib.import_module("drive_server")
    tucked = ROWS[1][1:]
    clock = [1000.0]
    monkeypatch.setattr(ds.time, "monotonic", lambda: clock[0])
    for why, read in _BAD_READERS.items():
        monkeypatch.setitem(ds.UB_MEASURED, "read", read)
        clock[0] += ds.UB_REGRAB_LOG_EVERY_S         # each reason gets its own log line
        ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
        assert ds._slew_ub(list(tucked)) is None, why   # no arm command: SONIC keeps its arms
        assert ds.UB_SENT["pose"] is None, why          # nothing sent, so no reference either
        assert why in ds.UB_REGRAB["why"]
        log = capsys.readouterr().out
        assert "re-grab DEFERRED" in log and why in log, (why, log)
    # the frame itself goes out, with no upper body in it
    frame = ds._frame(ds.wire.MODE_IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), upper_body=list(tucked))
    assert "upper_body_position" not in ds.wire.decode_packed(frame)[1]
    # 2.5 s of 10 Hz deferral logs once more (every UB_REGRAB_LOG_EVERY_S), not 25 times
    capsys.readouterr()
    for _ in range(25):
        clock[0] += 0.1
        ds._slew_ub(list(tucked))
    assert capsys.readouterr().out.count("re-grab DEFERRED") == 1
    # fresh joints come back: the next tick seeds from them and ramps
    relaxed = list(ds.UPPER_BODY_POSE)
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: _lowstate_body(relaxed, time.time()))
    out = ds._slew_ub(list(tucked))
    assert out is not None and ds.UB_SENT["pose"] == out
    assert max(abs(a - b) for a, b in zip(out, relaxed)) < 0.05


def _blocked_job(ds, monkeypatch, clock, rows=ROWS):
    ds.UB_HOLD["pose"] = None
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: None)
    monkeypatch.setattr(ds.time, "monotonic", lambda: clock[0])
    return ds.UpperBodyJob({"yaw": 0.0}, rows, hold=True)


def test_an_arm_job_whose_regrab_stays_blocked_fails_with_the_reason(monkeypatch):
    ds = importlib.import_module("drive_server")
    clock = [2000.0]
    job = _blocked_job(ds, monkeypatch, clock)
    odom = {"yaw": 0.0}
    assert job.tick(odom, 0.0) is not None and job.result is None     # within the grace
    clock[0] += ds.UB_REGRAB_GRACE_S / 2
    assert job.tick(odom, 0.0) is not None and job.result is None
    clock[0] += ds.UB_REGRAB_GRACE_S
    assert job.tick(odom, 0.0) is None
    assert job.result["status"] == "error" and "no fresh measured joints" in job.result["reason"]
    assert "no lowstate body" in job.result["reason"] and job.result["held"] is False
    assert ds.UB_HOLD["pose"] is None                 # a refused motion never parks a hold


def test_a_short_motion_that_never_reached_the_arms_is_not_done_and_parks_no_hold(monkeypatch):
    """A 0.1 s trajectory used to end 'done', held=True, inside the grace,
    although no frame of it carried the arms."""
    ds = importlib.import_module("drive_server")
    clock = [3000.0]
    short = [[0.0] + ROWS[0][1:], [0.1] + ROWS[1][1:]]
    job = _blocked_job(ds, monkeypatch, clock, rows=short)
    odom = {"yaw": 0.0}
    assert job.tick(odom, 0.0) is not None
    clock[0] += 0.1 + ds.UB_TAIL_S + 0.05             # past the end and the tail, inside the grace
    assert job.tick(odom, 0.0) is None
    assert job.result["status"] == "error" and job.result["held"] is False
    assert ds.UB_HOLD["pose"] is None


def test_an_arm_job_gets_its_own_grace_after_a_blocked_one(monkeypatch):
    """A job accepted right after a blocked one (no silence between) failed
    on its first tick with the old block's age."""
    ds = importlib.import_module("drive_server")
    clock = [4000.0]
    old = _blocked_job(ds, monkeypatch, clock)
    old.tick({"yaw": 0.0}, 0.0)
    clock[0] += 2.0                                   # long blocked, never silenced
    new = ds.UpperBodyJob({"yaw": 0.0}, ROWS, hold=True)
    assert new.tick({"yaw": 0.0}, 0.0) is not None and new.result is None
    clock[0] += ds.UB_REGRAB_GRACE_S + 0.1
    assert new.tick({"yaw": 0.0}, 0.0) is None and new.result["status"] == "error"
    assert "0.6 s" in new.result["reason"]


def test_a_completed_arm_job_that_did_reach_the_arms_still_ends_done(monkeypatch):
    ds = importlib.import_module("drive_server")
    ds.UB_HOLD["pose"] = None
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
    clock = [5000.0]
    monkeypatch.setattr(ds.time, "monotonic", lambda: clock[0])
    job = ds.UpperBodyJob({"yaw": 0.0}, ROWS, hold=True)
    while job.tick({"yaw": 0.0}, 0.0) is not None:
        clock[0] += 0.1
    assert job.result["status"] == "done" and job.result["held"] and ds.UB_HOLD["pose"]


class _Walk:
    """The smallest walk job: every tick asks _frame to walk forward, as MoveDeltaJob does."""

    cal = None
    result = None

    def tick(self, odom, anchor):
        ds = importlib.import_module("drive_server")
        return ds._frame(ds.wire.MODE_SLOW_WALK, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.25)


def _walk_server(ds, job):
    s = _exec_server(ds)
    s.job = job
    s.last_request_t = time.monotonic()
    s.anchor_yaw = s.anchor_err = 0.0
    return s


def test_a_walk_whose_held_pose_cannot_be_regrabbed_stands_still_then_aborts(monkeypatch):
    """After a gap with no fresh joints, a walk that should carry the held tuck
    (through a door) walked on with the arms down."""
    ds = importlib.import_module("drive_server")
    tucked = ROWS[1][1:]
    monkeypatch.setitem(ds.UB_HOLD, "pose", list(tucked))
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: None)
    job = _Walk()
    s = _walk_server(ds, job)
    _one_executor_tick(s, monkeypatch)
    hdr, f = ds.wire.decode_packed(s.link.sent[-1])
    assert "upper_body_position" not in f
    assert f["movement"] == [0.0, 0.0, 0.0] and f["mode"] == [ds.wire.MODE_IDLE]
    assert s.job is job                                # standing still, within the grace
    monkeypatch.setitem(ds.UB_REGRAB, "hold_blocked_since",
                        time.monotonic() - ds.UB_REGRAB_GRACE_S - 0.1)
    s.last_request_t = time.monotonic()
    n = len(s.link.sent)
    _one_executor_tick(s, monkeypatch)
    assert s.job is None and len(s.link.sent) == n     # aborted: nothing more went out
    assert s.last_result["status"] == "aborted" and "held arm pose" in s.last_result["reason"]
    assert s.link.silenced == 1 and ds.UB_REGRAB["hold_blocked_since"] is None


def test_a_held_pose_block_never_carries_over_to_the_next_job(monkeypatch):
    ds = importlib.import_module("drive_server")
    monkeypatch.setitem(ds.UB_HOLD, "pose", list(ROWS[1][1:]))
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: None)
    monkeypatch.setitem(ds.UB_REGRAB, "hold_blocked_since", time.monotonic() - 5.0)
    s = _walk_server(ds, _Walk())                      # a new job, no silence in between
    _one_executor_tick(s, monkeypatch)
    assert s.job is not None                           # its own grace, not the old block's age


def test_a_walk_without_a_hold_keeps_walking_when_joints_are_missing(monkeypatch):
    ds = importlib.import_module("drive_server")
    monkeypatch.setitem(ds.UB_HOLD, "pose", None)
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: None)
    s = _walk_server(ds, _Walk())
    _one_executor_tick(s, monkeypatch)
    _, f = ds.wire.decode_packed(s.link.sent[-1])
    assert f["movement"] == [1.0, 0.0, 0.0]            # the pinned pose is SONIC's idle anyway
    assert ds.UB_REGRAB["hold_blocked_since"] is None


def test_only_the_simulator_keeps_the_old_unslewed_first_send(monkeypatch, capsys):
    ds = importlib.import_module("drive_server")
    monkeypatch.setitem(ds.UB_SEED_POLICY, "unslewed_fallback", True)
    tucked = ROWS[1][1:]
    relaxed = list(ds.UPPER_BODY_POSE)
    clock = [1000.0]
    monkeypatch.setattr(ds.time, "monotonic", lambda: clock[0])
    for why, read in _BAD_READERS.items():
        monkeypatch.setitem(ds.UB_MEASURED, "read", read)
        ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None
        assert ds._slew_ub(list(tucked)) == list(tucked), why
        log = capsys.readouterr().out
        assert "re-grab NOT slewed (sim" in log and why in log, (why, log)
    clock[0] += 0.1                                   # the fallback send is the next reference
    nxt = ds._slew_ub(relaxed)
    assert nxt[9] == pytest.approx(tucked[9] - 0.25, abs=1e-3)


def test_only_a_sim_drive_server_turns_the_unslewed_fallback_on():
    src = (REPO / "backends/g1_real/sonic/drive_server.py").read_text()
    init = src[src.index("class DriveServer"):]
    init = init[:init.index("\n    def ", init.index("def __init__") + 1)]
    sim_branch = init[init.index("if args.sim:"):init.index("else:", init.index("if args.sim:"))]
    assert 'UB_SEED_POLICY["unslewed_fallback"] = True' in sim_branch
    assert src.count('UB_SEED_POLICY["unslewed_fallback"] = True') == 1
    assert 'UB_SEED_POLICY: dict = {"unslewed_fallback": False}' in src


def test_the_drive_maps_lowstate_to_the_17_joints_like_the_device_does():
    ds = importlib.import_module("drive_server")
    from asena.device import upper_body as ub

    assert list(ds.UB_FROM_BODY) == list(ub.UB_FROM_BODY)
    remote = importlib.import_module("remote")
    msg = types.SimpleNamespace(
        motor_state=[types.SimpleNamespace(q=0.01 * k, dq=0.0) for k in range(35)],
        imu_state=None, mode_machine=0)
    body = remote.body_from_lowstate(msg)

    class Tap:
        def latest(self, topic):
            return (body, b"", time.time())

    got, age = ds.measured_ub(body, time.time())
    assert got == ub.measured_upper_body(Tap()) and 0.0 <= age < ds.UB_SEED_MAX_AGE_S


@pytest.mark.asyncio
async def test_device_tool_refuses_bad_motion_verbatim_and_proposes_good_ones(monkeypatch):
    from fakes import FakeEndpoint, FakeEvents

    from asena.device import upper_body as ub
    from asena.device.config import DeviceConfig
    from asena.device.server import build_toolbox, tool_names

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    assert "upper_body" in tool_names(box)
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    box.probe = FakeEndpoint(
        {
            "nav_upper_body": {
                "status": "ok",
                "result": "proposed",
                "proposal": {"state": "proposed", "t": 1.0},
            },
            "pixel_proposal": {
                "status": "ok",
                "proposal": {
                    "state": "done_arrived",
                    "t": 1.0,
                    "approved_by": "deck_human",
                    "outcome": "upper-body motion played (2.0 s)",
                },
            },
            "get_state": {"status": "ok"},
            "nav_upper_body_pose": {
                "status": "ok",
                "upper_body_pose": list(ub.NEUTRAL),
                "upper_body_hold": None,
            },
        }
    )
    monkeypatch.setattr(
        ub, "validate", lambda traj, model, q_now=None: {"ok": True, "duration_s": 2.0}
    )
    out = await box.upper_body({"t": [0.0, 2.0], "q": [ROWS[0][1:], ROWS[1][1:]]}, hold=True)
    assert out.startswith("ARRIVED")
    sent = [c for c in box.probe.calls if c[0] == "nav_upper_body"][0][1]
    assert sent["hold"] is True and len(sent["rows"]) == 2 and len(sent["rows"][0]) == 18

    def refuse(traj, model, q_now=None):
        raise ub.TrajectoryError("self-collision at t=1.20 s: left_elbow_link touches torso_link")

    monkeypatch.setattr(ub, "validate", refuse)
    out = await box.upper_body({"t": [0.0, 2.0], "q": [ROWS[0][1:], ROWS[1][1:]]})
    assert out == "REFUSED: self-collision at t=1.20 s: left_elbow_link touches torso_link"
