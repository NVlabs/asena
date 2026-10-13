"""Five defects of the gentle way home, each reproduced against the drive's real executor and fixed:

1. a way home started from the dropped job's `_last`, which can lead what SONIC was last sent; a
   tick in flight when the stop landed could still send the OLD job's frame after the way home
   was installed. Now: the way home re-plans from UB_SENT at its first tick, in the executor, and
   a frame computed for a job a stop dropped mid-tick is not sent (the slew reference put back).
2. UpperBodyJob seeds `_last` from a parked hold: a way home after the deadman or the floor pulled
   the arm toward an OLD tuck. Now: anchored to UB_SENT (1); the way home never writes the hold.
3. an arm job the measured joints never let stream (refused) left a way home toward a vector SONIC
   never got. Now: only a job that reached the arms, and did not end in error, leaves one.
4. HALT or STOP right after KILL installed a way home while SONIC was stopped; dormant, it would
   have woken with the next start. Now: never while SONIC is stopped.
5. get_state took the way home's end for the stage's result in the terminal-phase window. Now: the
   way home's end is never a stage's word, and an active one says what it is.

Plus the cap: a way longer than UB_MAX_S allows peaks above UB_RECOVER_RATE_RAD_S, as documented."""

from __future__ import annotations

import importlib
import math
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/sonic"))
sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))
pytest.importorskip("zmq")

import test_drive_keep_window as kw  # noqa: E402  the drive, the clock, the fake SONIC

_arm_state = kw._arm_state  # autouse: the measured joints and the module state, per test


@pytest.fixture(scope="module")
def ds():
    return importlib.import_module("drive_server")


def _playing(ds, clock, s, rows=None, tag="reach", ticks=8):
    """An arm job half way through its play."""
    job = ds.UpperBodyJob(kw.ODOM, rows or kw.ROWS, hold=False, tag=tag)
    s.job = job
    for _ in range(ticks):
        clock.step(s)
    assert s.job is job and job.phase == "playing" and ds.UB_SENT["pose"] is not None
    return job


def _home(ds, clock, s, max_ticks=200):
    """Tick the way home to its end; the vectors streamed, first to last."""
    seen = []
    for _ in range(max_ticks):
        if s.job is None or not getattr(s.job, "recover", False):
            break
        clock.step(s)
        if ds.UB_SENT["pose"] is not None:
            seen.append(list(ds.UB_SENT["pose"]))
    assert s.job is None
    return seen


def _dist_to_idle(ds, pose):
    return max(abs(p - q) for p, q in zip(pose, ds.SONIC_IDLE_UB))


def _assert_homeward(ds, before, seen):
    """The first vector is the last one sent before the stop; every later one is nearer idle; no
    joint moves faster than the way home's own rate between frames."""
    assert seen and seen[0] == pytest.approx(before, abs=1e-9)
    d_prev = _dist_to_idle(ds, seen[0])
    for a, b in zip(seen, seen[1:]):
        d = _dist_to_idle(ds, b)
        assert d <= d_prev + 1e-9
        d_prev = d
        assert max(abs(y - x) for x, y in zip(a, b)) / kw.TICK <= ds.UB_RECOVER_RATE_RAD_S * 1.05
    assert seen[-1] == pytest.approx(list(ds.SONIC_IDLE_UB), abs=1e-6)


# ---------- 1: the handoff ----------


def test_stop_mid_play_goes_home_from_the_last_sent_vector_and_never_out(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    # row 0 a quarter radian from where the arms are (inside the drive's start belt): the job's
    # own target starts there while the first vector sent is slewed from the MEASURED joints —
    # the review's probe (_last 0.204 rad where 0.0065 was sent)
    lead = [[0.0] + [v + (0.25 if k == 9 else 0.0) for k, v in enumerate(kw.ROWS[0][1:])],
            [2.0] + kw.ROWS[1][1:]]
    job = _playing(ds, clock, s, rows=lead, ticks=1)
    before = list(ds.UB_SENT["pose"])
    assert abs(job._last[9] - before[9]) > 0.2  # the job's own target leads what was sent
    assert s.handle("stop", {})["stopped_job"] is True
    rec = s.job
    assert rec is not None and rec.recover and not rec._anchored
    seen = _home(ds, clock, s)
    assert rec._anchored and rec.rows[0][1:] == pytest.approx(before, abs=1e-9)
    _assert_homeward(ds, before, seen)


def test_a_frame_computed_for_a_job_replaced_mid_tick_is_not_sent(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = _playing(ds, clock, s)
    n_sent = len(s.link.sent)
    before = (list(ds.UB_SENT["pose"]), ds.UB_SENT["t"])
    orig = job.tick

    def tick_then_stop(odom, anchor):
        frame = orig(odom, anchor)  # the old job's frame, the slew reference advanced
        s.handle("stop", {})  # a stop lands under the lock while this tick is in flight
        return frame

    monkeypatch.setattr(job, "tick", tick_then_stop)
    clock.step(s)
    assert len(s.link.sent) == n_sent  # the old job's frame never went out
    assert (ds.UB_SENT["pose"], ds.UB_SENT["t"]) == before  # the reference is what was sent
    assert s.job is not None and s.job.recover
    seen = _home(ds, clock, s)
    _assert_homeward(ds, before[0], seen)


# ---------- 2: a parked hold ----------


def test_deadman_mid_play_with_a_parked_hold_goes_home_not_back_to_the_hold(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    tuck = kw.ROWS[1][1:]  # a tuck parked by an earlier held job; the next motion starts there
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: kw._lowstate_body(tuck, time.time()))
    ds.UB_HOLD["pose"] = list(tuck)
    job = _playing(ds, clock, s, rows=kw.LIFT, tag="lift", ticks=6)
    before = list(ds.UB_SENT["pose"])
    assert _dist_to_idle(ds, before) > 0.2
    s.last_request_t = clock.t - 60.0  # the client went quiet
    clock.t += kw.TICK
    kw._one_executor_tick(s, monkeypatch)
    assert job.cancelled and s.job is not None and s.job.recover
    seen = [list(ds.UB_SENT["pose"])]  # the deadman's own tick already streams the way home
    for _ in range(200):
        if s.job is None:
            break
        clock.t += kw.TICK  # still nobody polls: the way home outlives the silent client
        kw._one_executor_tick(s, monkeypatch)
        if ds.UB_SENT["pose"] is not None:
            seen.append(list(ds.UB_SENT["pose"]))
    assert s.job is None
    _assert_homeward(ds, before, seen)
    assert ds.UB_HOLD["pose"] == list(tuck)  # the way home neither parks nor clears a hold


# ---------- 3: a refused job ----------


def test_a_refused_arm_job_leaves_no_way_home(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: None)  # no measured joints: no re-grab
    job = ds.UpperBodyJob(kw.ODOM, kw.ROWS, hold=False, tag="reach")
    s.job = job
    clock.run_until(s, lambda: s.job is not job)
    assert s.last_result["status"] == "error" and "refused" in s.last_result["reason"]
    assert s.job is None and ds.UB_SENT["pose"] is None


# ---------- 4: after KILL ----------


def test_halt_and_stop_after_kill_install_no_way_home(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    kw._keeping(ds, clock, s, keep_s=10.0)
    assert ds.UB_SENT["pose"] is not None
    s._kill("test")
    assert s.job is None and s.sonic_started is False
    s._halt("deck")
    assert s.job is None
    assert s.handle("stop", {})["stopped_job"] is False
    assert s.job is None
    clock.step(s)
    assert s.job is None and ds.UB_SENT["pose"] is None


# ---------- 5: the drive's word ----------


def test_get_state_never_reports_the_way_home_as_the_stage_result(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = kw._keeping(ds, clock, s, keep_s=10.0, tag="present")
    assert s.handle("upper_body_release", {})["keep_ended"] is True
    rec = s.job
    assert rec is not None and rec.recover
    st = s.handle("get_state", {})
    assert st["job"]["type"] == "upper_body" and st["job"]["recover"] is True
    assert st["last_result"]["tag"] == "present" and st["last_result"]["keep_ended"] == "released"
    # the terminal-phase window: the way home ended, the executor has not dropped it yet
    rec.phase = "ended"
    rec.result = {"status": "done", "tag": rec.tag, "elapsed_s": 2.0, "held": False}
    st = s.handle("get_state", {})
    assert st["job_active"] is False and st["job"] is None
    assert st["last_result"] is job.result


def test_a_walk_waits_for_the_way_home_and_an_arm_request_takes_over(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    kw._keeping(ds, clock, s, keep_s=10.0)
    s.handle("stop", {})
    assert s.job is not None and s.job.recover
    assert "already active" in s._guard_motion()
    assert s._guard_motion(splice="upper_body") is None


# ---------- the cap ----------


def test_a_way_longer_than_the_cap_peaks_above_the_rate_as_documented(ds):
    start = list(ds.SONIC_IDLE_UB)
    start[4] -= 3.0  # three radians from idle on one joint: the furthest a joint can be
    rows = ds.recover_rows(start)
    assert rows[-1][0] == pytest.approx(ds.UB_MAX_S)
    speeds = [abs(b[5] - a[5]) / (b[0] - a[0]) for a, b in zip(rows, rows[1:])]
    assert ds.UB_RECOVER_RATE_RAD_S < max(speeds) <= (math.pi / 2) * 3.0 / ds.UB_MAX_S * 1.001
