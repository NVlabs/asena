"""The gentle way home: whenever an arm job leaves the arms out, the drive streams them
back to SONIC's own idle, eased, no joint faster than UB_RECOVER_RATE_RAD_S, and only then goes
silent. Before, it went silent with the arms out and SONIC's staleness watchdog snapped them home in
one motion. The paths: an arm job's own end without a hold, a keep that expires, a release, a stop,
a HALT, the battery floor, a lost client. KILL is not softened.

Built on the keep-window tests' drive (tests/test_drive_keep_window.py): the real executor, one
tick at a time, against a fake SONIC link that records every frame."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/sonic"))
sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))
pytest.importorskip("zmq")

import test_drive_keep_window as kw  # noqa: E402  the drive, the clock, the fake SONIC

ds_fixture = kw.ds
_arm_state = kw._arm_state  # autouse: the measured joints and the module state, per test


@pytest.fixture(scope="module")
def ds():
    import importlib

    return importlib.import_module("drive_server")


def _ub_of(frame_bytes, ds):
    """The upper-body vector a planner frame carries, or None."""
    wire = sys.modules.get("wire") or __import__("wire")
    try:
        msg = wire.decode_planner_frame(frame_bytes)
    except AttributeError:  # no decoder on this build: read what the drive last sent
        return list(ds.UB_SENT["pose"]) if ds.UB_SENT["pose"] else None
    return msg.get("upper_body")


def _drive_home(ds, clock, s, max_ticks=200):
    """Tick until the way home has ended; returns the upper-body vectors streamed meanwhile."""
    seen = []
    for _ in range(max_ticks):
        job = s.job
        if job is None or not getattr(job, "recover", False):
            break
        clock.step(s)
        if ds.UB_SENT["pose"] is not None:
            seen.append(list(ds.UB_SENT["pose"]))
    return seen


def _max_rate(seen, dt):
    worst = 0.0
    for a, b in zip(seen, seen[1:]):
        worst = max(worst, max(abs(y - x) for x, y in zip(a, b)) / dt)
    return worst


# ---------- the rows ----------


def test_the_way_home_ends_on_sonic_idle_eased_and_within_the_rate(ds):
    start = list(ds.SONIC_IDLE_UB)
    start[4] -= 1.0  # the right shoulder pitched 1 rad forward
    rows = ds.recover_rows(start)
    assert rows[0][1:] == pytest.approx(start) and rows[-1][1:] == pytest.approx(ds.SONIC_IDLE_UB)
    t = [r[0] for r in rows]
    assert t == sorted(t) and t[-1] >= ds.UB_RECOVER_MIN_S
    # the cosine: slow at both ends, fastest in the middle, never past the rate
    speeds = [abs(b[5] - a[5]) / (b[0] - a[0]) for a, b in zip(rows, rows[1:])]
    assert speeds[0] < speeds[len(speeds) // 2] and speeds[-1] < speeds[len(speeds) // 2]
    assert max(speeds) <= ds.UB_RECOVER_RATE_RAD_S * 1.001


def test_no_way_home_when_the_arms_are_home_or_unknown(ds):
    assert ds.recover_rows(list(ds.SONIC_IDLE_UB)) is None
    assert ds.recover_rows([v + 0.03 for v in ds.SONIC_IDLE_UB]) is None
    assert ds.recover_rows([0.0] * 16) is None
    assert ds.recover_rows([float("nan")] * 17) is None
    assert ds.recover_rows(None) is None


def test_a_long_way_home_is_capped_at_the_longest_motion(ds):
    start = [v + 3.0 for v in ds.SONIC_IDLE_UB]
    rows = ds.recover_rows(start)
    assert rows[-1][0] == pytest.approx(ds.UB_MAX_S)


def test_sonic_idle_is_the_measured_constant():
    import drive_server

    from capra.device import upper_body as ub

    assert drive_server.SONIC_IDLE_UB == tuple(round(v, 3) for v in ub.SONIC_IDLE)


# ---------- the executor ----------


def test_an_arm_job_that_ends_without_a_hold_streams_home_then_goes_silent(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = ds.UpperBodyJob(kw.ODOM, kw.ROWS, hold=False, tag="reach")
    s.job = job
    clock.run_until(s, lambda: s.job is not job)
    assert s.job is not None and s.job.recover and s.job.tag == "recover:after reach"
    assert s.last_result is job.result  # the motion's own result stays the drive's word
    silenced = s.link.silenced
    seen = _drive_home(ds, clock, s)
    assert s.job is None and seen
    assert seen[-1] == pytest.approx(list(ds.SONIC_IDLE_UB), abs=1e-6)
    assert _max_rate(seen, kw.TICK) <= ds.UB_RECOVER_RATE_RAD_S * 1.05
    clock.step(s)
    assert s.link.silenced > silenced  # only now silent: SONIC's idle is where the arms are


def test_a_held_job_parks_and_does_not_go_home(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = ds.UpperBodyJob(kw.ODOM, kw.ROWS, hold=True, tag="tuck")
    s.job = job
    clock.run_until(s, lambda: s.job is not job)
    assert s.job is None and ds.UB_HOLD["pose"] is not None


def test_a_keep_that_expires_goes_home_gently(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = kw._keeping(ds, clock, s, keep_s=1.0)
    clock.run_until(s, lambda: s.job is not job)
    assert job.keep_ended == "expired"
    assert s.job is not None and s.job.recover
    seen = _drive_home(ds, clock, s)
    assert seen and seen[-1] == pytest.approx(list(ds.SONIC_IDLE_UB), abs=1e-6)
    assert _max_rate(seen, kw.TICK) <= ds.UB_RECOVER_RATE_RAD_S * 1.05


@pytest.mark.parametrize("how", ["halt", "stop", "release"])
def test_halt_stop_and_release_go_home_gently(ds, monkeypatch, how):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = kw._keeping(ds, clock, s, keep_s=10.0)
    if how == "halt":
        s._halt("test")
        assert s.armed is False
    elif how == "stop":
        assert s.handle("stop", {})["stopped_job"] is True
    else:
        assert s.handle("upper_body_release", {})["keep_ended"] is True
    assert job.cancelled
    rec = s.job
    assert rec is not None and rec.recover and rec.tag.startswith("recover:")
    assert rec.rows[0][1:] == pytest.approx(job._last)  # from where the arms were held
    seen = _drive_home(ds, clock, s)
    assert seen and seen[-1] == pytest.approx(list(ds.SONIC_IDLE_UB), abs=1e-6)
    assert _max_rate(seen, kw.TICK) <= ds.UB_RECOVER_RATE_RAD_S * 1.05


def test_the_deadman_spares_the_way_home_and_starts_one_for_an_arm_it_drops(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = kw._keeping(ds, clock, s, keep_s=10.0)
    s.last_request_t = clock.t - 60.0  # the client went quiet a minute ago
    clock.t += kw.TICK
    kw._one_executor_tick(s, monkeypatch)
    assert job.cancelled and s.job is not None and s.job.recover
    s.last_request_t = clock.t - 60.0
    assert s._heartbeat_lost(clock.t) is False  # the way home outlives a silent client
    for _ in range(200):
        if s.job is None:
            break
        clock.t += kw.TICK  # no client poll: the deadman stays tripped
        kw._one_executor_tick(s, monkeypatch)
    assert s.job is None


def test_the_battery_floor_turns_an_arm_job_into_the_way_home(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = kw._keeping(ds, clock, s, keep_s=10.0)
    s.odom = kw.Odom(soc=19)
    s._floor_check_t = -math.inf  # sample the floor on this tick
    clock.step(s)
    assert s._battery_floor and job.cancelled
    assert s.job is not None and s.job.recover
    assert s.last_result == {"status": "stopped", "reason": "battery floor"}
    s._floor_check_t = -math.inf
    clock.step(s)  # the floor stays tripped: the way home runs on
    assert s.job is not None and s.job.recover


def test_a_new_motion_takes_over_from_the_way_home(ds, monkeypatch):
    clock = kw.Clock(ds, monkeypatch)
    s = kw._server(ds)
    job = ds.UpperBodyJob(kw.ODOM, kw.ROWS, hold=False, tag="reach")
    s.job = job
    clock.run_until(s, lambda: s.job is not job)
    assert s.job.recover
    for _ in range(4):
        clock.step(s)
    here = list(ds.UB_SENT["pose"])
    rows = [[0.0] + here, [1.0] + here]
    ok = s.handle("upper_body_traj", {"rows": rows, "hold": False})
    assert ok["status"] == "ok", ok
    assert not getattr(s.job, "recover", False)
