"""Unit tests for the drive-server fixes from the hardware session.

Each test pins a failure mode observed live on the robot:
- anchor estimator runaway on strings of pure turns (rotate-evidence gating)
- "stall" reported for jobs that ended inside the arrival tolerance
- SONIC log scanning missing/refiring events (line-count cursor)
- sonic_start silently lost while the binary was still deserializing TRT
  engines (Init Done gate)
"""

import math
import os
import sys
import threading
import time
import types

_SONIC = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "backends", "g1_real", "sonic"))
sys.path.insert(0, _SONIC)

import drive_server as ds  # noqa: E402


def odom_at(x=0.0, y=0.0, yaw=0.0, vx=0.0, vy=0.0, yaw_speed=0.0):
    return {"position": [x, y, 0.8], "yaw": yaw,
            "velocity": [vx, vy], "yaw_speed": yaw_speed, "fresh": True}


# ---- anchor-drift estimator: rotate-evidence gating ---------------------------

def _cal_server():
    s = ds.DriveServer.__new__(ds.DriveServer)
    s.anchor_err = 0.0
    s._face_target = None
    s._face_t0 = s._face_still_t0 = 0.0
    return s


def _face_job(target):
    return types.SimpleNamespace(cal=("face", target))


def test_face_evidence_rejected_during_spinup(monkeypatch):
    """A turn's spin-up (still base, full remaining rotation as 'error') must
    not feed the estimator — this inflated anchor_err to +34 deg on hardware."""
    t = [1000.0]
    monkeypatch.setattr(ds.time, "monotonic", lambda: t[0])
    s = _cal_server()
    target = math.radians(45.0)
    # robot still at yaw 0, commanded to face 45 deg — spin-up window
    for _ in range(20):  # 2 s of ticks, inside FACE_CAL_WARMUP_S
        s._anchor_cal(_face_job(target), odom_at(yaw=0.0))
        t[0] += 0.1
    assert s.anchor_err == 0.0


def test_face_evidence_rejected_while_turning(monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(ds.time, "monotonic", lambda: t[0])
    s = _cal_server()
    target = math.radians(45.0)
    for _ in range(60):  # way past warmup, but the base is actively turning
        s._anchor_cal(_face_job(target), odom_at(yaw=0.2, yaw_speed=0.4))
        t[0] += 0.1
    assert s.anchor_err == 0.0


def test_face_evidence_accepted_at_true_equilibrium(monkeypatch):
    """After warmup + sustained stillness the residual IS the anchor error."""
    t = [1000.0]
    monkeypatch.setattr(ds.time, "monotonic", lambda: t[0])
    s = _cal_server()
    target = math.radians(10.0)
    # SONIC 'arrived' in its own frame but odometry says yaw=0: 10 deg residual
    for _ in range(int((ds.FACE_CAL_WARMUP_S + ds.FACE_CAL_STILL_S) / 0.1) + 20):
        s._anchor_cal(_face_job(target), odom_at(yaw=0.0))
        t[0] += 0.1
    assert s.anchor_err > 0.0
    assert abs(s.anchor_err - target) < math.radians(3.0)  # converging toward it


def test_face_target_change_restarts_warmup(monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(ds.time, "monotonic", lambda: t[0])
    s = _cal_server()
    # converge warmup on target A, then switch to target B: no instant evidence
    a, b = math.radians(10.0), math.radians(55.0)
    for _ in range(int(ds.FACE_CAL_WARMUP_S / 0.1) + 10):
        s._anchor_cal(_face_job(a), odom_at(yaw=a))  # zero residual on A
        t[0] += 0.1
    assert s.anchor_err == 0.0
    for _ in range(10):  # 1 s on B — inside B's fresh warmup window
        s._anchor_cal(_face_job(b), odom_at(yaw=a))
        t[0] += 0.1
    assert s.anchor_err == 0.0


def test_move_evidence_unaffected_by_gate():
    s = _cal_server()
    job = types.SimpleNamespace(cal=("move", math.radians(15.0)))
    s._anchor_cal(job, odom_at(vx=0.3, vy=0.0))  # walking along odom +x
    assert s.anchor_err > 0.0


# ---- stall-at-tolerance reclassification --------------------------------------

def _age_stall_clocks(job):
    now = time.monotonic()
    job.t_start = now - ds.STALL_S - ds.STALL_GRACE_S - 1.0
    job._t_progress = now - ds.STALL_S - 1.0


def test_move_delta_stall_inside_tol_is_arrived():
    job = ds.MoveDeltaJob(odom_at(), dx=0.5, dy=0.0, dtheta_rad=0.0)
    job.phase = "rotate"
    job._best_err = 0.0
    _age_stall_clocks(job)
    frame = job.tick(odom_at(x=0.42, yaw=math.radians(6.0)), 0.0)
    assert frame is None
    assert job.result["status"] == "arrived"  # err 0.08 m <= ARRIVE_TOL_M


def test_move_delta_stall_outside_tol_stays_stall():
    job = ds.MoveDeltaJob(odom_at(), dx=1.0, dy=0.0, dtheta_rad=0.0)
    job._best_err = 0.0
    _age_stall_clocks(job)
    frame = job.tick(odom_at(x=0.3), 0.0)
    assert frame is None
    assert job.result["status"] == "stall"


def test_follow_path_stall_at_endpoint_is_done():
    job = ds.FollowPathJob(odom_at(), [(0.5, 0.0)])
    job._best_rem = 0.0
    _age_stall_clocks(job)
    frame = job.tick(odom_at(x=0.44), 0.0)
    assert frame is None
    assert job.result["status"] == "done"  # end_dist 0.06 m <= ARRIVE_TOL_M


def test_follow_path_stall_far_from_endpoint_stays_stall():
    job = ds.FollowPathJob(odom_at(), [(2.0, 0.0)])
    job._best_rem = 0.0
    _age_stall_clocks(job)
    frame = job.tick(odom_at(x=0.5), 0.0)
    assert frame is None
    assert job.result["status"] == "stall"


# ---- SONIC log scanner: line-count cursor -------------------------------------

class FakeSupervisor:
    def __init__(self):
        self.lines: list[str] = []

    def feed(self, *lines):
        self.lines.extend(lines)

    def status(self):
        return {"log_lines": len(self.lines), "log_tail": self.lines[-5:]}

    def tail(self, n):
        return self.lines[-n:] if n > 0 else []


def _scan_server(sup):
    s = ds.DriveServer.__new__(ds.DriveServer)
    s.supervisor = sup
    s.sonic_started = True
    s.anchor_suspect = False
    s._went_silent = False
    s._planner_restart_midjob = False
    s._log_scanned = 0
    s._lock = threading.Lock()
    s.job = object()  # no t_start attr -> treated as an OLD job (age huge)
    s.last_result = None
    return s


def test_scan_detects_midjob_planner_timeout_once():
    sup = FakeSupervisor()
    s = _scan_server(sup)
    sup.feed("tick", "Planner timeout - reset to IDLE and cleared buffer")
    s._scan_sonic_log()
    assert s.job is None and s._went_silent
    assert "starved" in s.last_result["reason"]
    # already-scanned lines must not re-fire on the next pass
    s.job, s.last_result = object(), None
    s._scan_sonic_log()
    assert s.job is not None and s.last_result is None


def test_scan_absorbs_planner_timeout_during_job_spinup():
    """A between-jobs staleness marker scanned just AFTER the next job
    started (PTY latency) must not abort that job — it reports starvation that
    precedes it. Instead the executor is asked to re-send command{start}."""
    sup = FakeSupervisor()
    s = _scan_server(sup)
    s.job = types.SimpleNamespace(t_start=time.monotonic())  # job just started
    sup.feed("Planner timeout - reset to IDLE and cleared buffer")
    s._scan_sonic_log()
    assert s.job is not None          # job survives
    assert s.last_result is None
    assert s._went_silent
    assert s._planner_restart_midjob  # executor will re-engage the planner


def test_scan_detects_reset_marker_and_locks_motion():
    sup = FakeSupervisor()
    s = _scan_server(sup)
    sup.feed("normal line", "reinitialize_heading_ after planner error")
    s._scan_sonic_log()
    assert s.anchor_suspect
    assert "reset" in s.last_result["reason"]


def test_scan_batches_are_each_processed_once():
    sup = FakeSupervisor()
    s = _scan_server(sup)
    sup.feed("a", "b")
    s._scan_sonic_log()
    assert s.job is not None  # benign lines: no action
    sup.feed("c", "Planner timeout mid-job")
    s._scan_sonic_log()
    assert s.job is None  # the new batch was seen


# ---- sonic_start Init Done gate ------------------------------------------------

class _StubLink:
    connected = False
    #: sonic_start branches on this: `thor` anchors once per process, `legacy`
    #: re-anchors on every start. The stub lacked it entirely, so the attribute
    #: lookup raised AttributeError and took out three unrelated tests.
    codec = "thor"

    def __init__(self, codec: str = "thor"):
        self.sent = []
        self.codec = codec

    def send(self, msg):
        self.sent.append(msg)


class _StubOdom:
    def snapshot(self):
        return odom_at()


def _start_server(init_done, codec: str = "thor"):
    s = ds.DriveServer.__new__(ds.DriveServer)
    s.allow_motion = True
    s.armed = True
    s.sonic_started = False
    s.anchor_yaw = s.anchor_err = 0.0
    s.anchor_suspect = False
    s._face_target = None
    s._face_t0 = s._face_still_t0 = 0.0
    s._went_silent = False
    s._log_scanned = 0
    s._lock = threading.Lock()
    s.job = None
    s.last_result = None
    s.last_request_t = time.monotonic()
    s.odom = _StubOdom()
    s.link = _StubLink(codec)
    s.supervisor = types.SimpleNamespace(
        loaded=True, init_done=init_done,
        status=lambda: {"log_lines": 3}, tail=lambda n: [])
    return s


def test_sonic_start_refused_until_init_done():
    s = _start_server(init_done=False)
    resp = s.handle("sonic_start", {})
    assert resp["status"] == "error" and "initializing" in resp["message"]
    assert not s.sonic_started and not s.link.sent


def test_sonic_start_force_overrides_gate():
    s = _start_server(init_done=False)
    resp = s.handle("sonic_start", {"force": True})
    assert resp["status"] == "ok" and s.sonic_started


def test_sonic_start_proceeds_after_init_done_and_skips_log_history():
    s = _start_server(init_done=True)
    resp = s.handle("sonic_start", {})
    assert resp["status"] == "ok" and s.sonic_started and s.link.sent
    assert s._log_scanned == 3  # pre-start log lines can't be treated as faults


# ---- repeated sonic_start must NOT re-capture the anchor -------------
# The binary anchors once per process and ignores later command{start}; if the
# drive server re-captures anchor_yaw on a re-start, the accumulated heading
# change becomes frame error (measured live: ~140° runaway after a battery run).

def test_repeat_sonic_start_REBINDS_anchor_on_legacy():
    """deploy_backup re-anchors on every start+planner=True, so we must too.

    Not doing this produced a 142 deg stale frame on hardware:
    anchor_yaw was captured at +15.1 deg while the robot sat at -127.2, so a
    commanded +120 (LEFT) reached SONIC as -97.7 and it turned RIGHT. The guard
    keyed on the SONIC pid, which is the constant string "external" under
    --keep-external-sonic, so a human relaunch never re-bound it.
    """
    s = _start_server(init_done=True, codec="legacy")

    class Odom:
        yaw = 0.3

        def snapshot(self):
            return odom_at(yaw=self.yaw)

    s.odom = Odom()
    assert s.handle("sonic_start", {})["status"] == "ok"
    assert s.anchor_yaw == 0.3
    s.anchor_err = 0.05
    s.odom.yaw = -2.1                 # human relaunched SONIC after turning
    assert s.handle("sonic_start", {})["status"] == "ok"
    assert s.anchor_yaw == -2.1       # RE-BOUND to the new heading
    assert s.anchor_err == 0.0        # and the drift estimate reset with it


def test_repeat_sonic_start_keeps_anchor_after_heading_change():
    """THOR codec only. `main` anchors once per process, so re-capturing there
    injects the accumulated heading change as frame error.

    deploy_backup (legacy) does the OPPOSITE — a fresh start+planner=True
    RE-ANCHORS, which nav_eval's _reinit_planner depends on. Not re-binding
    there produced a 142 deg stale frame on hardware that turned
    every LEFT command into a RIGHT one. See the legacy test below."""
    s = _start_server(init_done=True)
    class Odom:
        yaw = 0.3
        def snapshot(self):
            return odom_at(yaw=self.yaw)
    s.odom = Odom()
    assert s.handle("sonic_start", {})["status"] == "ok"
    assert s.anchor_yaw == 0.3
    s.anchor_err = 0.05          # estimator has learned some drift since
    s.odom.yaw = -2.1            # robot turned a lot (battery / smoke run)
    assert s.handle("sonic_start", {})["status"] == "ok"
    assert s.anchor_yaw == 0.3   # unchanged — binary never re-anchored
    assert s.anchor_err == 0.05  # learned drift survives too


def test_sonic_start_rebinds_anchor_for_a_fresh_binary():
    s = _start_server(init_done=True)
    s.supervisor = types.SimpleNamespace(
        loaded=True, init_done=True,
        status=lambda: {"log_lines": 0, "pid": 111}, tail=lambda n: [])
    class Odom:
        yaw = 0.3
        def snapshot(self):
            return odom_at(yaw=self.yaw)
    s.odom = Odom()
    assert s.handle("sonic_start", {})["status"] == "ok"
    assert s.anchor_yaw == 0.3
    # reload: new binary process = new pid = fresh binary-side anchor
    s.supervisor = types.SimpleNamespace(
        loaded=True, init_done=True,
        status=lambda: {"log_lines": 0, "pid": 222}, tail=lambda n: [])
    s.sonic_started = False
    s.odom.yaw = -2.1
    assert s.handle("sonic_start", {})["status"] == "ok"
    assert s.anchor_yaw == -2.1  # re-captured for the new process


def test_drive_listen_returns_immediately_and_result_polls():
    """The drive's listen JOINED the capture thread on the
    REP thread, so a listen during a walk blocked the heartbeats the
    executor's deadman watches — the walk aborted 'client heartbeat lost'
    because the robot was busy listening. Same async shape as the facade
    now."""
    import time

    d = ds.DriveServer.__new__(ds.DriveServer)
    d._listen = {}
    d._auth_token = None
    d.odom = types.SimpleNamespace(
        snapshot=lambda: types.SimpleNamespace(x=0, y=0, yaw=0, vx=0, vy=0,
                                               yaw_speed=0, t=time.monotonic()))
    d.job = None
    d._walked_m = 0.0
    d._odom_prev = None
    t0 = time.monotonic()
    r = d.handle("listen", {"seconds": 3})
    assert time.monotonic() - t0 < 0.5, "listen held the REP"
    assert r["status"] == "ok" and r["listening"] is True
    assert d.handle("listen", {})["status"] == "error", "one at a time"
    g = d.handle("listen_result", {})
    assert g["status"] == "ok" and g["listening"] is True


def test_the_deadman_decision_is_the_method_the_executor_runs():
    """F4 used to recompute the predicate inline in the fault gate, which
    passes even if the executor's branch is deleted. The decision is a
    method now; the gate and the executor share it."""
    import time

    d = ds.DriveServer.__new__(ds.DriveServer)
    d.job = object()
    d.last_request_t = time.monotonic()
    assert not d._heartbeat_lost(time.monotonic())
    d.last_request_t = time.monotonic() - (ds.HEARTBEAT_TIMEOUT_S + 1)
    assert d._heartbeat_lost(time.monotonic())
    d.job = None
    assert not d._heartbeat_lost(time.monotonic()), "no job, no deadman"
    # and the executor actually calls it
    import inspect
    assert "._heartbeat_lost(" in inspect.getsource(ds.DriveServer._executor)
