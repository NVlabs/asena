"""The drive's KEEP WINDOW — after its tail an upper-body job may go on streaming the pose
it reached (phase 'keeping') for a bounded window, so the jaws can close on what the arm holds and
the next stage can splice over it before SONIC relaxes the arms. The keep expires with kept_s and
parks the hold only then; keep_s is clamped to UB_KEEP_MAX_S (a tunable); no keep outlives
the ceiling; today's job (no keep_s) ends exactly as before. Then the drive around the job (step 2):
get_state names an arm job and its phase, the guard admits a splice over a KEEPING job only, a
matching upper_body_traj splices with no gap while a mismatched row 0 is refused and the keep stays,
a jaw motion is accepted during a keep without re-arming it, every stop tier and the drive's own
aborts end a keep as they end any job, and upper_body_release ends one early."""

from __future__ import annotations

import importlib
import inspect
import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/sonic"))
sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))
pytest.importorskip("zmq")

# the reach: 2 s from the neutral elbows (0.9 rad) to 1.55 rad
ROWS = [
    [0.0] + [0.0, 0.0, 0.0, 0.2, 0.2, 0.2, -0.2, 0.0, 0.0, 0.9, 0.9, 0, 0, 0, 0, 0, 0],
    [2.0] + [0.0, 0.0, 0.0, 0.35, 0.35, 0.12, -0.12, 0.0, 0.0, 1.55, 1.55, 0, 0, 0, 0, 0, 0],
]
# a lift that starts where the reach ends (row 0 = the kept pose)
LIFT = [
    [0.0] + ROWS[1][1:],
    [1.5] + [0.0, 0.0, 0.0, 0.1, 0.35, 0.12, -0.12, 0.0, 0.0, 1.2, 1.55, 0, 0, 0, 0, 0, 0],
]
# a motion that starts nowhere near the kept pose (1 rad on every joint)
FAR = [[0.0] + [1.0] * 17, [1.0] + [1.0] * 17]
ODOM = {"yaw": 0.0, "velocity": [0.0, 0.0, 0.0], "position": [0, 0, 0.7]}
#: the executor period the tests tick at: 1/8 s is exactly representable, so the keep's clock
#: arithmetic is exact and a 3 s keep reads kept_s 3.0 (at 0.1 s ticks float drift could land the
#: expiry one tick late and read 3.1)
TICK = 0.125


@pytest.fixture(scope="module")
def ds():
    return importlib.import_module("drive_server")


@pytest.fixture(autouse=True)
def _arm_state(ds, monkeypatch):
    """Each test starts on the robot's re-grab policy (defer, never jump) with fresh measured joints
    at the pinned pose, no held pose, no slew reference and the cap at its prior — as
    tests/test_upper_body_trajectories.py's fixture does."""
    monkeypatch.setitem(ds.UB_SEED_POLICY, "unslewed_fallback", False)
    for k, v in (("why", ""), ("last_log", 0.0), ("hold_blocked_since", None)):
        monkeypatch.setitem(ds.UB_REGRAB, k, v)
    pinned = list(ds.UPPER_BODY_POSE)
    monkeypatch.setitem(ds.UB_MEASURED, "read", lambda: _lowstate_body(pinned, time.time()))
    monkeypatch.setattr(ds, "UB_KEEP_MAX_S", 30.0)  # set_tunables/apply_profile mutate it
    ds.UB_HOLD["pose"] = None
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None


def _lowstate_body(ub17, t):
    """A body sample as the drive's remote monitor makes one from rt/lowstate, with the 17
    upper-body joints at `ub17` (35 wire slots, legs at 0)."""
    ds = importlib.import_module("drive_server")
    remote = importlib.import_module("remote")
    q = [0.0] * 35
    for i, v in zip(ds.UB_FROM_BODY, ub17):
        q[i] = float(v)
    msg = types.SimpleNamespace(
        motor_state=[types.SimpleNamespace(q=v, dq=0.0) for v in q], imu_state=None, mode_machine=0
    )
    return remote.body_from_lowstate(msg, t=t)


class FakeLink:
    """The gripper link stand-in of tests/test_drive_gripper_gateway.py: records what the drive
    submits and fires, answers telemetry."""

    def __init__(self, side="right"):
        self.side = side
        self.calls = []
        self.fired = []
        self.seqs = []
        self.stale = False
        self.instance = 4242

    def submit(self, action, params=None, token=False):
        self.calls.append((action, dict(params or {}), token))

    def fire(self, action, params=None):
        self.fired.append(action)
        self.seqs.append((params or {}).get("seq"))

    def state(self):
        return {
            "side": self.side,
            "state": "READY",
            "width_mm": 91.0,
            "stale": self.stale,
            "instance": self.instance,
            "last_fire": None,  # the real link's ack record
        }


class Odom:
    def __init__(self, soc=80, v=0.0):
        self.soc, self.v = soc, v

    def snapshot(self):
        return {**ODOM, "velocity": [self.v, 0.0, 0.0], "fresh": True, "bms": {"soc": self.soc}}


class Sonic:
    """The SONIC link as the executor sees it: every frame sent, every silence counted."""

    codec = "thor"
    connected = alive = True

    def __init__(self):
        self.sent = []
        self.silenced = 0

    def send(self, msg):
        self.sent.append(msg)

    def silence(self):
        self.silenced += 1


def _server(ds, link=None):
    """A drive server built without __init__ (no sockets, no SONIC), armed and started, its real
    executor runnable one tick at a time (tests/test_drive_gripper_gateway.py's idiom)."""
    s = ds.DriveServer.__new__(ds.DriveServer)
    s._lock = threading.Lock()
    s.job = None
    s.last_result = None
    s.abort_reason = ""
    s._battery_floor = False
    s._floor_check_t = float("inf")  # the floor is not under test here: never sampled
    s.allow_motion = True
    s.armed = True
    s.sonic_started = True
    s.anchor_suspect = False
    s.keep_external = True
    s.world = "real"
    s._auth_token = None
    s.last_request_t = time.monotonic()
    s._pl_last = None
    s._path_len = 0.0
    s.anchor_yaw = s.anchor_err = 0.0
    s._went_silent = False
    s._planner_restart_midjob = False
    s.odom = Odom()
    s.link = Sonic()
    s.remote = types.SimpleNamespace(seen_data=True)
    s.supervisor = types.SimpleNamespace(loaded=True, init_done=True, press_o=lambda: None)
    s.announce = lambda *a, **k: None
    s.grippers = {"right": link or FakeLink()}
    return s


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


class Clock:
    """The drive's monotonic clock under the test's control. Each step is one executor tick and
    one client poll: the facade's watcher feeds the deadman while a card waits."""

    def __init__(self, ds, monkeypatch, t0=1000.0):
        self.mp, self.t = monkeypatch, t0
        monkeypatch.setattr(ds.time, "monotonic", lambda: self.t)

    def step(self, s, dt=TICK):
        self.t += dt
        s.last_request_t = self.t
        _one_executor_tick(s, self.mp)

    def run_until(self, s, done, max_ticks=400):
        for _ in range(max_ticks):
            if done():
                return
            self.step(s)
        raise AssertionError("the executor never reached the expected state")


def _keeping(ds, clock, s, keep_s, hold=False, rows=ROWS, tag="reach"):
    """Install a job with a keep and play it through its tail: it is keeping when this returns."""
    job = ds.UpperBodyJob(ODOM, rows, hold=hold, tag=tag, keep_s=keep_s)
    s.job = job
    clock.run_until(s, lambda: job.phase == "keeping" or s.job is not job)
    assert s.job is job and job.phase == "keeping"
    return job


def test_keep_streams_the_final_pose_and_reports_keeping(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    job = ds.UpperBodyJob(ODOM, ROWS, tag="reach", keep_s=12.0)
    assert job.phase == "playing" and job.keep_s == 12.0 and job.keep_left_s(clock.t) is None
    s.job = job
    clock.run_until(s, lambda: job.phase != "playing" or s.job is not job)
    # the keep began on the first tick past the tail, with the arms where the play left them
    assert s.job is job and job.phase == "keeping" and job.result is None
    el = clock.t - job.t_start
    assert ROWS[-1][0] + ds.UB_TAIL_S < el <= ROWS[-1][0] + ds.UB_TAIL_S + TICK
    assert job.t_keep0 == clock.t and job.keep_ended is None
    n = len(s.link.sent)
    for _ in range(16):  # 2 s into the keep
        clock.step(s)
    assert s.job is job and job.phase == "keeping" and job.result is None
    assert len(s.link.sent) == n + 16 and s.link.silenced == 0  # a frame every tick, no silence
    _, f = ds.wire.decode_packed(s.link.sent[-1])
    assert f["mode"] == [ds.wire.MODE_IDLE] and f["movement"] == [0.0, 0.0, 0.0]
    assert f["facing"][0] == pytest.approx(1.0) and f["facing"][1] == pytest.approx(0.0)
    assert f["upper_body_position"][9] == pytest.approx(1.55, abs=0.01)  # the kept elbow
    assert job._last[9] == pytest.approx(1.55, abs=1e-6)
    assert job.keep_left_s(clock.t) == pytest.approx(10.0)
    st = s.handle("get_state", {})
    assert st["job_active"] is True and st["last_result"] is None
    assert st["upper_body_hold"] is None  # nothing is parked while the arm is still streamed


@pytest.mark.parametrize("hold", [True, False])
def test_keep_expires_with_kept_s_and_parks_the_hold_only_then(ds, monkeypatch, hold):
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    job = _keeping(ds, clock, s, keep_s=3.0, hold=hold, tag="present")
    t_keep0 = job.t_keep0
    for _ in range(8):  # 1 s into the keep
        clock.step(s)
    assert s.job is job and ds.UB_HOLD["pose"] is None and s.last_result is None
    assert job.keep_left_s(clock.t) == pytest.approx(2.0)
    clock.run_until(s, lambda: s.job is not job)
    # an unheld keep that expires hands the arms to the drive's gentle way home
    assert (s.job is None) if hold else s.job.recover
    r = s.last_result
    assert r["status"] == "done" and r["tag"] == "present" and r["keep_ended"] == "expired"
    assert r["keep_s"] == 3.0 and r["kept_s"] == 3.0
    assert clock.t - t_keep0 == pytest.approx(3.0)  # ended on the tick the keep ran out
    assert r["elapsed_s"] == pytest.approx(t_keep0 - job.t_start + 3.0)
    assert r["held"] is hold and r["final_pose"][9] == pytest.approx(1.55, abs=1e-3)
    assert ("pose armed for later motions" in r["note"]) is hold
    # parked at expiry iff hold; a held keep goes silent that same tick, an unheld one streams
    # the arms home first (the gentle way home)
    assert (ds.UB_HOLD["pose"] is not None) is hold
    if hold:
        assert ds.UB_HOLD["pose"] == job._last
    assert s.link.silenced == (1 if hold else 0) and job.keep_ended == "expired"


def test_keep_s_is_clamped_to_the_cap(ds, tmp_path):
    assert ds.UB_KEEP_MAX_S == 30.0
    assert ds.UpperBodyJob(ODOM, ROWS, keep_s=99).keep_s == 30.0  # accepted AS the cap
    assert ds.UpperBodyJob(ODOM, ROWS, keep_s=7.5).keep_s == 7.5
    assert ds.UpperBodyJob(ODOM, ROWS, keep_s=-3).keep_s == 0.0
    assert ds.UpperBodyJob(ODOM, ROWS, keep_s=float("nan")).keep_s == 0.0
    assert ds.UpperBodyJob(ODOM, ROWS).keep_s == 0.0
    # a person changes the cap between holds without a restart: a tunable inside hard bounds, refused
    # mid-job like every tunable; a profile may set it too
    assert ds.TUNE_LIMITS["UB_KEEP_MAX_S"] == (0.0, 30.0)
    s = _server(ds)
    assert s.handle("get_tunables", {})["tunables"]["UB_KEEP_MAX_S"] == 30.0
    r = s.handle("set_tunables", {"values": {"UB_KEEP_MAX_S": 20}})
    assert r["status"] == "ok" and r["applied"] == {"UB_KEEP_MAX_S": 20.0} and r["clamped"] == []
    assert ds.UB_KEEP_MAX_S == 20.0 and ds.UpperBodyJob(ODOM, ROWS, keep_s=99).keep_s == 20.0
    r = s.handle("set_tunables", {"values": {"UB_KEEP_MAX_S": 45}})
    assert r["clamped"] == ["UB_KEEP_MAX_S"] and ds.UB_KEEP_MAX_S == 30.0
    s.job = ds.UpperBodyJob(ODOM, ROWS, keep_s=5.0)
    r = s.handle("set_tunables", {"values": {"UB_KEEP_MAX_S": 10}})
    assert r["status"] == "error" and "mid-job" in r["message"] and ds.UB_KEEP_MAX_S == 30.0
    prof = tmp_path / "keep.json"
    prof.write_text(json.dumps({"_world": "test", "UB_KEEP_MAX_S": 12}))
    assert ds.apply_profile(str(prof))["applied"] == {"UB_KEEP_MAX_S": 12.0}
    assert ds.UpperBodyJob(ODOM, ROWS, keep_s=99).keep_s == 12.0


def test_a_keep_never_outlives_the_ceiling(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    ceiling = ds.UB_TIMEOUT_S + ds.UB_KEEP_MAX_S
    # a capped keep after the longest play allowed ends by its own clock, inside the ceiling
    longest = [[0.0] + ROWS[0][1:], [ds.UB_MAX_S] + ROWS[1][1:]]
    s = _server(ds)
    _keeping(ds, clock, s, keep_s=ds.UB_KEEP_MAX_S, rows=longest)
    clock.run_until(s, lambda: s.job is None)
    r = s.last_result
    assert r["keep_ended"] == "expired" and r["kept_s"] == ds.UB_KEEP_MAX_S
    assert r["elapsed_s"] <= ceiling
    # a keep_s that escaped the clamp (a hot-patched job) still ends at the ceiling: the belt
    s = _server(ds)
    job = _keeping(ds, clock, s, keep_s=1.0, rows=longest)
    job.keep_s = 1e9
    clock.run_until(s, lambda: s.job is None)
    r = s.last_result
    assert r["status"] == "done" and r["keep_ended"] == "expired"
    assert ceiling <= r["elapsed_s"] < ceiling + TICK  # the first tick at or past the ceiling
    assert r["kept_s"] == pytest.approx(r["elapsed_s"] - (job.t_keep0 - job.t_start))
    assert s.link.silenced == 1


def test_todays_job_without_keep_s_ends_as_before(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    job = ds.UpperBodyJob(ODOM, ROWS, hold=True)  # today's call: no keep_s
    assert job.keep_s == 0.0 and job.phase == "playing" and job.keep_left_s(clock.t) is None
    s.job = job
    phases = set()
    for _ in range(100):
        if s.job is not job:
            break
        clock.step(s)
        phases.add(job.phase)
    # never 'keeping': from 'playing' straight to the terminal 'ended' on the tick of the tail
    assert s.job is None and phases == {"playing", "ended"} and job.phase == "ended"
    assert job.t_keep0 is None and job.keep_ended is None
    r = s.last_result
    assert list(r) == [
        "status",
        "tag",
        "elapsed_s",
        "held",
        "final_pose",
        "keep_s",
        "kept_s",
        "keep_ended",
        "note",
    ]
    assert {k: r[k] for k in ("keep_s", "kept_s", "keep_ended")} == {
        "keep_s": 0.0,
        "kept_s": 0.0,
        "keep_ended": None,
    }
    assert r["status"] == "done" and r["tag"] == "upper_body" and r["held"] is True
    assert "pose armed for later motions" in r["note"]
    assert r["final_pose"][9] == pytest.approx(1.55, abs=1e-3)
    el = clock.t - job.t_start
    assert r["elapsed_s"] == pytest.approx(el)
    assert ROWS[-1][0] + ds.UB_TAIL_S < el <= ROWS[-1][0] + ds.UB_TAIL_S + TICK
    assert (
        ds.UB_HOLD["pose"] == job._last and s.link.silenced == 1
    )  # parked at the tail, then silent
    # the handler's call of today still builds a job without a keep
    ds.UB_HOLD["pose"] = None
    ok = s.handle("upper_body_traj", {"rows": ROWS, "hold": False})
    assert ok["status"] == "ok" and isinstance(s.job, ds.UpperBodyJob)
    assert s.job.keep_s == 0.0 and s.job.phase == "playing"


def test_supersede_end_keep_and_seed_pin_the_splice_api(ds, monkeypatch):
    """The job-level surface the handler splice (step 2) is written against."""
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=12.0, hold=True)
    for _ in range(8):  # 1 s kept
        clock.step(s)
    # a splice: the superseded reach says how long it streamed and parks its hold (a natural end)
    reach.supersede(clock.t)
    assert reach.result["keep_ended"] == "superseded" and reach.result["kept_s"] == 1.0
    assert reach.result["status"] == "done" and reach.result["held"] is True
    assert ds.UB_HOLD["pose"] == reach._last and reach.keep_ended == "superseded"
    lift = ds.UpperBodyJob(ODOM, LIFT, tag="lift", seed=reach)
    assert lift._last == reach._last and lift._yaw == reach._yaw and lift.cal is None
    assert lift.phase == "playing" and lift.keep_s == 0.0 and lift.result is None
    # a release: ended early, nothing parked, held False
    ds.UB_HOLD["pose"] = None
    s2 = _server(ds)
    present = _keeping(ds, clock, s2, keep_s=12.0, hold=True, tag="present")
    clock.step(s2)
    clock.step(s2)
    present.end_keep(clock.t)
    assert present.result["keep_ended"] == "released" and present.result["held"] is False
    assert present.result["kept_s"] == 0.25 and ds.UB_HOLD["pose"] is None
    # a cancelled job (a stop tier dropped it) parks nothing even at a natural end
    s3 = _server(ds)
    dropped = _keeping(ds, clock, s3, keep_s=12.0, hold=True, tag="dropped")
    dropped.cancelled = True
    dropped._finish_done(1.0, clock.t)
    assert dropped.result["held"] is False and ds.UB_HOLD["pose"] is None
    # ENDED ONCE: a second end of the superseded reach — the tick's
    # expiry, a release — is a no-op: the first result stands, nothing is parked again
    r0 = reach.result
    reach._finish_done(1.0, clock.t, ended="expired")
    assert reach.result is r0 and reach.keep_ended == "superseded" and reach.phase == "ended"
    assert ds.UB_HOLD["pose"] is None


# ---- drive step 2: the drive around the job ------------------------------------------------------

#: the facade's stage tags: 'stage:<chain_id>:<k>:<name>',
#: chain_id the chain's slot t as its record prints it — two chains never share one, so another
#: chain's stage of the same number and name (present over present) is another word to the drive,
#: which compares a tag whole and parses nothing. Two chains' worth, half a minute apart:
CHAIN_A = "1759050000.123456"
CHAIN_B = "1759050031.987654"
T_REACH = f"stage:{CHAIN_A}:1:reach"
T_PRESENT = f"stage:{CHAIN_A}:2:present"
T_LIFT = f"stage:{CHAIN_A}:3:lift"
T_X2 = f"stage:{CHAIN_A}:2:x"
T_X4 = f"stage:{CHAIN_A}:4:x"
T_OTHER = f"stage:{CHAIN_B}:9:other"
BUSY = "a motion job is already active (stop it first)"


def test_get_state_names_an_upper_body_job_and_its_phase(ds, monkeypatch):
    """An arm job reads as an upper_body job, not as the job_info fallback {'type': 'set_velocity'}."""
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    job = ds.UpperBodyJob(ODOM, ROWS, hold=True, tag=T_REACH, keep_s=12.0)
    s.job = job
    st = s.handle("get_state", {})
    assert st["job"] == {
        "type": "upper_body",
        "recover": False,  # the drive's own way home, not a request
        "tag": T_REACH,
        "phase": "playing",
        "hold": True,
        "elapsed_s": 0.0,
        "keep_s": 12.0,
        "keep_left_s": None,
    }
    assert st["job_active"] is True
    clock.run_until(s, lambda: job.phase == "keeping")
    st = s.handle("get_state", {})
    assert st["job"]["phase"] == "keeping" and st["job"]["keep_left_s"] == 12.0
    assert st["job"]["elapsed_s"] == pytest.approx(clock.t - job.t_start)
    for _ in range(16):  # 2 s into the keep: the card's countdown
        clock.step(s)
    st = s.handle("get_state", {})
    assert st["job"]["keep_left_s"] == pytest.approx(10.0) and st["job_active"] is True
    assert st["last_result"] is None
    # the other jobs keep their labels, and the fallback still names the rest
    s.job = ds.FollowPathJob(ODOM, [(1.0, 0.0)], tag="walk")
    assert s.handle("get_state", {})["job"]["type"] == "follow_path"
    s.job = ds.SetVelocityJob(0.1, 0.0, 0.0, 1.0)
    assert s.handle("get_state", {})["job"] == {"type": "set_velocity"}
    s.job = None
    assert s.handle("get_state", {})["job"] is None


def test_the_guard_admits_only_a_keeping_arm_job_for_an_upper_body_splice(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    job = ds.UpperBodyJob(ODOM, ROWS, tag="reach", keep_s=12.0)
    s.job = job
    assert s._guard_motion() == BUSY
    assert s._guard_motion(splice=True) == BUSY  # a walk never splices over the arms
    assert s._guard_motion(splice="upper_body") == BUSY  # a PLAYING arm job is not spliced
    clock.run_until(s, lambda: job.phase == "keeping")
    assert s._guard_motion(splice="upper_body") is None
    assert s._guard_motion() == BUSY and s._guard_motion(splice=True) == BUSY
    assert s.handle("follow_path", {"waypoints": [[1.0, 0.0]]})["message"] == BUSY
    assert s.job is job and job.phase == "keeping"
    # the string never admits an arm motion over a walk
    s.job = ds.FollowPathJob(ODOM, [(1.0, 0.0)], tag="walk")
    assert s._guard_motion(splice="upper_body") == BUSY and s._guard_motion(splice=True) is None
    assert s.handle("upper_body_traj", {"rows": ROWS})["message"] == BUSY
    # the parameter keeps its name and default: tests/test_authority.py stubs `lambda splice=False`
    assert inspect.signature(ds.DriveServer._guard_motion).parameters["splice"].default is False


def test_a_matching_upper_body_traj_splices_over_a_keep(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=12.0, tag=T_REACH)
    for _ in range(8):  # 1 s kept
        clock.step(s)
    n_sent = len(s.link.sent)
    kept = list(reach._last)
    r = s.handle(
        "upper_body_traj", {"rows": LIFT, "hold": True, "tag": T_LIFT, "keep_s": 0.0}
    )
    assert r == {
        "status": "ok",
        "spliced": True,
        "accepted": {"rows": 2, "duration_s": 1.5, "hold": True, "keep_s": 0.0},
    }
    lift = s.job
    assert isinstance(lift, ds.UpperBodyJob) and lift is not reach and lift.tag == T_LIFT
    assert lift.phase == "playing" and lift._last == kept and lift._yaw == reach._yaw
    # the superseded reach is the last_result: how long it streamed and why it ended
    lr = s.last_result
    assert lr is reach.result and lr["status"] == "done" and lr["tag"] == T_REACH
    assert lr["keep_ended"] == "superseded" and lr["kept_s"] == 1.0 and lr["held"] is False
    assert ds.UB_HOLD["pose"] is None  # an earlier stage rides the wire with hold False
    assert ds.UB_SENT["pose"] is not None  # the slew reference lives on: no gap
    clock.step(s)
    assert len(s.link.sent) == n_sent + 1 and s.link.silenced == 0
    _, f = ds.wire.decode_packed(s.link.sent[-1])
    elbow = f["upper_body_position"][9]
    assert abs(elbow - 1.55) <= ds.UB_MAX_RATE * TICK + 1e-6  # within one slew step of the kept
    assert elbow < 1.55  # and already on its way to the lift's 1.2
    assert f["mode"] == [ds.wire.MODE_IDLE] and f["movement"] == [0.0, 0.0, 0.0]
    assert f["facing"][0] == pytest.approx(1.0) and f["facing"][1] == pytest.approx(0.0)
    st = s.handle("get_state", {})
    assert st["job"]["tag"] == T_LIFT and st["job"]["phase"] == "playing"
    assert st["last_result"]["keep_ended"] == "superseded"
    # the lift plays out as any job: its hold parked at the tail, then silence
    clock.run_until(s, lambda: s.job is None)
    lr = s.last_result
    assert lr["tag"] == T_LIFT and lr["held"] is True and lr["status"] == "done"
    assert lr["keep_ended"] is None and lr["kept_s"] == 0.0
    assert ds.UB_HOLD["pose"] == lift._last and s.link.silenced == 1
    assert lift._last[9] == pytest.approx(1.2, abs=1e-3)


def test_a_mismatched_row_0_is_refused_and_the_keep_stays(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=12.0, tag="reach")
    clock.step(s)
    left = reach.keep_left_s(clock.t)
    r = s.handle("upper_body_traj", {"rows": FAR, "tag": "wrong"})
    dev = max(abs(1.0 - v) for v in reach._last)
    assert r["status"] == "error"
    assert r["message"].startswith(
        f"row 0 must start at the kept pose ({dev:.2f} rad off); kept: ["
    )
    assert "held" not in r["message"]
    assert s.job is reach and reach.phase == "keeping" and reach.keep_ended is None
    assert reach.keep_left_s(clock.t) == left and s.last_result is None
    clock.step(s)  # still streaming the kept pose
    assert s.job is reach and s.link.silenced == 0
    _, f = ds.wire.decode_packed(s.link.sent[-1])
    assert f["upper_body_position"][9] == pytest.approx(1.55, abs=0.01)
    # without a keep the gate reads the HELD pose, with today's text
    s2 = _server(ds)
    ds.UB_HOLD["pose"] = list(ds.UPPER_BODY_POSE)
    r = s2.handle("upper_body_traj", {"rows": FAR})
    assert r["status"] == "error" and s2.job is None
    assert (
        r["message"].startswith("row 0 must start at the held pose (")
        and "; held: [" in r["message"]
    )


def test_a_refused_splice_keeps_old_last_result_untouched(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=12.0, tag="reach")
    earlier = {"status": "arrived", "tag": "walk-3"}  # what the facade last read
    s.last_result = earlier
    refusals = [
        ({"rows": FAR}, "kept pose"),
        ({"rows": [[0.0] * 18]}, "rows must be"),
        ({"rows": LIFT, "keep_s": "soon"}, "non-numeric keep_s"),
        ({"rows": LIFT, "keep_s": True}, "non-numeric keep_s"),  # float(True) is a 1 s keep
        ({"rows": LIFT, "over": T_OTHER}, f"the drive keeps 'reach', not '{T_OTHER}'"),
    ]
    for params, text in refusals:
        r = s.handle("upper_body_traj", params)
        assert r["status"] == "error" and text in r["message"], r
        assert s.job is reach and reach.phase == "keeping" and s.last_result is earlier
    s.odom = Odom(v=0.3)  # the base moving: refused after the gate, still before the lock
    r = s.handle("upper_body_traj", {"rows": LIFT})
    assert "standing still" in r["message"]
    assert s.job is reach and reach.phase == "keeping" and s.last_result is earlier
    # the accepted splice is what replaces it, with the superseded reach's result
    s.odom = Odom()
    r = s.handle("upper_body_traj", {"rows": LIFT, "tag": "lift"})
    assert r["spliced"] is True and s.last_result is reach.result and s.job.tag == "lift"


def test_a_jaw_motion_is_accepted_during_a_keep(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    link = FakeLink()
    s = _server(ds, link)
    reach = _keeping(ds, clock, s, keep_s=12.0, tag="reach")
    t_keep0 = reach.t_keep0
    for _ in range(8):  # 1 s kept
        clock.step(s)
    r = s.handle(
        "gripper", {"side": "right", "verb": "close", "hold_nm": 0.5, "expect_width_mm": 36}
    )
    assert r["status"] == "ok" and r["queued"] == "close" and r["side"] == "right"
    verb, params, token = link.calls[-1]
    assert verb == "close" and token is True
    assert params["epoch"] == r["epoch"] and params["instance"] == 4242
    assert params["hold_nm"] == 0.5 and params["expect_width_mm"] == 36
    # the keep clock is NOT re-armed by the jaw motion: one keep per stage
    assert reach.t_keep0 == t_keep0 and reach.keep_left_s(clock.t) == pytest.approx(11.0)
    for _ in range(8):
        clock.step(s)
    assert s.job is reach and reach.phase == "keeping" and link.fired == []
    assert reach.keep_left_s(clock.t) == pytest.approx(10.0)
    st = s.handle("get_state", {})
    assert st["job"]["phase"] == "keeping" and st["job"]["keep_left_s"] == pytest.approx(10.0)
    assert st["grippers"]["right"]["state"] == "READY"


def test_stop_halt_kill_deadman_and_the_floor_end_a_keep(ds, monkeypatch):
    """Nothing new: each tier ends a keeping job exactly as it ends any job, with its own
    last_result; cancelled before the drop, so no hold is ever parked; the jaws as the gateway says."""
    clock = Clock(ds, monkeypatch)

    def keeping_server():
        link = FakeLink()
        s = _server(ds, link)
        job = _keeping(ds, clock, s, keep_s=12.0, hold=True, tag="reach")
        clock.step(s)
        assert ds.UB_HOLD["pose"] is None and s.link.silenced == 0
        return s, link, job

    # STOP (the agent's halt): the jaws freeze first, the job is cancelled and dropped
    s, link, job = keeping_server()
    assert s.handle("stop", {}) == {"status": "ok", "stopped_job": True}
    assert (s.job is None or s.job.recover) and job.cancelled is True
    assert s.last_result == {"status": "stopped"}
    assert link.fired == ["halt"] and ds.UB_HOLD["pose"] is None
    # the arms stream home gently, then the executor goes silent
    clock.run_until(s, lambda: s.job is None)
    clock.step(s)
    assert s.link.silenced >= 1 and ds.UB_SENT["pose"] is None
    assert s.handle("get_state", {})["job"] is None
    clock.t += 20.0  # a stray final tick of the dropped job parks nothing
    assert job.tick(ODOM, 0.0) is None and job.result["held"] is False
    assert ds.UB_HOLD["pose"] is None

    # HALT: disarmed, jaws frozen, the hold gone
    s, link, job = keeping_server()
    s.handle("halt", {"source": "deck"})
    # the arms stream home gently, then the executor goes silent
    assert s.job.recover and job.cancelled is True
    assert s.last_result == {"status": "halt", "source": "deck"}
    assert link.fired == ["halt"] and s.armed is False and ds.UB_HOLD["pose"] is None
    clock.run_until(s, lambda: s.job is None)
    clock.step(s)
    assert s.link.silenced >= 1

    # KILL: halt first, then the jaws go limp
    s, link, job = keeping_server()
    s.handle("kill", {"source": "deck"})
    assert s.job is None and s.last_result == {"status": "kill", "source": "deck"}
    assert link.fired == ["halt", "kill"] and s.sonic_started is False
    assert ds.UB_HOLD["pose"] is None

    # the deadman: 3 s without a request mid-keep aborts it like any job — no gripper verb; the
    # arms stream home gently, the way home outliving the silent client
    s, link, job = keeping_server()
    clock.t += ds.HEARTBEAT_TIMEOUT_S + 0.1  # nobody polled
    _one_executor_tick(s, monkeypatch)
    assert s.job.recover and job.cancelled is True
    assert s.last_result == {"status": "aborted", "reason": "client heartbeat lost"}
    assert link.fired == [] and ds.UB_HOLD["pose"] is None
    for _ in range(200):
        if s.job is None:
            break
        clock.t += TICK  # still nobody polls
        _one_executor_tick(s, monkeypatch)
    assert s.job is None and s.link.silenced >= 1

    # the battery floor: sampled by the executor, freezes the jaws once, drops the job
    s, link, job = keeping_server()
    s.odom = Odom(soc=15)
    s._floor_check_t = 0.0  # the floor is sampled on the next tick
    clock.step(s)
    assert s._battery_floor and s.job.recover  # the arms go home gently
    assert s.last_result == {"status": "stopped", "reason": "battery floor"}
    assert link.fired == ["halt"] and ds.UB_HOLD["pose"] is None
    clock.run_until(s, lambda: s.job is None)
    clock.step(s)
    assert s.link.silenced >= 1
    assert "battery floor" in s.handle("upper_body_traj", {"rows": ROWS})["message"]
    assert "battery floor" in s.handle("gripper", {"side": "right", "verb": "close"})["message"]


def test_upper_body_release_ends_a_keep_early(ds, monkeypatch):
    clock = Clock(ds, monkeypatch)
    link = FakeLink()
    s = _server(ds, link)
    present = _keeping(ds, clock, s, keep_s=12.0, hold=True, tag=T_PRESENT)
    for _ in range(4):  # 0.5 s kept
        clock.step(s)
    r = s.handle("upper_body_release", {})
    assert r == {"status": "ok", "released": True, "keep_ended": True}
    assert (s.job is None or s.job.recover) and ds.UB_HOLD["pose"] is None
    assert present.cancelled is True
    lr = s.last_result
    assert lr["status"] == "done" and lr["tag"] == T_PRESENT
    assert lr["keep_ended"] == "released" and lr["kept_s"] == 0.5 and lr["keep_s"] == 12.0
    assert lr["held"] is False and "pose armed" not in lr["note"]
    assert link.fired == [] and link.calls == []  # the jaws are untouched
    # the arms stream home gently to SONIC's idle, then the executor goes silent
    clock.run_until(s, lambda: s.job is None)
    clock.step(s)
    assert s.link.silenced >= 1 and ds.UB_SENT["pose"] is None
    assert s.handle("get_state", {})["job_active"] is False
    # a tick already in flight when the tap landed: the job is ENDED (a terminal phase — never
    # the keep's expiry branch, which a stray tick used to take at the keep's last instant), so
    # it emits the kept pose once more and parks nothing: the hold the tap cleared stays cleared,
    # the result the tap wrote stands (the executor drops the job on its next loop: silence)
    clock.t += 20.0
    assert present.phase == "ended"
    assert present.tick(ODOM, 0.0) is not None and ds.UB_HOLD["pose"] is None
    assert s.last_result is lr and present.result is lr and present.keep_ended == "released"
    # with no keep to end: today's release, a held pose cleared
    ds.UB_HOLD["pose"] = list(ds.UPPER_BODY_POSE)
    r = s.handle("upper_body_release", {})
    assert r == {"status": "ok", "released": True, "keep_ended": False}
    assert ds.UB_HOLD["pose"] is None
    # a PLAYING job is not ended by a release (a stop tier is): only the hold goes
    s2 = _server(ds)
    playing = ds.UpperBodyJob(ODOM, ROWS, hold=True, keep_s=5.0)
    s2.job = playing
    clock.step(s2)
    assert s2.handle("upper_body_release", {})["keep_ended"] is False
    assert s2.job is playing and playing.phase == "playing" and s2.last_result is None


KEEP_GONE = "the kept pose is gone (its keep ended): not played from relaxed arms"


def test_over_names_the_kept_job_and_a_gone_keep_is_refused_under_the_lock(ds, monkeypatch):
    """`over`: the caller names the kept job it splices over, and the drive
    refuses the motion unless a job in phase 'keeping' carries that tag — next to the guard, and
    again under the lock, where the executor drops an expired keep. The facade's own check before
    the submit is a check-then-act across two processes; the drive's state is the authority."""
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=12.0, tag=T_REACH)
    clock.step(s)
    # another tag than the one keeping: refused, the keep stays
    r = s.handle("upper_body_traj", {"rows": LIFT, "tag": T_LIFT, "over": T_X2})
    assert r == {
        "status": "error",
        "message": f"the drive keeps '{T_REACH}', not '{T_X2}': not played over another pose",
    }
    assert s.job is reach and reach.phase == "keeping" and s.last_result is None
    # the kept job named: the splice as before
    r = s.handle(
        "upper_body_traj",
        {"rows": LIFT, "hold": True, "tag": T_LIFT, "keep_s": 0.0, "over": T_REACH},
    )
    assert r["status"] == "ok" and r["spliced"] is True and s.job.tag == T_LIFT
    assert s.last_result is reach.result and reach.keep_ended == "superseded"
    # the lift plays out and ends (no keep of its own): nothing is kept, and a motion that names
    # the lift's tag is refused BEFORE any side effect (no planner restart, no frame, no job)
    clock.run_until(s, lambda: s.job is None)
    assert s.last_result["tag"] == T_LIFT and s._went_silent is True
    n_sent, silenced = len(s.link.sent), s.link.silenced
    r = s.handle("upper_body_traj", {"rows": LIFT, "tag": T_X4, "over": T_LIFT})
    assert r == {"status": "error", "message": KEEP_GONE}
    assert s.job is None and s.last_result["tag"] == T_LIFT
    assert len(s.link.sent) == n_sent and s.link.silenced == silenced and s._went_silent is True
    # without `over` a motion after a keep is today's fresh job (the arms in SONIC's idle, the
    # held pose gated as before): stage-less callers see nothing new
    ds.UB_HOLD["pose"] = None
    r = s.handle("upper_body_traj", {"rows": ROWS, "tag": "upper_body"})
    assert r["status"] == "ok" and r["spliced"] is False and s.job.tag == "upper_body"
    s.handle("stop", {})

    # THE RACE the early check cannot close: the keep expires between that check and the lock.
    # Reproduced by expiring it inside _ensure_planner (the handler's last step before the lock,
    # outside it): the executor's tick ends the keep and drops the job; the locked check refuses
    # instead of installing a fresh lift from relaxed arms
    ds.UB_HOLD["pose"] = None
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=1.0, tag=T_REACH)
    planner_calls = []

    def expire_inside_the_round_trip():
        planner_calls.append(reach.phase)  # the early check passed: still keeping here
        clock.t += 2.0  # past the keep
        s.last_request_t = clock.t  # not the deadman
        _one_executor_tick(s, monkeypatch)
        assert s.job is None or s.job.recover
        assert s.last_result["keep_ended"] == "expired"
        return None

    monkeypatch.setattr(s, "_ensure_planner", expire_inside_the_round_trip)
    r = s.handle(
        "upper_body_traj",
        {"rows": LIFT, "hold": True, "tag": T_LIFT, "keep_s": 0.0, "over": T_REACH},
    )
    assert planner_calls == ["keeping"]
    assert r == {"status": "error", "message": KEEP_GONE}
    assert (s.job is None or s.job.recover) and s.last_result["tag"] == T_REACH
    assert s.last_result["keep_ended"] == "expired" and ds.UB_HOLD["pose"] is None
    # the same round trip WITHOUT `over` admits the fresh job — the contract stage-less callers
    # rely on, and exactly what the chain must never do
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=1.0, tag=T_REACH)
    monkeypatch.setattr(s, "_ensure_planner", expire_inside_the_round_trip)
    r = s.handle("upper_body_traj", {"rows": LIFT, "hold": True, "tag": T_LIFT})
    assert r["status"] == "ok" and r["spliced"] is False and s.job.tag == T_LIFT


def test_a_stray_tick_of_a_superseded_job_emits_the_kept_pose_not_silence(ds, monkeypatch):
    """The executor snapshots `job` under the lock and ticks it OUTSIDE it: a splice landing while
    that tick runs leaves the OLD job's tick to finish. At the keep's last instant it took the
    expiry branch (supersede() left phase 'keeping') and returned None — the executor then went
    silent, cleared the slew reference and set _went_silent while the NEW job was installed: one
    dropped frame, the lift re-seeded from the measured joints, the next handler re-sending
    command{start}. A
    superseded job is in a terminal phase: the stray tick emits the kept pose once more."""
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=1.0, tag=T_REACH)
    while reach.keep_left_s(clock.t) > TICK + 1e-9:  # to the keep's last tick before expiry
        clock.step(s)
    assert reach.t_keep0 + reach.keep_s - clock.t == pytest.approx(TICK)  # (keep_left_s rounds)
    n_sent, silenced = len(s.link.sent), s.link.silenced
    orig_tick = reach.tick
    lift = {
        "rows": LIFT, "hold": True, "tag": T_LIFT, "keep_s": 0.0, "over": T_REACH
    }

    def racing_tick(odom, anchor):
        # the splice lands inside the old job's tick (the executor holds `reach` outside the lock)
        r = s.handle("upper_body_traj", lift)
        assert r["status"] == "ok" and r["spliced"] is True, r
        assert reach.phase == "ended" and s.job.tag == T_LIFT
        reach.tick = orig_tick
        return orig_tick(odom, anchor)  # past the keep, on a superseded job

    reach.tick = racing_tick
    clock.step(s)
    assert s.job.tag == T_LIFT and reach.keep_ended == "superseded"
    assert s.last_result is reach.result and s.last_result["keep_ended"] == "superseded"
    assert s.last_result["kept_s"] == pytest.approx(1.0)  # spliced at the keep's last instant
    # no silence, the slew reference alive, one more frame — the kept pose, byte for byte
    assert s.link.silenced == silenced and s._went_silent is False
    assert ds.UB_SENT["pose"] is not None and len(s.link.sent) == n_sent + 1
    assert s.link.sent[-1] == s.link.sent[n_sent - 1]
    _, f = ds.wire.decode_packed(s.link.sent[-1])
    assert f["upper_body_position"][9] == pytest.approx(1.55, abs=1e-6)
    # the lift's first frame is slewed from the KEPT pose, not re-seeded from the measured joints
    clock.step(s)
    assert s.job.tag == T_LIFT and s.link.silenced == silenced
    _, f1 = ds.wire.decode_packed(s.link.sent[-1])
    assert abs(f1["upper_body_position"][9] - 1.55) <= ds.UB_MAX_RATE * TICK + 1e-6
    assert f1["upper_body_position"][9] < 1.55
    # the same terminal phase after a release: a stray tick never re-ends the job (its result,
    # the tap's, stands) — see test_upper_body_release_ends_a_keep_early; and after the natural
    # end of today's job, where nothing else holds it
    s2 = _server(ds)
    job = ds.UpperBodyJob(ODOM, ROWS, hold=True)
    s2.job = job
    clock.run_until(s2, lambda: s2.job is None)
    assert job.phase == "ended" and job.keep_left_s(clock.t) is None


def test_get_state_presents_an_ended_job_as_the_drop_will(ds, monkeypatch):
    """The executor ticks a job OUTSIDE its lock and drops a finished one under it a few
    microseconds on: in between, get_state showed the job in its terminal phase — job_active
    True, phase 'ended', last_result still an OLDER job's — a shape no card was written against.
    The facade's consumers all reached the right verdict off it, but a splice
    met the guard's 'a motion job is already active' where the keep-gone text is the truth, and
    _raise_next took the keep's word from the older result. An ended job is presented as the drop
    leaves it, and `over` is asked before the guard."""
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    older = {"status": "done", "tag": "upper_body", "keep_ended": None}
    s.last_result = older
    reach = _keeping(ds, clock, s, keep_s=1.0, tag=T_REACH)
    while reach.keep_left_s(clock.t) > TICK + 1e-9:
        clock.step(s)
    clock.t += TICK  # the keep's last instant: the executor's tick, outside its lock
    assert reach.tick(s.odom.snapshot(), 0.0) is None
    assert s.job is reach and reach.phase == "ended" and s.last_result is older
    st = s.handle("get_state", {})
    assert st["job"] is None and st["job_active"] is False
    assert st["last_result"] is reach.result and st["last_result"]["keep_ended"] == "expired"
    assert st["upper_body_hold_live"] is False
    # in the window a splice naming the kept job is refused for the keep, not by the guard; a
    # stage-less motion still meets the guard (the job IS installed until the drop)
    r = s.handle("upper_body_traj", {"rows": LIFT, "tag": T_LIFT, "over": T_REACH})
    assert r == {"status": "error", "message": KEEP_GONE}
    assert s.handle("upper_body_traj", {"rows": ROWS})["message"] == BUSY
    assert s.job is reach and s.last_result is older
    # the drop (the same executor iteration, under the lock): get_state reads as it did
    with s._lock:
        if s.job is reach:
            s.last_result, s.job = reach.result, None
    st2 = s.handle("get_state", {})
    keys = ("job", "job_active", "last_result", "upper_body_hold_live")
    assert {k: st2[k] for k in keys} == {k: st[k] for k in keys}


# ---- regressions ---------------------------------------------------------------


def test_upper_body_release_over_ends_only_the_named_keep(ds, monkeypatch):
    """(B) An old chain watcher's release must never end a newer keep. `over` names the kept job
    (the arm stage's tag) whose keep the release ends: under the drive lock, the keep ends — and
    UB_HOLD is cleared — only if a KEEPING job carries that tag; else nothing is touched. Without
    `over` the tokenless operator/agent release stays unconditional (today)."""
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    # the replacement: a newer card's lift, keeping — while the old chain's watcher, whose
    # release stage settled late, sends the release it owed for the reach's keep
    lift = _keeping(ds, clock, s, keep_s=12.0, hold=True, tag=T_LIFT)
    parked = list(ds.UPPER_BODY_POSE)
    ds.UB_HOLD["pose"] = list(parked)
    n = len(s.link.sent)
    r = s.handle("upper_body_release", {"over": T_REACH})
    assert r == {"status": "ok", "released": False, "keep_ended": False,
                 "reason": "no keep of that tag"}
    assert s.job is lift and lift.phase == "keeping" and lift.cancelled is False
    assert s.last_result is None and ds.UB_HOLD["pose"] == parked
    clock.step(s)  # the newer keep streams on: no silence, one more frame
    assert s.link.silenced == 0 and len(s.link.sent) == n + 1 and s.job is lift
    # the keep it names ends, as before: cancelled (a tick in flight parks nothing), released,
    # UB_HOLD cleared
    r = s.handle("upper_body_release", {"over": T_LIFT})
    assert r == {"status": "ok", "released": True, "keep_ended": True}
    assert (s.job is None or s.job.recover) and lift.cancelled is True
    assert ds.UB_HOLD["pose"] is None
    assert s.last_result is lift.result and lift.result["keep_ended"] == "released"
    # no keep at all: a named release touches nothing — a parked hold (a tuck) survives it
    ds.UB_HOLD["pose"] = list(parked)
    r = s.handle("upper_body_release", {"over": T_LIFT})
    assert r["released"] is False and r["keep_ended"] is False
    assert ds.UB_HOLD["pose"] == parked and s.last_result is lift.result
    # a PLAYING job of that very tag is not a keep: nothing to end
    s2 = _server(ds)
    playing = ds.UpperBodyJob(ODOM, ROWS, hold=True, tag=T_REACH, keep_s=5.0)
    s2.job = playing
    clock.step(s2)
    assert s2.handle("upper_body_release", {"over": T_REACH})["released"] is False
    assert s2.job is playing and playing.phase == "playing" and ds.UB_HOLD["pose"] == parked
    # WITHOUT `over`: today's unconditional release — any keep ends, the hold goes
    s3 = _server(ds)
    other = _keeping(ds, clock, s3, keep_s=12.0, tag=T_REACH)
    r = s3.handle("upper_body_release", {})
    assert r == {"status": "ok", "released": True, "keep_ended": True}
    assert s3.job is None or s3.job.recover
    assert other.keep_ended == "released" and ds.UB_HOLD["pose"] is None


def test_another_chains_stage_of_the_same_name_is_another_tag_to_the_drive(ds, monkeypatch):
    """ Two chains each beginning with a 'present': under the old word
    'stage:k:name' both arm jobs carried 'stage:1:present', and the old chain's delayed chain-end
    release, naming that word, ended the NEWER chain's keep — released True, keep_ended True, the
    replacement job removed, its card still up. The facade's tag now carries the chain's slot t;
    this is the drive's side of the regression: it compares the word whole, so a release and a
    stale stage-2 splice naming chain A's present while chain B's present keeps touch nothing,
    and chain B's own words still work."""
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    a_present, b_present = f"stage:{CHAIN_A}:1:present", f"stage:{CHAIN_B}:1:present"
    assert a_present != b_present and a_present.split(":")[2:] == b_present.split(":")[2:]
    present = _keeping(ds, clock, s, keep_s=12.0, tag=b_present)
    n = len(s.link.sent)
    # the old chain's release, delayed past the newer present's keep: nothing ends
    r = s.handle("upper_body_release", {"over": a_present})
    assert r == {"status": "ok", "released": False, "keep_ended": False,
                 "reason": "no keep of that tag"}
    assert s.job is present and present.phase == "keeping" and present.cancelled is False
    # a stale stage-2 submit of the old chain over its present: refused, the keep untouched
    r = s.handle("upper_body_traj", {"rows": LIFT, "tag": f"stage:{CHAIN_A}:2:lift",
                                     "over": a_present})
    assert r == {"status": "error",
                 "message": f"the drive keeps '{b_present}', not '{a_present}': "
                            "not played over another pose"}
    assert s.job is present and present.phase == "keeping" and s.last_result is None
    clock.step(s)  # the keep streams on: no silence, one more frame
    assert s.link.silenced == 0 and len(s.link.sent) == n + 1
    # the newer chain's own words: its lift splices over its present, its release ends the keep
    b_lift = f"stage:{CHAIN_B}:2:lift"
    r = s.handle("upper_body_traj", {"rows": LIFT, "tag": b_lift, "keep_s": 5.0,
                                     "over": b_present})
    assert r["status"] == "ok" and r["spliced"] is True and s.job.tag == b_lift
    assert present.keep_ended == "superseded" and s.last_result is present.result
    lift = s.job
    clock.run_until(s, lambda: lift.phase == "keeping" or s.job is not lift)
    assert s.job is lift and lift.phase == "keeping"
    assert s.handle("upper_body_release", {"over": a_present})["released"] is False
    r = s.handle("upper_body_release", {"over": b_lift})
    assert r == {"status": "ok", "released": True, "keep_ended": True}
    assert (s.job is None or s.job.recover) and lift.keep_ended == "released"
    assert s.last_result is lift.result


def test_a_splice_between_the_expiry_branch_and_finish_done_keeps_the_stream(ds, monkeypatch):
    """(D) The exact interleaving the review reproduced: the old job's tick has entered its expiry
    branch (phase still 'keeping') when the splice's supersede() runs under the lock and installs
    the replacement; the tick's _finish_done then re-wrote the result as 'expired' (parking
    UB_HOLD over the splice's word) and returned None, and the executor silenced the link,
    cleared UB_SENT and set _went_silent under the NEW job. Now: _finish_done is idempotent (the
    first writer wins) and the executor silences only when nothing is installed after the drop."""
    clock = Clock(ds, monkeypatch)
    s = _server(ds)
    reach = _keeping(ds, clock, s, keep_s=1.0, hold=True, tag=T_REACH)
    while reach.keep_left_s(clock.t) > TICK + 1e-9:  # to the keep's last tick before expiry
        clock.step(s)
    n_sent, silenced = len(s.link.sent), s.link.silenced
    kept_pose = list(reach._last)
    lift = {"rows": LIFT, "hold": True, "tag": T_LIFT, "keep_s": 0.0,
            "over": T_REACH}
    orig = reach._finish_done
    ends = []

    def racing_finish(el, now, ended=None, park=True):
        # the tick's expiry branch has been entered (phase read 'keeping' a moment ago) and the
        # splice lands right here, before the tick writes its end
        ends.append(ended)
        if ended == "expired":
            # the splice: supersede() under the lock -> orig(ended='superseded')
            r = s.handle("upper_body_traj", lift)
            assert r["status"] == "ok" and r["spliced"] is True, r
            assert reach.phase == "ended" and reach.keep_ended == "superseded"
            assert s.job.tag == T_LIFT and s.last_result is reach.result
        return orig(el, now, ended=ended, park=park)

    reach._finish_done = racing_finish
    clock.step(s)  # the tick past the keep
    assert ends == ["expired", "superseded"]
    # the splice's word stands: the same result object, 'superseded', kept_s the full window
    assert s.last_result is reach.result and reach.result["keep_ended"] == "superseded"
    assert reach.keep_ended == "superseded" and reach.result["kept_s"] == pytest.approx(1.0)
    assert ds.UB_HOLD["pose"] == kept_pose  # parked once, by the supersede (hold=True)
    # the replacement is installed and the stream is NOT silenced: no silence(), the slew
    # reference alive, _went_silent untouched; the old job's frame was simply not sent
    assert s.job.tag == T_LIFT and s.job.phase == "playing"
    assert s.link.silenced == silenced and s._went_silent is False
    assert ds.UB_SENT["pose"] is not None and len(s.link.sent) == n_sent
    # the lift's first frame is slewed from the KEPT pose, not re-seeded from measured joints
    clock.step(s)
    assert s.job.tag == T_LIFT and s.link.silenced == silenced
    assert len(s.link.sent) == n_sent + 1
    _, f1 = ds.wire.decode_packed(s.link.sent[-1])
    assert abs(f1["upper_body_position"][9] - 1.55) <= ds.UB_MAX_RATE * TICK + 1e-6
    assert f1["upper_body_position"][9] < 1.55
    # the write order inside the one end that ran: the result before the phase (get_state reads
    # both off the REP thread without the lock)
    src = inspect.getsource(ds.UpperBodyJob._finish_done_locked)
    assert src.index("self.result = {") < src.index('self.phase = "ended"')
    assert "if self.phase == \"ended\":" in inspect.getsource(ds.UpperBodyJob._finish_done)
    # and the executor still goes silent when NOTHING is installed after the drop (an expiry
    # with no splice: today's between-jobs silence)
    s2 = _server(ds)
    lone = _keeping(ds, clock, s2, keep_s=1.0, tag=T_REACH)
    clock.run_until(s2, lambda: s2.job is None)
    assert lone.keep_ended == "expired" and s2.link.silenced == 1 and s2._went_silent is True
    assert ds.UB_SENT["pose"] is None


def test_the_link_records_the_last_fire_and_its_ack_and_the_drive_passes_it_through(ds,
                                                                                    monkeypatch):
    """(C) Fresh READY telemetry does not prove an asynchronous release executed: link.fire retries
    in the background until the service answers ok. The link records the acknowledgement —
    state()['last_fire'] = {action, seq, t_sent, t_ack | None}, t_ack the wall time the service
    replied ok, None until then — and the drive's get_state passes it through; the stop-tier
    semantics (the stamp, the retry) are unchanged."""
    import zmq

    gl = importlib.import_module("link")
    ctx = zmq.Context()
    lk = gl.GripperLink("right", endpoints=("inproc://adr123-lf-rep", "inproc://adr123-lf-pub"),
                        ctx=ctx)
    svc = {"reply": {"status": "error", "reason": "busy: enabling"}, "calls": []}

    def transport(action, params=None, token=False, timeout_s=0.3):
        svc["calls"].append((action, dict(params or {}), timeout_s))
        return dict(svc["reply"])

    monkeypatch.setattr(lk, "call", transport)
    assert lk.state()["last_fire"] is None and lk.state()["state"] == "UNKNOWN"
    t0 = time.time()
    th = lk.fire("release", {"seq": 7})
    lf = lk.state()["last_fire"]
    assert lf["action"] == "release" and lf["seq"] == 7 and lf["t_ack"] is None
    # t_sent is round(time.time(), 3): it rounds UP past a later time.time() read by up to 0.5 ms,
    # so the upper bound carries the record's own precision (6/10 runs failed
    # on `<= time.time()` when the fire landed in the upper half of a millisecond)
    assert t0 - 0.01 <= lf["t_sent"] <= time.time() + 0.001
    assert lk.max_seq == 7  # the stop-tier stamp, as before
    time.sleep(0.12)  # the service stays busy: retried, still unacknowledged
    assert lk.state()["last_fire"]["t_ack"] is None and len(svc["calls"]) >= 2
    assert all(c[0] == "release" and c[1] == {"seq": 7} and c[2] == gl.FIRE_TIMEOUT_S
               for c in svc["calls"])
    svc["reply"] = {"status": "ok"}
    th.join(1.0)
    assert not th.is_alive()
    lf = lk.state()["last_fire"]
    assert lf["t_ack"] is not None and lf["t_ack"] >= lf["t_sent"] and lf["seq"] == 7
    n_calls = len(svc["calls"])
    time.sleep(0.05)
    assert len(svc["calls"]) == n_calls  # acknowledged: no more retries
    # a later fire replaces the record — last means last — and stamps as before
    lk.fire("halt", {"seq": 9}).join(1.0)
    lf = lk.state()["last_fire"]
    assert lf["action"] == "halt" and lf["seq"] == 9 and lf["t_ack"] is not None
    assert lk.max_seq == 9
    # a fire without a seq (today's callers) records None for it
    lk.fire("kill").join(1.0)
    assert lk.state()["last_fire"]["seq"] is None
    # the drive: gripper_release's reply carries the seq the link fired, and get_state carries
    # the link's record through (the facade's release watcher reads it there)
    s = _server(ds, lk)
    r = s.handle("gripper_release", {"side": "right"})
    assert r["status"] == "ok" and r["sent"] == "release"
    for _ in range(50):
        g = s.handle("get_state", {})["grippers"]["right"]
        if g["last_fire"]["t_ack"] is not None:
            break
        time.sleep(0.02)
    assert g["last_fire"]["action"] == "release" and g["last_fire"]["seq"] == r["seq"]
    assert g["last_fire"]["t_ack"] is not None and g["state"] == "UNKNOWN"
    lk.close()
    ctx.term()

