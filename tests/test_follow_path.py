"""Kinematic unit tests for FollowPathJob (the receding-horizon executor).

A perfect kinematic robot obeys every planner frame exactly (movement/facing/
speed decoded via sonic_wire, planner frame -> odom via anchor_yaw), with
instant stops on IDLE — no gait momentum. This isolates the chaser geometry:
carrot pursuit, skip-behind entry, cross-track bounds, frame math under a
non-zero SONIC anchor. Momentum/gait behavior is the battery's job (path suite
against the emulator / sim-sonic twins).
"""

import math
import os
import sys
import time

_SONIC = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "backends", "g1_real", "sonic"))
sys.path.insert(0, _SONIC)

import drive_server as ds  # noqa: E402
import sonic_wire as wire  # noqa: E402

DT = 0.1  # one 10 Hz executor tick


def odom_at(x, y, yaw, vx=0.0, vy=0.0):
    return {"position": [x, y, 0.8], "yaw": yaw,
            "velocity": [vx, vy], "yaw_speed": 0.0, "fresh": True}


def run_kinematic(job, x=0.0, y=0.0, yaw=0.0, anchor_yaw=0.0, max_ticks=600):
    """Integrate the job against a perfectly obedient kinematic base."""
    vx = vy = 0.0
    traj = [(x, y)]
    for _ in range(max_ticks):
        frame = job.tick(odom_at(x, y, yaw, vx, vy), anchor_yaw)
        if frame is None:
            return job.result, traj
        topic, f = wire.decode_packed(frame)
        assert topic == "planner"
        mode, mv, spd = f["mode"][0], f["movement"], f["speed"][0]
        if mode != wire.MODE_IDLE:   # obey facing even in rotate frames (v=0)
            yaw = math.atan2(f["facing"][1], f["facing"][0]) + anchor_yaw
        if mode == wire.MODE_IDLE or spd <= 0:
            vx = vy = 0.0
        else:
            mvx, mvy = ds.rot((mv[0], mv[1]), anchor_yaw)  # planner -> odom
            vx, vy = mvx * spd, mvy * spd
        x, y = x + vx * DT, y + vy * DT
        traj.append((x, y))
    return {"status": "test_timeout"}, traj


def straight_pts(n=8, step=0.25):
    return [((i + 1) * step, 0.0) for i in range(n)]


def test_straight_path_completes_on_track():
    job = ds.FollowPathJob(odom_at(0, 0, 0), straight_pts())
    res, traj = run_kinematic(job)
    assert res["status"] == "done"
    assert res["final_err_m"] <= 0.30          # brake-lead stop, no momentum model
    assert res["cross_track_max_m"] <= 0.05
    assert res["progress_m"] >= res["path_len_m"] - 0.30


def test_l_shaped_path_bounded_corner_cut():
    pts = [(0.25, 0), (0.5, 0), (0.75, 0), (1.0, 0),
           (1.0, 0.25), (1.0, 0.5), (1.0, 0.75), (1.0, 1.0)]
    job = ds.FollowPathJob(odom_at(0, 0, 0), pts)
    res, traj = run_kinematic(job)
    assert res["status"] == "done"
    assert res["final_err_m"] <= 0.30
    # pure pursuit cuts the corner by less than the lookahead distance
    assert res["cross_track_max_m"] <= ds.PATH_LOOKAHEAD_M


def test_skip_behind_entry_does_not_backtrack():
    # robot already 0.5 m along a 2 m path: it must enter ahead, not walk back
    job = ds.FollowPathJob(odom_at(0.5, 0.03, 0), straight_pts())
    res, traj = run_kinematic(job, x=0.5, y=0.03)
    assert res["status"] == "done"
    assert min(p[0] for p in traj) >= 0.5 - 1e-9   # never moved backwards
    assert res["traveled_m"] <= 1.7                 # ~1.5 m remainder, not 2.0


def test_nonzero_sonic_anchor_frame_roundtrip():
    # same geometry under an arbitrary SONIC anchor: odom->planner->odom cancels
    job = ds.FollowPathJob(odom_at(0, 0, 0), straight_pts())
    res, _ = run_kinematic(job, anchor_yaw=0.7)
    assert res["status"] == "done"
    assert res["cross_track_max_m"] <= 0.05


def test_stall_aborts_when_robot_frozen(monkeypatch):
    monkeypatch.setattr(ds, "STALL_S", 0.3)
    monkeypatch.setattr(ds, "STALL_GRACE_S", 0.1)
    job = ds.FollowPathJob(odom_at(0, 0, 0), straight_pts())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        frame = job.tick(odom_at(0, 0, 0), 0.0)   # robot never moves
        if frame is None:
            break
        time.sleep(0.05)
    assert job.result is not None and job.result["status"] == "stall"


def test_final_yaw_rotate_phase():
    # the yaw convention: heading AT the goal, anchor-relative, +=LEFT
    job = ds.FollowPathJob(odom_at(0, 0, 0), straight_pts(),
                           yaw_target=math.radians(90))
    res, _ = run_kinematic(job)
    assert res["status"] == "done"
    assert abs(res["err_yaw_deg"]) <= ds.YAW_TOL_DEG
    assert res["final_err_m"] <= 0.30


def test_no_yaw_means_no_rotate_and_no_yaw_report():
    job = ds.FollowPathJob(odom_at(0, 0, 0), straight_pts())
    res, _ = run_kinematic(job)
    assert res["status"] == "done" and "err_yaw_deg" not in res


def test_anchor_drift_calibration_converges():
    """Emulate a SONIC whose internal anchor drifted 0.3 rad from ours: every
    planner-frame command is realized rotated by the TRUE sonic anchor. The
    executor's estimator (replicated here) must converge anchor_err so the
    final-yaw rotate phase closes despite the stale anchor."""
    OUR_ANCHOR, SONIC_ANCHOR = 0.0, 0.3       # 17.2 deg drift
    job = ds.FollowPathJob(odom_at(0, 0, 0), straight_pts(),
                           yaw_target=math.radians(45))
    x = y = 0.0
    yaw = 0.0
    vx = vy = 0.0
    anchor_err = 0.0
    for _ in range(1200):
        eff = OUR_ANCHOR - anchor_err
        odom = odom_at(x, y, yaw, vx, vy)
        frame = job.tick(odom, eff)
        if frame is None:
            break
        _, f = wire.decode_packed(frame)
        mode, mv, spd = f["mode"][0], f["movement"], f["speed"][0]
        if mode != wire.MODE_IDLE:   # realized in SONIC's (drifted) frame
            yaw = math.atan2(f["facing"][1], f["facing"][0]) + SONIC_ANCHOR
        if mode == wire.MODE_IDLE or spd <= 0:
            vx = vy = 0.0
        else:
            mvx, mvy = ds.rot((mv[0], mv[1]), SONIC_ANCHOR)
            vx, vy = mvx * spd, mvy * spd
        x, y = x + vx * DT, y + vy * DT
        # executor's _anchor_cal, replicated
        cal = job.cal
        if cal:
            kind, intended = cal
            if kind == "move" and math.hypot(vx, vy) > 0.15:
                err = ds.wrap(intended - math.atan2(vy, vx))
                anchor_err += ds.ANCHOR_CAL_GAIN_MOVE * err
            elif kind == "face":   # kinematic model: instant equilibrium
                err = ds.wrap(intended - yaw)
                anchor_err += ds.ANCHOR_CAL_GAIN_FACE * err
    res = job.result
    assert res is not None and res["status"] == "done", res
    assert abs(res["err_yaw_deg"]) <= ds.YAW_TOL_DEG + 1.0
    drift = OUR_ANCHOR - SONIC_ANCHOR
    assert abs(ds.wrap(anchor_err - drift)) < math.radians(6), \
        f"estimator at {math.degrees(anchor_err):.1f} deg, true {math.degrees(drift):.1f}"


def test_project_progress_is_monotonic():
    job = ds.FollowPathJob(odom_at(0, 0, 0), straight_pts())
    s1, _ = job._project(1.0, 0.0)
    job.s = s1
    s2, _ = job._project(0.2, 0.0)   # position jumped backwards (odom glitch)
    assert s2 >= s1                   # progress never rewinds
