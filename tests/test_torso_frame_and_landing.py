"""Manipulation targets in torso_link; the landing is read where the arm settles; one grip
point for the solver and head_calib.

A grasp is planned from the head camera, whose calibration reports in torso_link. The
arms hang off torso_link too, so a target fixed to it is free of the floor, the stance and the
waist the robot happens to hold. The body frame stays for arm design and for scene boxes.

The numbers pinned here were measured in the Phase 2C prototype (scratchpad): the two
FKs agree to 0.57 um; a torso target solves to the same joints whatever the waist; the settled
landing on a synthetic underdamped tracker is 0.03 mm off the command where the old measured-apex
sample is 5.5 mm off at the grip."""

from __future__ import annotations

import ast
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from asena.device import robot_model
from asena.device import upper_body as ub

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/head_calib"))
import fk  # noqa: E402

BASE = REPO / robot_model.BASE
MODEL = REPO / ub.DEFAULT_MODEL
SPEC = robot_model.load_spec()
needs_base = pytest.mark.skipif(not BASE.exists(), reason="Menagerie G1 model not fetched")
EXPORT = "uv run --no-sync python backends/g1_real/head_calib/fk.py --export-chain"
#: the 7 arm joints of each side in q17 (SONIC order), in head_calib's ARM_JOINTS order
ARM = {"left": [3, 5, 7, 9, 11, 13, 15], "right": [4, 6, 8, 10, 12, 14, 16]}
IDLE = list(ub.SONIC_IDLE)
#: the example grasp: the right grip to this body-frame point from SONIC_IDLE
REACH_BODY = [0.40, -0.20, 0.95]


@pytest.fixture(scope="module")
def mj():
    return pytest.importorskip("mujoco")


# ---- one grip point (no mujoco needed)


def test_one_grip_point_for_the_solver_and_head_calib():
    got = fk.load_gripper()
    assert got["source"] == "spec"
    assert {k: got[k] for k in fk.GRIPPER_KEYS} == {
        k: (list(SPEC[k]) if isinstance(SPEC[k], list) else SPEC[k]) for k in fk.GRIPPER_KEYS
    }
    vendored = fk.load_gripper(Path("/nonexistent.json"))
    assert vendored["source"] == "vendored"
    for k in fk.GRIPPER_KEYS:
        assert vendored[k] == got[k], (
            f"g1_arm_chain.json carries {k} = {vendored[k]}, refs/robot/gripper_yam.json says "
            f"{got[k]}: the Thor's head_calib would use a stale grip — re-export it ({EXPORT})"
        )
    # the solver runs on the same numbers
    assert ub.GRIP_M == got["grip_m"] and ub.TIP_M == got["tip_m"]
    assert ub.FINGERS_AXIS == tuple(got["fingers_axis"])
    assert ub.JAW_AXIS == tuple(got["jaw_axis"])
    arm = fk.ArmFK()
    assert arm.gripper["grip_m"] == got["grip_m"]
    q7 = np.random.default_rng(0).uniform(-1.0, 1.0, 7)
    W = arm.wrist("right", q7)
    for anchor, d in (("wrist", 0.0), ("grip", SPEC["grip_m"]), ("tip", SPEC["tip_m"])):
        want = (W @ np.append(d * np.asarray(SPEC["fingers_axis"]), 1.0))[:3]
        assert np.allclose(arm.point("right", q7, anchor), want, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="anchor must be"):
        arm.point("right", q7, "palm")
    # the dead rail-mount frame (its z pointed back at the wrist) is gone
    assert not hasattr(fk, "GRIPPER_MOUNT_XYZ") and not hasattr(fk.ArmFK, "gripper_mount")


def test_head_calib_fk_stays_numpy_and_stdlib():
    """fk.py runs in the Thor's calibration venv: numpy and the standard library, nothing else."""
    tree = ast.parse((REPO / "backends/g1_real/head_calib/fk.py").read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods <= {"json", "pathlib", "xml.etree.ElementTree", "numpy", "sys"}, mods


# ---- head_calib's torso frame is the solver's (mujoco)


def _random_q17(mj, n: int, seed: int = 0) -> np.ndarray:
    """n poses, every joint (the waist too) uniform in the model's range shrunk by 0.05 rad."""
    mc = ub._load(MODEL)
    rng_ = mc["m"].jnt_range[mc["jids"]]
    lo, hi = rng_[:, 0] + 0.05, rng_[:, 1] - 0.05
    return np.random.default_rng(seed).uniform(lo, hi, (n, 17))


def _world(mc, mj, kind, name) -> np.ndarray:
    """T_world<-body (4x4), or a site's world position."""
    if kind == "site":
        return mc["d"].site_xpos[mj.mj_name2id(mc["m"], mj.mjtObj.mjOBJ_SITE, name)].copy()
    b = mj.mj_name2id(mc["m"], mj.mjtObj.mjOBJ_BODY, name)
    T = np.eye(4)
    T[:3, :3] = mc["d"].xmat[b].reshape(3, 3)
    T[:3, 3] = mc["d"].xpos[b]
    return T


def _q29(q17) -> np.ndarray:
    q29 = np.zeros(29)
    q29[list(ub.UB_FROM_BODY)] = q17
    return q29


def _rot_deg(Ra, Rb) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1.0, 1.0))))


@needs_base
def test_head_calib_fk_agrees_with_the_design_model(mj):
    """Every joint origin and axis of the two chains is the same; the only difference is
    Menagerie's 6-digit shoulder quaternions against the URDF's rpy (5.4e-5°). So the pinned bound
    is 100x under the 1 mm / 0.1° requirement: a real sub-millimetre model edit must not pass.
    Measured: 0.00057 mm, 8.3e-5°, grip 0.00081 mm. Both FKs read the same body-wire q, so encoder
    zero offsets are invisible here — they show in the solve residuals."""
    sources = [fk.ArmFK(Path("/nonexistent.urdf"))]  # the vendored chain the Thor uses
    if fk.DEFAULT_URDF.exists():
        sources.append(fk.ArmFK(fk.DEFAULT_URDF))
    mc = ub._scratch(ub._load(MODEL))
    pos_mm = rot_deg = pt_mm = naive_mm = 0.0
    for q17 in _random_q17(mj, 500):
        ub._set_upper(mc, q17)
        T_wt = _world(mc, mj, "body", "torso_link")
        T_tw = np.linalg.inv(T_wt)
        for side in ("left", "right"):
            T_mj = T_tw @ _world(mc, mj, "body", f"{side}_wrist_yaw_link")
            sites = {
                a: (T_tw @ np.append(_world(mc, mj, "site", f"{side}_{a}"), 1.0))[:3]
                for a in ("grip", "tip")
            }
            q7 = fk.arm_q(_q29(q17), side)
            assert np.array_equal(q7, q17[ARM[side]])
            for arm in sources:
                T_fk = arm.wrist(side, q7)
                pos_mm = max(pos_mm, 1000 * float(np.linalg.norm(T_fk[:3, 3] - T_mj[:3, 3])))
                rot_deg = max(rot_deg, _rot_deg(T_fk[:3, :3], T_mj[:3, :3]))
                for a in ("grip", "tip"):
                    d = np.linalg.norm(arm.point(side, q7, a) - sites[a])
                    pt_mm = max(pt_mm, 1000 * float(d))
        # negative control: slicing the left arm as q17[3:10] (the SONIC order interleaves sides)
        T_bad = sources[0].wrist("left", q17[3:10])
        T_mj = T_tw @ _world(mc, mj, "body", "left_wrist_yaw_link")
        naive_mm = max(naive_mm, 1000 * float(np.linalg.norm(T_bad[:3, 3] - T_mj[:3, 3])))
    assert pos_mm < 0.01 and rot_deg < 0.001 and pt_mm < 0.01, (pos_mm, rot_deg, pt_mm)
    assert naive_mm > 100.0  # the check sees a mapping error (measured 702.8 mm)


@needs_base
def test_upper_body_torso_frame_is_head_calibs_torso_frame(mj):
    arm = fk.ArmFK()
    for q17 in _random_q17(mj, 100, seed=1):
        fr = ub.hand_frames(q17, MODEL, frame="torso")
        pos = ub.hand_positions(q17, MODEL, frame="torso")
        for side in ("left", "right"):
            q7 = fk.arm_q(_q29(q17), side)
            T = arm.wrist(side, q7)
            assert np.allclose(fr[side]["pos"], T[:3, 3], atol=1e-4, rtol=0)
            assert np.allclose(pos[side], T[:3, 3], atol=1e-4, rtol=0)
            for a in ("grip", "tip"):
                assert np.allclose(fr[side][a], arm.point(side, q7, a), atol=1e-4, rtol=0)
            assert np.allclose(pos[f"{side}_grip"], arm.point(side, q7, "grip"), atol=1e-4, rtol=0)
            f = T[:3, :3] @ np.asarray(SPEC["fingers_axis"])
            j = T[:3, :3] @ np.asarray(SPEC["jaw_axis"])
            assert np.allclose(fr[side]["fingers"], f, atol=2e-3, rtol=0)
            assert np.allclose(fr[side]["jaw"], j, atol=2e-3, rtol=0)


@needs_base
def test_torso_frame_points_are_body_points_seen_from_the_torso(mj):
    for q17 in _random_q17(mj, 50, seed=2):
        tf = ub.torso_frame(q17, MODEL)
        p0, R = np.asarray(tf["pos"]), np.asarray(tf["R"])
        body_pos = ub.hand_positions(q17, MODEL)
        torso_pos = ub.hand_positions(q17, MODEL, frame="torso")
        for k in body_pos:
            assert np.allclose(body_pos[k], p0 + R @ np.asarray(torso_pos[k]), atol=2e-4, rtol=0)
        body_fr = ub.hand_frames(q17, MODEL)
        torso_fr = ub.hand_frames(q17, MODEL, frame="torso")
        for side in ("left", "right"):
            for k in ("pos", "grip", "tip"):
                want = p0 + R @ np.asarray(torso_fr[side][k])
                assert np.allclose(body_fr[side][k], want, atol=2e-4, rtol=0)
            for k in ("fingers", "jaw"):
                want = R @ np.asarray(torso_fr[side][k])
                assert np.allclose(body_fr[side][k], want, atol=2e-3, rtol=0)
    # at waist 0 the torso is the body frame lifted to the waist roll/pitch centre
    tf = ub.torso_frame(ub.NEUTRAL, MODEL)
    assert np.allclose(tf["pos"], [-0.004, 0.0, 0.836], atol=1e-3, rtol=0)
    assert np.allclose(tf["R"], np.eye(3), atol=1e-6, rtol=0)
    # SONIC's resting waist leans it
    R = np.asarray(ub.torso_frame(ub.SONIC_IDLE, MODEL)["R"])
    assert np.degrees(np.arccos(R[2, 2])) == pytest.approx(7.9, abs=0.1)


# ---- the torso-frame reach (mujoco)


def _torso_target(body_point, q_now) -> np.ndarray:
    """A body-frame point seen from the torso at q_now."""
    tf = ub.torso_frame(q_now, MODEL)
    mc = ub._scratch(ub._load(MODEL))
    ub._set_upper(mc, q_now)
    tp, tR = ub._express(mc, "torso")  # unrounded: the conversion the solver itself makes
    assert np.allclose(tf["pos"], tp - [0, 0, mc["z0"]], atol=1e-4)
    return tR.T @ (np.asarray(body_point) + [0, 0, mc["z0"]] - tp)


def _grip_torso(q17, side="right") -> np.ndarray:
    return ub._hand_frames(ub._scratch(ub._load(MODEL)), q17, "torso", raw=True)[side]["grip"]


@needs_base
def test_a_torso_frame_grip_target_lands_in_the_torso_frame(mj):
    target = _torso_target(REACH_BODY, IDLE)
    assert np.allclose(target, [0.388, -0.190, 0.173], atol=1e-3)
    sol = ub.solve_hands(
        {"right": target.tolist()},
        IDLE,
        MODEL,
        anchor="grip",
        tol_m=0.005,
        pull_back=0.0,
        frame="torso",
    )
    grip = ub.hand_frames(sol["q"], MODEL, frame="torso")["right"]["grip"]
    assert np.linalg.norm(np.asarray(grip) - target) < 0.005  # measured 4.1 mm
    assert sol["frame"] == "torso"
    assert np.allclose(sol["hands"]["right_grip"], grip, atol=2e-4, rtol=0)
    assert sol["q"][:3] == IDLE[:3]  # the waist is exactly the one the target was converted at
    body = ub.solve_hands(
        {"right": REACH_BODY}, IDLE, MODEL, anchor="grip", tol_m=0.005, pull_back=0.0
    )
    assert body["frame"] == "body"
    assert np.allclose(
        np.asarray(sol["q"])[ARM["right"]], np.asarray(body["q"])[ARM["right"]], atol=1e-6, rtol=0
    )


@needs_base
def test_a_torso_frame_target_ignores_the_waist(mj):
    target = _torso_target(REACH_BODY, IDLE)
    kw = dict(anchor="grip", tol_m=0.005, pull_back=0.0)
    at_idle = ub.solve_hands({"right": target.tolist()}, IDLE, MODEL, frame="torso", **kw)
    bent = list(IDLE)
    bent[2] += 0.10  # waist pitch
    bent[1] = 0.0  # waist roll
    at_bent = ub.solve_hands({"right": target.tolist()}, bent, MODEL, frame="torso", **kw)
    assert at_bent["q"][:3] == [round(v, 4) for v in bent[:3]]  # "q" is rounded to 4 dp
    r = ARM["right"]
    assert np.allclose(np.asarray(at_bent["q"])[r], np.asarray(at_idle["q"])[r], atol=1e-6, rtol=0)
    g0 = _grip_torso(at_idle["q"])
    assert np.linalg.norm(_grip_torso(at_bent["q"]) - g0) < 1e-6
    # the same point asked in the body frame is where the torso is NOT: 37.6 mm in the prototype
    body = ub.solve_hands({"right": REACH_BODY}, bent, MODEL, **kw)
    assert np.linalg.norm(_grip_torso(body["q"]) - g0) > 0.020


@needs_base
def test_torso_frame_orient_is_in_the_torso_frame(mj):
    target = _torso_target(REACH_BODY, IDLE)
    ask = np.array([0.707, 0.0, -0.707])
    sol = ub.solve_hands(
        {"right": target.tolist()},
        IDLE,
        MODEL,
        anchor="grip",
        tol_m=0.02,
        orient={"right": {"fingers": ask.tolist()}},
        frame="torso",
    )
    f = np.asarray(sol["orient"]["right"]["fingers"])
    angle = np.degrees(np.arccos(f @ ask / np.linalg.norm(f) / np.linalg.norm(ask)))
    assert angle < ub.TOL_DEG
    assert sol["orient"]["right"]["err_deg"]["fingers"] == pytest.approx(angle, abs=0.2)
    fr_t = ub.hand_frames(sol["q"], MODEL, frame="torso")["right"]
    assert np.allclose(f, fr_t["fingers"], atol=2e-3, rtol=0)
    # in the body frame the same fingers are turned by the torso's pose at q_now
    R = np.asarray(ub.torso_frame(IDLE, MODEL)["R"])
    fr_b = ub.hand_frames(sol["q"], MODEL)["right"]
    assert np.allclose(fr_b["fingers"], R @ f, atol=2e-3, rtol=0)
    assert np.allclose(fr_b["jaw"], R @ np.asarray(fr_t["jaw"]), atol=2e-3, rtol=0)


@needs_base
def test_torso_frame_refuses_a_free_waist_and_unknown_frames(mj):
    target = _torso_target(REACH_BODY, IDLE).tolist()
    with pytest.raises(ub.TrajectoryError, match="lock_waist"):
        ub.solve_hands(
            {"right": target}, IDLE, MODEL, anchor="grip", frame="torso", lock_waist=False
        )
    with pytest.raises(ub.TrajectoryError, match="frame must be"):
        ub.solve_hands({"right": target}, IDLE, MODEL, frame="pelvis")
    with pytest.raises(ub.TrajectoryError, match="frame must be"):
        ub.hand_positions(IDLE, MODEL, frame="pelvis")
    with pytest.raises(ub.TrajectoryError, match="frame must be"):
        ub.hand_frames(IDLE, MODEL, frame="pelvis")
    wave = ub.anchor_motion(ub.load_motion("wave_right"), IDLE, MODEL)
    with pytest.raises(ub.TrajectoryError, match="frame must be"):
        ub.settled_landing(wave, [IDLE, IDLE], [0.0, 0.05], MODEL, frame="pelvis")
    # a waist within LIMIT_MARGIN_RAD of its limit: the torso frame
    # refuses — trajectory_between clips the waist back and validate() refuses row zero, so the
    # torso pose the solve assumed is not the one that would play; the body frame clips as before
    lim = ub._load(MODEL)["m"].jnt_range[ub._load(MODEL)["jids"][1]]
    assert lim[1] - ub.LIMIT_MARGIN_RAD < 0.51 < lim[1]
    leaning = list(IDLE)
    leaning[1] = 0.51
    name = ub.UPPER_BODY_JOINTS[1]
    with pytest.raises(ub.TrajectoryError, match=f"{name} is at 0.510 rad, within"):
        ub.solve_hands({"right": target}, leaning, MODEL, anchor="grip", frame="torso")
    body = ub.solve_hands({"right": REACH_BODY}, leaning, MODEL, anchor="grip")
    assert body["q"][1] == pytest.approx(lim[1] - ub.LIMIT_MARGIN_RAD, abs=1e-12)


@needs_base
def test_grasp_anchors_default_to_grasp_grade_tolerances(mj):
    """decisions_made: anchor grip/tip default to tol_m 5 mm and no pull toward
    q_now; the wrist keeps 2.5 cm and 0.02, so every designed and shipped motion is unchanged."""
    assert ub.SOLVE_TOL_M == {"wrist": 0.025, "grip": 0.005, "tip": 0.005}
    assert ub.SOLVE_PULL_BACK == {"wrist": 0.02, "grip": 0.0, "tip": 0.0}
    grip = ub.solve_hands({"right": REACH_BODY}, IDLE, MODEL, anchor="grip")
    assert grip == ub.solve_hands(
        {"right": REACH_BODY}, IDLE, MODEL, anchor="grip", tol_m=0.005, pull_back=0.0
    )
    assert grip["err_m"]["right"] < 0.005  # measured 4.1 mm
    wrist = ub.solve_hands({"right": REACH_BODY}, IDLE, MODEL)
    assert wrist == ub.solve_hands(
        {"right": REACH_BODY}, IDLE, MODEL, anchor="wrist", tol_m=0.025, pull_back=0.02
    )
    # an explicit value wins: the old wrist-grade numbers leave the grip 22.8 mm off...
    old = ub.solve_hands(
        {"right": REACH_BODY}, IDLE, MODEL, anchor="grip", tol_m=0.025, pull_back=0.02
    )
    assert old["err_m"]["right"] > 0.02
    # ...and the pull toward q_now alone keeps it over a centimetre from the target
    with pytest.raises(ub.TrajectoryError, match="best residual 1.4 cm"):
        ub.solve_hands(
            {"right": REACH_BODY}, IDLE, MODEL, anchor="grip", tol_m=0.01, pull_back=0.02
        )


# ---- the settled landing


def _track(traj, zeta=0.45, wn=9.0, wait=3.0, after=1.0, waist_off=None, wiggle=None):
    """A synthetic arm (not robot data): a second-order tracker of the command, integrated in 5 ms
    steps and polled at 20 Hz — from `wait` s before the command starts (the card waiting) until
    `after` s past its last row. waist_off is added to every measured waist (a bias the torso frame
    must not see); wiggle (rad) shakes the right elbow at 2 Hz once the command runs."""
    tc, Qc = np.asarray(traj["t"], float), np.asarray(traj["q"], float)
    dt = 0.005
    T = np.arange(0.0, wait + tc[-1] + after, dt)
    U = np.stack([np.interp(np.clip(T - wait, 0.0, tc[-1]), tc, Qc[:, j]) for j in range(17)], 1)
    x, v = Qc[0].copy(), np.zeros(17)
    S, TS = [], []
    elbow = ub.UPPER_BODY_JOINTS.index("right_elbow_joint")
    for k, tk in enumerate(T):
        v = v + (wn * wn * (U[k] - x) - 2 * zeta * wn * v) * dt
        x = x + v * dt
        if k % 10 == 0:
            s = x.copy()
            if waist_off is not None:
                s[:3] += waist_off
            if wiggle is not None and tk > wait:
                s[elbow] += wiggle * np.sin(2 * np.pi * 2.0 * (tk - wait))
            S.append(s.tolist())
            TS.append(float(tk))
    return S, TS


def _reach(hold_s: float) -> dict:
    sol = ub.solve_hands({"right": REACH_BODY}, IDLE, MODEL, anchor="grip")
    return ub.trajectory_between(
        IDLE, sol["q"], 2.0, hold_s=hold_s, via=sol["via"], model_xml=MODEL
    )


@needs_base
def test_settled_landing_reads_the_held_pose_in_the_torso_frame(mj):
    traj = _reach(hold_s=1.0)
    S, T = _track(traj, waist_off=np.array([0.0, 0.0, 0.05]))  # the waist reads 0.05 rad off
    land = ub.landing_report(traj, S, MODEL, t_samples=T)
    st = land["settled"]
    assert st["ok"] is True and st["frame"] == "torso" and st["anchor"] == "grip"
    assert st["hold_s"] == [2.0, 3.4]  # the goal row, its 1 s hold and the drive's 0.4 s tail
    r = st["sides"]["right"]
    assert list(st["sides"]) == ["right"]  # the left arm never moved
    assert r["settled"] and r["err_mm"] < 0.5  # prototype 0.03 mm
    assert 0.05 <= r["settle_s"] <= 0.6 and r["n"] >= ub.SETTLE_MIN_SAMPLES  # prototype 0.25 s
    assert r["window_s"] == [3.1, 3.4] and "why" not in r
    # the body frame carries the measured waist: the same samples read 2 cm off there
    body = ub.settled_landing(traj, S, T, MODEL, frame="body")
    assert body["sides"]["right"]["err_mm"] > 15.0  # prototype 21.9 mm
    # the old measured apex is the overshoot: millimetres off at the grip even in the torso frame
    Sa = np.asarray(S)
    apex = Sa[int(np.argmax(np.abs(Sa - Sa[0]).max(axis=1)))]
    cmd = np.asarray(traj["q"])[ub.apex_row(traj)]
    assert np.linalg.norm(_grip_torso(apex) - _grip_torso(cmd)) > 0.003  # prototype 5.5 mm
    text = land["text"]
    assert text.startswith("landed:") and "followed the command" in text
    assert "; settled (torso frame, grip): right" in text
    # every earlier key is still there
    for k in ("measured_apex", "wrist_err_m", "excursion_ratio", "onset_s", "stall"):
        assert k in land
    json.dumps(land)


@needs_base
def test_settled_landing_says_so_when_the_arm_never_stills(mj):
    traj = _reach(hold_s=1.0)
    S, T = _track(traj, wiggle=0.02)
    land = ub.landing_report(traj, S, MODEL, t_samples=T)
    st = land["settled"]
    assert st["ok"] is False and "still moving" in st["sides"]["right"]["why"]
    assert st["sides"]["right"]["span_mm"] > 3.0  # prototype 9.4 mm
    assert st["sides"]["right"]["err_mm"] is not None  # reported even when not settled
    assert "; not settled (torso frame, grip)" in land["text"]
    assert "hold_s=1.0" in land["text"]
    # no hold: only the drive's 0.4 s tail. The underdamped arm is still ringing there...
    bare = _reach(hold_s=0.0)
    S, T = _track(bare)
    st = ub.settled_landing(bare, S, T, MODEL)
    assert st["hold_s"] == [2.0, 2.4]
    assert st["ok"] is False and st["sides"]["right"]["span_mm"] > 3.0  # prototype 6.3 mm
    # ...a stiff, well-damped one has come to rest
    S, T = _track(bare, zeta=0.9, wn=20.0)
    st = ub.settled_landing(bare, S, T, MODEL)
    assert st["ok"] is True and st["sides"]["right"]["n"] >= ub.SETTLE_MIN_SAMPLES


def _gesture_samples(traj, T, wait_s=3.0, ratio=0.65, lag=0.15, seed=0):
    """test_adr110's play: rest with noise, then the command at 65 % excursion, 0.15 s late."""
    Q, tt = np.asarray(traj["q"]), np.asarray(traj["t"])
    rng = np.random.default_rng(seed)
    out = []
    for tk in T:
        if tk < wait_s:
            out.append((Q[0] + rng.normal(0, 0.005, 17)).tolist())
            continue
        qc = np.stack([np.interp(tk - wait_s - lag, tt, Q[:, j]) for j in range(17)])
        out.append((Q[0] + ratio * (qc - Q[0])).tolist())
    return out


@needs_base
def test_gestures_without_a_held_pose_get_no_settled_clause(mj):
    wave = ub.anchor_motion(ub.load_motion("wave_right"), IDLE, MODEL)
    T = np.arange(0, 3.0 + wave["t"][-1] + 1.0, 0.05)
    land = ub.landing_report(wave, _gesture_samples(wave, T), MODEL, t_samples=T.tolist())
    assert "stall" in land and land["settled"] is None  # its holds last 0.2 s
    assert "settled" not in land["text"]
    # without times there is no timeline, and no settled key
    assert "settled" not in ub.landing_report(wave, _gesture_samples(wave, T), MODEL)
    # a gesture that holds its apex is read there, not in the tail after it came home
    arms = ub.anchor_motion(ub.load_motion("arms_out"), IDLE, MODEL)
    S, TS = _track(arms)
    st = ub.settled_landing(arms, S, TS, MODEL)
    assert st["hold_s"] == [2.5, 3.5] and set(st["sides"]) == {"left", "right"}
    # the arms never left the rest pose: no onset, nothing to read
    assert ub.settled_landing(arms, [IDLE] * 30, list(np.arange(30) * 0.05), MODEL) is None


@needs_base
def test_a_wire_that_stops_before_the_hold_ends_reads_not_settled(mj):
    """Samples cut 2.25 s before a 3 s hold ended read "settled,
    0.16 mm" — the window slid back to the last sample and read the stretch before the cut. The
    end of the hold must be observed, to within SETTLE_COVER_S."""
    traj = _reach(hold_s=3.0)
    S, T = _track(traj)
    assert ub.landing_report(traj, S, MODEL, t_samples=T)["settled"]["ok"] is True
    t_rel = np.asarray(ub.timeline(traj, np.asarray(S), np.asarray(T))["t"])

    def cut(until):
        keep = np.nonzero(t_rel <= until)[0]
        return [S[i] for i in keep], [T[i] for i in keep]

    Sc, Tc = cut(3.15)  # the hold (2.0 .. 5.0 and the drive's tail) ends at 5.4
    land = ub.landing_report(traj, Sc, MODEL, t_samples=Tc)
    st = land["settled"]
    assert st["ok"] is False and st["hold_s"] == [2.0, 5.4]
    r = st["sides"]["right"]
    assert re.match(r"telemetry ended 2\.2\d s before the hold did", r["why"]), r["why"]
    assert "not observed" in r["why"]
    assert r["err_mm"] is not None  # the earlier stretch is reported, never called settled
    assert "; not settled (torso frame, grip)" in land["text"]
    assert "the body wire stopped before the pose was released" in land["text"]
    # a wire that stops within SETTLE_COVER_S of the end still reads the hold; a sample earlier
    # (the last at 5.24 s: 0.16 s short) it does not
    Sc, Tc = cut(5.30)
    assert ub.settled_landing(traj, Sc, Tc, MODEL)["ok"] is True
    Sc, Tc = cut(5.27)
    why = ub.settled_landing(traj, Sc, Tc, MODEL)["sides"]["right"]["why"]
    assert why.startswith("telemetry ended 0.16 s"), why


def _reach_then_block(go_gap_s: float = 0.05, blocked: int = 90):
    """An arm that reached and came back BEFORE the card was approved (a hold of 2 s), then never
    left the rest pose during the play (blocked): the samples and the GO's time."""
    sol = ub.solve_hands({"right": REACH_BODY}, IDLE, MODEL, anchor="grip")
    pre = ub.trajectory_between(
        IDLE, sol["q"], 2.0, hold_s=2.0, back=True, via=sol["via"], model_xml=MODEL
    )
    S, T = _track(pre, wait=1.0, after=1.0)
    t_go = T[-1] + go_gap_s
    S += [list(IDLE)] * blocked
    T += [t_go + 0.05 * k for k in range(blocked)]
    return S, T, t_go


@needs_base
def test_a_reach_before_the_go_is_not_the_motions(mj):
    """The device samples while the card waits, and timeline() takes the
    first movement for the motion's onset. An arm that reached and came back before the GO, then
    stayed blocked through the play, read "settled, 0.0 mm" with the grip half a metre from the
    command. The report and the record read only samples from the GO on (t_from)."""
    reach = _reach(hold_s=1.0)
    S, T, t_go = _reach_then_block()
    fooled = ub.landing_report(reach, S, MODEL, t_samples=T)
    assert fooled["settled"]["ok"] is True  # unbounded: the pre-GO reach passes for the play
    land = ub.landing_report(reach, S, MODEL, t_samples=T, t_from=t_go)
    assert land.get("settled") is None and "settled" not in land["text"]
    assert "onset_s" not in land  # nothing moved after the GO: no timeline to read
    assert land["samples"] == 90 and land["excursion_ratio"] == 0.0
    assert "joints reached 0 % of the commanded excursion" in land["text"]
    rec = ub.play_record(reach, S, T, MODEL, t_from=t_go)
    assert rec["note"].startswith("no onset") and rec["n_samples"] == 90
    # the bound keeps a real play whole, even one that starts the instant the card is approved
    S, T = _track(reach)  # the card waits 3 s, then the command starts
    whole = ub.landing_report(reach, S, MODEL, t_samples=T)["settled"]
    bound = ub.landing_report(reach, S, MODEL, t_samples=T, t_from=3.0)["settled"]
    assert bound["ok"] is True
    assert bound["sides"]["right"]["err_mm"] == pytest.approx(
        whole["sides"]["right"]["err_mm"], abs=0.05
    )


@needs_base
def test_the_start_pose_is_read_before_the_go(mj):
    """Bounded at the GO, the rest pose came from the first samples
    after it — already moving on a fast arm. The command's clock slipped 0.14 s, and a hold whose
    telemetry ended 0.36 s short read "settled"; a small correction lost its onset. The rest is now
    read in the REST_WINDOW_S before the GO, and the onset searched after it."""
    reach = _reach(hold_s=1.0)
    S, T = _track(reach, zeta=0.9, wn=20.0)  # a fast arm: the command starts at the GO (3.0 s)
    cut = [i for i, t in enumerate(T) if t <= 6.15]  # the wire stops before the hold ends
    S, T = [S[i] for i in cut], [T[i] for i in cut]
    post = [i for i, t in enumerate(T) if t >= 3.0]
    fooled = ub.landing_report(reach, [S[i] for i in post], MODEL, t_samples=[T[i] for i in post])
    assert fooled["onset_s"] < 0 and fooled["settled"]["ok"] is True  # the rest taken after GO
    land = ub.landing_report(reach, S, MODEL, t_samples=T, t_from=3.0)
    why = land["settled"]["sides"]["right"]["why"]
    assert land["settled"]["ok"] is False and why.startswith("telemetry ended 0.36 s"), why
    # the command's clock: t = 0 falls at the GO plus the arm's lag, not before the GO
    tl = ub.timeline(reach, np.asarray(S), np.asarray(T), 3.0)
    kept = [t for t in T if t >= 3.0 - ub.REST_WINDOW_S]  # the timeline starts there
    t0 = kept[0] + tl["onset_s"]
    assert 3.0 < t0 < 3.2 and tl["t"][0] == pytest.approx(kept[0] - t0, abs=1e-3)
    # a 0.08 rad correction, held: the rest after the GO swallowed it — no onset, no reading
    el = ub.UPPER_BODY_JOINTS.index("right_elbow_joint")
    q1 = list(IDLE)
    q1[el] += 0.08
    corr = {"t": [0.0, 0.5, 1.5], "q": [list(IDLE), q1, q1]}
    S, T = _track(corr, zeta=0.9, wn=20.0, after=0.5)
    post = [i for i, t in enumerate(T) if t >= 3.0]
    Sp, Tp = np.asarray([S[i] for i in post]), np.asarray([T[i] for i in post])
    assert ub.timeline(corr, Sp, Tp) is None
    land = ub.landing_report(corr, S, MODEL, t_samples=T, t_from=3.0)
    assert land["settled"]["ok"] is True and land["settled"]["sides"]["right"]["err_mm"] < 0.5


def test_no_measured_start_pose_means_no_reading():
    """Without a still rest in the REST_WINDOW_S before the GO there is no trustworthy start: no
    timeline, no settled reading, and the text says which."""
    traj = {"t": [0.0, 2.0, 3.0], "q": [list(IDLE), _moved(0.5), _moved(0.5)]}
    T = [3.0 + 0.05 * k for k in range(60)]
    S = [_moved(min(1.0, 0.05 * k / 2.0) * 0.5) for k in range(60)]
    # nothing sampled before the GO (a wire that came up late)
    land = ub.landing_report(traj, S, t_samples=T, t_from=3.0)
    assert land["settled"] is None and "onset_s" not in land
    assert (
        "; no timeline and no settled reading: 0 body samples in the 0.3 s before the GO"
        in (land["text"])
    )
    rec = ub.play_record(traj, S, T, t_from=3.0)
    assert rec["note"].startswith("no onset: 0 body samples")
    # the arm still moving when the card was approved (a previous play relaxing)
    pre_T = [2.7 + 0.05 * k for k in range(6)]
    pre_S = [_moved(0.05 * (5 - k) / 5) for k in range(6)]  # 0.05 rad of drift in 0.3 s
    rest, why = ub.rest_at_go(traj, pre_S, pre_T, 3.0)
    assert rest is None and why.startswith("the arm was moving when the motion was approved (0.050 rad")
    land = ub.landing_report(traj, pre_S + S, t_samples=pre_T + T, t_from=3.0)
    assert "no settled reading: the arm was moving" in land["text"]
    # still: the median of the window
    rest, why = ub.rest_at_go(traj, [list(IDLE)] * 6, pre_T, 3.0)
    assert why is None and np.allclose(rest, IDLE)


def _moved(d: float) -> list:
    q = list(IDLE)
    q[ub.UPPER_BODY_JOINTS.index("right_elbow_joint")] += d
    return q


@needs_base
def test_a_stopped_play_gets_no_settled_reading(mj):
    """A play the stop or HALT cut short never held its pose to the end;
    whatever the arm did before the cut is no settled landing."""
    traj = _reach(hold_s=1.0)
    S, T = _track(traj)
    land = ub.landing_report(traj, S, MODEL, t_samples=T, completed=False)
    assert land["settled"] is None
    assert land["text"].endswith("; no settled reading: the motion was stopped before it ended")
    assert "onset_s" in land and "followed the command" in land["text"]  # the rest stays


def test_the_landing_assumes_the_drives_tail():
    src = (REPO / "backends/g1_real/sonic/drive_server.py").read_text()
    m = re.search(r"^UB_TAIL_S = ([0-9.]+)", src, re.MULTILINE)
    assert m and float(m.group(1)) == ub.DRIVE_TAIL_S == 0.4


# ---- fresh frames only (no mujoco needed)


def _q29(q17) -> list[float]:
    q29 = [0.0] * 29
    for name, v in zip(ub.UPPER_BODY_JOINTS, q17):
        q29[ub.BODY_JOINTS_29.index(name)] = float(v)
    return q29


def _state(q17) -> list[bytes]:
    """A body frame without a capture time (the tap's receipt time stands in)."""
    return [b"state", json.dumps({"q": _q29(q17)}).encode(), b""]


def test_measured_frame_carries_the_frame_time_and_skips_repeats():
    from asena.device.tap import WireTap

    tap = WireTap(None, None)  # fed by offer(), no socket
    t0 = time.time() - 0.1
    tap.offer(_state(IDLE), now=t0)
    got = ub.measured_frame(tap)
    assert got == (ub.measured_upper_body(tap), t0)
    assert np.allclose(got[0], IDLE, atol=0, rtol=0)
    # the same frame polled again is not a new sample
    assert ub.measured_frame(tap, after_t=t0) is None
    assert ub.measured_frame(tap, after_t=t0 - 0.05) == got
    moved = list(IDLE)
    moved[ub.UPPER_BODY_JOINTS.index("right_elbow_joint")] += 0.2
    tap.offer(_state(moved), now=t0 + 0.05)
    new = ub.measured_frame(tap, after_t=t0)
    assert new is not None and new[1] == t0 + 0.05 and new[0] == pytest.approx(moved)
    # a frame older than max_age_s is no frame (and the old reader agrees)
    tap.offer(_state(IDLE), now=time.time() - 5.0)
    assert ub.measured_frame(tap) is None and ub.measured_upper_body(tap) is None
    assert ub.measured_frame(tap, max_age_s=10.0) is not None
    assert ub.measured_frame(None) is None


def test_measured_frame_goes_by_the_samples_capture_time():
    """The drive republishes remote.snapshot() at 20 Hz whether or not a
    new lowstate arrived (drive_server._body_loop), so the time a frame was RECEIVED is no evidence
    of a new sample: one frozen encoder sample read as "settled, 0.4 mm". The frame's own "t"
    (remote.body_from_lowstate's capture time; the drive adds only t_pub) is — fed here through the
    real publisher's code."""
    sonic = str(REPO / "backends/g1_real/sonic")
    if sonic not in sys.path:
        sys.path.insert(0, sonic)
    import drive_server as ds
    import remote

    from asena.device.tap import WireTap

    class _Motor:
        def __init__(self, q):
            self.q, self.dq = q, 0.0

    class _Low:
        imu_state = None
        mode_machine = 4

        def __init__(self, q17):
            self.motor_state = [_Motor(v) for v in _q29(q17)] + [_Motor(0.0)] * 6

    def publish(tap, q17, t_cap, t_pub):
        body = remote.body_from_lowstate(_Low(q17), t=t_cap)
        frame = ds.body_frame(body, None, t_pub)
        tap.offer([b"state", json.dumps(frame).encode()], now=t_pub + 0.001)

    def poll(tap, stamps):
        got = ub.measured_frame(tap, 0.5, after_t=stamps[-1] if stamps else None)
        if got is not None:
            stamps.append(got[1])
        return got

    tap = WireTap(None, None)
    now = time.time()
    t_cap = now - 0.2
    stamps: list = []
    # the lowstate froze: the drive keeps republishing that one sample, fresh t_pub and receipt
    for k in range(4):
        publish(tap, IDLE, t_cap, now - 0.15 + 0.05 * k)
        poll(tap, stamps)
    assert stamps == [t_cap]
    # a genuinely new measurement of the same pose is a new sample
    publish(tap, IDLE, t_cap + 0.01, now)
    assert poll(tap, stamps) is not None and stamps == [t_cap, t_cap + 0.01]
    # a sample captured 10 s ago is no measurement of now, however freshly it was published
    publish(tap, IDLE, now - 10.0, now)
    assert ub.measured_frame(tap) is None and ub.measured_upper_body(tap) is None
    assert ub.measured_frame(tap, max_age_s=20.0)[1] == now - 10.0
    # a capture time that is not a number is no frame
    tap.offer([b"state", json.dumps({"t": "soon", "q": _q29(IDLE)}).encode()], now=now)
    assert ub.measured_frame(tap) is None


class _Endpoint:
    def __init__(self, replies):
        self.replies = replies

    async def acall(self, action, params=None, rcv_ms=None):
        r = self.replies.get(action)
        return r(params or {}) if callable(r) else r


def test_the_twin_sampler_keeps_only_new_frames():
    """A wire slower than the poll hands the same frame back; the rehearsal keeps it once, stamped
    with its capture time (these frames carry none: the time it arrived)."""
    import asyncio

    from asena.device import twin as tw
    from asena.device.tap import WireTap

    def lane(publish: bool):
        tap = WireTap(None, None)
        tap.offer(_state(IDLE), now=time.time())
        polls = {"n": 0}

        def status(_p):
            polls["n"] += 1
            if publish:  # the wire publishes a new frame between two polls
                tap.offer(_state(IDLE), now=time.time())
            return {
                "status": "ok",
                "job": {"type": "upper_body"} if polls["n"] < 4 else None,
                "last_result": {"result": "done"},
            }

        ln = tw.TwinLane.__new__(tw.TwinLane)
        ln.sim = _Endpoint({"scene_get": {"status": "ok", "objects": []}})
        ln.drive = _Endpoint({"upper_body_traj": {"status": "ok"}, "get_state": status})
        ln.tap, ln._token = tap, None
        return ln, polls

    stale, _ = lane(publish=False)
    res = asyncio.run(stale.rehearse_upper_body([[0.0] + IDLE, [1.0] + IDLE], False, 1.0))
    assert len(res["samples"]) == 1 and len(res["stamps"]) == 1
    fresh, polls = lane(publish=True)
    res = asyncio.run(fresh.rehearse_upper_body([[0.0] + IDLE, [1.0] + IDLE], False, 1.0))
    # every frame the wire published is kept once (the sampler runs apart from the job poll)
    assert polls["n"] <= len(res["samples"]) <= polls["n"] + 1
    assert np.all(np.diff(res["stamps"]) > 0)


def test_the_twin_samples_at_the_device_rate_not_the_job_poll():
    """Sampled inside the job poll (0.1 s plus the status RPC) the twin
    read under 10 Hz, and the 0.3 s settled window held 2-3 samples — 'too few' on every
    rehearsal. It now samples on its own at SAMPLE_PERIOD_S, like the device lane."""
    import asyncio
    import threading

    from asena.device import twin as tw
    from asena.device.tap import WireTap

    assert tw.SAMPLE_PERIOD_S == 0.05
    tap = WireTap(None, None)
    stop = threading.Event()

    def wire():  # a 50 Hz body wire
        while not stop.is_set():
            tap.offer(_state(IDLE), now=time.time())
            time.sleep(0.02)

    t0 = time.monotonic()

    def status(_p):
        time.sleep(0.03)  # the status RPC takes time too
        busy = time.monotonic() - t0 < 1.0
        return {
            "status": "ok",
            "job": {"type": "upper_body"} if busy else None,
            "last_result": {"result": "done"},
        }

    ln = tw.TwinLane.__new__(tw.TwinLane)
    ln.sim = _Endpoint({"scene_get": {"status": "ok", "objects": []}})
    submitted: list = []

    def submit(_p):
        submitted.append(time.time())
        return {"status": "ok"}

    ln.drive = _Endpoint({"upper_body_traj": submit, "get_state": status})
    ln.tap, ln._token = tap, None
    th = threading.Thread(target=wire, daemon=True)
    th.start()
    try:
        res = asyncio.run(ln.rehearse_upper_body([[0.0] + IDLE, [1.0] + IDLE], False, 1.0))
    finally:
        stop.set()
        th.join(1)
    # ~1.1 s of job + 0.5 s of tail at 20 Hz: well over the ~10 the job poll gave
    assert len(res["samples"]) >= 20, len(res["samples"])
    gaps = np.diff(res["stamps"])
    assert np.median(gaps) <= 0.07
    # the rest is sampled BEFORE the submit: the landing's start pose
    t_go = res["t_go"]
    assert t_go <= submitted[0]
    rest = [t for t in res["stamps"] if t_go - ub.REST_WINDOW_S <= t < t_go]
    assert len(rest) >= ub.REST_MIN_SAMPLES


def test_each_not_settled_case_gets_its_own_hint():
    """'too few samples' was told to hold the pose longer, which misleads
    when the hold was already long and the wire was the problem."""
    base = {
        "settled": False,
        "n": 3,
        "err_m": [0.0, 0.0, 0.0],
        "err_mm": 0.0,
        "rot_err_deg": 0.0,
        "settle_s": None,
    }
    few = ub._settled_text(
        False, "torso", "grip", {"right": {**base, "why": "too few samples (3)"}}
    )
    assert "too few fresh body-wire frames" in few and "hold_s" not in few
    moving = ub._settled_text(
        False,
        "torso",
        "grip",
        {
            "right": {
                **base,
                "n": 6,
                "why": "still moving at the end of the hold (9.2 mm, 0.031 rad "
                "over the last 0.3 s)",
            }
        },
    )
    assert "hold the goal pose longer" in moving and "trajectory_between" in moving
    tiny = ub._settled_text(
        True,
        "torso",
        "grip",
        {
            "right": {
                "settled": True,
                "n": 6,
                "err_m": [-1e-5, 2e-5, -3e-6],
                "err_mm": 0.02,
                "rot_err_deg": 0.0,
                "settle_s": 0.24,
            }
        },
    )
    assert "-0.0" not in tiny and "(+0.0, +0.0, +0.0 mm)" in tiny


# ---- the tools pass the play's bounds (no mujoco model beyond the design one)


class _FreshTap:
    """A body wire whose every read is a new capture: the arms at rest."""

    def __init__(self, q17):
        self.q29 = _q29(q17)

    def latest(self, topic):
        assert topic == "state"
        now = time.time()
        return ({"t": now, "q": list(self.q29)}, b"", now)


def _box(tmp_path, proposal: dict):
    sys.path.insert(0, str(REPO / "tests/device"))
    from fakes import FakeEndpoint, FakeEvents

    from asena.device.config import DeviceConfig
    from asena.device.server import build_toolbox

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    box.probe = FakeEndpoint(
        {
            "nav_upper_body": {
                "status": "ok",
                "result": "proposed",
                "proposal": {"state": "proposed", "t": 1.0},
            },
            "pixel_proposal": {"status": "ok", "proposal": proposal},
            "get_state": {"status": "ok"},
            "nav_upper_body_pose": {
                "status": "ok",
                "upper_body_pose": IDLE,
                "upper_body_hold": None,
            },
        }
    )
    box.tap = _FreshTap(IDLE)
    box.agent_scratch_root = str(tmp_path / "scratch")
    (tmp_path / "scratch" / "task-1").mkdir(parents=True)
    return box


def _spy(monkeypatch):
    seen: dict = {}
    real = {"landing_report": ub.landing_report, "play_record": ub.play_record}

    def wrap(name):
        def f(*a, **k):
            seen[name] = a
            return real[name](*a, **k)

        return f

    for name in real:
        monkeypatch.setattr(ub, name, wrap(name))
    return seen


@pytest.mark.asyncio
async def test_the_device_reads_the_play_from_the_go(monkeypatch, tmp_path):
    """The card's t_resp (the facade's GO, on the Thor's clock like the body wire's capture times)
    bounds what the landing and the record read; a play that ENDED EARLY gets no landing."""
    seen = _spy(monkeypatch)
    t_go = time.time() - 30.0
    done = {"state": "done_arrived", "t": 1.0, "t_resp": t_go, "outcome": "played"}
    box = _box(tmp_path, done)
    plays = str(tmp_path / "scratch" / "task-1" / "plays")
    out = await box.upper_body(motion="wave_right", record_dir=plays)
    assert out.startswith("ARRIVED") and "record: " in out
    assert seen["landing_report"][4] == t_go  # (traj, samples, model, stamps, t_from)
    assert seen["play_record"][4] == t_go  # (traj, samples, stamps, model, t_from)
    seen.clear()
    box = _box(tmp_path / "b", {**done, "state": "done_stopped"})
    out = await box.upper_body(motion="wave_right")
    assert out.startswith("ENDED EARLY") and not seen
    # how a proposal resolved goes to its own caller, never into a slot on the toolbox
    assert not hasattr(box, "_last_resolved")
    resolved: dict = {}
    out = await box._propose_and_wait("nav_upper_body", {}, "upper_body", 5.0, resolved)
    assert resolved == {"t": 1.0, "state": "done_stopped", "t_resp": t_go}


@pytest.mark.asyncio
async def test_a_concurrent_proposal_cannot_take_the_plays_go(monkeypatch, tmp_path):
    """The GO lived in one slot on the toolbox; a second proposal that
    resolved while the play awaited its decorations overwrote it, and the play was read unbounded
    (the pre-GO false "settled" again). Each call now gets its own."""
    seen = _spy(monkeypatch)
    t_go, t_other = time.time() - 30.0, time.time() - 5.0
    box = _box(tmp_path, {})
    box.probe.replies["pixel_proposal"] = [
        {"status": "ok", "proposal": {"state": "done_arrived", "t": 1.0, "t_resp": t_go}},
        {"status": "ok", "proposal": {"state": "denied", "t": 2.0, "t_resp": t_other}},
    ]
    box.probe.replies["nav_nudge"] = {
        "status": "ok",
        "result": "proposed",
        "proposal": {"state": "proposed", "t": 2.0},
    }
    other: dict = {}

    async def decorations():  # another tool's proposal resolves in the meantime
        other["out"] = await box._propose_and_wait("nav_nudge", {}, "nudge", 5.0, other)
        return ""

    box._decorations = decorations
    out = await box.upper_body(motion="wave_right")
    assert out.startswith("ARRIVED") and other["out"].startswith("DENIED")
    assert other["t_resp"] == t_other
    assert seen["landing_report"][4] == t_go


@pytest.mark.asyncio
async def test_the_twin_reads_a_stopped_rehearsal_as_unsettled(monkeypatch, tmp_path):
    """The twin drive's last_result says how the rehearsal ended: only "done" held its pose to
    the end (drive_server: "stopped" for stop(), "halt" for a HALT, "error"/"aborted")."""
    seen = _spy(monkeypatch)

    class _Twin:
        tap = None

        def __init__(self, status):
            self.status = status

        async def drive_status(self):
            return {"status": "ok", "upper_body_hold": list(IDLE)}

        async def scene_get(self):
            return {"status": "ok", "objects": []}

        async def ready(self):
            return None

        async def rehearse_upper_body(self, rows, hold, duration_s):
            return {
                "result": {"status": self.status},
                "samples": [list(IDLE)] * 3,
                "stamps": [0.0, 0.05, 0.1],
                "t_go": 0.07,
                "scene_before": {"objects": []},
                "scene_after": {"objects": []},
            }

    box = _box(tmp_path, {})
    for status, completed in (("done", True), ("stopped", False), ("halt", False)):
        box.twin = _Twin(status)
        out = await box.twin_upper_body(motion="wave_right")
        assert out.startswith("REHEARSED"), out
        # (traj, samples, model, stamps, t_from, completed): the twin's own GO
        assert seen["landing_report"][4:] == (0.07, completed), status
