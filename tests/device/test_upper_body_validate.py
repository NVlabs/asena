"""The upper-body trajectory validator — shape, speed, lean, joint limits and
self-collision, checked in the same MuJoCo model the agent designs in. Skips when mujoco or the
model is absent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capra.device import upper_body as ub

REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / ub.DEFAULT_MODEL


def _traj(rows, t_end=3.0, joints=None):
    t = np.linspace(0.0, t_end, len(rows)).tolist()
    d = {"t": t, "q": rows}
    if joints:
        d["joints"] = joints
    return d


# ---- shape and kinematic caps: pure numpy, always run


def test_normalize_accepts_named_joint_subsets_and_holds_the_rest():
    t, Q = ub.normalize(
        _traj([[0.0, 0.0], [0.5, 0.5]], joints=["left_elbow_joint", "right_elbow_joint"])
    )
    assert Q.shape == (2, 17)
    assert Q[1, 9] == 0.5 and Q[1, 10] == 0.5  # the elbows moved
    assert Q[0, 3] == ub.NEUTRAL[3] and Q[1, 0] == 0.0  # shoulders/waist held at neutral


@pytest.mark.parametrize(
    "bad, msg",
    [
        ({"t": [0.0], "q": [[0.0] * 17]}, ">= 2 rows"),
        ({"t": [0.0, 1.0], "q": [[0.0] * 5, [0.1] * 5]}, "has 17"),
        ({"t": [0.0, 0.5, 0.4], "q": [[0.0] * 17] * 3}, "increase strictly"),
        ({"t": [0.0, 9.0], "q": [[0.0] * 17] * 2}, "cap is 8 s"),
        ({"t": [0.0, 1.0], "q": [[0.0] * 17, [float("nan")] + [0.0] * 16]}, "NaN"),
        ({"t": [0.0, 1.0], "q": [[0.0], [0.1]], "joints": ["left_finger_joint"]}, "unknown joint"),
    ],
)
def test_shape_errors_are_named(bad, msg):
    with pytest.raises(ub.TrajectoryError, match=msg):
        ub.normalize(bad)


def test_speed_change_at_rows_is_the_abruptness_rule_not_a_sampled_acceleration(tmp_path):
    N = list(ub.NEUTRAL)
    gentle_pause = {"t": [0.0, 0.5, 1.5], "q": [N, N, N[:9] + [N[9] + 0.6, N[10]] + N[11:]]}
    # 0.6 rad/s after a pause: a speed change of 0.6 rad/s at t=0.5 — fine
    with pytest.raises(ub.TrajectoryError, match="cannot check"):        # passes every numpy check
        ub.validate(gentle_pause, model_xml=tmp_path / "absent.xml")
    jump = {"t": [0.0, 1.0], "q": [N, N[:9] + [N[9] + 2.4, N[10]] + N[11:]]}
    with pytest.raises(ub.TrajectoryError, match="too abrupt.*first and last rows"):
        ub.validate(jump, model_xml=tmp_path / "absent.xml")             # rest -> 2.4 rad/s at t=0
    # the verdict does not depend on where a row falls relative to any sampling grid
    for t1 in (0.5, 0.525, 0.55):
        gentle = {"t": [0.0, t1, t1 + 1.0], "q": [N, N, N[:9] + [N[9] + 0.6, N[10]] + N[11:]]}
        with pytest.raises(ub.TrajectoryError, match="cannot check"):
            ub.validate(gentle, model_xml=tmp_path / "absent.xml")


def test_row_zero_must_start_at_the_commanded_pose(tmp_path):
    N = list(ub.NEUTRAL)
    held = list(N)
    held[9] = held[10] = 1.55                                          # arms tucked and held
    from_neutral = {"t": [0.0, 2.0], "q": [N, N]}
    with pytest.raises(ub.TrajectoryError, match="start where the arms are.*left_elbow_joint"):
        ub.validate(from_neutral, model_xml=tmp_path / "absent.xml", q_now=held)
    # a waist-only motion keeps the held arms, not neutral
    t, Q = ub.normalize({"joints": ["waist_yaw_joint"], "t": [0.0, 1.0], "q": [[0.0], [0.4]]},
                        q_now=held)
    assert Q[0, 9] == 1.55 and Q[1, 9] == 1.55 and Q[1, 0] == 0.4


def test_speed_and_lean_caps_refuse_before_touching_the_model(tmp_path):
    fast = _traj(
        [[0.0] * 17, [0.0] * 9 + [2.0, 2.0] + [0.0] * 6], t_end=0.5
    )  # elbows 2 rad in 0.5 s
    with pytest.raises(ub.TrajectoryError, match="too fast"):
        ub.validate(fast, model_xml=tmp_path / "absent.xml")
    lean = _traj([[0.0] * 17, [0.0, 0.0, 0.6] + [0.0] * 14], t_end=4.0)
    with pytest.raises(ub.TrajectoryError, match="waist leans"):
        ub.validate(lean, model_xml=tmp_path / "absent.xml")


def test_missing_model_is_a_refusal_not_a_pass(tmp_path):
    ok = _traj([list(ub.NEUTRAL), list(ub.NEUTRAL)], t_end=2.0)
    with pytest.raises(ub.TrajectoryError, match="cannot check"):
        ub.validate(ok, model_xml=tmp_path / "absent.xml")


# ---- the model-backed checks

needs_model = pytest.mark.skipif(not MODEL.exists(), reason="Menagerie G1 model not fetched")


@needs_model
def test_a_slow_arms_tuck_passes_and_reports():
    pytest.importorskip("mujoco")
    tucked = list(ub.NEUTRAL)
    tucked[3] = tucked[4] = 0.35  # shoulder pitch forward
    tucked[9] = tucked[10] = 1.55  # elbows bent (the shoulder roll stays: rolling in on a straight
    # joint-space line drags the YAM grippers across the hips)
    rep = ub.validate(_traj([list(ub.NEUTRAL), tucked], t_end=2.0), model_xml=MODEL)
    assert rep["ok"] and rep["samples"] >= 40 and rep["max_vel_rad_s"] < ub.MAX_VEL_RAD_S
    assert rep["max_speed_jump_rad_s"] <= ub.MAX_VEL_JUMP_RAD_S
    assert rep["final_pose"][9] == pytest.approx(1.55, abs=1e-3)


@needs_model
def test_a_joint_limit_violation_is_named():
    pytest.importorskip("mujoco")
    over = list(ub.NEUTRAL)
    over[9] = 3.0  # elbow far past its range
    with pytest.raises(ub.TrajectoryError, match="joint limit: left_elbow_joint"):
        ub.validate(_traj([list(ub.NEUTRAL), over], t_end=4.0), model_xml=MODEL)


@needs_model
def test_arms_swung_into_the_torso_are_a_self_collision():
    pytest.importorskip("mujoco")
    into = list(ub.NEUTRAL)
    into[5], into[6] = -1.2, 1.2  # shoulder roll: both arms swung hard INTO the body
    into[9] = into[10] = 1.2
    with pytest.raises(ub.TrajectoryError, match="self-collision"):
        ub.validate(_traj([list(ub.NEUTRAL), into], t_end=6.0), model_xml=MODEL)


def test_wire_rows_carry_time_then_seventeen_targets():
    t, Q = ub.normalize(_traj([list(ub.NEUTRAL), list(ub.NEUTRAL)], t_end=1.0))
    rows = ub.as_rows(t, Q)
    assert len(rows) == 2 and len(rows[0]) == 18 and rows[1][0] == 1.0


def test_measured_upper_body_comes_from_the_body_wire_in_sonic_order():
    class Tap:
        def __init__(self, q, age=0.1):
            import time
            self.meta = {"q": q}
            self.t = time.time() - age

        def latest(self, topic):
            return (self.meta, b"", self.t) if topic == "state" else None

    q29 = [0.0] * 29
    q29[ub.BODY_JOINTS_29.index("left_elbow_joint")] = 1.05
    q29[ub.BODY_JOINTS_29.index("left_shoulder_yaw_joint")] = -0.6
    q29[ub.BODY_JOINTS_29.index("waist_pitch_joint")] = 0.14
    m = ub.measured_upper_body(Tap(q29))
    assert len(m) == 17 and m[9] == 1.05 and m[7] == -0.6 and m[2] == 0.14
    assert ub.measured_upper_body(Tap(q29, age=5.0)) is None
    assert ub.measured_upper_body(None) is None
    assert ub.measured_upper_body(Tap([0.0] * 12)) is None
