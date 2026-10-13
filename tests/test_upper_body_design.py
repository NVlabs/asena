"""Fast upper-body design — hand targets to a validated pose in milliseconds, the measured
pose's own model contacts tolerated."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
from capra.device import upper_body as ub  # noqa: E402

MODEL = REPO / ub.DEFAULT_MODEL
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="Menagerie G1 model not fetched")

IDLE = list(ub.SONIC_IDLE)  # measured (two bags); see upper_body.SONIC_IDLE
# a start pose that DOES touch in the model: arms swept back with the forearms turned in — the
# reconstruction used before the bags were read; the wrists sit inside the hip links here
TOUCHING = list(ub.NEUTRAL)
TOUCHING[2], TOUCHING[7], TOUCHING[8], TOUCHING[9], TOUCHING[10] = 0.14, -0.6, 0.6, 1.05, 1.05


def test_hand_positions_match_the_recorded_poses():
    poses = json.load(open(REPO / "refs/robot/poses/poses.json"))
    for name, pose in poses.items():
        hands = ub.hand_positions(pose["q"], MODEL)
        x_ref, z_ref = (float(v.split()[1]) for v in pose["hand"].replace("x ", "x ").split(", "))
        assert abs(hands["left"][0] - x_ref) < 0.02, name
        assert abs(hands["left"][2] - z_ref) < 0.01, name  # read off a render by eye, to 1 cm
        assert hands["left"][1] > 0 > hands["right"][1]  # y left positive


def test_measured_idle_is_clear_and_a_touching_start_pose_is_tolerated():
    import mujoco

    mc = ub._load(MODEL)
    ub._set_upper(mc, IDLE)
    idle_contacts = ub._contacts(mc["m"], mc["d"])
    # the YAM grippers hang beside the hips at the measured idle: the carrier plates reach
    # 71 mm along the jaw axis in any jaw position and graze the hip roll links, no deeper than the
    # model's approximation; nothing else touches
    names = {
        tuple(sorted(mujoco.mj_id2name(mc["m"], mujoco.mjtObj.mjOBJ_BODY, b) for b in pair)): d
        for pair, d in idle_contacts.items()
    }
    assert set(names) <= {("left_gripper", "left_hip_roll_link"),
                          ("right_gripper", "right_hip_roll_link")}, names
    assert max(names.values(), default=0.0) < 0.003
    ub._set_upper(mc, TOUCHING)
    contacts = ub._contacts(mc["m"], mc["d"])
    assert contacts and max(contacts.values()) > 0.01  # the old reconstruction sat inside the hips
    # a trajectory starting from a touching measured pose is not refused for it. From a forearm
    # already against the hip the 14 cm gripper needs a wider swing-out than the default 0.12 rad
    # before it travels: at 0.12 it drags 17 mm through the hip yaw link
    sol = ub.solve_hands({"right": [0.40, -0.15, 1.05]}, TOUCHING, MODEL, lift_off_rad=0.2)
    traj = ub.trajectory_between(
        TOUCHING, sol["q"], duration_s=2.5, back=True, via=sol["via"], model_xml=MODEL
    )
    assert ub.validate(traj, MODEL, q_now=TOUCHING)["ok"]


@pytest.mark.parametrize(
    "targets",
    [
        {"right": [0.15, -0.35, 1.2418]},  # wave
        {"left": [0.22, 0.18, 0.8118], "right": [0.22, -0.18, 0.8118]},  # forward tuck
        {"left": [0.30, 0.30, 1.0418], "right": [0.30, -0.30, 1.0418]},  # arms out
    ],
)
def test_solve_hands_designs_a_validated_motion_from_the_idle_pose(targets):
    sol = ub.solve_hands(targets, IDLE, MODEL)
    for side, tgt in targets.items():
        assert np.linalg.norm(np.array(sol["hands"][side]) - np.array(tgt)) < 0.03
    assert sol["via"] and len(sol["q"]) == 17
    # the waist stays locked by default
    assert sol["q"][:3] == [round(v, 4) for v in IDLE[:3]]
    traj = ub.trajectory_between(
        IDLE,
        sol["q"],
        duration_s=2.5,
        hold_s=1.0,
        back=True,
        gain=1.3,
        via=sol["via"],
        model_xml=MODEL,
    )
    rep = ub.validate(traj, MODEL, q_now=IDLE)
    assert (
        rep["ok"] and rep["max_vel_rad_s"] < ub.MAX_VEL_RAD_S and traj["t"][-1] <= ub.MAX_DURATION_S
    )
    assert traj["q"][0] == [round(v, 4) for v in IDLE] and traj["q"][-1] == [
        round(v, 4) for v in IDLE
    ]


def test_hands_are_in_the_model_and_overlapping_hands_are_refused():
    hands = ub.hand_positions(IDLE, MODEL)
    # the grip point hangs GRIP_M below the wrist at idle (the fingers point down)
    assert "right_grip" in hands and hands["right_grip"][2] < hands["right"][2] - 0.1
    with pytest.raises(ub.TrajectoryError, match="hand"):
        ub.solve_hands({"left": [0.22, 0.08, 0.8118], "right": [0.22, -0.08, 0.8118]}, IDLE, MODEL)


def test_solve_hands_refuses_out_of_reach_and_into_the_trunk():
    with pytest.raises(ub.TrajectoryError, match="out of reach"):
        ub.solve_hands({"right": [0.9, 0.0, 1.6]}, IDLE, MODEL)
    with pytest.raises(ub.TrajectoryError, match="self-collides"):
        ub.solve_hands({"right": [0.05, -0.05, 1.05]}, IDLE, MODEL)
    with pytest.raises(ub.TrajectoryError, match="already in"):
        ub.trajectory_between(IDLE, IDLE, model_xml=MODEL)


def test_validator_still_refuses_a_new_collision_when_the_start_touches():
    # start at the touching pose, then swing the right forearm into the chest (wrist links 3–5 cm
    # inside torso_link — not a neighbour of anything the start pose rests against)
    into_trunk = list(TOUCHING)
    into_trunk[4], into_trunk[6], into_trunk[8], into_trunk[10] = -0.8, 0.0, 2.27, 0.0
    traj = {"t": [0.0, 3.0], "q": [TOUCHING, into_trunk]}
    with pytest.raises(ub.TrajectoryError, match="self-collision"):
        ub.validate(traj, MODEL, q_now=TOUCHING)
    # and from the measured resting pose too
    traj = {"t": [0.0, 3.0], "q": [IDLE, into_trunk]}
    with pytest.raises(ub.TrajectoryError, match="self-collision"):
        ub.validate(traj, MODEL, q_now=IDLE)


def test_the_tolerated_contacts_are_the_measured_poses_own_not_row_zeros():
    """START_TOL_RAD lets row 0 sit 0.3 rad from the measurement — far enough to put the right
    wrist inside the hip. Row 0 must not become the baseline everything else is judged against."""
    q0 = list(IDLE)
    for name, dv in (
        ("right_shoulder_pitch_joint", 0.29),
        ("right_shoulder_roll_joint", 0.29),
        ("right_shoulder_yaw_joint", -0.29),
        ("right_elbow_joint", -0.29),
    ):
        q0[ub.UPPER_BODY_JOINTS.index(name)] += dv
    mc = ub._load(MODEL)
    ub._set_upper(mc, q0)
    deep = ub._contacts(mc["m"], mc["d"])
    assert deep and max(deep.values()) > 0.02, "the pose must actually collide in the model"
    with pytest.raises(ub.TrajectoryError, match="self-collision at t=0.00"):
        ub.validate({"t": [0.0, 2.0], "q": [q0, q0]}, MODEL, q_now=IDLE)
    # without a measurement row 0 is all there is (a design check on a laptop)
    assert ub.validate({"t": [0.0, 2.0], "q": [IDLE, IDLE]}, MODEL, q_now=None)["ok"]
