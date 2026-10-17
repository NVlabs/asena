"""T1: SE(2) trajectory integration — frame-convention tests.

These pin down the body-frame delta -> reference-frame pose convention, which is
exactly where coordinate bugs hide. FLU: +x fwd, +y LEFT, yaw CCW-positive.
"""

from __future__ import annotations

import math

import pytest

from asena.nav import (
    Delta,
    Pose2D,
    compose,
    deltas_from_poses,
    integrate,
    parse_deltas,
    path_length,
    wrap_angle,
)

TOL = 1e-9


def _close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(a - b) <= tol


# ---- wrap_angle ----

def _same_angle(a: float, b: float, tol: float = TOL) -> bool:
    """True if a and b are the same heading (handles the +/-pi boundary)."""
    return abs(wrap_angle(a - b)) <= tol


def test_wrap_angle_basic() -> None:
    assert _close(wrap_angle(0.0), 0.0)
    assert _same_angle(wrap_angle(math.pi), math.pi)
    assert _same_angle(wrap_angle(-math.pi), math.pi)  # +/-pi are the same heading
    assert _same_angle(wrap_angle(3 * math.pi), math.pi)
    assert _close(wrap_angle(1.5 * math.pi), -0.5 * math.pi)
    assert -math.pi - TOL <= wrap_angle(123.4) <= math.pi + TOL  # always in range


# ---- compose: single-segment semantics ----

def test_pure_forward_keeps_heading() -> None:
    p = compose(Pose2D(), Delta(dx=1.0))
    assert _close(p.x, 1.0) and _close(p.y, 0.0) and _close(p.yaw, 0.0)


def test_pure_strafe_left_is_plus_y() -> None:
    p = compose(Pose2D(), Delta(dy=1.0))
    assert _close(p.x, 0.0) and _close(p.y, 1.0) and _close(p.yaw, 0.0)


def test_pure_turn_left_is_positive_yaw_no_translation() -> None:
    p = compose(Pose2D(), Delta(dyaw=math.radians(90)))
    assert _close(p.x, 0.0) and _close(p.y, 0.0)
    assert _close(p.yaw, math.radians(90))


def test_translation_uses_heading_before_turn() -> None:
    """Convention: (dx,dy) is rotated by the CURRENT yaw, then dyaw is added.
    Starting facing +y (yaw=90deg), forward 1 must move to +y, not +x, and the
    turn applies afterwards."""
    p = compose(Pose2D(0.0, 0.0, math.radians(90)), Delta(dx=1.0, dyaw=math.radians(90)))
    assert _close(p.x, 0.0) and _close(p.y, 1.0)       # moved along prior heading (+y)
    assert _close(p.yaw, math.radians(180))            # then turned to 180deg


def test_forward_while_facing_right() -> None:
    # yaw = -90deg (facing -y / 'right'); forward 2 -> moves to -y.
    p = compose(Pose2D(0.0, 0.0, math.radians(-90)), Delta(dx=2.0))
    assert _close(p.x, 0.0) and _close(p.y, -2.0)
    assert _close(p.yaw, math.radians(-90))


# ---- integrate: multi-segment ----

def test_integrate_returns_one_pose_per_delta_excludes_start() -> None:
    poses = integrate([Delta(dx=1.0), Delta(dx=1.0)])
    assert len(poses) == 2
    assert _close(poses[0].x, 1.0)
    assert _close(poses[1].x, 2.0)


def test_l_shaped_path() -> None:
    """Forward 1, turn left 90deg, forward 1 -> end at (1,1) facing +y."""
    poses = integrate([
        Delta(dx=1.0),
        Delta(dyaw=math.radians(90)),
        Delta(dx=1.0),
    ])
    end = poses[-1]
    assert _close(end.x, 1.0) and _close(end.y, 1.0)
    assert _close(end.yaw, math.radians(90))


def test_square_returns_to_origin() -> None:
    """Four (forward 1, turn left 90deg) segments -> back to start, full turn."""
    seg = [Delta(dx=1.0, dyaw=math.radians(90))]
    poses = integrate(seg * 4)
    end = poses[-1]
    assert _close(end.x, 0.0, 1e-9) and _close(end.y, 0.0, 1e-9)
    assert _close(end.yaw, 0.0, 1e-9)  # 4*90 = 360 wraps to 0


def test_integrate_with_nonzero_start() -> None:
    poses = integrate([Delta(dx=1.0)], start=Pose2D(5.0, -2.0, 0.0))
    assert _close(poses[0].x, 6.0) and _close(poses[0].y, -2.0)


def test_integrate_empty_is_empty() -> None:
    assert integrate([]) == []


# ---- path_length ----

def test_path_length_sums_segment_chords() -> None:
    # 3-4-5: a (3,4) strafe+forward segment has chord 5; rotation ignored.
    deltas = [Delta(dx=3.0, dy=4.0, dyaw=math.radians(45)), Delta(dx=1.0)]
    assert _close(path_length(deltas), 6.0)


def test_path_length_empty_is_zero() -> None:
    assert _close(path_length([]), 0.0)


# ---- parse_deltas: tolerant parsing ----

def test_parse_list_of_lists() -> None:
    ds = parse_deltas([[1.0, 0.0, 0.0], [0.5, 0.0, 0.3]])
    assert ds[0] == Delta(1.0, 0.0, 0.0)
    assert ds[1] == Delta(0.5, 0.0, 0.3)


def test_parse_short_sequences_default_zero() -> None:
    ds = parse_deltas([[1.0], [2.0, 0.5]])
    assert ds[0] == Delta(1.0, 0.0, 0.0)
    assert ds[1] == Delta(2.0, 0.5, 0.0)


def test_parse_dicts_with_aliases() -> None:
    ds = parse_deltas([
        {"dx": 1.0, "dy": -0.2, "dyaw": 0.1},
        {"forward": 2.0, "left": 0.5, "turn": -0.3},
    ])
    assert ds[0] == Delta(1.0, -0.2, 0.1)
    assert ds[1] == Delta(2.0, 0.5, -0.3)


def test_parse_dict_degrees_alias() -> None:
    ds = parse_deltas([{"dx": 1.0, "dyaw_deg": 90.0}])
    assert _close(ds[0].dyaw, math.radians(90))


def test_parse_rejects_non_list() -> None:
    with pytest.raises(ValueError):
        parse_deltas({"dx": 1.0})


def test_parse_rejects_garbage_segment() -> None:
    with pytest.raises(ValueError):
        parse_deltas([[1.0, 0.0], "not-a-segment"])


def test_parse_empty_list() -> None:
    assert parse_deltas([]) == []


# --- deltas_from_poses: the cumulative-pose → body-frame-delta inverse --------

def test_deltas_from_poses_round_trips_integrate() -> None:
    # An arbitrary delta chain -> poses -> back to deltas must be identity.
    deltas = [Delta(1.0, 0.0, math.radians(30)),
              Delta(0.5, 0.3, math.radians(-45)),
              Delta(2.0, -0.4, 0.0)]
    poses = integrate(deltas)
    back = deltas_from_poses(poses)
    assert len(back) == len(deltas)
    for a, b in zip(back, deltas):
        assert _close(a.dx, b.dx) and _close(a.dy, b.dy) and _close(a.dyaw, b.dyaw)


def test_deltas_from_poses_first_segment_is_capture_frame() -> None:
    # cumulative poses are in the capture frame (start = origin, yaw 0),
    # so the first delta equals the first pose verbatim.
    poses = [Pose2D(1.5, 0.0, 0.0), Pose2D(3.0, 0.0, 0.0)]
    ds = deltas_from_poses(poses)
    assert _close(ds[0].dx, 1.5) and _close(ds[0].dy, 0.0)
    assert _close(ds[1].dx, 1.5) and _close(ds[1].dy, 0.0)


def test_deltas_from_poses_left_turn_is_ccw_positive() -> None:
    # Move forward 1 m, then to a waypoint 1 m to the LEFT and facing left:
    # after the first segment heading is 0, so the second segment's body-frame
    # offset is dx≈1 (still forward-projected)... check the pure-left case
    # where the model turns 90° left first: pose (0,0,+90°) then (0,1,+90°).
    poses = [Pose2D(0.0, 0.0, math.radians(90)), Pose2D(0.0, 1.0, math.radians(90))]
    ds = deltas_from_poses(poses)
    assert _close(ds[0].dyaw, math.radians(90))       # first: turn 90° left in place
    # second: after facing +90° (left), a +y (world-left) move is straight ahead
    assert _close(ds[1].dx, 1.0) and _close(ds[1].dy, 0.0, 1e-9)
    # accepts sequence form too
    ds2 = deltas_from_poses([(0.0, 0.0, math.radians(90)), (0.0, 1.0, math.radians(90))])
    assert _close(ds2[1].dx, 1.0)
