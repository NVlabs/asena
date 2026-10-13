"""T2: non-privileged trajectory feasibility — segment classification.

Pure geometry over a synthetic obstacle cloud (the depth capture that produces
the real cloud lives in the backend and is exercised live in T4).
"""

from __future__ import annotations

import math

import numpy as np

from capra.nav import Delta, Pose2D, integrate
from capra.nav.planner.feasibility import check_trajectory

# Wide coverage so 'unverified' never trips unless a test wants it.
FULL = [0.0, math.pi / 2, math.pi, -math.pi / 2]
HFOV = math.radians(110.0)


def _straight(forward_m: float, n: int = 1) -> list[Pose2D]:
    return integrate([Delta(dx=forward_m / n) for _ in range(n)])


def test_empty_cloud_all_clear() -> None:
    wps = _straight(2.0, n=2)
    v = check_trajectory(wps, np.empty((0, 2)), FULL)
    assert v.all_clear
    assert v.safe_prefix_len == 2
    assert v.first_block_index is None
    assert math.isclose(v.total_len_m, 2.0, abs_tol=1e-9)


def test_obstacle_on_path_blocks() -> None:
    # Straight 3 m forward; a cluster of points sitting at x=1.5 on the line.
    wps = _straight(3.0)
    cloud = np.array([[1.5, 0.0], [1.5, 0.05], [1.5, -0.05], [1.4, 0.0]])
    v = check_trajectory(wps, cloud, FULL)
    assert not v.all_clear
    assert v.first_block_index == 0
    assert v.segments[0].status == "blocked"
    assert v.segments[0].n_blocking >= 3
    assert math.isclose(v.first_collision_dist_m, 1.4, abs_tol=0.11)


def test_obstacle_beside_path_is_clear() -> None:
    # Points 0.5 m to the side of a forward path; agent_radius 0.18 -> clear.
    wps = _straight(3.0)
    cloud = np.array([[1.5, 0.5], [1.5, 0.55], [1.5, 0.6]])
    v = check_trajectory(wps, cloud, FULL, agent_radius=0.18)
    assert v.all_clear


def test_speckle_below_threshold_does_not_block() -> None:
    # Two stray points on the path, block_min=3 -> not blocked.
    wps = _straight(2.0)
    cloud = np.array([[1.0, 0.0], [1.0, 0.02]])
    v = check_trajectory(wps, cloud, FULL, block_min=3)
    assert v.all_clear
    assert v.segments[0].n_blocking == 2


def test_beyond_range_is_unverified() -> None:
    # Target at 5 m but max_range 3 m -> the far segment is unverified.
    wps = _straight(5.0)
    v = check_trajectory(wps, np.empty((0, 2)), FULL, max_range=3.0)
    assert v.segments[0].status == "unverified"
    assert v.safe_prefix_len == 0


def test_outside_observed_heading_is_unverified() -> None:
    # Only looked forward (heading 0); a waypoint behind (turn 180, go fwd) is unseen.
    wps = integrate([Delta(dyaw=math.pi), Delta(dx=1.5)])
    v = check_trajectory(wps, np.empty((0, 2)), covered_headings=[0.0], hfov_rad=HFOV)
    # seg 0 is a pure rotation at origin (covered); seg 1 heads to -x (behind) -> unverified.
    assert wps[-1].x < 0  # sanity: ended behind the start
    assert v.segments[1].status == "unverified"


def test_safe_prefix_stops_at_first_nonclear() -> None:
    # 3 forward segments of 1 m; obstacle blocks the 2nd -> safe prefix = 1.
    wps = _straight(3.0, n=3)
    cloud = np.array([[1.5, 0.0], [1.5, 0.03], [1.5, -0.03]])  # mid of segment idx 1
    v = check_trajectory(wps, cloud, FULL)
    assert v.segments[0].status == "clear"
    assert v.segments[1].status == "blocked"
    assert v.safe_prefix_len == 1
    assert v.first_block_index == 1


def test_to_dict_serializable() -> None:
    wps = _straight(1.0)
    d = check_trajectory(wps, np.empty((0, 2)), FULL).to_dict()
    assert set(d) >= {"segments", "safe_prefix_len", "total_len_m", "all_clear",
                      "first_block_index"}
    assert isinstance(d["segments"], list)


def test_in_place_rotation_clear_when_no_close_points() -> None:
    wps = integrate([Delta(dyaw=math.radians(90))])
    v = check_trajectory(wps, np.array([[2.0, 0.0]]), FULL)
    assert v.segments[0].status == "clear"  # far point, pure rotation
