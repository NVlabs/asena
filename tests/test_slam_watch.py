"""The SLAM lane relaunches arise_slam when it goes silent while
the lidar still flows; the bring-up verifies a pose, not just lidar frames."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends" / "g1_real" / "slam"))

import slam_watch as sw  # noqa: E402


def test_verdicts():
    # lidar dead: the sensor is the problem, not the SLAM
    assert sw.verdict(None, None, None, 100) == "no_lidar"
    assert sw.verdict(9.0, 1.0, 1.0, 100) == "no_lidar"
    # inside the grace: waiting unless it already speaks
    assert sw.verdict(0.1, None, None, 10) == "waiting"
    assert sw.verdict(0.1, 0.2, 0.1, 10) == "ok"
    # after the grace: silent when EITHER stream is dead (the 07:33 crash left
    # laser_mapping alive with nothing to map)
    assert sw.verdict(0.1, 0.2, 0.1, 100) == "ok"
    assert sw.verdict(0.1, None, None, 100) == "silent"
    assert sw.verdict(0.1, 30.0, 0.1, 100) == "silent"
    assert sw.verdict(0.1, 0.1, 25.0, 100) == "silent"


def test_relaunch_policy_rate_limits_and_counts():
    p = sw.RelaunchPolicy(min_gap_s=60)
    assert p.allow(1000.0) and p.count == 1
    assert not p.allow(1030.0) and p.count == 1
    assert p.allow(1061.0) and p.count == 2


def test_the_bridge_supervises_the_launch_and_the_lane_uses_it():
    bridge = (REPO / "backends/g1_real/slam/ros_zmq_bridge.py").read_text()
    for needle in (
        '"--slam-launch"',
        '"--slam-log"',
        "slam_watch",
        'b"slam_health"',
        "self.gmap = GlobalMap()",
        "FrameNorm()",
        "killpg",
    ):
        assert needle in bridge, needle
    lane = (REPO / "backends/g1_real/slam/slam_lane.sh").read_text()
    assert "--slam-launch" in lane and "arize_slam.launch.py" in lane
    assert lane.count("ros2 launch arise_slam_mid360") == 1, "launched by the bridge only"


def test_bring_up_verifies_a_slam_pose_not_just_lidar():
    recipe = (REPO / "just/g1-real.just").read_text()
    assert "[up] 3c  verify the SLAM pose" in recipe
    assert "--topic slam_pose" in recipe


def test_the_deck_shows_how_old_the_slam_pose_is():
    """A silent SLAM reads on the deck as a slam_pose age going amber, then red, while the
    lidar's stays green."""
    deck = (REPO / "asena/web/static/g1_agent_deck.html").read_text()
    assert "for (const k of ['lidar', 'slam_pose', 'rgb360', 'slam_map', 'status'])" in deck
    assert "ageCls(ages[k], 1.0, 5.0)" in deck


def test_a_lane_restart_can_never_stack_slam_instances():
    """The supervised child ran in its own session and
    survived `kill 0`; four arise_slams fed one map."""
    bridge = (REPO / "backends/g1_real/slam/ros_zmq_bridge.py").read_text()
    assert "def _sweep_stale_slam" in bridge and "self._sweep_stale_slam()" in bridge
    for sig in ("signal.SIGTERM", "signal.SIGINT", "signal.SIGHUP"):
        assert sig in bridge
    assert "atexit.register(self._stop_slam)" in bridge
    lane = (REPO / "backends/g1_real/slam/slam_lane.sh").read_text()
    assert 'pkill -TERM -f "arize_slam.launch.py"' in lane
    assert 'pkill -TERM -f "arise_slam_mid360/lib"' in lane
