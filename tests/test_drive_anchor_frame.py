"""The drive's follow_path reads a chunk's `anchor` in its own leg
odometry. A pose stamped in the facade's frame — SLAM whenever the lane runs — is registered into
that frame before the chunk is sent; a drive refusal is logged, never returned in silence."""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
from nav_facade import NavFacade  # noqa: E402


class _Drive:
    """Scripted drive: leg odometry at `odom`, records calls, may refuse follow_path."""

    def __init__(self, odom=(1.0, 2.0, 0.0), refuse: str = ""):
        self.odom = odom
        self.refuse = refuse
        self.calls: list = []

    def state(self):
        return {
            "status": "ok",
            "job_active": False,
            "odom": {"position": [self.odom[0], self.odom[1], 0.79], "yaw": self.odom[2]},
        }

    def guard(self, st=None):
        return None

    def call(self, action, params=None, rcv_ms=None):
        self.calls.append((action, dict(params or {})))
        if action == "follow_path" and self.refuse:
            return {"status": "error", "message": self.refuse}
        return {"status": "ok", "accepted": {"path_len_m": 1.0}}

    def wait_result(self):
        return {"status": "done", "traveled_m": 0.0}


class _Lidar:
    """A SLAM lane: `slam_pose()` -> (x, y, yaw, age_s), or None when the lane is down."""

    def __init__(self, pose=None, age_s: float = 0.1):
        self.pose, self.age_s = pose, age_s

    def slam_pose(self):
        return None if self.pose is None else (*self.pose, self.age_s)

    def clear_crumbs(self):
        pass


def _facade(odom=(1.0, 2.0, 0.0), slam=None, age_s: float = 0.1, refuse: str = ""):
    f = NavFacade.__new__(NavFacade)
    f.drive = _Drive(odom, refuse)
    f.lidar = _Lidar(slam, age_s)
    f._path_total = 0.0
    f._pose_src = "slam" if slam is not None else "leg"
    return f


def _sent_anchor(f):
    fp = [p for a, p in f.drive.calls if a == "follow_path"]
    assert fp, "nothing reached the drive"
    return fp[-1].get("anchor")


def test_a_slam_anchor_is_registered_into_the_drives_odometry():
    # SLAM: the robot at (10, 5) heading +90°; the drive's odometry: (1, 2) heading 0
    f = _facade(odom=(1.0, 2.0, 0.0), slam=(10.0, 5.0, math.pi / 2))
    # the frame was captured half a metre BEHIND the robot along its heading (in SLAM: y - 0.5)
    out = f.vln_traj_execute(
        {
            "waypoints": [[0.5, 0.0]],
            "wait": False,
            "enforce": False,
            "anchor": {"x": 10.0, "y": 4.5, "yaw": math.pi / 2, "frame": "slam"},
        }
    )
    assert out["status"] == "ok" and out["anchor_frame"] == "slam"
    a = _sent_anchor(f)
    # half a metre behind the robot in ODOMETRY: (0.5, 2.0), heading 0
    assert abs(a["x"] - 0.5) < 1e-3 and abs(a["y"] - 2.0) < 1e-3 and abs(a["yaw"]) < 1e-3


def test_coinciding_frames_change_nothing_and_a_leg_anchor_passes_through():
    f = _facade(odom=(1.0, 2.0, 0.3), slam=(1.0, 2.0, 0.3))
    f.vln_traj_execute(
        {
            "waypoints": [[0.5, 0.0]],
            "wait": False,
            "enforce": False,
            "anchor": {"x": 1.2, "y": 2.1, "yaw": 0.35, "frame": "slam"},
        }
    )
    a = _sent_anchor(f)
    assert abs(a["x"] - 1.2) < 1e-6 and abs(a["y"] - 2.1) < 1e-6 and abs(a["yaw"] - 0.35) < 1e-6
    # a leg-frame anchor is never touched, whatever SLAM says
    f = _facade(odom=(1.0, 2.0, 0.0), slam=(10.0, 5.0, math.pi / 2))
    f.vln_traj_execute(
        {
            "waypoints": [[0.5, 0.0]],
            "wait": False,
            "enforce": False,
            "anchor": {"x": 1.0, "y": 2.0, "yaw": 0.5, "frame": "leg"},
        }
    )
    assert _sent_anchor(f) == {"x": 1.0, "y": 2.0, "yaw": 0.5}


def test_an_untagged_anchor_follows_the_facades_pose_source():
    # older callers tag nothing: under a live SLAM lane the anchor IS a SLAM pose
    f = _facade(odom=(0.0, 0.0, 0.0), slam=(3.0, 0.0, 0.0))
    f.vln_traj_execute(
        {
            "waypoints": [[0.5, 0.0]],
            "wait": False,
            "enforce": False,
            "anchor": {"x": 3.0, "y": 0.0, "yaw": 0.0},
        }
    )
    a = _sent_anchor(f)
    assert abs(a["x"]) < 1e-6 and abs(a["y"]) < 1e-6  # registered: the robot's own odom pose
    # ...and with the lane down it is the drive's frame already
    f = _facade(odom=(0.0, 0.0, 0.0), slam=None)
    f.vln_traj_execute(
        {
            "waypoints": [[0.5, 0.0]],
            "wait": False,
            "enforce": False,
            "anchor": {"x": 3.0, "y": 0.0, "yaw": 0.0},
        }
    )
    assert _sent_anchor(f)["x"] == 3.0


def test_a_slam_anchor_without_a_fresh_slam_pose_is_refused_before_the_drive():
    f = _facade(odom=(1.0, 2.0, 0.0), slam=(10.0, 5.0, 0.0), age_s=5.0)  # lane gone stale
    out = f.vln_traj_execute(
        {
            "waypoints": [[0.5, 0.0]],
            "wait": False,
            "enforce": False,
            "anchor": {"x": 10.0, "y": 5.0, "yaw": 0.0, "frame": "slam"},
        }
    )
    assert out["status"] == "error" and "re-capture" in out["message"]
    assert not [a for a, _ in f.drive.calls if a == "follow_path"]


def test_a_drive_refusal_is_logged_and_returned(caplog):
    f = _facade(
        odom=(1.0, 2.0, 0.0), slam=None, refuse="path length 1.00 m + entry 9.50 m > 6.0 m budget"
    )
    with caplog.at_level(logging.WARNING):
        out = f.vln_traj_execute(
            {
                "waypoints": [[0.5, 0.0]],
                "wait": False,
                "enforce": False,
                "anchor": {"x": 1.0, "y": 2.0, "yaw": 0.0, "frame": "leg"},
            }
        )
    assert out["status"] == "error" and "budget" in out["message"]
    assert any(
        "follow_path refused chunk" in r.getMessage() and "budget" in r.getMessage()
        for r in caplog.records
    )


def test_the_helper_rotates_and_wraps():
    f = _facade(odom=(0.0, 0.0, -3.0), slam=(0.0, 0.0, 3.0))  # dθ wraps to -6 -> +0.283 rad
    a = f._anchor_for_drive(1.0, 0.0, 3.0, "slam")
    dth = -3.0 - 3.0 + 2 * math.pi  # the wrapped difference, ~0.283
    # the wire values are rounded (4 decimals for metres, 5 for radians)
    assert abs(a["x"] - math.cos(dth)) < 1e-4 and abs(a["y"] - math.sin(dth)) < 1e-4
    assert abs(a["yaw"] - (-3.0)) < 1e-5  # 3.0 + dθ wraps back to the odom heading
    assert f._anchor_for_drive(1.0, 0.0, 3.0, "leg") == {"x": 1.0, "y": 0.0, "yaw": 3.0}


def test_the_leg_executor_is_internal_no_socket_dispatches_it():
    """Every leg reaches vln_traj_execute through _submit_leg, behind the GO verbs' token and the
    halt epoch; a direct request for it is an unknown action and reaches no drive."""
    f = _facade(odom=(1.0, 2.0, 0.0), slam=None)
    r = f.dispatch("vln_traj_execute", {"waypoints": [[0.5, 0.0]], "enforce": False})
    assert r["status"] == "error" and "unknown action" in r["message"]
    assert not f.drive.calls
