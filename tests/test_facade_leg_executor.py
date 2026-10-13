"""The facade's leg executor (NavFacade.vln_traj_execute) against a fake drive — no robot.

Every leg reaches the drive's follow_path through this one method (via _submit_leg). These
pin what it hands the drive: headings in degrees, no terminal yaw on a mid-walk chunk, the
drive's path budget, and the anchor pose.
"""
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends" / "g1_mujoco"))


class _FakeDrive:
    def __init__(self):
        self.calls = []
        self.job_active = False

    def guard(self, st=None):
        return None

    def call(self, action, params=None):
        self.calls.append((action, params))
        if action == "follow_path":
            return {"status": "ok", "spliced": self.job_active,
                    "accepted": {"path_len_m": 1.0}}
        return {"status": "ok"}

    def wait_result(self, timeout_s=90.0):
        return {"status": "done", "traveled_m": 1.0}


def _facade_with_fake_drive():
    from nav_facade import NavFacade
    f = NavFacade.__new__(NavFacade)
    f.drive = _FakeDrive()
    f._path_total = 0.0
    return f


def test_traj_execute_converts_theta_to_degrees():
    """Conversion still happens — but only the FINAL chunk ships a heading."""
    f = _facade_with_fake_drive()
    out = f.vln_traj_execute({"waypoints": [[1.0, 0.0, math.pi / 2]], "final": True})
    assert out["status"] == "ok"
    action, params = f.drive.calls[-1]
    assert action == "follow_path"
    assert params["waypoints"] == [[1.0, 0.0, 90.0]]


def test_mid_episode_chunk_ships_no_terminal_yaw():
    """The pause between steps, pinned.

    drive_server enforces the LAST waypoint's yaw with a rotate+settle phase
    (YAW_TOL_DEG=4.0, ROTATE_MODE=SLOW_WALK, STALL_S=4.0 if it cannot
    converge). On a chunk that is not the last one that waypoint is not a goal
    pose — it is a point the walk passes through — so every chunk used to end
    with the robot shuffling in place for up to 4 s of real time and no
    displacement. A 2-element waypoint leaves yaw_target None and the chase
    simply ends facing travel direction.
    """
    f = _facade_with_fake_drive()
    f.vln_traj_execute({"waypoints": [[0.5, 0.0, 0.1], [1.0, 0.0, math.pi / 2]]})
    _, params = f.drive.calls[-1]
    assert params["waypoints"][-1] == [1.0, 0.0], "terminal yaw not stripped"
    # Interior waypoints keep theirs — the chase reads them for nothing today,
    # but stripping them would silently discard the caller's headings.
    assert len(params["waypoints"][0]) == 3


def test_traj_execute_clamps_to_budget():
    f = _facade_with_fake_drive()
    # 10 waypoints marching 1 m apart -> only ~6 m of path may pass
    wps = [[float(i + 1), 0.0, 0.0] for i in range(10)]
    out = f.vln_traj_execute({"waypoints": wps})
    assert out["status"] == "ok"
    _, params = f.drive.calls[-1]
    assert len(params["waypoints"]) == 6      # 6 m budget
    assert out["waypoints_sent"] == 6


def test_traj_execute_passes_the_anchor():
    f = _facade_with_fake_drive()
    f.vln_traj_execute({"waypoints": [[0.5, 0, 0]],
                        "anchor": {"x": 1.0, "y": 2.0, "yaw": 0.5}})
    _, params = f.drive.calls[-1]
    assert params["anchor"] == {"x": 1.0, "y": 2.0, "yaw": 0.5}
