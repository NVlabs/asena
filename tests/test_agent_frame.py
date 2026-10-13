"""ONE number frame for the agent — the map's (raw SLAM).

Every coordinate the agent reads (its own position, the leg and walk
outcomes) and every coordinate it acts on (goto, walk) must share ONE
frame, or a goal taken from one report is chased at its y-MIRRORED ghost
in another.

The convention: the agent's frame IS the raw SLAM map's. The facade
converts at its boundaries; get_state's `map_pose` is the agent's pose of
record, in that frame, next to the untouched odom fields the deck and the
drive metering read. Sim tiers publish no map_pose.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
from nav_facade import NavFacade  # noqa: E402


class _Drive:
    def __init__(self, state=None):
        self._state = state or {"status": "ok"}

    def state(self):
        return self._state


def _facade(**attrs):
    f = NavFacade.__new__(NavFacade)
    f.drive = _Drive()
    f._path_total = 0.0
    f._pixel_proposal = {}
    for k, v in attrs.items():
        setattr(f, k, v)
    return f


# ---- get_state: map_pose is the agent's pose of record --------------------

def test_get_state_publishes_the_map_pose():
    f = _facade(_slam_fresh=lambda: (0.19, -10.31, math.radians(-136.3)))
    f.drive = _Drive({"status": "ok",
                      "odom": {"position": [1.0, 2.0, 0.7], "yaw": 0.5}})
    st = f.get_state()
    assert st["map_pose"]["position"] == [0.19, 10.31]
    assert abs(st["map_pose"]["heading_deg"] - 136.3) < 0.05
    # odom fields untouched — the deck and drive metering still read them
    assert st["position"][:2] == [1.0, 2.0]


def test_get_state_map_pose_absent_without_slam():
    f = _facade(_slam_fresh=lambda: None)
    f.drive = _Drive({"status": "ok",
                      "odom": {"position": [1.0, 2.0, 0.7], "yaw": 0.5}})
    assert f.get_state()["map_pose"] is None
