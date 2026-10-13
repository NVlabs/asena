"""The SLAM lane's watchdog policy — pure, stdlib only.

arise_slam's feature_extraction_node can die with SIGABRT some minutes after
launch (seen in launch logs at +945 s, +1349 s, +2250 s); `ros2
launch` keeps the other two nodes alive, so the lane looks up while no
registered scan and no pose ever reach the wire again, and only a lane
restart brings them back. This decides, from message ages the bridge
already sees, when arise_slam must be relaunched.
"""

from __future__ import annotations

#: how long after a launch the SLAM may stay silent while it initialises
GRACE_S = 45.0
#: registered scans / poses older than this, with lidar flowing, = SLAM dead
SILENT_S = 20.0
#: lidar frames older than this = the sensor, not the SLAM, is the problem
LIDAR_FRESH_S = 3.0
#: never relaunch more often than this (a crash loop must stay legible)
RELAUNCH_MIN_S = 60.0


def verdict(
    lidar_age: float | None,
    reg_age: float | None,
    pose_age: float | None,
    up_s: float,
    grace_s: float = GRACE_S,
    silent_s: float = SILENT_S,
    lidar_fresh_s: float = LIDAR_FRESH_S,
) -> str:
    """'ok' | 'waiting' (inside the grace) | 'no_lidar' | 'silent' (relaunch).

    Ages are seconds since the last message of each kind (None = never)."""
    if lidar_age is None or lidar_age > lidar_fresh_s:
        return "no_lidar"
    if up_s < grace_s:
        # still initialising — but a SLAM that already speaks is simply ok
        if (
            reg_age is not None
            and reg_age <= silent_s
            and pose_age is not None
            and pose_age <= silent_s
        ):
            return "ok"
        return "waiting"
    reg_dead = reg_age is None or reg_age > silent_s
    pose_dead = pose_age is None or pose_age > silent_s
    return "silent" if (reg_dead or pose_dead) else "ok"


class RelaunchPolicy:
    """Rate-limits relaunches and counts them."""

    def __init__(self, min_gap_s: float = RELAUNCH_MIN_S) -> None:
        self.min_gap_s = float(min_gap_s)
        self.last_t: float | None = None
        self.count = 0

    def allow(self, now: float) -> bool:
        if self.last_t is not None and now - self.last_t < self.min_gap_s:
            return False
        self.last_t = now
        self.count += 1
        return True
