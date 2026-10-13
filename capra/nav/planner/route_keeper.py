"""Route commitment with hysteresis — the cure for chunk-boundary swerves.

The receding-horizon executor replans at every chunk boundary on the
newest map, with no memory of the route it was already walking. When two ways
around an obstacle cost nearly the same, any twitch of the map — a transient
return that survives the 2-hit filter, a drift ghost, a person passing — flips
the tie and the robot visibly swerves mid-walk.

The keeper holds the committed route (ODOM frame, so robot motion does not
move it) and answers one question per replan: KEEP walking it, or SWITCH?

    switch only if:  the committed remainder is blocked on the live map, or
                     consumed, or the fresh plan is substantially shorter
                     (ratio + absolute margin — BOTH, so short routes are not
                     flapped by centimetre differences).

Pure geometry, no I/O: the facade supplies the fresh plan and the committed
remainder's feasibility verdict; this class only decides. Unit-tested without
a robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["RouteKeeper"]


def _polyline_len(pts: list[tuple[float, float]],
                  from_xy: tuple[float, float] | None = None) -> float:
    if not pts:
        return 0.0
    total = 0.0
    prev = from_xy if from_xy is not None else pts[0]
    for p in pts:
        total += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
    return total


@dataclass
class RouteKeeper:
    #: A fresh route displaces the committed one only when it is BOTH this
    #: fraction shorter AND shorter by the absolute margin. Ratio alone flaps
    #: short routes; margin alone flaps long ones.
    switch_ratio: float = 0.8
    switch_margin_m: float = 0.3
    #: Waypoints closer than this to the robot count as already walked.
    passed_r_m: float = 0.35
    wps: list[tuple[float, float]] = field(default_factory=list)  # ODOM

    def clear(self) -> None:
        self.wps = []

    def remaining(self, pose_xy: tuple[float, float]) -> list[tuple[float, float]]:
        """The committed route from the robot forward: start at the nearest
        vertex (waypoints are ~0.25 m apart — vertex resolution is enough),
        drop it too if it is inside the already-walked radius."""
        if not self.wps:
            return []
        d = [math.hypot(w[0] - pose_xy[0], w[1] - pose_xy[1]) for w in self.wps]
        i = d.index(min(d))
        if d[i] < self.passed_r_m and i + 1 < len(self.wps):
            i += 1
        return self.wps[i:]

    def decide(self, pose_xy: tuple[float, float],
               fresh_wps: list[tuple[float, float]],
               remaining_clear: bool | None,
               ) -> tuple[list[tuple[float, float]], bool, str]:
        """(route to walk — ODOM, switched?, why). Trims the kept committed
        route to its remainder as a side effect, so progress is monotone."""
        rem = self.remaining(pose_xy)
        fresh_len = _polyline_len(fresh_wps, pose_xy)
        if not rem or len(rem) < 2:
            self.wps = list(fresh_wps)
            return self.wps, True, "committed new route"
        if remaining_clear is False:
            self.wps = list(fresh_wps)
            return self.wps, True, "committed route blocked — replanned"
        rem_len = _polyline_len(rem, pose_xy)
        if fresh_wps and fresh_len < rem_len * self.switch_ratio - 1e-9 \
                and fresh_len < rem_len - self.switch_margin_m:
            self.wps = list(fresh_wps)
            return self.wps, True, (f"switched: fresh route {fresh_len:.1f} m "
                                    f"vs {rem_len:.1f} m committed")
        self.wps = rem
        return rem, False, f"kept committed route ({rem_len:.1f} m left)"
