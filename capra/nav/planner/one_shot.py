"""One plan, one leg, at most two metres — the simple alternative.

THE PIPELINE THIS SITS BESIDE. `nav_fsm` + `route_keeper` + the facade's
`nav_tick` implement a receding horizon: the caller ticks at 300 ms, the FSM
holds the goal, A* re-plans at every chunk boundary, a keeper decides whether
to stay on the committed route, and a 20 Hz guard can reroute mid-chunk. It is
the right architecture for driving a long way through a changing world, and
none of it is deleted — see `nav_fsm.py`, still the default for `nav_tick`.

WHY THIS EXISTS ANYWAY. All of that machinery is also four places a leg can be
quietly redirected between the operator approving it and the robot walking it:
the FSM re-planning, the keeper switching routes when a fresh A* comes back
shorter, `nav_plan_goal` pulling the aim inward half a metre at a time when a
goal will not plan, and the guard's bounded reroute. Each is defensible alone;
together they mean the path that executes is not reliably the path anyone saw.

So: plan ONCE against the map as it is, walk at most `LEG_MAX_M`, and stop.
Obstacle avoidance is whatever A* found when it planned — a leg is short
enough that "the world changed" is better answered by the next leg than by
re-deciding this one mid-stride. If the goal is further than the cap, the leg
ends short and the caller asks again; that makes "go there" a sequence of
consented steps rather than one open-ended commitment, which is the contract
the real robot already has for `move_delta`.

WHAT IS DELIBERATELY GIVEN UP, so nobody is surprised: no goal memory across
an interruption, no re-route around something that appears mid-leg (the guard
can still STOP — it just has nowhere to replan to), and no route commitment,
because a single plan cannot swerve off a route it never left.

Pure: no sockets, no clock, no threads. Geometry and policy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["LEG_MAX_M", "ARRIVE_M", "Leg", "clip_polyline", "plan_leg"]

#: The cap. Two metres is roughly two seconds of walking at the G1's cruise,
#: which is the horizon over which "the map I planned against" and "the world
#: I am walking through" are still the same thing indoors.
LEG_MAX_M = 2.0

#: Close enough that a leg is not worth walking. Matches nav_fsm.ARRIVE_THRESH_M
#: so the two pipelines agree about what "arrived" means.
ARRIVE_M = 0.25


@dataclass(frozen=True)
class Leg:
    """What to walk, and what is left over."""

    waypoints: list = field(default_factory=list)
    length_m: float = 0.0
    #: Distance from the leg's end to the goal. 0 when the leg reaches it.
    remaining_m: float = 0.0
    #: True when the cap cut the plan short — the caller has more to do.
    capped: bool = False
    arrived: bool = False
    reason: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.waypoints)


def clip_polyline(pts, max_m: float = LEG_MAX_M):
    """Cut a polyline to `max_m`, INTERPOLATING the final point.

    Returns (points, length). Dropping whole waypoints instead would make the
    cap mean "the last waypoint under two metres", which at the planner's
    0.25 m spacing is anything from 1.75 to 2.0 m and at coarser spacing is
    anything at all. A cap that varies with waypoint spacing is not a cap.

    The first point is the robot (implicitly the origin of the body frame), so
    the length is measured from (0, 0) through the list.
    """
    out: list = []
    total = 0.0
    px, py = 0.0, 0.0
    limit = max(0.0, float(max_m))
    for p in pts or []:
        x, y = float(p[0]), float(p[1])
        seg = math.hypot(x - px, y - py)
        if seg <= 0.0:
            continue
        if total + seg <= limit + 1e-9:
            out.append([x, y])
            total += seg
            px, py = x, y
            continue
        # The cap falls inside this segment: walk the fraction of it that fits.
        room = limit - total
        if room > 1e-6:
            f = room / seg
            out.append([px + (x - px) * f, py + (y - py) * f])
            total = limit
        break
    return out, total


def plan_leg(waypoints, goal_xy, *, max_m: float = LEG_MAX_M,
             arrive_m: float = ARRIVE_M, plan_status: str = "planned") -> Leg:
    """Turn one local plan into one capped leg. No memory, no retry.

    `waypoints` is the planner's body-frame polyline toward `goal_xy` (also
    body frame). `plan_status` is carried through so the caller can tell
    "the planner clamped this to its window" from "I capped it" — they look
    identical in the output otherwise, and only one of them means the goal is
    still where the caller thinks it is.
    """
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    goal_d = math.hypot(gx, gy)
    if goal_d <= arrive_m:
        return Leg(arrived=True, remaining_m=goal_d,
                   reason=f"already within {goal_d:.2f} m of the goal")
    if not waypoints:
        return Leg(remaining_m=goal_d,
                   reason=f"no route from the local planner ({plan_status})")

    pts, length = clip_polyline(waypoints, max_m)
    if not pts:
        return Leg(remaining_m=goal_d,
                   reason="route degenerate — every waypoint is the robot")
    ex, ey = pts[-1][0], pts[-1][1]
    remaining = math.hypot(gx - ex, gy - ey)
    capped = length >= max_m - 1e-6
    if capped:
        why = (f"capped at {max_m:.1f} m; {remaining:.2f} m still to go")
    elif remaining <= arrive_m:
        why = f"reaches the goal ({length:.2f} m)"
    else:
        # The plan itself stopped short — the planner clamped to its window or
        # could only get this close. Say which, because the caller's next move
        # differs: re-ask (window) versus re-aim (unreachable).
        why = (f"planner stopped {remaining:.2f} m short ({plan_status})")
    return Leg(waypoints=pts, length_m=length, remaining_m=remaining,
               capped=capped, reason=why)
