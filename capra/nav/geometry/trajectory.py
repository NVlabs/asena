"""SE(2) trajectory integration: body-frame motion deltas <-> cumulative waypoint poses.

A motion is either a short list of body-frame deltas or a chunk of cumulative
waypoint poses in the robot's CURRENT frame; this module converts between the
two. Pure geometry: no ROS, no rendering.

Frame convention (FLU body frame, right-handed, z up):
  - +x = forward, +y = LEFT, yaw = heading in radians, CCW-positive, 0 = the
    robot's heading at propose time (the reference / start frame).
  - A ``Delta`` is one motion segment expressed in the robot's CURRENT body
    frame: translate by (dx, dy) THEN rotate heading by dyaw. Formally the new
    pose is the SE(2) group product  T_next = T_cur · Δ , i.e. the (dx, dy)
    offset is rotated by the CURRENT yaw (the heading BEFORE this segment's
    turn) and dyaw is added to the heading. So a waypoint's POSITION is reached
    while still facing the previous heading, and the robot then turns to the new
    heading at the waypoint — matching "walk forward to a spot, then face a new
    direction."
  - dy (strafe) is meaningful for holonomic bases (the G1 has vy); a
    differential base keeps dy ~ 0 and steers with dyaw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "Delta",
    "Pose2D",
    "compose",
    "integrate",
    "parse_deltas",
    "path_length",
    "wrap_angle",
]


def wrap_angle(yaw: float) -> float:
    """Wrap an angle (rad) to (-pi, pi]."""
    return math.atan2(math.sin(yaw), math.cos(yaw))


@dataclass(frozen=True)
class Pose2D:
    """A planar pose in the reference (propose-time) frame. FLU: +x fwd, +y left."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0  # radians, CCW-positive, 0 = reference heading

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.yaw)

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw)


@dataclass(frozen=True)
class Delta:
    """One body-frame motion segment: translate (dx, dy) in the CURRENT heading,
    then turn by dyaw. See module docstring for the exact SE(2) convention."""

    dx: float = 0.0  # forward (m), current body frame
    dy: float = 0.0  # left (m), current body frame
    dyaw: float = 0.0  # heading change (rad), CCW-positive

    def length(self) -> float:
        """Translational length of this segment (m); ignores rotation."""
        return math.hypot(self.dx, self.dy)


def compose(pose: Pose2D, delta: Delta) -> Pose2D:
    """Apply a body-frame ``delta`` to ``pose`` (SE(2) product T_next = T_cur · Δ).

    The (dx, dy) offset is rotated into the reference frame by ``pose.yaw`` (the
    heading BEFORE this segment turns), then ``dyaw`` is added to the heading.
    """
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    nx = pose.x + delta.dx * c - delta.dy * s
    ny = pose.y + delta.dx * s + delta.dy * c
    return Pose2D(nx, ny, wrap_angle(pose.yaw + delta.dyaw))


def integrate(
    deltas: list[Delta], start: Pose2D | None = None
) -> list[Pose2D]:
    """Integrate a sequence of body-frame deltas into cumulative waypoint poses.

    Returns one ``Pose2D`` per delta (the pose AFTER that segment), in the
    reference frame defined by ``start`` (default = origin / current heading).
    The start pose itself is NOT included in the returned list.
    """
    cur = start if start is not None else Pose2D()
    out: list[Pose2D] = []
    for d in deltas:
        cur = compose(cur, d)
        out.append(cur)
    return out


def deltas_from_poses(
    poses: list, start: Pose2D | None = None
) -> list[Delta]:
    """Inverse of :func:`integrate` — cumulative waypoint poses → body-frame deltas.

    Each ``poses`` item is a ``Pose2D`` or a ``(x, y, yaw)`` sequence, expressed in
    the SAME reference frame as ``start`` (default = origin / current heading), with
    the FLU convention +x forward, +y left, yaw CCW-positive radians. This is the
    frame of a proposed chunk (cumulative body-frame poses relative to the capture
    pose), so it converts a chunk into the ``Delta`` segments an executor walks.
    Segment i is ``T_{i-1}^{-1} · T_i``; feeding the result back through
    :func:`integrate` reproduces ``poses`` (round-trip identity).
    """
    def _as_pose(p) -> Pose2D:
        if isinstance(p, Pose2D):
            return p
        x = float(p[0])
        y = float(p[1]) if len(p) > 1 else 0.0
        yaw = float(p[2]) if len(p) > 2 else 0.0
        return Pose2D(x, y, yaw)

    cur = start if start is not None else Pose2D()
    out: list[Delta] = []
    for raw in poses:
        nxt = _as_pose(raw)
        c, s = math.cos(cur.yaw), math.sin(cur.yaw)
        ddx, ddy = nxt.x - cur.x, nxt.y - cur.y
        out.append(Delta(
            dx=ddx * c + ddy * s,        # into cur's body frame (rotate by -cur.yaw)
            dy=-ddx * s + ddy * c,
            dyaw=wrap_angle(nxt.yaw - cur.yaw),
        ))
        cur = nxt
    return out


def path_length(deltas: list[Delta]) -> float:
    """Total translational path length (m) = sum of per-segment lengths.

    This is the as-driven distance (sum of segment chords), not the
    straight-line displacement from start to end.
    """
    return sum(d.length() for d in deltas)


def parse_deltas(raw: object) -> list[Delta]:
    """Tolerantly parse the agent's proposed deltas into ``Delta`` objects.

    Accepts a list where each item is either:
      - a mapping with keys dx/dy/dyaw (or forward/left/turn aliases), or
      - a sequence [dx, dy, dyaw] (dy and dyaw optional, default 0).
    ``dyaw`` may be given in radians (default) or, if the mapping carries a
    ``dyaw_deg`` / ``turn_deg`` key, in degrees. Missing fields default to 0.
    Raises ValueError on a non-list or an unparseable item so the caller can
    surface a clear error message to the agent.
    """
    if not isinstance(raw, (list, tuple)):
        raise ValueError("deltas must be a list of segments")
    out: list[Delta] = []
    for i, item in enumerate(raw):
        try:
            if isinstance(item, dict):
                dx = float(item.get("dx", item.get("forward", 0.0)) or 0.0)
                dy = float(item.get("dy", item.get("left", 0.0)) or 0.0)
                if "dyaw_deg" in item or "turn_deg" in item:
                    dyaw = math.radians(
                        float(item.get("dyaw_deg", item.get("turn_deg", 0.0)) or 0.0)
                    )
                else:
                    dyaw = float(item.get("dyaw", item.get("turn", 0.0)) or 0.0)
            elif isinstance(item, (list, tuple)):
                vals = [float(v) for v in item]
                dx = vals[0] if len(vals) > 0 else 0.0
                dy = vals[1] if len(vals) > 1 else 0.0
                dyaw = vals[2] if len(vals) > 2 else 0.0
            else:
                raise ValueError(f"segment {i} must be a mapping or sequence")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unparseable trajectory segment {i}: {item!r} ({exc})")
        out.append(Delta(dx=dx, dy=dy, dyaw=dyaw))
    return out
