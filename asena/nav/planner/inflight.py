# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-flight guard: re-check the REMAINING path while a chunk is executing.

THE GAP THIS ADDRESSES. Without it the safety check runs once, before a chunk is
submitted, and the chunk then executes open-loop with respect to obstacles. The
drive server has no lidar awareness at all — it can abort for "client heartbeat
lost" and "odometry stale", and for nothing else. So a person stepping in front
of a walking robot is seen by the terrain map within ~0.1-0.9 s, drawn on the
deck, and acted on by nothing. The robot keeps walking until it physically
stalls (STALL_S 4.0 + GRACE 3.0 = up to 7 s, and only AFTER contact), a human
hits the e-stop, or the chunk finishes.

In this release the facade runs this guard OBSERVE-ONLY (guard_enabled False on
every path): its verdicts are recorded and drawn, and nothing stops the robot
(refs/safety.md).

This module is the decision half, kept pure so it tests without a robot: given
the drive server's job state and a current occupancy grid, decide whether to
cancel. The facade owns the thread and the actual stop call.

TWO WAYS TO BE WRONG, and both matter:

  * trip too slowly and the robot walks into someone
  * trip on noise and it stutters to a halt constantly, which trains everyone
    to disable the guard — the worst outcome available

Hence hysteresis rather than a single bad frame, and hence BLINDNESS COUNTS AS
BLOCKED: losing the map while moving is a reason to stop, not a reason to
continue on the last good picture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from asena.nav.map.footprint import AGENT_RADIUS_M
from asena.nav.map.occupancy import OccupancyGrid, check_path

__all__ = ["GuardState", "GuardVerdict", "remaining_after", "guard_step",
           "point_at", "travelled_fraction", "chunk_progress",
           "ACT_CONTINUE", "ACT_REPLAN", "ACT_STOP"]

TRIP_TICKS = 2

EMERGENCY_TIME_S = 0.8

NOMINAL_SPEED_MS = 0.35

BLIND_TICKS = 5


@dataclass
class GuardState:
    """Rolling counters. The caller owns one per job and threads it through."""

    blocked_ticks: int = 0
    blind_ticks: int = 0
    ticks: int = 0


ACT_CONTINUE, ACT_REPLAN, ACT_STOP = "continue", "replan", "stop"


@dataclass(frozen=True)
class GuardVerdict:
    trip: bool
    reason: str = ""
    min_clearance_m: float = float("inf")
    n_remaining: int = 0
    done: bool = False
    action: str = ACT_CONTINUE
    block_xy: tuple[float, float] | None = None
    block_dist_m: float = float("inf")

    @property
    def time_to_impact_s(self) -> float:
        return self.block_dist_m / max(NOMINAL_SPEED_MS, 1e-6)


def point_at(wps: list, s_m: float) -> tuple[float, float]:
    """Position along the chunk at arclength `s_m` from the origin.

    Needed as check_path's `start`: it densifies from the start point to the
    first waypoint, and its default start is the ORIGIN. Passing the remaining
    waypoints without moving the start makes it re-sweep the ground already
    covered, so anything the robot has driven PAST keeps failing the check and
    the guard trips continuously on obstacles behind it.
    """
    if not wps:
        return (0.0, 0.0)
    acc, prev = 0.0, (0.0, 0.0)
    for w in wps:
        p = (float(w[0]), float(w[1]))
        seg = math.hypot(p[0] - prev[0], p[1] - prev[1])
        if acc + seg >= s_m:
            t = 0.0 if seg <= 1e-9 else (s_m - acc) / seg
            return (prev[0] + t * (p[0] - prev[0]), prev[1] + t * (p[1] - prev[1]))
        acc += seg
        prev = p
    return prev


def remaining_after(wps: list, s_m: float) -> list:
    """The waypoints still ahead at arclength `s_m` from the origin.

    Checking the WHOLE chunk would be wrong, not merely wasteful: a waypoint
    the robot has already passed can become blocked the moment a person steps
    in BEHIND it, and cancelling for an obstacle in the robot's wake is a false
    positive that looks exactly like a real one.
    """
    if not wps:
        return []
    pts = [(float(w[0]), float(w[1])) for w in wps]
    acc, prev = 0.0, (0.0, 0.0)
    for k, p in enumerate(pts):
        acc += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
        if acc > s_m:
            return [tuple(w) for w in wps[k:]]
    return []


def chunk_progress(drive_state: dict, wps: list) -> float:
    """Translate the drive server's job state into arclength from the origin.

    Two regimes, because `progress_m` is silent about the entry leg:

      * ON THE PATH (`progress_m > 0`). The robot has projected onto the
        polyline, so origin arclength is exactly `|wps[0]| + progress_m`.
      * ON THE ENTRY LEG (`progress_m == 0`). FollowPathJob clamps `s` to zero
        for the whole approach to `pts[0]` (`_project` returns
        `max(self.s, best_s)` and every segment projects to t=0), so the reading
        alone cannot say where on that leg the robot is. Recover it from the
        distance still to run: the job publishes `pts` in the odom frame and
        `get_state` publishes `odom`, and |odom -> pts[0]| is the same length in
        either frame.

    Falls back to 0.0 — the robot at the origin, which over-checks rather than
    under-checks — when the state lacks `pts` or `odom`.
    """
    if not wps:
        return 0.0
    entry = math.hypot(float(wps[0][0]), float(wps[0][1]))
    job = drive_state.get("job") or {}
    prog = float(job.get("progress_m") or 0.0)
    if prog > 1e-6:
        return entry + prog
    pts = job.get("pts") or []
    pos = (drive_state.get("odom") or {}).get("position") or []
    if len(pts) and len(pos) >= 2:
        d = math.hypot(float(pts[0][0]) - float(pos[0]),
                       float(pts[0][1]) - float(pos[1]))
        return max(0.0, min(entry, entry - d))
    return 0.0


def guard_step(state: GuardState, drive_state: dict, grid: OccupancyGrid | None,
               wps: list, *, tag: str | None = None,
               agent_radius: float = AGENT_RADIUS_M,
               map_ok: bool = True) -> GuardVerdict:
    """One tick. Pure: no sockets, no clock, no thread.

    `grid` is the CURRENT occupancy in the same frame as `wps`; None means the
    map could not be rendered. `map_ok` is the freshness verdict — separated
    from `grid is None` so a caller can distinguish "no map" from "stale map"
    in its logging without changing the decision.
    """
    state.ticks += 1

    if not drive_state.get("job_active"):
        return GuardVerdict(False, "job ended", done=True)
    job = drive_state.get("job") or {}
    if tag is not None and job.get("tag") not in (None, tag):
        return GuardVerdict(False, "job replaced", done=True)

    prog = chunk_progress(drive_state, wps)
    rem = remaining_after(wps, prog)
    if not rem:
        return GuardVerdict(False, "path complete", done=True)

    if grid is None or not map_ok:
        state.blind_ticks += 1
        if state.blind_ticks >= BLIND_TICKS:
            return GuardVerdict(True, "map unusable while moving",
                                n_remaining=len(rem), action=ACT_STOP)
        return GuardVerdict(False, "map unusable", n_remaining=len(rem))
    state.blind_ticks = 0

    _here_pt = point_at(wps, prog)
    _here = float(grid.clearance(
        np.asarray([[float(_here_pt[0]), float(_here_pt[1])]]))[0])
    v = check_path(grid, [(float(w[0]), float(w[1])) for w in rem],
                   agent_radius=agent_radius,
                   start=_here_pt,
                   here_clearance_m=_here)
    clr = float(min(v.clearance_m)) if v.clearance_m else 0.0
    if v.all_clear:
        state.blocked_ticks = 0
        return GuardVerdict(False, "clear", clr, len(rem), action=ACT_CONTINUE)

    state.blocked_ticks += 1
    here = point_at(wps, prog)
    bxy = v.first_block_xy
    dist = (math.hypot(bxy[0] - here[0], bxy[1] - here[1])
            if bxy is not None else 0.0)
    if state.blocked_ticks < TRIP_TICKS:
        return GuardVerdict(False, "blocked, below trip threshold", clr,
                            len(rem), block_xy=bxy, block_dist_m=dist)

    if dist / max(NOMINAL_SPEED_MS, 1e-6) < EMERGENCY_TIME_S:
        return GuardVerdict(True, f"imminent ({dist:.2f} m, {clr:.2f} m clear)",
                            clr, len(rem), action=ACT_STOP,
                            block_xy=bxy, block_dist_m=dist)
    return GuardVerdict(True, f"blocked at {dist:.2f} m ({clr:.2f} m clear)",
                        clr, len(rem), action=ACT_REPLAN,
                        block_xy=bxy, block_dist_m=dist)


def travelled_fraction(wps: list, s_m: float) -> float:
    """Progress along the chunk in [0, 1] — for logging and the deck.

    `s_m` is origin arclength, so pass `chunk_progress(...)`, not the raw
    `progress_m`: the denominator here spans origin -> wps[-1], and dividing a
    `pts[0]`-based numerator by it would peg a finished 4-waypoint chunk at 75%.
    """
    if not wps:
        return 1.0
    pts = np.array([(float(w[0]), float(w[1])) for w in wps])
    total = float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], pts]), axis=0),
                                 axis=1).sum())
    return 1.0 if total <= 1e-9 else min(1.0, max(0.0, s_m / total))
