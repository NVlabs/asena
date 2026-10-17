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

#: Consecutive bad ticks before cancelling. Long enough that one noisy frame
#: cannot stop the robot: a guard that stutters gets switched off, and then
#: protects nothing.
#:
#: IN TICKS, NOT SECONDS, AND THAT IS A LIABILITY. This was written as "200 ms
#: at 10 Hz", and the loop then ran at 5.8 Hz because every grid build was
#: computing a distance transform nothing read — so the real trip time was
#: 344 ms, not 200, and nothing said so. Making the distance field lazy took
#: the loop to 8.7 Hz (2 x 116 = 232 ms).
#:
#: The lesson is that this constant's guarantee is only as good as the caller's
#: cadence, which lives in another process. Measure the publish rate before
#: trusting a number in milliseconds here; `just groot-svc-log facade` and the
#: plan-pub interval are the ground truth.
TRIP_TICKS = 2

#: Time-to-impact below which there is no time to think — stop, do not replan.
#: Above it a blockage is a routing problem; below it, it is a braking problem,
#: and trying to be clever is how you arrive cleverly at the obstacle.
#:
#: NOT THE SAME AS SCAN-PLANNER. Their `fsm/emergency_time_` is 1.0
#: (plan_manage/launch/advanced_param.xml), not 0.8. Ours is the LESS conservative of the two: a shorter
#: window means more blockages are treated as routing problems and fewer as
#: braking problems.
#:
#: Kept at 0.8 rather than silently raised, because the two robots are not
#: comparable here — theirs is a Go2 moving considerably faster than our
#: NOMINAL_SPEED_MS of 0.35, so the same window buys them more metres. At 0.35
#: m/s, 0.8 s is 0.28 m of travel and 1.0 s would be 0.35 m. Worth revisiting
#: deliberately if the speed profile rises; not worth changing by accident
#: because a comment was wrong.
EMERGENCY_TIME_S = 0.8

#: Assumed forward speed for the time-to-impact estimate. Deliberately the
#: profile's cap rather than a measured instantaneous speed: over-estimating
#: speed shortens the estimated time and biases toward STOP, which is the safe
#: direction to be wrong in.
NOMINAL_SPEED_MS = 0.35

#: Consecutive ticks of unusable map before cancelling. Deliberately higher
#: than TRIP_TICKS: a dropped frame is common and harmless, while genuinely
#: losing the sensor mid-stride is not, and the two look identical for the
#: first few hundred milliseconds.
BLIND_TICKS = 5


@dataclass
class GuardState:
    """Rolling counters. The caller owns one per job and threads it through."""

    blocked_ticks: int = 0
    blind_ticks: int = 0
    ticks: int = 0


#: What the guard wants the caller to do. Three outcomes, not two: SCAN-Planner
#: tries planFromCurrentTraj() BEFORE any emergency stop, and reserves stopping
#: for a collision inside emergency_time_. Stopping unconditionally — which is
#: what this did first — turns every passing pedestrian into a full halt.
ACT_CONTINUE, ACT_REPLAN, ACT_STOP = "continue", "replan", "stop"


@dataclass(frozen=True)
class GuardVerdict:
    trip: bool
    reason: str = ""
    min_clearance_m: float = float("inf")
    n_remaining: int = 0
    done: bool = False        # job finished or was taken over; stop watching
    action: str = ACT_CONTINUE
    #: Where the path first becomes unsafe, in the waypoints' frame.
    block_xy: tuple[float, float] | None = None
    #: Distance along the remaining path to that point.
    block_dist_m: float = float("inf")

    @property
    def time_to_impact_s(self) -> float:
        return self.block_dist_m / max(NOMINAL_SPEED_MS, 1e-6)


#: THE UNIT OF `s_m` BELOW, STATED ONCE. Every function here measures arclength
#: from the ORIGIN of the waypoints' frame — the robot pose the chunk was
#: anchored to — walking origin -> wps[0] -> wps[1] ->...
#:
#: The drive server does NOT use this origin. FollowPathJob builds `cum` over
#: the submitted points alone, so `cum[0] == 0` sits at `pts[0]` and its
#: `progress_m` EXCLUDES the robot -> wps[0] entry leg (which it measures once,
#: separately, and reports as `accepted.entry_m`).
#:
#: Feeding `progress_m` straight in therefore places the robot |wps[0]| — one
#: STEP_M, 0.25 m — behind where it is. That is not a rounding error: ACT_STOP
#: needs `dist < EMERGENCY_TIME_S * NOMINAL_SPEED_MS` = 0.28 m, so a 0.25 m
#: inflation covers almost the whole emergency band. Swept over a person at
#: 1.30 m, every robot position from 0.65 m to 0.85 m along the chunk read as
#: ACT_REPLAN when the truth was ACT_STOP — and ACT_REPLAN makes the facade
#: splice a fresh follow_path and keep walking. The guard first said "stop"
#: when true distance had already reached 0.00 m.
#:
#: `chunk_progress` is the only sanctioned way to get an `s_m` from drive state.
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
        # Somebody else's job now — a splice, or a human command. Not ours to
        # cancel: stopping another controller's motion is worse than not
        # guarding it, because the operator would have no idea what stopped it.
        return GuardVerdict(False, "job replaced", done=True)

    # NOT job["progress_m"] — that is measured from wps[0], not the origin.
    # See the note above point_at for what reading it raw cost.
    prog = chunk_progress(drive_state, wps)
    rem = remaining_after(wps, prog)
    if not rem:
        return GuardVerdict(False, "path complete", done=True)

    if grid is None or not map_ok:
        state.blind_ticks += 1
        # A BLIND TICK IS NOT EVIDENCE OF CLEARANCE, so it must not clear the
        # blocked counter. It used to, and because a sighted tick clears
        # blind_ticks in turn, an alternating blind/blocked sequence reached
        # NEITHER threshold: with a person standing on the path and a map
        # flapping either side of MAP_MAX_AGE_S, the guard reported "blocked,
        # below trip threshold" forever and never issued ACT_STOP or
        # ACT_REPLAN. Verified over 30 alternating ticks — blocked_ticks pinned
        # at 1, blind_ticks at 0, `tripped: False` in last_guard the whole time.
        # A silent, total loss of the in-flight brake in exactly the degraded
        # sensor condition BLIND_TICKS exists to cover.
        if state.blind_ticks >= BLIND_TICKS:
            # Moving without a map is not a safe default, and there is nothing
            # to replan against either. Stop.
            return GuardVerdict(True, "map unusable while moving",
                                n_remaining=len(rem), action=ACT_STOP)
        return GuardVerdict(False, "map unusable", n_remaining=len(rem))
    state.blind_ticks = 0

    # ANNEALED FROM WHERE THE ROBOT IS NOW. The guard used to demand the
    # full radius from the first centimetre of the remaining path, so a leg
    # escaping a wall-adjacent start — planned and approved at the start's
    # own clearance — was killed the moment it began walking ("imminent
    # (0.03 m, 0.10 m clear)", ten of twelve legs in one recorded session).
    # The robot demonstrably HAS the clearance it is standing in; the
    # requirement ramps back to the full margin within a metre AHEAD, so a
    # person stepping in at range still trips exactly as before, and the
    # anneal slides along with the robot as it walks out.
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

    # URGENCY DECIDES THE RESPONSE, which is SCAN-Planner's rule and a better
    # one than "blocked -> stop": most blockages are a routing problem, and
    # halting for each of them makes the robot unusable around people.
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
