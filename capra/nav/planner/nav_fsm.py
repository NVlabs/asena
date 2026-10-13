"""Goal persistence across interruptions — the layer above the local planner.

Modelled on SCAN-Planner's `scan_replan_fsm`, which holds `end_pt_` and
`have_target_` and cycles WAIT_TARGET -> GEN_NEW_TRAJ -> EXEC_TRAJ ->
REPLAN_TRAJ. Ours is the same shape with their conservative choice kept
exactly: after an EMERGENCY stop the machine returns to WAIT_TARGET and
requires a NEW target rather than silently resuming.

WHY THIS IS NOT IN THE LOCAL PLANNER. `plan_to_goal` takes a goal per call and
retains nothing, deliberately: a planner that holds a goal it cannot guarantee
it still understands will drive to a stale one. The receding-horizon loop is
the caller's (docs/G1_PLANNER.md §6c), and this is that caller's memory.

Pure, like capra.nav.inflight: no sockets, no clock, no threads. `step` takes a
snapshot of the situation and returns what to do next, so the whole policy —
including the parts that decide whether a robot resumes toward a human — is
testable without a robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["NavFSM", "NavState", "Situation", "Command",
           "S_WAIT_TARGET", "S_PLAN", "S_EXEC", "S_REPLAN", "S_EMERGENCY",
           "S_ARRIVED", "C_NONE", "C_PLAN", "C_STOP", "C_ARRIVED"]

S_WAIT_TARGET = "wait_target"
S_PLAN = "plan"
S_EXEC = "exec"
S_REPLAN = "replan"
S_EMERGENCY = "emergency"
S_ARRIVED = "arrived"

C_NONE = "none"          # keep doing what you are doing
C_PLAN = "plan"          # produce and submit a path toward `goal`
C_STOP = "stop"          # cancel motion
C_ARRIVED = "arrived"    # goal reached; nothing more to do

#: Within this of the goal, stop replanning. SCAN-Planner's `no_replan_thresh_`.
#: Without it the machine re-plans continuously on arrival, because the
#: remaining path is short enough that any noise looks like a deviation worth
#: correcting — the robot shuffles at the goal instead of stopping at it.
NO_REPLAN_THRESH_M = 0.5

#: Goal reached.
ARRIVE_THRESH_M = 0.25

#: Consecutive planning failures before giving up on a goal. A goal that cannot
#: be planned to now may be reachable in a second (a person is walking past);
#: one that has failed repeatedly is a goal the robot should hand back rather
#: than keep straining at.
MAX_PLAN_FAILS = 5

#: A chunk that completed while moving the robot less than this made NO
#: progress. 0.08 m is below any real chunk (the planner's quantum is 0.25 m)
#: and above odometry noise at rest.
NO_PROGRESS_EPS_M = 0.08

#: Consecutive no-progress chunks before the goal is handed back. THE STROKE
#: BUG: near a wall, planning to a goal just beyond it SUCCEEDS every time —
#: the route is truncated to a step or two, the robot walks ~0.05 m, the chunk
#: completes, and the next tick plans the identical stub. plan_fails never
#: fires because nothing failed; arrive never fires because the goal stays
#: 1 m away; the robot twitches every couple of seconds until a human halts
#: it. Read off a real recording: THIRTY-FIVE sub-3 s jobs, each
#: walking 0.00-0.22 m, ended only by HALT.
MAX_NO_PROGRESS = 3


@dataclass(frozen=True)
class Situation:
    """Everything the machine needs to decide. Supplied by the caller."""

    pose_xy: tuple[float, float] = (0.0, 0.0)
    job_active: bool = False
    #: From capra.nav.inflight: "stop" after an imminent blockage, "replan"
    #: after a distant one, None if the guard said nothing this tick.
    guard_action: str | None = None
    #: Whether the last requested plan produced a usable path.
    plan_ok: bool | None = None


@dataclass(frozen=True)
class Command:
    action: str
    reason: str = ""
    goal_xy: tuple[float, float] | None = None


@dataclass
class NavState:
    state: str = S_WAIT_TARGET
    goal_xy: tuple[float, float] | None = None
    plan_fails: int = 0
    #: Pose at the last chunk boundary, and how many consecutive boundaries
    #: arrived with ~no motion between them — the stroke detector's memory.
    chunk_end_xy: tuple[float, float] | None = None
    no_progress: int = 0
    history: list[str] = field(default_factory=list)


class NavFSM:
    """Holds the goal so an interruption does not lose it."""

    def __init__(self, *, arrive_m: float = ARRIVE_THRESH_M,
                 no_replan_m: float = NO_REPLAN_THRESH_M,
                 max_fails: int = MAX_PLAN_FAILS) -> None:
        self.s = NavState()
        self.arrive_m = float(arrive_m)
        self.no_replan_m = float(no_replan_m)
        self.max_fails = int(max_fails)

    # -- inputs -------------------------------------------------------------- #
    def set_goal(self, xy: tuple[float, float]) -> None:
        """A new target. Accepted from ANY state, including EMERGENCY — that is
        how the machine leaves emergency, and the only way."""
        self.s.goal_xy = (float(xy[0]), float(xy[1]))
        self.s.plan_fails = 0
        self.s.chunk_end_xy = None
        self.s.no_progress = 0
        self._to(S_PLAN, "new goal")

    def abandon(self, reason: str = "abandoned") -> None:
        self.s.goal_xy = None
        self._to(S_WAIT_TARGET, reason)

    # -- the machine --------------------------------------------------------- #
    def step(self, sit: Situation) -> Command:
        st = self.s
        goal = st.goal_xy

        # EMERGENCY is sticky BY DESIGN. SCAN-Planner exits EMERGENCY_STOP to
        # WAIT_TARGET and requires a new target; copied exactly, because the
        # alternative is a robot that stopped hard for a human and then decided
        # by itself to carry on toward them.
        if st.state == S_EMERGENCY:
            return Command(C_NONE, "emergency — needs a new goal")

        if goal is None:
            return Command(C_NONE, "no goal")

        dist = math.hypot(sit.pose_xy[0] - goal[0], sit.pose_xy[1] - goal[1])

        if sit.guard_action == "stop":
            self._to(S_EMERGENCY, "guard: imminent")
            return Command(C_STOP, "guard stopped for an imminent obstacle")

        if st.state == S_ARRIVED:
            return Command(C_ARRIVED, "already arrived", goal)

        if dist <= self.arrive_m:
            self._to(S_ARRIVED, "goal reached")
            return Command(C_ARRIVED, f"within {dist:.2f} m", goal)

        if st.state in (S_PLAN, S_REPLAN):
            if sit.plan_ok is False:
                st.plan_fails += 1
                if st.plan_fails >= self.max_fails:
                    self.abandon(f"{st.plan_fails} planning failures")
                    return Command(C_NONE, "goal abandoned: unplannable")
                return Command(C_PLAN, "retry", goal)
            if sit.plan_ok is True:
                st.plan_fails = 0
                self._to(S_EXEC, "path submitted")
                return Command(C_NONE, "executing", goal)
            return Command(C_PLAN, "need a path", goal)

        if st.state == S_EXEC:
            if sit.guard_action == "replan":
                # The guard's bounded reroute handles a small detour itself;
                # reaching here means it could not, so re-plan from scratch.
                self._to(S_REPLAN, "guard: blocked")
                return Command(C_PLAN, "path blocked, replanning", goal)
            if not sit.job_active:
                # A chunk finished. Near the goal, stop rather than re-plan a
                # sliver — that is what NO_REPLAN_THRESH_M prevents.
                if dist <= self.no_replan_m:
                    self._to(S_ARRIVED, "close enough")
                    return Command(C_ARRIVED, f"within {dist:.2f} m of goal", goal)
                # DID THAT CHUNK MOVE THE ROBOT? Planning near a wall succeeds
                # every time — the route truncates to a stub, walks ~0.05 m,
                # completes, and the next tick plans the identical stub.
                # Nothing in plan_fails or arrive can end that loop, so it
                # twitched until a human halted it. Three boundaries with no
                # motion between them means the goal is unreachable FROM HERE
                # in a way the planner cannot see, and the honest move is to
                # hand it back.
                prev = self.s.chunk_end_xy
                self.s.chunk_end_xy = sit.pose_xy
                if prev is not None and math.hypot(
                        sit.pose_xy[0] - prev[0],
                        sit.pose_xy[1] - prev[1]) < NO_PROGRESS_EPS_M:
                    self.s.no_progress += 1
                    if self.s.no_progress >= MAX_NO_PROGRESS:
                        self.abandon(
                            f"no progress over {self.s.no_progress} chunks — "
                            f"blocked {dist:.1f} m short of the goal")
                        return Command(C_STOP, "goal abandoned: chunks "
                                               "complete but the robot is "
                                               "not moving")
                else:
                    self.s.no_progress = 0
                self._to(S_PLAN, "chunk done, goal remains")
                return Command(C_PLAN, "continue toward goal", goal)
            return Command(C_NONE, "executing", goal)

        return Command(C_PLAN, "resume", goal)

    # -- bookkeeping --------------------------------------------------------- #
    def _to(self, state: str, why: str) -> None:
        if state != self.s.state:
            self.s.history.append(f"{self.s.state}->{state} ({why})")
            del self.s.history[:-20]
            self.s.state = state

    @property
    def state(self) -> str:
        return self.s.state

    @property
    def goal(self) -> tuple[float, float] | None:
        return self.s.goal_xy

    def to_dict(self) -> dict:
        return {"state": self.s.state, "goal": self.s.goal_xy,
                "plan_fails": self.s.plan_fails,
                "last": self.s.history[-1] if self.s.history else ""}
