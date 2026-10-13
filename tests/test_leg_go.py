"""One GO is one leg — bounded, continuous, and honest about how it ended.

Read off a real 461 MB recording: a 3.9 m pixel goal walked
3.9 m under a "2 m cap" everyone believed was global, because GO ran the
receding-horizon loop rather than a leg; and near a wall that loop degenerated
into THIRTY-FIVE sub-3 s jobs each walking 0.00-0.22 m — the robot twitching
every couple of seconds until a human pressed HALT. Between chunks it stood
still, so "has it finished?" had no observable answer.
"""
from __future__ import annotations

from pathlib import Path

from capra.nav.planner.nav_fsm import (
    C_PLAN,
    C_STOP,
    MAX_NO_PROGRESS,
    NO_PROGRESS_EPS_M,
    NavFSM,
    Situation,
)

REPO = Path(__file__).resolve().parents[1]


def _fsm_walking() -> NavFSM:
    f = NavFSM()
    f.set_goal((3.0, 0.0))
    assert f.step(Situation(pose_xy=(0.0, 0.0), plan_ok=True)).action == "none"
    return f


def test_chunks_that_move_nothing_abandon_after_three() -> None:
    """Planning near a wall SUCCEEDS every time — the route truncates to a
    stub, walks ~0.05 m, completes, and the next tick plans the identical
    stub. plan_fails never fires (nothing failed); arrive never fires (the
    goal stays a metre away). Only motion can be the test."""
    f = _fsm_walking()
    pose = (0.5, 0.0)
    verdicts = []
    for _ in range(MAX_NO_PROGRESS + 1):
        cmd = f.step(Situation(pose_xy=pose, job_active=False))
        verdicts.append(cmd.action)
        if cmd.action == C_PLAN:            # re-enter EXEC for the next chunk
            f.step(Situation(pose_xy=pose, plan_ok=True))
        pose = (pose[0] + 0.02, pose[1])    # 2 cm per "chunk": the stroke
    assert C_STOP in verdicts, "the stroke loop never ended"
    assert f.state == "wait_target"
    assert "no progress" in f.s.history[-1]


def test_real_progress_resets_the_counter() -> None:
    """A slow squeeze past furniture is not a stroke: chunks that move the
    robot keep the goal alive indefinitely."""
    f = _fsm_walking()
    pose = 0.0
    for _ in range(MAX_NO_PROGRESS * 3):
        cmd = f.step(Situation(pose_xy=(pose, 0.0), job_active=False))
        assert cmd.action == C_PLAN
        f.step(Situation(pose_xy=(pose, 0.0), plan_ok=True))
        pose += NO_PROGRESS_EPS_M * 3       # honest, if slow, progress
        if 3.0 - pose <= 0.5:
            break
    assert f.state != "wait_target"


def test_a_new_goal_starts_with_a_clean_slate() -> None:
    f = _fsm_walking()
    f.s.no_progress = MAX_NO_PROGRESS - 1
    f.set_goal((5.0, 5.0))
    assert f.s.no_progress == 0 and f.s.chunk_end_xy is None


def _deck() -> str:
    return (REPO / "capra/web/static/g1_agent_deck.html").read_text()


def test_GO_is_one_leg_not_the_tick_loop() -> None:
    """The cap everyone believed was global now IS global: every approval
    walks at most one nav_leg (a campaign's GO walks its first leg; every
    later leg is its own card). The deck never drives the tick loop."""
    html = _deck()
    i = html.index("async function go()")
    body = html[i:html.index("\n}", i)]
    assert "nav_leg" in body and "stamp: true" in body
    assert "navGo(" not in body, "GO still reaches the receding-horizon loop"
    assert "nav_set_goal" not in html and "nav_tick" not in html


def test_the_deck_whitelists_the_leg_action() -> None:
    src = (REPO / "capra/web/g1_real_viewer.py").read_text()
    i = src.index("_NAV_ACTIONS")
    assert "nav_leg" in src[i:i + 200]


def _facade() -> str:
    return (REPO / "backends/g1_mujoco/nav_facade.py").read_text()


def test_the_leg_stamps_its_own_proposal() -> None:
    """nav_set_goal marked the proposal approved and nav_tick stamped its
    ending; a leg that bypasses both would leave move_to's operator wait
    staring at 'approved' forever."""
    src = _facade()
    i = src.index('if action == "nav_leg":')
    body = src[i:src.index('if action in ("nav_set_goal"', i)]
    for needed in ('"approved"', "done_arrived", "done_stopped",
                   "_guard_events.clear()"):
        assert needed in body, f"nav_leg lost {needed}"


def test_a_capped_leg_does_not_claim_arrival_at_the_click() -> None:
    """Live failure: the outcome said "~0.8 m short of the
    clicked point", the model read a proximity report — though the click had
    been SNAPPED off an obstacle, so the number was route remainder to a
    MOVED goal — and marked a plan step "approached and confirmed". The
    outcome now reports what is true and no more: metres MOVED (odometer),
    route remainder, NOT at the target, re-observe. And the deck must not
    stamp "✓ ARRIVED" on it either — the operator was being taught the same
    wrong thing as the model."""
    src = _facade()
    i = src.index("def _watch_leg")
    body = src[i:i + 4200]
    # CODE ONLY — the block's own comment RETELLS the old wording to explain
    # it, and matching prose failed this test on correct code (third time
    # this trap has fired this week; it will not get a fourth).
    body_code = "\n".join(ln for ln in body.splitlines()
                          if not ln.strip().startswith("#"))
    assert "clicked point" not in body_code, "the proximity framing is back"
    assert "of the route remains" in body_code
    assert "NOT at the target" in body_code
    assert '"leg_short"' in src
    assert 'st.get("path_length")' in body, "moved metres must be odometry"


def test_planning_moments_wait_for_stillness() -> None:
    """A proposal made mid-deceleration plans against a sweep smeared along
    the path — the operator approves trajectories drawn over blur. The wait is
    bounded and FAIL-OPEN: a dead drive link must not make planning
    impossible."""
    src = _facade()
    assert src.count("self._wait_still()") >= 3   # nudge, the sidestep, nav_leg
    i = src.index("def _wait_still")
    body = src[i:i + 2400]
    assert "STILL_TIMEOUT_S" in body
    assert 'st.get("status") != "ok"' in body, "must fail OPEN on a dead drive"


def test_a_stopped_leg_names_the_authority_that_stopped_it() -> None:
    """"Operator approved but execution ENDED EARLY (leg ended early
    (stopped))" — passive voice, no actor, and by the time anyone asks,
    last_guard has been overwritten by the next job's "job ended". The watcher
    reads the guard's reason WHILE it is still about this leg (t >= the leg's
    own start), so the outcome says "guard: imminent (0.03 m ...)" or
    "operator or HALT" instead of a shrug."""
    src = _facade()
    i = src.index("def _watch_leg")
    body = src[i:src.index("threading.Thread(target=_watch_leg", i)]
    code = "\n".join(ln for ln in body.splitlines()
                     if not ln.strip().lstrip('"').startswith("#")
                     and "read as a proximity" not in ln)
    assert "self.last_guard" in code
    assert ">= leg_t0" in code, "the trip must postdate THIS leg's start"
    assert "guard stop: " in code
    # wrapped across source lines; assert the fragment that is contiguous
    assert "stopped (operator or " in code


def test_guard_off_is_observe_only_and_loud() -> None:
    """The operator may disable the guard's motion authority for debugging —
    but OFF must mean observe-only, not blind: verdicts still recorded (that
    is the tuning evidence), the log says DISABLED and what it WOULD have
    done, and blocked_ticks must not accumulate into a stop the moment it is
    re-enabled."""
    src = _facade()
    # The observe branch, sliced to ITS OWN `continue` — a fixed window broke
    # the moment the branch grew a longer comment, and the branch now sits
    # ABOVE the reroute code, so a window past its end reads someone else's
    # body.
    i = src.index("if v.trip and not self.guard_enabled:")
    body = src[i:src.index("continue", i) + len("continue")]
    code = "\n".join(ln for ln in body.splitlines()
                     if not ln.strip().startswith("#"))
    assert '"disabled": True' in code, "the record must say it was disabled"
    assert '"would"' in code, "the record must say what it WOULD have done"
    assert "blocked_ticks = 0" in code
    assert "_guard_events.append" not in code, (
        "a disabled guard must queue nothing for the FSM")
    # and it must outrank the reroute branch — observe first, steer never
    j_replan = src.index("v.action == inflight.ACT_REPLAN", i)
    assert j_replan > i, "the observe-only gate must come before the reroute"
    # OBSERVE-ONLY is the class default and no verb toggles it
    assert "guard_enabled = False" in src
    assert 'if action == "set_guard":' not in src
    # TWO whitelists guard the nav port — the deck's _NAV_ACTIONS and the
    # facade's NAV_WRITE — and a deploy once added an action to only one:
    # the deck forwarded it and the facade refused it. Whatever the deck
    # forwards, the facade serves.
    import sys as _sys
    _sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
    from nav_facade import NAV_WRITE

    from capra.web.g1_real_viewer import _NAV_ACTIONS
    assert _NAV_ACTIONS <= NAV_WRITE
    assert "set_guard" not in NAV_WRITE and "set_guard" not in _NAV_ACTIONS


def test_observe_only_is_the_only_state_and_ON_is_refused() -> None:
    """Observe-only is the ONLY state: no
    verb turns the guard on (the set_guard RPC is gone) and the /tmp
    persistence flag is retired at startup (observed, removed, never
    honored)."""
    src = _facade()
    assert '_GUARD_ON_FLAG = "/tmp/capra_guard_on"' in src
    assert 'if action == "set_guard":' not in src, "no ON path at dispatch"
    ci = src.index("class NavFacade")
    init = src[src.index("def __init__", ci):src.index("def __init__", ci) + 1800]
    assert "_retire_guard_flag(self._GUARD_ON_FLAG)" in init, \
        "the flag must be read at startup — to RETIRE it"


def test_a_leg_retires_the_receding_campaign() -> None:
    """RESUME after a mid-mission HALT left the FSM with a live goal, and its
    browser tick loop ran a parallel campaign for the rest of the session —
    in a recorded bag it superseded 13 agent legs ~4 s in, and the
    stutter read as 'the guard is still affecting motion' (it wasn't: zero
    reroutes, zero guard stops in that bag). One commander at a time: a
    fresh leg abandons the old campaign, which also stops the deck's tick
    loop (it exits when the FSM goes inactive)."""
    import sys as _sys
    _sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
    import collections

    from nav_facade import NavFacade

    f = NavFacade.__new__(NavFacade)
    f._guard_events = collections.deque(maxlen=16)
    f._route_keeper = None
    f._pixel_proposal = {}
    f._wait_still = lambda: 0.0
    f.drive = type("_D", (), {"state": lambda self: {"status": "ok"},
                              "call": lambda self, a, p: {"status": "ok"}})()
    f.dispatch = lambda a, p: {"status": "ok", "result": {
        "status": "ok", "waypoints": [], "length_m": 0.0}}

    fsm = NavFSM()
    fsm.set_goal((5.0, 0.0))
    f._fsm = fsm
    assert fsm.to_dict().get("goal") is not None
    NavFacade.dispatch(f, "nav_leg", {"x": 1.0, "y": 0.0})
    assert fsm.to_dict().get("goal") is None, (
        "the old campaign survived — two commanders share the drive again")
