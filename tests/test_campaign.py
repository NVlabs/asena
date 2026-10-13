"""A campaign (goto, walk) is one proposal; its GO starts a facade-side
loop that slices the breadcrumbed global corridor into legs of at most 2 m for
the receding executor until arrival. Every leg after the first is its own card: the person's GO walks that leg only, a DENY or no GO ends the walk.
Every exit is pinned here: arrive, nearby-unstandable, no-progress (covers a
disarmed drive), emergency, abandonment, supersession, timeout, a leg card
denied or unanswered — and the hooks that end a campaign from outside (CLEAR,
a fresh leg, a pose-frame flip).
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
from nav_facade import NavFacade  # noqa: E402


def _facade(pose=(0.0, 0.0, 0.79, 0.0)):
    f = NavFacade.__new__(NavFacade)
    f._pixel_proposal = {}
    f._base_pose = lambda: pose
    f._slam_grid = lambda: None
    f._announce = lambda *a, **k: None
    f.lidar = None
    f.last_guard = None
    f.drive = type("_D", (), {"state": lambda self: {"status": "ok"}})()
    return f


# ---- the proposal -----------------------------------------------------------


def test_campaign_proposes_once_in_the_agent_frame():
    f = _facade()
    out = f.nav_campaign({"x": 1.0, "y": 2.0})  # map frame
    assert out["result"] == "proposed" and out["campaign"] is True
    assert out["goal_world"] == [1.0, 2.0]
    assert out["goal"]["x"] == 1.0
    assert f._pixel_proposal["src"] == "campaign"
    assert "CONTINUOUS" in f._pixel_proposal["route"]["reason"]


def test_campaign_arrival_checks_run_at_propose_time():
    f = _facade(pose=(1.0, -2.0, 0.79, 0.0))  # FLU of map (1, 2)
    out = f.nav_campaign({"x": 1.0, "y": 2.0})
    assert out["result"] == "arrived_already"


def test_go_approves_and_spawns_exactly_one_runner(monkeypatch):
    f = _facade()
    f.nav_campaign({"x": 1.0, "y": 2.0})
    spawned = []

    class _T:
        def __init__(self, target=None, daemon=None):
            spawned.append(target)

        def start(self):
            pass

    monkeypatch.setattr(threading, "Thread", _T)
    r = f.nav_campaign_go({})
    assert r["status"] == "ok"
    assert f._pixel_proposal["state"] == "approved"
    assert len(spawned) == 1
    # no proposal -> refused
    f2 = _facade()
    assert f2.nav_campaign_go({})["status"] == "error"


# ---- the loop: every exit ----------------------------------------------------


def _loop_facade(poses, fsm_frames):
    """poses: consumed per pose read; fsm_frames: consumed per tick. Nobody answers a leg card:
    a walk that reaches leg 2 ends there, fast (see _lane_loop_facade for the person's GO)."""
    f = _facade()
    f.LEG_GO_WAIT_S = 1.0
    seq = list(poses)
    f._base_pose = lambda: seq.pop(0) if len(seq) > 1 else seq[0]
    calls = []
    frames = list(fsm_frames)

    def call(action, params):
        calls.append((action, params))
        if action == "nav_set_goal":
            return {"status": "ok"}
        return {"status": "ok", "fsm": frames.pop(0) if frames else {"state": "wait_target"}}

    return f, call, calls


def test_loop_arrives_when_the_pose_reaches_the_goal():
    f, call, calls = _loop_facade(
        poses=[(0.0, 0.0, 0.79, 0.0), (1.8, 0.0, 0.79, 0.0), (1.95, 0.0, 0.79, 0.0)],
        fsm_frames=[
            {"state": "exec", "goal": [1, 0]},
            {"state": "arrived", "goal": [2, 0], "last": "exec->arrived (goal reached)"},
        ]
        * 3,
    )
    end, why = f._campaign_loop(2.0, 0.0, call, threading.Event())
    assert end == "done_arrived"
    assert "EYES" in why
    assert any(a == "nav_set_goal" for a, _ in calls)


def test_loop_returns_arrived_on_the_fsms_own_arrival_when_the_leg_was_the_goal():
    """The FSM keeps its goal after 'arrived' (a later tick says 'already arrived'); the loop
    used to wait for the goal to clear and spun to the time limit. With no SLAM grid
    the leg target is the goal itself, so the FSM's arrival ends the walk — even while the
    outer SLAM distance is still 0.6 m (the FSM's no_replan judgment stands)."""
    f, call, calls = _loop_facade(
        poses=[(0.0, 0.0, 0.79, 0.0), (1.4, 0.0, 0.79, 0.0)],
        fsm_frames=[
            {"state": "exec", "goal": [2, 0]},
            {"state": "arrived", "goal": [2, 0], "last": "exec->arrived (close enough)"},
        ]
        * 4,
    )
    end, why = f._campaign_loop(2.0, 0.0, call, threading.Event())
    assert end == "done_arrived" and "EYES" in why
    assert sum(1 for a, _ in calls if a == "nav_set_goal") == 1


def test_loop_stops_after_two_zero_metre_legs():
    """Covers a disarmed drive and a hard block alike: commands accepted,
    nothing moves, the campaign must not spin forever."""
    f, call, calls = _lane_loop_facade(
        poses=[(0.0, 0.0, 0.79, 0.0)],
        fsm_frames=[{"state": "wait_target", "goal": None, "last": "plan->wait_target (arrived)"}]
        * 9,
        verdicts=["go"] * 3,
    )
    end, why = f._campaign_loop(5.0, 0.0, call, threading.Event())
    assert end == "done_stopped" and "no progress" in why
    assert sum(1 for a, _ in calls if a == "nav_set_goal") == 2


def test_loop_relays_an_emergency_with_the_guards_reason():
    f, call, _ = _loop_facade(
        poses=[(0.0, 0.0, 0.79, 0.0), (0.5, 0.0, 0.79, 0.0)],
        fsm_frames=[{"state": "emergency", "goal": [1, 0]}],
    )
    f.last_guard = {"reason": "imminent (0.31 m)"}
    end, why = f._campaign_loop(5.0, 0.0, call, threading.Event())
    assert end == "done_stopped" and "imminent" in why


def test_loop_ends_when_the_fsm_abandons():
    f, call, _ = _loop_facade(
        poses=[(0.0, 0.0, 0.79, 0.0), (0.5, 0.0, 0.79, 0.0)],
        fsm_frames=[
            {
                "state": "wait_target",
                "goal": None,
                "last": "exec->wait_target (abandoned (operator))",
            }
        ],
    )
    end, why = f._campaign_loop(5.0, 0.0, call, threading.Event())
    assert end == "done_stopped" and "abandoned" in why


def test_loop_stops_on_the_fsms_no_progress_abandonment():
    f, call, _ = _loop_facade(
        poses=[(0.0, 0.0, 0.79, 0.0), (0.5, 0.0, 0.79, 0.0)],
        fsm_frames=[
            {
                "state": "wait_target",
                "goal": None,
                "last": "exec->wait_target (no progress over 3 chunks — blocked 4.5 m short "
                "of the goal)",
            }
        ],
    )
    end, why = f._campaign_loop(5.0, 0.0, call, threading.Event())
    assert end == "done_stopped" and "no progress" in why


def test_loop_yields_to_a_newer_commander():
    ev = threading.Event()
    ev.set()
    f, call, _ = _loop_facade(poses=[(0.0, 0.0, 0.79, 0.0)], fsm_frames=[])
    end, why = f._campaign_loop(5.0, 0.0, call, ev)
    assert end == "done_stopped" and "superseded" in why


# ---- the outside hooks --------------------------------------------------------


def test_abandon_a_leg_and_a_frame_flip_all_end_the_campaign():
    src = (Path(__file__).resolve().parents[1] / "backends/g1_mujoco/nav_facade.py").read_text()
    import re

    code = re.sub(r"(?m)#.*$", "", src)
    i_ab = code.index('if action == "nav_abandon":')
    assert "_stop_campaign" in code[i_ab : i_ab + 300]
    i_leg = code.index('if action == "nav_leg":')
    assert "_stop_campaign" in code[i_leg : code.index("_wait_still", i_leg)]
    i_flip = code.index("_pose_frame_changed = True")
    assert "_stop_campaign" in code[i_flip : i_flip + 300]


def test_the_deck_starts_a_campaign_not_a_leg():
    html = (Path(__file__).resolve().parents[1] / "capra/web/static/g1_agent_deck.html").read_text()
    i = html.index("async function go()")
    body = html[i : html.index("\n}", i)]
    assert "if (p.campaign) r = await navCall('nav_campaign_go'" in body


def test_stalling_SHORT_of_the_goal_is_not_reported_as_a_dead_drive():
    """FIRST REAL MOTION RUN: the robot walked 3 m, ended
    0.63 m from its goal (arrival radius 0.35), and the campaign said
    'no progress — blocked, halted, or the drive is disarmed'. It had
    moved; none of the three named causes applied. The agent caught the
    contradiction itself (proposal 0009) and refused to re-issue — an
    operator that believed the message would have driven another 3 m into
    whatever stopped it."""
    import threading

    f, call, _ = _lane_loop_facade(
        [(0.0, 0.0, 0.79, 0.0)] + [(3.0, 0.6, 0.79, 0.0)] * 12,
        [{"state": "wait_target", "goal": None, "history": ["arrived"]}] * 9,
        verdicts=["go"] * 4,
    )
    end, why = f._campaign_loop(3.0, 0.0, call, threading.Event())
    assert end == "done_stopped"
    assert "DID move" in why and "disarmed" not in why, why


def test_a_robot_that_never_moved_still_says_so():
    """The other half — the message must not claim movement that did not
    happen."""
    import threading

    f, call, _ = _lane_loop_facade(
        [(0.0, 0.0, 0.79, 0.0)] * 12,
        [{"state": "wait_target", "goal": None, "history": ["arrived"]}] * 9,
        verdicts=["go"] * 3,
    )
    end, why = f._campaign_loop(5.0, 0.0, call, threading.Event())
    assert end == "done_stopped" and "no progress" in why
    assert "disarmed" in why


# ---- the effort knobs -------------------------------


def test_effort_knobs_ride_the_proposal_post_clamp():
    """The agent DECIDES effort inside human-fixed safety bounds it can
    never move: arrival_m only loosens (the 0.35 floor is a collision
    property — nav-1 stalled 0.63 m out in a narrow aisle asking exactly
    for this knob), timeout_s only shortens (CAMPAIGN_MAX_S is the
    unattended-walk exposure ceiling). The approver and the bag see the
    GRANTED values, never the asked ones."""
    f = _facade()
    out = f.nav_campaign({"x": 3.0, "y": 2.0, "arrival_m": 0.7, "timeout_s": 90})
    assert out["result"] == "proposed"
    assert f._pixel_proposal["arrival_m"] == 0.7
    assert f._pixel_proposal["timeout_s"] == 90.0
    assert "<0.70 m" in f._pixel_proposal["route"]["reason"]


def test_effort_knobs_clamp_never_refuse_in_range_abuse():
    f = _facade()
    # tighter-than-floor arrival and longer-than-ceiling budget both clamp
    out = f.nav_campaign({"x": 3.0, "y": 2.0, "arrival_m": 0.05, "timeout_s": 99999})
    assert out["result"] == "proposed"
    assert f._pixel_proposal["arrival_m"] == 0.35, (
        "the floor is a collision property — the agent may never tighten it"
    )
    assert f._pixel_proposal["timeout_s"] == f.CAMPAIGN_MAX_S, (
        "the ceiling is the human's exposure limit — never raised"
    )
    f2 = _facade()
    out2 = f2.nav_campaign({"x": 3.0, "y": 2.0, "timeout_s": 1})
    assert f2._pixel_proposal["timeout_s"] == 30.0, (
        "below CAMPAIGN_MIN_S every walk reads as a timeout"
    )
    assert out2["result"] == "proposed"


def test_omitted_knobs_are_todays_behaviour():
    f = _facade()
    f.nav_campaign({"x": 3.0, "y": 2.0})
    assert f._pixel_proposal["arrival_m"] == 0.35
    assert f._pixel_proposal["timeout_s"] == f.CAMPAIGN_MAX_S


def test_garbage_knobs_reselect_with_the_reason():
    f = _facade()
    out = f.nav_campaign({"x": 3.0, "y": 2.0, "arrival_m": "close"})
    assert out["result"] == "reselect" and "numeric" in out["reason"]


def test_loosened_arrival_reaches_the_walk_loop():
    """A knob that rides the proposal but never reaches the loop is a
    lie to the approver. At 0.6 m out with arrival_m=0.7 granted, the
    loop must declare arrival on its first pose read."""
    f, call, _ = _loop_facade(poses=[(0.6, 0.0, 0.79, 0.0)], fsm_frames=[])
    end, why = f._campaign_loop(0.0, 0.0, call, threading.Event(), arrival_m=0.7, timeout_s=60.0)
    assert end == "done_arrived", why
    # and the DEFAULT ring still walks (i.e. does not arrive at 0.6 m):
    # a pre-set stop event ends the loop right after the arrival check
    f2, call2, _ = _loop_facade(poses=[(0.6, 0.0, 0.79, 0.0)], fsm_frames=[])
    evt = threading.Event()
    real_pose = f2._base_pose

    def pose_then_stop():
        evt.set()
        return real_pose()

    f2._base_pose = pose_then_stop
    end2, _ = f2._campaign_loop(0.0, 0.0, call2, evt)
    assert end2 != "done_arrived"


def test_the_loop_re_clamps_because_a_ceiling_with_one_door_is_no_ceiling():
    """nav_campaign clamps, but the loop must not TRUST that every caller
    went through it."""
    import time as _time

    f = _facade(pose=(5.0, 0.0, 0.79, 0.0))
    f._ext_deadman_tripped = lambda: False
    t = {"n": 0}

    def fake_monotonic():
        t["n"] += 1
        # first read stamps t0; the second is CAMPAIGN_MAX_S+1 later
        return 0.0 if t["n"] == 1 else f.CAMPAIGN_MAX_S + 1.0

    real = _time.monotonic
    _time.monotonic = fake_monotonic
    try:
        end, why = f._campaign_loop(
            0.0, 0.0, None, threading.Event(), timeout_s=10 * f.CAMPAIGN_MAX_S
        )
    finally:
        _time.monotonic = real
    assert end == "done_stopped" and "time limit" in why


def test_a_halt_mid_walk_reports_HALT_not_superseded():
    """Would the coding agent also know a HALT happened? It did stop — but
    _stop_campaign threw the WHY away, the loop exited via the bare event,
    and the operator read 'superseded — a newer command took the drive'.
    The truth about WHAT with a lie about WHY, again."""
    f, call, _ = _loop_facade(poses=[(5.0, 0.0, 0.79, 0.0)], fsm_frames=[])
    evt = threading.Event()
    f._campaign_stop = evt
    f._stop_campaign("HALT pressed on the deck")
    end, why = f._campaign_loop(0.0, 0.0, call, evt)
    assert end == "done_stopped"
    assert "HALT pressed on the deck" in why, why
    assert "superseded" not in why
    # ...and an event set by anything that did NOT record a reason still
    # reads as supersession, not a phantom halt
    f2, call2, _ = _loop_facade(poses=[(5.0, 0.0, 0.79, 0.0)], fsm_frames=[])
    evt2 = threading.Event()
    evt2.set()
    end2, why2 = f2._campaign_loop(0.0, 0.0, call2, evt2)
    assert "superseded" in why2


# ---- the FSM's pose is the goal's frame ---------------------------------------


def _tick_facade(slam_xy, odom_xy):
    """A facade whose SLAM pose and drive odom disagree — the bag's situation after 3 m."""
    import collections
    import threading as _th

    f = NavFacade.__new__(NavFacade)
    f._fsm = None
    f._fsm_lock = _th.Lock()
    f._halt_seq = 0
    f._route_keeper = None
    f._pixel_proposal = {}
    f._pose_frame_changed = False
    f._guard_events = collections.deque()
    f.last_guard = None
    f._pose_src = "slam"
    f._announce = lambda *a, **k: None
    f._base_xy_yaw = lambda st=None: (slam_xy[0], slam_xy[1], 0.0)
    f.drive = type(
        "_D",
        (),
        {
            "state": lambda self: {
                "status": "ok",
                "job_active": False,
                "odom": {"position": [odom_xy[0], odom_xy[1], 0.79], "yaw": 0.0},
            }
        },
    )()
    return f


def test_nav_tick_judges_arrival_in_the_goal_frame_not_the_drives_odom():
    # SLAM says the robot stands 0.1 m short of the goal; the drive's odom lags by 0.5 m
    f = _tick_facade(slam_xy=(2.4, 0.0), odom_xy=(1.9, 0.0))
    r = f.dispatch("nav_set_goal", {"x": 2.5, "y": 0.0, "frame": "odom"})
    assert r["status"] == "ok"
    r = f.dispatch("nav_tick", {"execute": True})
    assert r["fsm"]["state"] == "arrived", r
    assert "last" in r["fsm"] and "arrived" in r["fsm"]["last"]
    # ... and the reverse: odom claims arrival, SLAM says 1.4 m to go -> keep planning
    f = _tick_facade(slam_xy=(1.1, 0.0), odom_xy=(2.45, 0.0))
    f.dispatch("nav_set_goal", {"x": 2.5, "y": 0.0, "frame": "odom"})
    r = f.dispatch("nav_tick", {"execute": True})
    assert r["fsm"]["state"] != "arrived" and r["command"] == "plan"


def test_chunk_without_input_headings_sends_none_even_when_repaired(monkeypatch):
    """The repair pads theta=0.0 onto 2-element waypoints; the final chunk kept
    the last one and the drive rotated back to the chunk-start heading."""
    f = NavFacade.__new__(NavFacade)
    sent = {}
    f.drive = type(
        "_D", (), {"call": lambda self, a, p: sent.setdefault(a, p) or {"status": "ok"}}
    )()
    f._chunk_seq = 0
    f.TRAJ_MAX_WPS = 64
    f.TRAJ_MAX_LEN_M = 6.0
    f._base_xy_yaw = lambda st=None: (0.0, 0.0, 0.0)
    f._pose_src = "slam"
    # bypass everything before the triplet build: the repaired plan hands back padded rows
    monkeypatch.setattr(
        NavFacade,
        "_plan_chunk",
        lambda self, wps, *a, **k: ([[w[0], w[1], 0.0] for w in wps], {"decision": "repaired"}),
        raising=False,
    )
    import inspect

    src = inspect.getsource(NavFacade.vln_traj_execute)
    assert "had_yaw = any(len(w) > 2 for w in wps)" in src
    assert "if (had_yaw and len(wp) > 2) else None" in src


# ---- every leg after the first is its own card ---------------------------------


def _lane_loop_facade(poses, fsm_frames, verdicts):
    """The loop facade in the device's lane, with the person on the deck. `verdicts`: what the
    person does with each leg card, consumed in order: 'go' | 'deny' | None (nobody answers)."""
    import threading as _th

    f, call, calls = _loop_facade(poses, fsm_frames)
    f._lane_st = {"name": "coding_agent", "t": __import__("time").time()}
    f._go_lock = _th.Lock()
    f._pixel_proposal = {"status": "ok", "campaign": True, "state": "approved", "route": {}}
    f.LEG_GO_WAIT_S = 0.6
    answers = list(verdicts)
    orig_announce = f._announce

    def announce(kind, text, *a, **k):
        # the person reacts to the card as soon as it is announced
        if kind == "prop" and answers:
            v = answers.pop(0)
            if v == "go":
                f.dispatch("nav_campaign_go", {"approved_by": "test_human"})
            elif v == "deny":
                f._pixel_proposal = {
                    **f._pixel_proposal,
                    "state": "denied",
                    "deny_reason": "operator DECLINED: person ahead",
                }
        return orig_announce(kind, text, *a, **k)

    f._announce = announce
    return f, call, calls


def test_agent_lane_puts_the_second_leg_on_a_card_and_walks_it_on_go():
    # the FSM 'arrives' at each leg target; no SLAM grid, so the leg target is the goal itself —
    # force two legs by making the first pose read far and the second arrive
    f, call, calls = _lane_loop_facade(
        poses=[
            (0.0, 0.0, 0.79, 0.0),
            (0.0, 0.0, 0.79, 0.0),
            (1.9, 0.0, 0.79, 0.0),
            (2.0, 0.0, 0.79, 0.0),
        ],
        fsm_frames=[
            {"state": "exec", "goal": [2, 0]},
            {
                "state": "wait_target",
                "goal": None,
                "last": "exec->wait_target (abandoned (arrived))",
            },
            {"state": "exec", "goal": [2, 0]},
            {"state": "arrived", "goal": [2, 0], "last": "exec->arrived (goal reached)"},
        ],
        verdicts=["go"],
    )
    end, why = f._campaign_loop(2.0, 0.0, call, threading.Event())
    assert end == "done_arrived", (end, why)
    assert sum(1 for a, _ in calls if a == "nav_set_goal") == 2
    assert (
        f._pixel_proposal.get("leg") == 2 and f._pixel_proposal.get("approved_by") == "test_human"
    )


def test_agent_lane_ends_the_walk_when_a_leg_card_is_denied_with_the_reason():
    f, call, calls = _lane_loop_facade(
        poses=[(0.0, 0.0, 0.79, 0.0), (0.0, 0.0, 0.79, 0.0), (0.5, 0.0, 0.79, 0.0)],
        fsm_frames=[
            {"state": "exec", "goal": [5, 0]},
            {
                "state": "wait_target",
                "goal": None,
                "last": "exec->wait_target (abandoned (arrived))",
            },
        ],
        verdicts=["deny"],
    )
    end, why = f._campaign_loop(5.0, 0.0, call, threading.Event())
    assert end == "done_stopped" and "leg 2 denied" in why and "person ahead" in why
    assert sum(1 for a, _ in calls if a == "nav_set_goal") == 1


def test_agent_lane_leg_card_times_out_without_a_go():
    f, call, calls = _lane_loop_facade(
        poses=[(0.0, 0.0, 0.79, 0.0), (0.0, 0.0, 0.79, 0.0), (0.5, 0.0, 0.79, 0.0)],
        fsm_frames=[
            {"state": "exec", "goal": [5, 0]},
            {
                "state": "wait_target",
                "goal": None,
                "last": "exec->wait_target (abandoned (arrived))",
            },
        ],
        verdicts=[None],
    )
    end, why = f._campaign_loop(5.0, 0.0, call, threading.Event())
    assert end == "done_stopped" and "no GO within" in why


def test_a_silent_lane_beacon_still_puts_the_second_leg_on_a_card():
    """One mode: the lane beacon gates only the arm and jaw cards. Without it a walk still puts
    every leg after the first on its own card — there is no single-GO walk."""
    poses = [
        (0.0, 0.0, 0.79, 0.0),
        (0.0, 0.0, 0.79, 0.0),
        (1.9, 0.0, 0.79, 0.0),
        (2.0, 0.0, 0.79, 0.0),
    ]
    frames = [
        {"state": "exec", "goal": [2, 0]},
        {
            "state": "wait_target",
            "goal": None,
            "last": "exec->wait_target (abandoned (arrived))",
        },
        {"state": "exec", "goal": [2, 0]},
        {"state": "arrived", "goal": [2, 0], "last": "exec->arrived (goal reached)"},
    ]
    f, call, calls = _lane_loop_facade(poses=poses, fsm_frames=frames, verdicts=["go"])
    f._lane_st = None
    end, why = f._campaign_loop(2.0, 0.0, call, threading.Event())
    assert end == "done_arrived" and sum(1 for a, _ in calls if a == "nav_set_goal") == 2
    p = f._pixel_proposal
    assert p["leg"] == 2 and p["approved_by"] == "test_human"
    # nobody answers leg 2's card: the walk ends there, it never walks on
    f, call, calls = _lane_loop_facade(poses=poses, fsm_frames=frames, verdicts=[None])
    f._lane_st = None
    end, why = f._campaign_loop(2.0, 0.0, call, threading.Event())
    assert end == "done_stopped" and "leg 2: no GO within" in why
    assert sum(1 for a, _ in calls if a == "nav_set_goal") == 1


def test_legs_are_two_metres_whatever_the_lane(monkeypatch):
    """A card every 2 m is the walk's safety; the 4 m leg is gone."""
    import time as _time

    import capra.nav.planner.global_route as groute

    assert NavFacade.CAMPAIGN_LEG_M_AGENT == 2.0
    assert not hasattr(NavFacade, "CAMPAIGN_LEG_M") and not hasattr(NavFacade, "_leg_len_m")
    route = {
        "status": "ok",
        "waypoints": [[float(i), 0.0] for i in range(9)],
        "clearance_m": [1.0] * 9,
        "length_m": 8.0,
    }
    monkeypatch.setattr(groute, "plan_route", lambda *a, **k: route)
    for lane in (None, {"name": "coding_agent", "t": _time.time()}):
        f, call, calls = _lane_loop_facade(
            poses=[(0.0, 0.0, 0.79, 0.0)],
            fsm_frames=[
                {
                    "state": "wait_target",
                    "goal": None,
                    "last": "exec->wait_target (abandoned (arrived))",
                }
            ],
            verdicts=["deny"],
        )
        f._lane_st = lane
        f._pose_src = "slam"
        f._slam_grid = lambda: (None, None, None, None, 0.1, 40)
        end, why = f._campaign_loop(8.0, 0.0, call, threading.Event())
        goals = [q for a, q in calls if a == "nav_set_goal"]
        assert len(goals) == 1 and goals[0]["x"] == pytest.approx(2.0, abs=0.05), (lane, goals)
        assert end == "done_stopped" and "leg 2 denied" in why


def test_leg_card_carries_its_target_and_the_corridor_for_the_preview():
    import threading as _th
    import time as _time

    f = _facade()
    f._lane_st = {"name": "coding_agent", "t": _time.time()}
    f._go_lock = _th.Lock()
    f._pixel_proposal = {
        "status": "ok",
        "campaign": True,
        "state": "approved",
        "route": {"reason": "x"},
    }
    f.LEG_GO_WAIT_S = 0.3
    f._pixel_proposal["t"] = 1234.5
    ev = _th.Event()
    corridor = [(0, 0), (1.5, -0.5), (3.0, -1.0), (6, -2)]
    ok, why = f._await_leg_go(2, (3.0, -1.0), 5.0, ev, corridor=corridor)
    assert ok is False and "no GO" in why
    p = f._pixel_proposal
    # `t` is the record's IDENTITY (the agent's poll, the runner's stamp): the card keeps it and
    # gets its own clock
    assert p["t"] == 1234.5 and p["t_leg"] > 1e9 and p["leg_pending"] is False
    assert p["leg"] == 2 and p["leg_target"] == [3.0, 1.0]  # FLU (3, -1) -> agent frame (3, +1)
    assert p["route"]["waypoints"][0] == [0.0, 0.0] and p["route"]["waypoints"][-1] == [6.0, -2.0]
    assert p["x"] == 3.0 and p["y"] == 1.0 and p["range_m"] == pytest.approx(3.16, abs=0.01)


def test_a_doorway_on_the_route_is_walked_as_an_ordinary_leg(monkeypatch):
    """No automatic door pass. The doorway on the route is walked as an ordinary leg (its
    own card after the first), never a face-the-door turn plus a straight at the pelvis radius —
    that pass overshot a 1 m goal and turned the robot around."""
    import capra.nav.planner.global_route as groute

    assert not hasattr(NavFacade, "_thread_door") and not hasattr(groute, "find_gap")
    f, call, calls = _lane_loop_facade(
        poses=[
            (0.0, 0.0, 0.79, 0.0),
            (2.0, 0.0, 0.79, 0.0),
            (2.0, 0.0, 0.79, 0.0),
            (5.0, 0.0, 0.79, 0.0),
        ],
        fsm_frames=[
            {"state": "exec", "goal": [2, 0]},
            {
                "state": "wait_target",
                "goal": None,
                "last": "exec->wait_target (abandoned (arrived))",
            },
            {"state": "exec", "goal": [5, 0]},
            {"state": "arrived", "goal": [5, 0], "last": "exec->arrived (goal reached)"},
        ],
        verdicts=["go"],
    )
    f._pose_src = "slam"
    f._slam_grid = lambda: (None, None, None, None, 0.1, 40)
    # a 0.72 m doorway at 3 m: the corridor's clearance dips there
    route = {
        "status": "ok",
        "waypoints": [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
        "clearance_m": [1.0, 1.0, 1.0, 0.36, 1.0, 1.0],
        "length_m": 5.0,
    }
    monkeypatch.setattr(groute, "plan_route", lambda *a, **k: route)
    end, why = f._campaign_loop(5.0, 0.0, call, threading.Event())
    assert end == "done_arrived", (end, why)
    p = f._pixel_proposal
    assert p["leg"] == 2 and "door" not in p["route"]["reason"]
    goals = [q for a, q in calls if a == "nav_set_goal"]
    assert len(goals) == 2 and goals[0]["x"] == pytest.approx(2.0, abs=0.05)


def test_the_stall_message_speaks_the_agents_frame():
    """The 'stopped short at (x, y)' text printed the FLU y; the agent read '(7.10, -5.85)' for a
    goal at (7.0, 6.5) and spent a look checking whether it was lost."""
    src = (Path(__file__).resolve().parents[1] / "backends/g1_mujoco/nav_facade.py").read_text()
    assert "at ({px:.2f}, {-py:.2f}) after two legs of" in src
    assert "at ({px:.2f}, {py:.2f}) after two legs of" not in src
