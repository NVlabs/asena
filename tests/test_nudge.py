"""nudge: atomic motion the agent may ask for, through the gate.

The raw motion verbs are never served to the agent: they command the drive
raw. Fine alignment — "forward 25 cm, turn 30°" — comes back as a SHADOW
PROPOSAL instead: planned from stillness, clearance-checked against live
lidar, and executed only on the operator's GO, exactly like a walked leg.
A step ends facing the way it stepped (follow_path semantics); a pure turn
runs the drive's yaw job under the same gate (nav_leg turn_deg).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
from nav_facade import PROBE_OK, NavFacade  # noqa: E402


def _plan_ok(p):
    return {"status": "ok",
            "waypoints": [[p["x"], p["y"]]],
            "length_m": math.hypot(p["x"], p["y"]),
            "full_length_m": math.hypot(p["x"], p["y"]),
            "min_clearance_m": 0.5, "truncated": False, "pulled_m": 0.0}


def _facade(plan=_plan_ok):
    f = NavFacade.__new__(NavFacade)
    f._pixel_proposal = {}
    f._wait_still = lambda: None
    f._announce = lambda *a, **k: None
    f.dispatch = lambda a, p: {"status": "ok", "result": plan(p)}
    return f


# ---- the proposal ----------------------------------------------------------

def test_step_at_a_bearing_proposes_the_checked_leg():
    f = _facade()
    out = f.nudge({"turn_deg": 30.0, "forward_m": 0.25})
    assert out["result"] == "proposed"
    g = out["goal"]
    assert g["x"] == pytest.approx(0.25 * math.cos(math.radians(30)), abs=0.01)
    assert g["y"] == pytest.approx(0.25 * math.sin(math.radians(30)), abs=0.01)
    assert g["y"] > 0, "+turn must mean LEFT (body FLU, CCW)"
    assert f._pixel_proposal["src"] == "nudge"
    assert f._pixel_proposal["turn_deg"] == 30.0
    assert f._pixel_proposal["state"] == "proposed"


def test_a_blocked_step_is_refused_without_a_proposal():
    f = _facade(plan=lambda p: {"status": "blocked", "waypoints": [],
                                "length_m": 0.0, "full_length_m": 0.0,
                                "min_clearance_m": 0.0, "truncated": False,
                                "pulled_m": 0.0})
    out = f.nudge({"forward_m": 0.5})
    assert out["result"] == "reselect"
    assert "blocked" in out["reason"]
    assert f._pixel_proposal == {}


def test_pure_turn_proposes_without_a_plan():
    calls = []

    def plan(p):
        calls.append(p)
        return _plan_ok(p)
    f = _facade(plan=plan)
    out = f.nudge({"turn_deg": -45.0})
    assert out["result"] == "proposed"
    assert out["turn_deg"] == -45.0
    assert calls == [], "a standing rotation must not consult the planner"
    assert f._pixel_proposal["route"]["status"] == "turn_only"
    assert f._pixel_proposal["x"] == 0.0 and f._pixel_proposal["y"] == 0.0


def test_inputs_are_clamped_and_trivial_asks_refused():
    f = _facade()
    out = f.nudge({"forward_m": 5.0})
    assert out["goal"]["range_m"] == 1.0          # NUDGE_MAX_M
    f2 = _facade()
    out = f2.nudge({"turn_deg": 720.0})
    assert out["turn_deg"] == 180.0
    f3 = _facade()
    out = f3.nudge({})
    assert out["result"] == "reselect"


def test_a_pending_proposal_holds_the_nudge():
    f = _facade()
    f._pixel_proposal = {"state": "proposed", "t": time.time()}
    out = f.nudge({"forward_m": 0.3})
    assert out["result"] == "pending"


def test_nudge_is_on_the_agent_port_allowlist():
    assert "nudge" in PROBE_OK


# ---- pure-turn execution (nav_leg turn_deg) ---------------------------------

class _TurnDrive:
    def __init__(self):
        self.calls = []
        self._polls = 0

    def call(self, action, params):
        self.calls.append((action, params))
        return {"status": "ok"}

    def state(self):
        # first poll: job active (armed); afterwards: settled
        self._polls += 1
        return {"status": "ok", "job_active": self._polls <= 1}


def test_nav_leg_runs_the_yaw_job_and_stamps_it():
    import collections
    f = NavFacade.__new__(NavFacade)
    f.drive = _TurnDrive()
    f._wait_still = lambda: 0.0
    f._guard_events = collections.deque(maxlen=16)
    f._pixel_proposal = {"state": "proposed", "src": "nudge",
                         "turn_deg": 30.0, "t": time.time()}
    out = f.dispatch("nav_leg", {"x": 0.0, "y": 0.0, "turn_deg": 30.0,
                                 "execute": True, "stamp": True})
    assert out["status"] == "ok"
    assert out["execute"]["status"] == "ok"
    assert ("turn_by", {"degrees": 30.0}) in f.drive.calls
    deadline = time.time() + 3.0
    while time.time() < deadline \
            and f._pixel_proposal.get("state") != "done_arrived":
        time.sleep(0.05)
    assert f._pixel_proposal["state"] == "done_arrived"
    assert "turned +30°" in f._pixel_proposal["outcome"]


def test_a_walked_nudge_needs_no_turn_branch():
    """turn+step collapses into ONE leg: walking to the bearing point ends
    facing that way, so nav_leg's ordinary path handles it untouched."""
    import collections
    f = NavFacade.__new__(NavFacade)
    f.drive = _TurnDrive()
    f._wait_still = lambda: 0.0
    f._guard_events = collections.deque(maxlen=16)
    f._pixel_proposal = {}
    seen = []
    orig = NavFacade.dispatch

    def spy(self, action, params):
        seen.append(action)
        if action == "nav_plan_goal":
            return {"status": "ok", "result": _plan_ok(params)}
        return orig(self, action, params)
    f.dispatch = spy.__get__(f)
    f.vln_traj_execute = lambda params: (seen.append("vln_traj_execute"), {"status": "ok"})[1]
    out = f.dispatch("nav_leg", {"x": 0.22, "y": 0.13, "turn_deg": 30.0,
                                 "execute": True})
    assert out["status"] == "ok"
    assert "vln_traj_execute" in seen, "the step must ride the lidar-clipped path"
    assert not any(c[0] == "turn_by" for c in f.drive.calls)


# ---- the deck forwards the angle --------------------------------------------

def test_deck_passes_turn_deg_through_the_go_button():
    deck = (Path(__file__).resolve().parents[1]
            / "capra/web/static/g1_agent_deck.html").read_text()
    i = deck.index("async function go()")
    body = deck[i:deck.index("\n}", i)]
    assert "turn_deg: p.turn_deg || 0" in body


def test_a_tiny_step_is_refused_with_the_floor_named():
    """The agent asked for ~0.1 m nudges — below the gait's clean step the
    robot just rocks in place. Refused with the floor in the message so the
    model learns the practical range."""
    f = _facade()
    out = f.nudge({"forward_m": 0.1})
    assert out["result"] == "reselect"
    assert "0.25" in out["reason"]
    assert f._pixel_proposal == {}
    # a tiny step riding a turn is the same non-step
    f2 = _facade()
    assert f2.nudge({"turn_deg": 30, "forward_m": 0.1})["result"] == "reselect"
    # sub-noise forward (<0.05) still reads as PURE TURN, not a step
    f3 = _facade()
    assert f3.nudge({"turn_deg": 30, "forward_m": 0.02})["result"] == "proposed"


def test_travel_guard_reads_the_drive_odometer():
    """task_complete's travel guard reads facade path_length — which only
    counted wait=True paths while one-shot legs run wait=False, so finished
    missions read 0.0 m and success was rejected at the finish line. The
    facade now reports the DRIVE's odometer when it publishes one."""
    f = NavFacade.__new__(NavFacade)
    f._path_total = 0.0
    f._slam_fresh = lambda: None

    class _D:
        def state(self):
            return {"status": "ok", "path_length": 31.7,
                    "odom": {"position": [0.0, 0.0, 0.79], "yaw": 0.0}}
    f.drive = _D()
    assert f.get_state()["path_length"] == 31.7

    class _D2:
        def state(self):
            return {"status": "ok",
                    "odom": {"position": [0.0, 0.0, 0.79], "yaw": 0.0}}
    f.drive = _D2()
    f._path_total = 4.2
    assert f.get_state()["path_length"] == 4.2
