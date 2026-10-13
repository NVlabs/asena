"""The corridor keeps room from walls, and a leg never ends inside a doorway
(a long narrow passage may hold a leg's end). There is no automatic door pass: the local
planner walks a doorway like any corridor."""

from __future__ import annotations

import numpy as np

from capra.nav.planner import global_route as gr_mod
from capra.nav.planner.global_route import (
    leg_target,
    leg_target_clear,
    plan_route,
)

REPO_FACADE = (
    __import__("pathlib").Path(__file__).resolve().parents[1] / "backends/g1_mujoco/nav_facade.py"
)


def _doorway(n=160, res=0.1, half=8.0, door_w=1.4, door_y=0.0):
    """A wall at x=0 with a `door_w` opening centred on door_y; everything seen."""
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    ht = np.zeros((n, n), np.int32)
    wi = int((0.0 + half) / res)
    hits[wi : wi + 2, :] = 40
    ht[wi : wi + 2, :] = 20
    j0 = int((door_y - door_w / 2 + half) / res)
    j1 = int((door_y + door_w / 2 + half) / res)
    hits[wi : wi + 2, j0:j1] = 0
    ht[wi : wi + 2, j0:j1] = 0
    return hits, seen, ht


def _door_clearance(r: dict) -> float:
    """clearance of the corridor waypoint nearest the wall line x=0"""
    k = min(range(len(r["waypoints"])), key=lambda i: abs(r["waypoints"][i][0]))
    return r["clearance_m"][k]


def test_the_corridor_passes_a_door_near_its_middle_not_the_jamb(monkeypatch):
    hits, seen, ht = _doorway(door_w=1.4)
    # start well off the door's axis, goal on the far side also off-axis: the
    # shortest line cuts the jamb
    start, goal = (-4.0, -2.5), (4.0, 2.5)
    monkeypatch.setattr(gr_mod, "CLEAR_W", 0.0)
    before = plan_route(hits, seen, 0.1, 8.0, start, goal, height_dm=ht)
    monkeypatch.setattr(gr_mod, "CLEAR_W", 3.0)
    after = plan_route(hits, seen, 0.1, 8.0, start, goal, height_dm=ht)
    assert before["status"] == after["status"] == "ok"
    assert "clearance_m" in after and len(after["clearance_m"]) == len(after["waypoints"])
    cb, ca = _door_clearance(before), _door_clearance(after)
    assert cb < 0.55, f"the length-only corridor shaves the jamb: {cb:.2f} m"
    assert ca >= 0.6, f"the clearance-weighted corridor takes the middle: {ca:.2f} m"
    assert after["length_m"] < before["length_m"] * 1.25, "and pays little length for it"


def test_a_leg_never_ends_inside_a_gap():
    wps = [[float(x), 0.0] for x in range(0, 8)]
    clr = [1.5, 1.4, 1.2, 0.36, 0.34, 0.37, 1.3, 1.5]
    assert leg_target(wps, 4.0) == (4.0, 0.0), "the nominal target sits IN the door"
    assert leg_target_clear(wps, clr, 4.0) == (6.0, 0.0), "moved beyond the door"
    assert leg_target_clear(wps, clr, 3.0) == (2.0, 0.0), "3 m lands at the jamb: stop before"
    assert leg_target_clear(wps, None, 4.0) == (4.0, 0.0), "no clearance list: old rule"
    assert leg_target_clear(wps, clr, 1.0) == (1.0, 0.0), "roomy target untouched"


# ---- a door is a SHORT narrowing; a long tight run is a passage ------------------------


def _aisle():
    """A 0.6 m-spaced corridor: roomy for 1.2 m, then a 0.72 m-wide cubicle aisle for 4.8 m."""
    wps = [[i * 0.6, 0.0] for i in range(14)]
    clr = [1.0, 1.0] + [0.36] * 9 + [1.0, 1.0, 1.0]
    return wps, clr


def test_a_leg_may_end_inside_a_passage_but_not_in_a_doorway():
    from capra.nav.planner.global_route import leg_target, leg_target_clear

    wps, clr = _aisle()
    # the nominal 4 m target sits inside the aisle: a doorway rule would pull it back to the
    # mouth (1.2 m) — and every leg after it too, stalling the walk
    assert leg_target_clear(wps, clr, 4.0) == (0.6, 0.0)
    assert leg_target_clear(wps, clr, 4.0, max_run_m=1.5) == leg_target(wps, 4.0), (
        "a passage: end the leg in it"
    )
    door = [1.0] * 14
    door[6] = 0.36
    door[7] = 0.38
    assert leg_target_clear(wps, door, 4.0, max_run_m=1.5) == (4.8, 0.0), "a doorway: end beyond it"


def test_the_campaign_hands_the_passage_rule_to_its_leg_target():
    src = REPO_FACADE.read_text()
    assert "DOOR_MAX_RUN_M = 1.5" in src
    assert src.count("max_run_m=self.DOOR_MAX_RUN_M") == 1  # the one leg_target_clear call
    assert "def _thread_door" not in src and "find_gap" not in src, "no automatic door pass"


def test_a_leg_that_reaches_the_goal_ends_at_the_goal_even_beside_a_wall():
    """The goal sat 0.5 m from a wall; the doorway rule pulled the leg
    target back to the last roomy waypoint — the robot's own spot — and the walk ended in 0.1 m
    stubs, "0.65 m short". The goal is where the agent asked to stop; the card is the judgment."""
    from capra.nav.planner.global_route import leg_target_clear

    wps = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.7, 0.0]]
    clr = [1.0, 1.0, 0.8, 0.5]  # the goal cell is tight (0.5 < LEG_END_CLEAR_M)
    assert leg_target_clear(wps, clr, 6.0) == (2.7, 0.0), "the leg reaches the goal: stop there"
    # a tight spot MID-corridor is still avoided
    wps2 = [[float(i), 0.0] for i in range(9)]
    clr2 = [1.0] * 9
    clr2[4] = 0.4
    assert leg_target_clear(wps2, clr2, 4.0) == (5.0, 0.0)
