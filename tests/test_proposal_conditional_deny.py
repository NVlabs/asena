"""A conditional withdraw: a GO that landed first wins.

pixel_proposal_respond's deny may carry expect_state. A caller that read the card as 'proposed'
and then denies it must not relabel a card the person approved in between — the robot is
already walking it.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_the_facade_refuses_a_deny_when_the_state_moved_on():
    sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
    nav_facade = importlib.import_module("nav_facade")
    f = nav_facade.NavFacade.__new__(nav_facade.NavFacade)
    f._pixel_proposal = {"state": "approved", "t": 1000.0, "approved_by": "deck_human"}
    r = f.dispatch("pixel_proposal_respond", {"decision": "deny", "expect_state": "proposed"})
    assert r["status"] == "error" and r["error"] == "state_changed"
    assert f._pixel_proposal["state"] == "approved", "a walking robot is never relabelled"
    f._pixel_proposal = {"state": "proposed", "t": 1001.0}
    ok = f.dispatch("pixel_proposal_respond", {"decision": "deny", "expect_state": "proposed",
                                               "denied_by": "agent_deck_human"})
    assert ok["status"] == "ok" and f._pixel_proposal["state"] == "denied"
    # the deck's DISMISS carries no expectation and still works
    f._pixel_proposal = {"state": "approved", "t": 1002.0}
    assert f.dispatch("pixel_proposal_respond", {"decision": "deny"})["status"] == "ok"
