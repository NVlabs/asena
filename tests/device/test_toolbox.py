"""Toolbox contracts: fake backends, real behavior pins.

Each test guards a review finding: verbatim refusal passthrough, the
propose-never-GO rule, the proposal wait loop's outcomes (arrived, denied,
superseded, no answer), who resolved a card, speech deadlines, and the
halt announcement that rides decorated replies.
"""

from __future__ import annotations

import os
import sys

from asena.device.tools import Toolbox

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402


def make_box(tmp_path=None, **endpoint_replies):
    probe = FakeEndpoint(
        endpoint_replies.get("probe")
        or {
            "get_state": {
                "status": "ok",
                "map_pose": {"position": [1.0, 0.0], "heading_deg": 0.0},
                "soc": 80,
            }
        }
    )
    main = FakeEndpoint(endpoint_replies.get("main"))
    return Toolbox(probe, main, FakeEvents())


# ---- verbatim refusals -------------------------------------------------------


async def test_backend_refusals_pass_through_verbatim():
    box = make_box(
        main={
            "pano": {
                "status": "error",
                "message": "rgb360 frame is 4.2s old (max 1.0s) — refusing to plan "
                "from a stale view",
            }
        }
    )
    out = await box.pano()
    assert "refusing to plan from a stale view" in out, (
        "the honest-feedback substrate: refusal prose is NEVER paraphrased"
    )


# ---- locomotion: propose, never GO ---------------------------------------------


async def test_goto_proposes_and_reads_the_outcome_never_sending_go():
    box = make_box(
        probe={
            "nav_campaign": {"result": "proposed", "campaign": True},
            "pixel_proposal": [
                {"status": "ok", "proposal": {"t": 5.0, "state": "approved"}},
                {
                    "status": "ok",
                    "proposal": {
                        "t": 5.0,
                        "state": "done_arrived",
                        "outcome": "walked 12.3 m — at the goal coordinate.",
                    },
                },
            ],
            "get_state": {"status": "ok"},
        }
    )
    out = await box.goto(12.0, -3.0)
    assert out.startswith("ARRIVED") and "12.3 m" in out
    sent = [a for a, _ in box.probe.calls] + [a for a, _ in box.main.calls]
    for verb in ("nav_campaign_go", "nav_leg", "nav_set_goal", "nav_tick"):
        assert verb not in sent, f"the device layer must NEVER send {verb}"


async def test_a_denial_reason_reaches_the_caller():
    box = make_box(
        probe={
            "nudge": {"result": "proposed"},
            "pixel_proposal": {
                "status": "ok",
                "proposal": {
                    "t": 6.0,
                    "state": "denied",
                    "deny_reason": "denied on the deck: the step is blocked — "
                    "clearance 0.11 m",
                },
            },
        }
    )
    out = await box.nudge(forward_m=0.5)
    assert out.startswith("DENIED") and "clearance 0.11 m" in out, (
        "the agent re-plans FROM THE REASON — it must arrive verbatim"
    )


async def test_reselect_refusals_return_immediately():
    box = make_box(
        probe={
            "nav_campaign": {
                "result": "reselect",
                "reason": "the goal coordinate lands ON a wall — ranging error does "
                "this to sightings. Approach VISUALLY",
            }
        }
    )
    out = await box.goto(1.0, 1.0)
    assert out.startswith("RESELECT") and "Approach VISUALLY" in out
    assert len(box.probe.calls) == 1, "no poll loop after a refusal"


async def test_halt_uses_the_composite_stop():
    box = make_box(main={"nav_halt": {"status": "ok", "did": ["campaign", "fsm", "drive_stop"]}})
    out = await box.halt()
    assert "drive_stop" in out
    assert box.main.calls[0][0] == "nav_halt"


# ---- the proposal wait loop -------------------------------------------------------


async def test_a_transient_poll_error_is_not_superseded():
    """A single failed poll mid-walk was read as 'the
    timestamp changed' and reported SUPERSEDED while the robot was still
    walking — and a failure on the FIRST poll latched t_prop=None so every
    later poll looked superseded. Errors are retried now."""
    box = make_box(
        probe={
            "nav_campaign": {"result": "proposed", "campaign": True},
            "pixel_proposal": [
                {"status": "error", "message": "facade busy"},  # transient
                {"status": "ok", "proposal": {"t": 5.0, "state": "approved"}},
                {"status": "error", "message": "facade busy"},  # another
                {
                    "status": "ok",
                    "proposal": {"t": 5.0, "state": "done_arrived", "outcome": "walked 8.0 m"},
                },
            ],
            "get_state": {"status": "ok"},
        }
    )
    out = await box.goto(3.0, 3.0)
    assert out.startswith("ARRIVED"), out
    assert "SUPERSEDED" not in out


async def test_a_genuinely_new_proposal_is_still_superseded():
    box = make_box(
        probe={
            "nudge": {"result": "proposed"},
            "pixel_proposal": [
                {"status": "ok", "proposal": {"t": 5.0, "state": "approved"}},
                {"status": "ok", "proposal": {"t": 9.0, "state": "proposed"}},
            ],
        }
    )
    out = await box.nudge(forward_m=0.5)
    assert out.startswith("SUPERSEDED")


async def test_a_resolved_proposal_records_who_answered_it(tmp_path):
    """The deck's record of each card's answer: the tool, the verdict and WHO gave it. The event
    carries no clear/not-clear judgment of the route — every card waits on a person's GO."""
    import asena.device.tools as dt

    box = make_box(tmp_path)
    seq = [
        {"status": "ok", "result": "proposed"},
        {
            "status": "ok",
            "proposal": {"t": 1.0, "state": "proposed", "route": {"status": "blocked"}},
        },
        {
            "status": "ok",
            "proposal": {
                "t": 1.0,
                "state": "done_arrived",
                "route": {"status": "blocked"},
                "approved_by": "human",
                "outcome": "at goal",
            },
        },
    ]

    async def fake_acall(action, params=None, rcv_ms=None):
        return seq.pop(0) if seq else seq[-1]

    box.probe.acall = fake_acall
    orig_sleep = dt.asyncio.sleep if hasattr(dt, "asyncio") else None
    out = await box._propose_and_wait("nudge", {}, "nudge", wait_s=5.0)
    assert "ARRIVED" in out
    ev = [e for e in box.events.events if e["kind"] == "proposal_resolved"][-1]
    assert ev["tool"] == "nudge" and ev["verdict"] == "go" and ev["by"] == "human"
    assert "clear" not in ev, "no clear/not-clear field: the person's GO is the record"
    assert orig_sleep is None or True


async def test_say_scales_its_deadline_and_reports_truncation(tmp_path):
    """Proposal 0010: a ~330-char line blocked past the fixed 12 s
    deadline and returned 'Resource temporarily unavailable' — an IPC
    error for what was really 'you asked for 20 seconds of speech'. The
    agent spent a turn testing whether its socket was broken."""
    box = make_box(tmp_path)
    seen = {}

    async def fake(action, params=None, rcv_ms=None):
        seen["rcv_ms"] = rcv_ms
        seen["chars"] = len(params["text"])
        return {"status": "ok"}

    box.main.acall = fake
    short = await box.say("brief")
    assert short.startswith("said") and seen["rcv_ms"] < 10000

    long_txt = "x" * 400
    out = await box.say(long_txt)
    assert seen["chars"] == box.SAY_MAX_CHARS
    assert seen["rcv_ms"] > 25000, "the deadline must follow the text"
    assert "NOT spoken" in out, "silent truncation is a lie about what was said"


async def test_a_human_halt_reaches_the_operator_once_via_decorations(tmp_path):
    """USER QUESTION: 'if pressed halt would the claude code
    also know?' Mid-goto the wait loop reports it; BETWEEN calls nothing
    did — the operator would discover the halt by noticing the robot
    stopped moving. get_state now carries last_halt and the decoration
    announces it ONCE (push, like watch hits), never for the operator's
    own halt()."""
    import time as _t

    box = make_box(
        tmp_path,
        probe={
            "get_state": {
                "status": "ok",
                "soc": 80,
                "map_pose": {"position": [0.0, 0.0], "heading_deg": 0.0},
                # recent on purpose: stale halts are age-capped (a device restart
                # must not re-announce a previous session's halt)
                "last_halt": {"t": _t.time() - 5.0, "why": "HALT pressed on the deck"},
            }
        },
    )
    d1 = await box._decorations()
    assert "HALTED" in d1 and "HALT pressed on the deck" in d1
    assert "reassess" in d1
    d2 = await box._decorations()
    assert "HALTED" not in d2, "announced once, not on every reply forever"


async def test_the_operators_own_halt_does_not_announce_itself(tmp_path):
    box = make_box(
        tmp_path,
        probe={
            "get_state": {
                "status": "ok",
                "soc": 80,
                "map_pose": {"position": [0.0, 0.0], "heading_deg": 0.0},
                "last_halt": {"t": 99.0e9, "why": "device halt()"},
            }
        },
        main={"nav_halt": {"status": "ok", "did": ["campaign", "drive_stop"]}},
    )
    out = await box.halt()
    assert out.startswith("halted")
    d = await box._decorations()
    assert "HALTED" not in d, "the agent's own stop is not news; the decoration is for the button"


# ---- two clocks on a motion call: an unanswered card vs an approved walk ---------


async def test_an_unanswered_card_returns_no_answer_but_an_approved_walk_keeps_the_call_open():
    """The tool's return is the agent's outcome channel. A card nobody answers within wait_s comes
    back as NO ANSWER (the agent can ask); a walk the person approved keeps the call open until it
    ends, however long the legs take — 'STILL RUNNING after 180 s' mid-walk sent the Codex agent
    polling state() and reading platform code to learn what happened to its own request."""
    box = make_box(
        probe={
            "nav_campaign": {"result": "proposed", "campaign": True},
            "pixel_proposal": [
                {"status": "ok", "proposal": {"t": 5.0, "state": "proposed"}},
                {"status": "ok", "proposal": {"t": 5.0, "state": "proposed"}},
            ],
            "get_state": {"status": "ok"},
        }
    )
    out = await box._propose_and_wait("nav_campaign", {"x": 1, "y": 0}, "goto", wait_s=0.0)
    assert out.startswith("NO ANSWER"), out
    # approved (walking), then a leg card of the running walk, then arrival — none of it is
    # 'no answer', even with a zero answer budget
    box = make_box(
        probe={
            "nav_campaign": {"result": "proposed", "campaign": True},
            "pixel_proposal": [
                {"status": "ok", "proposal": {"t": 5.0, "state": "approved"}},
                {
                    "status": "ok",
                    "proposal": {"t": 5.0, "state": "proposed", "leg_pending": True, "leg": 2},
                },
                {"status": "ok", "proposal": {"t": 5.0, "state": "approved"}},
                {
                    "status": "ok",
                    "proposal": {
                        "t": 5.0,
                        "state": "done_arrived",
                        "outcome": "walked 4.1 m — at the goal coordinate.",
                    },
                },
            ],
            "get_state": {"status": "ok"},
        }
    )
    out = await box._propose_and_wait("nav_campaign", {"x": 4, "y": 0}, "goto", wait_s=0.0)
    assert out.startswith("ARRIVED") and "4.1 m" in out, out
