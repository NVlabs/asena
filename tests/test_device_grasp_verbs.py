"""The device's side of a grasp: the agent's grasp verbs ride the
raw arm only. The surface first — gripper() is a lane tool (GRIP_TOOLS) listed only where a
right gripper wire is configured: listed while its service is down and refusing then, the head
tools' rule; a left wire alone serves nothing (v1 serves the right jaws only) — and the
device's bounds are the facade's, with the join between arm stages held tighter than the belt.
Then gripper() itself: its refusals before any card (the plan's texts, in order, the reflection
gate's verbatim), the nav_gripper proposal through _propose_and_wait, the facade's outcome with
the service's own reading appended ('telemetry: …'), the device_result record. Then
upper_body(stages=): each stage checked from the previous arm stage's end (the join tighter than
the belt), the grasp line on the arm stage before the first close, the chain on the wire in the
facade's shape, the stage cards followed through stage_pending to a result with one block per
stage that played, the record file's stages. The batch's later steps extend this file:
nudge(sideways_m), state()'s gripper line and the once-each decorations, the reflection gates, the
runners' MOTION_TOOLS and the Codex text.

Harness: tests/device/test_head_look.py's lane test (build_toolbox + tool_names over a
DeviceConfig: no socket is opened, no drive and no model is needed); tests/device/test_toolbox.py's
make_box (a fake probe scripted per action — a pixel_proposal LIST is consumed poll by poll, the
card's life) with a WireTap fed by hand, the gripper service's frames as it publishes them. The
stage tests that validate arms need mujoco and the Menagerie model (--with mujoco; skipped
without); the stage-card test runs plain with validate stubbed, the model being no part of it.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))
sys.path.insert(0, str(REPO / "tests/device"))

from asena.device import tools as dt  # noqa: E402
from asena.device import upper_body as ub  # noqa: E402
from asena.device.config import DeviceConfig  # noqa: E402
from asena.device.server import build_toolbox, tool_names  # noqa: E402
from asena.device.tap import WireTap  # noqa: E402
from asena.device.tools import GRIP_TOOLS, HEAD_TOOLS, LANE_TOOLS, TWIN_TOOLS, Toolbox  # noqa: E402

#: the config's default wires (asena/device/config.py): both sides configured, the right service
#: the one that runs in v1
RIGHT_WIRE = "tcp://127.0.0.1:5576"
LEFT_WIRE = "tcp://127.0.0.1:5578"


def _served(**kw) -> set:
    return set(tool_names(build_toolbox(DeviceConfig(events_pub="", **kw))))


# ---- the lane ---------------------------------------------------------------------------------


def test_gripper_rides_the_rawnav_lane_only_with_a_right_gripper_wire():
    assert GRIP_TOOLS == {"gripper"} and GRIP_TOOLS <= LANE_TOOLS
    assert asyncio.iscoroutinefunction(getattr(Toolbox, "gripper", None))  # a tool of the box
    assert len(_served(toolset="raw")) == 17  # +3
    with pytest.raises(ValueError):  # the raw toolset is the only one served
        _served(toolset="full")
    raw = _served(toolset="raw")
    assert GRIP_TOOLS <= raw and HEAD_TOOLS <= raw
    # no OAK wire: the head tools go, the gripper stays
    no_oak = _served(toolset="raw", oak_wire="")
    assert len(no_oak) == 12 and GRIP_TOOLS <= no_oak and not no_oak & HEAD_TOOLS
    # no gripper wire at all: no gripper tool, rather than one that could never answer, and no
    # grasp lane; either side's wire serves both
    from asena.device.tools import GRASP_TOOLS

    for wires in ((("right", ""),), (), {"right": "", "left": ""}):
        served = _served(toolset="raw", gripper_wires=wires)
        assert served == raw - GRIP_TOOLS - GRASP_TOOLS, wires
    for wires in ((("left", LEFT_WIRE),), {"right": "", "left": LEFT_WIRE}, {"right": RIGHT_WIRE}):
        assert _served(toolset="raw", gripper_wires=wires) == raw, wires
    # the twin lane adds its own and the gripper stays; the twin rehearses arms, it has no jaws
    twin = _served(toolset="raw", twin_drive="tcp://127.0.0.1:1", twin_socket="ipc:///tmp/x")
    assert twin == raw | TWIN_TOOLS and len(twin) == 17 + len(TWIN_TOOLS) == 26
    assert not any("grip" in name for name in TWIN_TOOLS)


def test_the_grasp_verbs_name_no_tool_the_rawnav_arm_withholds():
    """The MCP schema is the docstring and the returns are the source: neither may name a tool
    the device does not serve (tests/device/test_no_tool_name_leaks.py's rule and list):
    gripper(), upper_body() with its chain and the argument helpers whose words both return."""
    leaks = importlib.import_module("test_no_tool_name_leaks")
    withheld = set(leaks.NEVER_NAME) - _served(toolset="raw")
    for surface, text in (
        ("gripper's docstring", inspect.getdoc(Toolbox.gripper) or ""),
        ("gripper's source", inspect.getsource(Toolbox.gripper)),
        ("upper_body's docstring", inspect.getdoc(Toolbox.upper_body) or ""),
        ("upper_body's source", inspect.getsource(Toolbox.upper_body)),
        ("the one-motion run's source", inspect.getsource(Toolbox._upper_body_one)),
        ("the chain's source", inspect.getsource(Toolbox._upper_body_chain)),
        (
            "the argument helpers",
            inspect.getsource(dt._grip_args) + inspect.getsource(dt._stage_args),
        ),
        ("the carry refusal", inspect.getsource(dt._carry_refused)),
    ):
        hits = leaks._hits(text, withheld)
        assert not hits, f"{surface} names withheld tool(s) {hits}"


# ---- the bounds -------------------------------------------------------------------------------


def test_the_device_bounds_are_the_facades_and_the_join_is_tighter_than_the_belt():
    """The device refuses before it proposes, with the facade's own numbers — a stage count, a
    gripper side or action, a sidestep the facade would refuse never reaches a card. The join
    between arm stages is the one number the device holds TIGHTER: the facade's belt is the
    drive's UB_START_TOL (what gates a splice over the kept pose), but the drive seeds the next
    job from row 0 and slews at 2.5 rad/s, so a 0.3 rad join snaps the arm ~0.12 s with the bag
    in the jaws."""
    NF = importlib.import_module("nav_facade").NavFacade
    assert dt.STAGES_MAX == NF.STAGE_MAX == 6
    assert dt.GRIPPER_SIDES_SERVED == NF.GRIPPER_SIDES == ("right", "left")
    assert dt.GRIPPER_ACTIONS == NF.GRIPPER_ACTIONS == ("open", "close", "release")
    assert (dt.SIDESTEP_MIN_M, dt.SIDESTEP_MAX_M) == (NF.SIDESTEP_MIN_M, NF.SIDESTEP_MAX_M)
    assert (dt.SIDESTEP_MIN_M, dt.SIDESTEP_MAX_M) == (0.12, 0.30)
    assert dt.STAGE_JOIN_TOL_RAD == 0.02 < ub.START_TOL_RAD == NF.STAGE_JOIN_TOL_RAD == 0.3
    # the carry's reach ahead: the planner's own radius, mirrored
    # from asena/nav/map/footprint.py the way the facade imports it
    fp = importlib.import_module("asena.nav.map.footprint")
    nf = importlib.import_module("nav_facade")
    assert dt.CARRY_FORWARD_MAX_M == nf.AGENT_RADIUS_M == fp.AGENT_RADIUS_M == 0.35
    # a width the device lets through is one the service accepts: its open bounds with the
    # shipped priors are the closed-at-hold width + 1 to the stroke - 1 (gripper_core, 3..91.5)
    gc = importlib.import_module("gripper_core")
    lo, hi = dt.GRIPPER_WIDTH_MM
    assert (lo, hi) == (3.0, 91.0)
    assert gc.W_CLOSED_PRIOR_MM + 1.0 <= lo < hi <= gc.W_STROKE_PRIOR_MM - 1.0


# ---- gripper(): the refusals before any card, the card, the telemetry line --------------------

#: the facade's outcome for a close that held — nav_facade._grip_line off the drive's snapshot
#: (tests/test_facade_grasp_chain.py pins it) — and its refusal for jaws not homed
HOLDING_LINE = "HOLDING right 36 mm at 0.50 Nm (holding 36 mm at 0.50 Nm (expected ~36 mm))"
NOT_HOMED = (
    "the right gripper is not homed — the person homes it each session (just groot-gripper home)"
)
#: the device's refusals, the plan's texts
SIDE_TEXT = "REFUSED: side must be 'right' or 'left'"
ACTION_TEXT = (
    "REFUSED: action must be 'open' (to width_mm, default fully open), 'close' (squeeze until the "
    "jaws stop, then hold) or 'release' (open fully from a hold)"
)
RELEASE_WIDTH_TEXT = (
    "REFUSED: width_mm is read with open (the width to move to) and close (the width you expect "
    "the object to stop at); release opens fully"
)
BOUNDS_TEXT = (
    "REFUSED: width_mm must be 3..91 mm (the jaws' travel; the service refuses outside it)"
)
NOT_RUNNING = (
    "REFUSED: the right gripper service is not running (no reading on its wire within 2 s): ask "
    "the person to start it"
)
NO_TAP = (
    "REFUSED: this device server taps no sensor wires, so the right gripper's reading cannot be "
    "checked — ask the person"
)
SILENT_SINCE = (
    "\ntelemetry: no reading from the right gripper within 2 s — its service stopped publishing "
    "after the card"
)


def _grip_frame(tap, state="READY", width_mm=84.0, reason="", hold_nm=0.5, t_wall=None) -> None:
    """One telemetry frame as the right gripper's service publishes it (gripper_core.snapshot): TWO parts, keyed by its side on the tap, stamped t_wall on this computer's clock."""
    snap = {
        "side": "right",
        "state": state,
        "reason": reason,
        "enabled": True,
        "homed": width_mm is not None,
        "frozen": False,
        "allow_motion": True,
        "width_mm": width_mm,
        "held_width_mm": width_mm if state == "HOLDING" else None,
        "expect_mm": None,
        "force_est_n": None,
        "hold_nm": hold_nm,
        "fault": None,
        "instance": "i1",
        "t_wall": time.time() if t_wall is None else t_wall,
    }
    tap.offer([b"gripper", json.dumps(snap).encode()], now=time.time(), suffix="right")


def _grip_box(**probe):
    """test_toolbox's box — fake probe/main, no tap — with the probe scripted."""
    return importlib.import_module("test_toolbox").make_box(probe=probe)


async def _with_service(box, jaws, **kw) -> str:
    """gripper(**kw) while the right gripper's service publishes on the tap: one frame before the
    call (the pre-check reads it), then one every 0.1 s, each as `jaws()` says — (state,
    width_mm, reason)."""

    def frame() -> None:
        state, width_mm, reason = jaws()
        _grip_frame(box.tap, state, width_mm, reason)

    async def publish() -> None:
        while True:
            await asyncio.sleep(0.1)
            frame()

    frame()
    task = asyncio.create_task(publish())
    try:
        return await box.gripper(**kw)
    finally:
        task.cancel()


def _card(state: str, reason: str, **more) -> dict:
    """One pixel_proposal poll of the standalone jaw card (nav_gripper's record shape)."""
    prop = {
        "status": "ok",
        "x": 0.0,
        "y": 0.0,
        "range_m": 0.0,
        "turn_deg": 0.0,
        "src": "gripper",
        "route": {"status": "gripper", "reason": reason, "waypoints": [], "length_m": 0.0},
        "t": 7.0,
        "state": state,
        **more,
    }
    return {"status": "ok", "proposal": prop}


async def test_gripper_refuses_bad_arguments_before_any_card():
    """Nothing here reaches the facade — no nav_gripper, no poll. Each text is the plan's, in
    the plan's order: the reflection gate (_phase_block's words verbatim), the side, the action,
    a width where none is read, a width the service would refuse, then the wire (no reading, a
    stale one, one without a stamp), and a device server without a tap at all."""
    box = _grip_box(nav_gripper={"result": "proposed"})
    box.phase = "reflection"
    out = await box.gripper()
    assert (
        out
        == box._phase_block()
        == "REFUSED: reflection phase — motion disabled. Write your notes; motion returns with "
        "the next mission."
    )
    box.phase = "idle"
    box.tap = WireTap(None, None)
    _grip_frame(box.tap)  # a fresh READY reading: below, only the arguments refuse
    cases = [
        ({"side": "up"}, SIDE_TEXT),
        ({"side": "up", "action": "squeeze"}, SIDE_TEXT),  # the side before the action
        ({"side": None}, SIDE_TEXT),
        ({"action": "squeeze"}, ACTION_TEXT),
        ({"action": None}, ACTION_TEXT),
        ({"action": "release", "width_mm": 80.0}, RELEASE_WIDTH_TEXT),
        ({"action": "release", "width_mm": 500.0}, RELEASE_WIDTH_TEXT),  # before the bounds
        ({"action": "open", "width_mm": 2.0}, BOUNDS_TEXT),
        ({"action": "open", "width_mm": 92.0}, BOUNDS_TEXT),
        ({"action": "close", "width_mm": float("nan")}, BOUNDS_TEXT),
        ({"action": "close", "width_mm": True}, BOUNDS_TEXT),  # a bool is not a width
        ({"action": "open", "width_mm": "36"}, BOUNDS_TEXT),  # nor a text that reads as one
    ]
    for kw, says in cases:
        assert await box.gripper(**kw) == says, kw
    # the wire: no reading; a reading whose own stamp is beyond HEAD_JAW_TOL_S (the service fell
    # silent, the tap keeps its last frame); a reading without a usable stamp
    box.tap = WireTap(None, None)
    assert await box.gripper() == NOT_RUNNING
    _grip_frame(box.tap, t_wall=time.time() - 5.0)
    assert await box.gripper(action="open") == NOT_RUNNING
    box.tap.offer(
        [b"gripper", json.dumps({"side": "right", "state": "READY"}).encode()], suffix="right"
    )
    assert await box.gripper(action="release") == NOT_RUNNING
    assert f"{dt.HEAD_JAW_TOL_S:g} s" in NOT_RUNNING  # the wire's tolerance, not a keep cap
    box.tap = None
    assert await box.gripper() == NO_TAP
    assert box.probe.calls == [], "a refusal proposes nothing and polls nothing"
    refused = [
        e for e in box.events.events if e["kind"] == "device_result" and e["tool"] == "gripper"
    ]
    # every refusal is on the record with its words, the side and the action; the reflection
    # gate records nothing, as no motion tool's does
    assert len(refused) == len(cases) + 4
    assert all(e["ok"] is False and e["refused"] and e["side"] and e["action"] for e in refused)
    assert refused[0]["refused"] == SIDE_TEXT[len("REFUSED: ") :]
    assert refused[-1] == {**refused[-1], "refused": NO_TAP[len("REFUSED: ") :], "side": "right"}


async def test_gripper_proposes_nav_gripper_and_returns_the_outcome_with_the_telemetry_line():
    """The card: a close with the width the agent expects rides nav_gripper as expect_width_mm,
    the tool follows the card poll by poll to its end (never a GO), the facade's outcome comes
    back as ARRIVED and the service's own reading off the tap rides after it — the verdict is
    the telemetry. Then the other outcomes: the facade's refusal in its words, a card that
    re-attaches, DENIED with the reason, ENDED EARLY with the reading, and a service that fell
    silent after the card."""
    reason = (
        "GRIPPER right · CLOSE at 0.50 Nm (expect ~36 mm) — from 84 mm READY; HOLDING if the jaws "
        "stop above the empty width + 4 mm · the bag's neck"
    )
    proposed = {
        "result": "proposed",
        "route": {"status": "gripper", "reason": reason},
        "reason": "shadow mode — gripper motion proposed to the operator's deck",
    }
    go = {"approved_by": "agent_deck_human", "t_resp": 8.5}
    polls = [
        _card("proposed", reason),
        _card("approved", reason, **go),
        _card("done_arrived", reason, outcome=HOLDING_LINE, t_done=11.2, **go),
    ]
    box = _grip_box(
        nav_gripper=proposed, pixel_proposal=polls, get_state={"status": "ok", "soc": 80}
    )
    box.tap = WireTap(None, None)

    def jaws():
        # READY until the person's GO is seen (the 'approved' poll consumed), then the HOLDING
        # the close settled in — the service's reason with the expected width, as the service words it
        if len(polls) <= 1:
            return "HOLDING", 36.2, "holding 36 mm at 0.50 Nm (expected ~36 mm)"
        return "READY", 84.0, ""

    out = await _with_service(box, jaws, action="close", width_mm=36, summary="the bag's neck")
    assert out.startswith("ARRIVED: " + HOLDING_LINE), out
    tele = (
        "\ntelemetry: right HOLDING 36 mm at 0.50 Nm (holding 36 mm at 0.50 Nm (expected ~36 mm))"
    )
    assert out.endswith(tele) and out.index("telemetry:") > out.index("[soc=80%]"), out
    assert [(a, p) for a, p in box.probe.calls if a == "nav_gripper"] == [
        (
            "nav_gripper",
            {
                "side": "right",
                "action": "close",
                "expect_width_mm": 36.0,
                "summary": "the bag's neck",
            },
        )
    ]
    assert polls == [], "the card was followed to its end"
    sent = {a for a, _ in box.probe.calls}
    assert not sent & {"nav_leg", "nav_campaign_go", "nav_set_goal", "nav_tick"}, "never a GO"
    ev = [e for e in box.events.events if e["kind"] == "device_result" and e["tool"] == "gripper"]
    assert ev[0]["ok"] is True and (ev[0]["side"], ev[0]["action"]) == ("right", "close")
    assert ev[0]["width_mm"] == 36.0 and ev[0]["jaws"] == "READY"
    res = [e for e in box.events.events if e["kind"] == "proposal_resolved"]
    assert res[-1]["tool"] == "gripper" and res[-1]["verdict"] == "go"
    assert "clear" not in res[-1], "no clear/not-clear field: a person's GO is the record"

    # open with no width: no width key rides (the facade reads 'OPEN fully'); the facade's own
    # early refusal comes back in its words as 'error: …' with nothing appended (no card resolved)
    box = _grip_box(nav_gripper={"status": "error", "message": NOT_HOMED})
    box.tap = WireTap(None, None)
    _grip_frame(box.tap, "OFF", None)
    assert await box.gripper(action="open") == "error: " + NOT_HOMED
    assert box.probe.calls == [("nav_gripper", {"side": "right", "action": "open", "summary": ""})]
    # release: no width rides; a card already waiting re-attaches, as every card does
    box = _grip_box(
        nav_gripper={
            "result": "pending",
            "reason": "previous proposal still awaiting the operator — re-attached to it",
        }
    )
    box.tap = WireTap(None, None)
    _grip_frame(box.tap, "HOLDING", 36.2, "holding 36 mm at 0.50 Nm")
    out = await box.gripper(action="release", summary="into the person's hand")
    assert out == "PENDING: previous proposal still awaiting the operator — re-attached to it"
    assert box.probe.calls == [
        ("nav_gripper", {"side": "right", "action": "release", "summary": "into the person's hand"})
    ]
    # DENIED: the reason verbatim, no telemetry line (the jaws never moved)
    polls = [
        _card("proposed", reason),
        _card(
            "denied",
            reason,
            denied_by="agent_deck_human",
            deny_reason="operator DECLINED: not that bag",
        ),
    ]
    box = _grip_box(nav_gripper=proposed, pixel_proposal=polls, get_state={"status": "ok"})
    box.tap = WireTap(None, None)
    out = await _with_service(box, lambda: ("READY", 84.0, ""), action="close")
    assert out == "DENIED: operator DECLINED: not that bag"
    # ENDED EARLY — the service refused at GO: the facade's text, then the reading (a READY
    # carries no squeeze: the torque is a HOLDING's)
    stopped = "GRIPPER: the gripper service refused (busy: homing)"
    polls = [
        _card("proposed", reason),
        _card("approved", reason, **go),
        _card("done_stopped", reason, outcome=stopped, **go),
    ]
    box = _grip_box(nav_gripper=proposed, pixel_proposal=polls, get_state={"status": "ok"})
    box.tap = WireTap(None, None)
    out = await _with_service(box, lambda: ("READY", 84.0, ""), action="close")
    assert out.startswith("ENDED EARLY: " + stopped) and out.endswith(
        "\ntelemetry: right READY 84 mm"
    )
    # the service fell silent after the card (fresh at the pre-check, nothing since): the line
    # says so, never a stale reading passed off as the jaws now
    polls = [
        _card("proposed", reason),
        _card("approved", reason, **go),
        _card("done_stopped", reason, outcome=stopped, **go),
    ]
    box = _grip_box(nav_gripper=proposed, pixel_proposal=polls, get_state={"status": "ok"})
    box.tap = WireTap(None, None)
    _grip_frame(box.tap)
    out = await box.gripper(action="close")
    assert out.startswith("ENDED EARLY: " + stopped) and out.endswith(SILENT_SINCE), out


# ---- upper_body(stages=): each stage from the previous arm stage's end, the grasp stage, the
# chain on the wire, the stage cards followed to a per-stage result ------------------------------

IDLE = list(ub.SONIC_IDLE)
J = list(ub.UPPER_BODY_JOINTS)
#: chain A's stages (tests/test_facade_grasp_chain.py): a reach, a close, a lift
CHAIN_A = (("reach", "arm"), ("close", "gripper"), ("lift", "arm"))
#: the facade's outcomes for the stages that play (the chain test pins them)
LIFT_DONE = "played 1.0 s (pose armed for later motions)"
CHAIN_DONE = "chain 3/3 done — reach played 1.0 s · close " + HOLDING_LINE + " · lift " + LIFT_DONE
KEEP_EXPIRED = (
    "keep window expired (15 s) — the arm relaxed to SONIC's idle; the chain ended at CLOSE 2/3; "
    "gripper right READY 84 mm"
)
STOPPED_AT_REACH = "REACH 1/3 did not finish (stopped); the chain ended; gripper right READY 84 mm"


@pytest.fixture(scope="module")
def model():
    """mujoco and the Menagerie G1 the YAM model is built from (run with --with mujoco)."""
    pytest.importorskip("mujoco")
    from asena.device import robot_model

    if not (REPO / robot_model.BASE).exists():
        pytest.skip("Menagerie G1 model not fetched")
    return REPO / ub.DEFAULT_MODEL


def _moved(q17, **by) -> list:
    """q17 with the named joints moved by the given radians."""
    q = list(q17)
    for name, d in by.items():
        q[J.index(name)] += d
    return q


def _two_rows(q0, q1, dur: float = 1.0) -> dict:
    return {"t": [0.0, dur], "q": [list(q0), list(q1)]}


#: a reach from SONIC_IDLE (the right arm forward), a lift from its end (the elbow bent further):
#: two rows each, both clear of the model's limits and of the body (probed under the model)
REACH_END = _moved(IDLE, right_shoulder_pitch_joint=-0.3)
LIFT_END = _moved(REACH_END, right_elbow_joint=0.2)


def _chain(lift_from=REACH_END, width=36, lift_to=LIFT_END, lift_s: float = 1.0) -> list:
    """Chain A as the agent gives it: {"name", "trajectory"} arm stages and a gripper stage."""
    return [
        {"name": "reach", "trajectory": _two_rows(IDLE, REACH_END)},
        {"name": "close", "gripper": "right", "width_mm": width},
        {"name": "lift", "trajectory": _two_rows(lift_from, lift_to, lift_s)},
    ]


def _rows(traj: dict, q0) -> list:
    return ub.as_rows(*ub.normalize(traj, q0))


def _fates(t_resp=(None, None, None), outcome=("", "", "")) -> list:
    """The record's stages (nav_facade._stage_fields, one per stage of chain A) with each stage's
    fate: done with its outcome when one is given, else pending."""
    out = []
    for k, ((name, kind), t, oc) in enumerate(zip(CHAIN_A, t_resp, outcome), start=1):
        s = {"k": k, "name": name, "kind": kind}
        if kind == "gripper":
            s.update(side="right", action="close")
        s.update(state="done" if oc else "pending", t_resp=t, outcome=oc)
        out.append(s)
    return out


def _record(state: str, k: int, stage_pending: bool = False, stages=None, **more) -> dict:
    """One pixel_proposal poll of chain A's card on slot t 5.0 — nav_facade's record shape
    (_propose_chain's fields, _raise_next's flip to stage k, the terminal stamps), light: no rows,
    no preview."""
    name, kind = CHAIN_A[k - 1]
    stage = {"k": k, "n": 3, "name": name, "kind": kind}
    if kind == "gripper":
        stage.update(side="right", action="close")
    prop = {
        "status": "ok",
        "x": 0.0,
        "y": 0.0,
        "range_m": 0.0,
        "turn_deg": 0.0,
        "src": "upper_body",
        "route": {
            "status": "upper_body",
            "reason": f"{name.upper()} {k}/3 · …",
            "waypoints": [],
            "length_m": 0.0,
        },
        "rows": [],
        "hold": False,
        "t": 5.0,
        "state": state,
        "stages": _fates() if stages is None else stages,
        "stage": stage,
        "stage_pending": stage_pending,
        "keep_s": 15.0,
        "t_stage": 5.0,
        **more,
    }
    return {"status": "ok", "proposal": prop}


class _BodyTap:
    """A body wire with a fresh sample on every read: the arms standing at q17 (the fake arms
    never move), each sample stamped with its own capture time."""

    def __init__(self, q17):
        self.q29 = [0.0] * 29
        for k, i in enumerate(ub.UB_FROM_BODY):
            self.q29[i] = float(q17[k])

    def latest(self, topic):
        assert topic == "state"
        now = time.time()
        return ({"t": now, "q": list(self.q29)}, b"", now)


def _chain_box(tmp_path, polls):
    """The raw arm over tests/test_contact_toolkit.py's harness: the fake probe with the
    card's polls (a list: one per poll; a dict: every poll), the arms at SONIC_IDLE on the body
    wire, the agent's scratch in tmp."""
    fakes = importlib.import_module("fakes")
    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.main, box.events = fakes.FakeEndpoint({}), fakes.FakeEvents()
    box.probe = fakes.FakeEndpoint(
        {
            "nav_upper_body": {
                "status": "ok",
                "result": "proposed",
                "route": {"status": "upper_body", "reason": "REACH 1/3 · …"},
                "reason": "shadow mode — upper-body motion proposed to the operator's deck",
            },
            "pixel_proposal": polls,
            "get_state": {"status": "ok", "soc": 80},
            "nav_upper_body_pose": {
                "status": "ok",
                "upper_body_pose": IDLE,
                "upper_body_hold": None,
            },
        }
    )
    box.tap = _BodyTap(IDLE)
    (tmp_path / "scratch" / "task-1").mkdir(parents=True, exist_ok=True)
    box.agent_scratch_root = str(tmp_path / "scratch")
    return box


def _proposed(box) -> list:
    return [p for a, p in box.probe.calls if a == "nav_upper_body"]


def _fds() -> int:
    return len(os.listdir("/dev/fd"))


async def test_upper_body_stages_validates_each_stage_and_the_joins(model, tmp_path, monkeypatch):
    """The chain on the wire in the facade's shape — kind/name/rows/summary per arm stage, the
    jaw stage as gripper() sends it (a close's width is the width EXPECTED), the tool's hold and
    summary at the top — each arm stage validated from the previous arm stage's END and joined to
    it within 0.02 rad (a saved motion anchored there), the refusals before any card, each naming
    its stage, the record sink closed on every one of them, then a chain that
    plays to its end: one block per stage in order, the arm stages' landings read from the body
    samples between their GO and the next card's, the record file's stages."""
    denied = _record(
        "denied", 1, denied_by="agent_deck_human", deny_reason="operator DECLINED: seen"
    )
    box = _chain_box(tmp_path, denied)  # every card declined at the first look
    plays = str(tmp_path / "scratch" / "task-1" / "plays")
    out = await box.upper_body(
        stages=_chain(), hold=True, summary="pick up the bag", record_dir=plays
    )
    # the card the chain ended on, then the facade's reason verbatim
    assert out == "DENIED at REACH 1/3: operator DECLINED: seen", out
    reach_rows = _rows(_two_rows(IDLE, REACH_END), IDLE)
    lift_rows = _rows(_two_rows(REACH_END, LIFT_END), REACH_END)
    assert lift_rows[0][1:] == reach_rows[-1][1:]  # joined exactly
    [sent] = _proposed(box)
    assert sent == {
        "stages": [
            {"kind": "arm", "name": "reach", "rows": reach_rows, "summary": "pick up the bag"},
            {
                "kind": "gripper",
                "name": "close",
                "side": "right",
                "action": "close",
                "expect_width_mm": 36.0,
            },
            {"kind": "arm", "name": "lift", "rows": lift_rows, "summary": "pick up the bag"},
        ],
        "hold": True,
        "summary": "pick up the bag",
    }
    ev = [
        e
        for e in box.events.events
        if e["kind"] == "device_result" and e["tool"] == "upper_body" and "stages" in e
    ]
    assert ev[-1]["stages"] == [
        {"name": "reach", "kind": "arm", "duration_s": 1.0},
        {"name": "close", "kind": "gripper", "duration_s": None, "action": "close"},
        {"name": "lift", "kind": "arm", "duration_s": 1.0},
    ]
    assert ev[-1]["hold"] is True and "grasp" not in ev[-1]
    assert not list(Path(plays).glob("*.json")), "nothing played: no record"
    # a saved motion as a later arm stage anchors where the previous arm stage ends and, with no
    # chain summary, names itself on its card
    out = await box.upper_body(stages=[_chain()[0], {"name": "wave", "motion": "wave_right"}])
    assert out.startswith("DENIED at REACH 1/3")
    sent = _proposed(box)[-1]
    assert sent["stages"][1]["rows"][0][1:] == reach_rows[-1][1:]
    assert sent["stages"][1]["summary"].startswith("saved motion wave_right: right hand raised")
    assert sent["stages"][0]["summary"] == "" and sent["summary"] == "" and sent["hold"] is False
    # the refusals, before any card and with the sink closed behind each (the fd count holds)
    n_sent = len(_proposed(box))
    fds = _fds()
    reach = _chain()[0]
    close = _chain()[1]
    off = dict(stages=_chain(lift_from=_moved(REACH_END, right_elbow_joint=0.1)))
    join_text = (
        "REFUSED: stage 3 (lift) must start where stage 1 (reach) ends: right_elbow_joint is "
        "0.10 rad off (stage join 0.02 rad); begin it at "
        + str([round(v, 3) for v in reach_rows[-1][1:]])
    )
    shape = dt.STAGE_SHAPE
    cases = [
        (off, join_text),
        (dict(stages=_chain() * 2 + _chain()[:1]), "REFUSED: give 2 to 6 stages (got 7)"),
        (dict(stages=_chain()[:1]), "REFUSED: give 2 to 6 stages (got 1)"),
        (dict(stages=[]), "REFUSED: give 2 to 6 stages (got 0)"),
        (
            dict(stages=_chain(), trajectory=_two_rows(IDLE, REACH_END)),
            "REFUSED: give stages OR a trajectory/motion, not both",
        ),
        (
            dict(stages=_chain(), motion="wave_right"),
            "REFUSED: give stages OR a trajectory/motion, not both",
        ),
        (
            dict(stages="reach, close, lift"),
            f"REFUSED: stages must be a list of 2 to 6 stages; {shape}",
        ),
        (dict(stages=[reach, "close"]), f"REFUSED: stage 2 must be an object: {shape}"),
        (
            dict(stages=[{"trajectory": _two_rows(IDLE, REACH_END)}, close]),
            "REFUSED: stage 1 needs a name: a short word for the person's card (reach, close, "
            "lift, ...)",
        ),
        (
            dict(stages=[reach, {"name": "close", "gripper": "up"}]),
            "REFUSED: stage 2 (close): " + SIDE_TEXT[len("REFUSED: ") :],
        ),
        (
            dict(stages=[reach, {"name": "squeeze", "gripper": "right"}]),
            "REFUSED: stage 2 (squeeze): a gripper stage's name is its action: "
            + dt.GRIPPER_ACTION_WORDS,
        ),
        (
            dict(stages=[reach, {"name": "release", "gripper": "right", "width_mm": 80}]),
            "REFUSED: stage 2 (release): " + RELEASE_WIDTH_TEXT[len("REFUSED: ") :],
        ),
        (
            dict(stages=[reach, {"name": "open", "gripper": "right", "width_mm": 2}]),
            "REFUSED: stage 2 (open): " + BOUNDS_TEXT[len("REFUSED: ") :],
        ),
        (
            dict(stages=[reach, {"name": "close", "gripper": "right", "hold_nm": 0.3}]),
            f"REFUSED: stage 2 (close): hold_nm is not one of a gripper stage's keys; {shape}",
        ),
        (
            dict(stages=[{**reach, "motion": "wave_right"}, close]),
            "REFUSED: stage 1 (reach): give either a trajectory or a saved motion's name, not both",
        ),
        (
            dict(stages=[{"name": "reach"}, close]),
            "REFUSED: stage 1 (reach): give a trajectory, a saved motion's name (motion) or a "
            "gripper",
        ),
        (
            dict(stages=[{**reach, "hold": True}, close]),
            f"REFUSED: stage 1 (reach): hold is not one of an arm stage's keys; {shape}",
        ),
        (
            dict(stages=[{"name": "reach", "trajectory": {"t": [0.0], "q": [IDLE]}}, close]),
            "REFUSED: stage 1 (reach): trajectory needs >= 2 rows: t (N) and q (N x joints), "
            "same N",
        ),
        (
            dict(
                stages=[{"name": "open", "gripper": "right"}, close],
                grasp={"target": [0.3, -0.2, 0.1]},
            ),
            "REFUSED: grasp needs an arm stage to be judged at: the chain has none",
        ),
    ]
    for kw, says in cases:
        assert await box.upper_body(record_dir=plays, **kw) == says, kw
        assert _fds() == fds, f"the record sink leaked its fd on {says[:60]!r}"
    # validate's own belt, per stage: an unknown saved motion, a stage too fast for the model
    out = await box.upper_body(record_dir=plays, stages=[{"name": "wave", "motion": "nope"}, close])
    assert out.startswith("REFUSED: stage 1 (wave): unknown motion 'nope'; saved motions: ")
    fast = {
        "name": "lift",
        "trajectory": _two_rows(REACH_END, _moved(REACH_END, right_elbow_joint=3.0)),
    }
    out = await box.upper_body(record_dir=plays, stages=[reach, close, fast])
    assert out.startswith(
        "REFUSED: stage 3 (lift): too fast: right_elbow_joint moves at 3.00 rad/s"
    )
    assert _fds() == fds and len(_proposed(box)) == n_sent, "a refusal proposes nothing"
    # the one-motion run's refusal after the sink opened leaked its fd
    out = await box.upper_body(motion="nope", record_dir=plays)
    assert out.startswith("REFUSED: unknown motion 'nope'; saved motions: ") and _fds() == fds
    # a chain that plays to its end: the card's GOs stamped on a clock the body samples share, so
    # each arm stage's landing reads its own samples — from before its GO (the rest) to the next
    # card's GO; the last stage's to the end
    seen: list = []
    real = ub.landing_report

    def spy(*a, **k):
        seen.append(a)
        return real(*a, **k)

    monkeypatch.setattr(ub, "landing_report", spy)
    t0 = time.time()
    t1, t2, t3 = t0 + 2.0, t0 + 4.5, t0 + 6.0
    polls = [
        _record("proposed", 1),
        _record("approved", 1, t_resp=t1, stages=_fates((t1, None, None))),
        _record("proposed", 2, True, stages=_fates((t1, None, None), ("played 1.0 s", "", ""))),
        _record("approved", 2, t_resp=t2, stages=_fates((t1, t2, None), ("played 1.0 s", "", ""))),
        _record(
            "proposed", 3, True, stages=_fates((t1, t2, None), ("played 1.0 s", HOLDING_LINE, ""))
        ),
        _record(
            "approved",
            3,
            t_resp=t3,
            stages=_fates((t1, t2, t3), ("played 1.0 s", HOLDING_LINE, "")),
        ),
        _record(
            "done_arrived",
            3,
            t_resp=t3,
            outcome=CHAIN_DONE,
            stages=_fates((t1, t2, t3), ("played 1.0 s", HOLDING_LINE, LIFT_DONE)),
        ),
    ]
    box = _chain_box(tmp_path / "play", polls)
    plays = str(tmp_path / "play" / "scratch" / "task-1" / "plays")
    out = await box.upper_body(
        stages=_chain(), hold=True, summary="pick up the bag", record_dir=plays
    )
    head, deco, *blocks = out.split("\n")
    assert head == "ARRIVED: " + CHAIN_DONE and deco == "[soc=80%]", out
    assert blocks[0] == "stage 1 reach: played 1.0 s" and blocks[1].startswith(
        "landed: right wrist"
    )
    assert blocks[2] == "stage 2 close: " + HOLDING_LINE
    assert blocks[3] == "stage 3 lift: " + LIFT_DONE and blocks[4].startswith("landed: right wrist")
    assert blocks[5].startswith(f"record: {plays}/upper_body_") and blocks[5].endswith(
        ".json (each arm stage's play: t on the command's clock, q_meas, q_cmd, wrists)"
    )
    assert len(blocks) == 6 and polls == [], "the card was followed to its end"
    # (traj, samples, model, stamps, t_from): stage 1's samples end at the close's GO and begin
    # before its own; stage 3's run past its GO to the end
    assert len(seen) == 2 and seen[0][4] == t1 and seen[1][4] == t3
    assert min(seen[0][3]) < t1 and max(seen[0][3]) < t2 and len(seen[0][1]) == len(seen[0][3])
    assert min(seen[1][3]) < t2 and max(seen[1][3]) > t3
    land = [e for e in box.events.events if e["kind"] == "device_result" and "landing" in e]
    assert [e["stage"] for e in land] == [1, 3]
    [doc] = [json.loads(f.read_text()) for f in Path(plays).glob("upper_body_*.json")]
    assert doc["name"] == "pick up the bag" and doc["state"] == "done_arrived"
    assert doc["outcome"] == CHAIN_DONE and doc["scene"] is None
    assert [(s["k"], s["name"], s["kind"], s["state"]) for s in doc["stages"]] == [
        (1, "reach", "arm", "done"),
        (2, "close", "gripper", "done"),
        (3, "lift", "arm", "done"),
    ]
    assert doc["stages"][0]["trajectory"]["q"][0] == IDLE and doc["stages"][0]["t_resp"] == t1
    assert doc["stages"][0]["landing"]["text"].startswith("landed:")
    assert "record" in doc["stages"][0] and doc["stages"][0]["motion"] == ""
    assert doc["stages"][1] == {
        "k": 2,
        "name": "close",
        "kind": "gripper",
        "state": "done",
        "t_resp": t2,
        "outcome": HOLDING_LINE,
        "side": "right",
        "action": "close",
        "expect_width_mm": 36.0,
    }
    assert doc["stages"][2]["trajectory"]["q"][0] == reach_rows[-1][1:]
    assert _fds() == fds, "the record sink is closed after a play too"
    sent = {a for a, _ in box.probe.calls}
    assert not sent & {"nav_leg", "nav_campaign_go", "nav_set_goal", "nav_tick"}, "never a GO"


async def test_the_stage_join_admits_the_exact_tolerance(model, tmp_path):
    """The rows are rounded to 3 decimals, so a lift that begins exactly 0.02 rad from where the
    reach ends reads as 0.020000000000000018 in floating point — it is the agent's boundary, not
    a refusal (Codex); 0.03 rad off still is."""
    denied = _record(
        "denied", 1, denied_by="agent_deck_human", deny_reason="operator DECLINED: seen"
    )
    box = _chain_box(tmp_path, denied)
    reach_end = _rows(_two_rows(IDLE, REACH_END), IDLE)[-1][1:]
    elbow = J.index("right_elbow_joint")
    out = await box.upper_body(stages=_chain(lift_from=_moved(reach_end, right_elbow_joint=0.02)))
    assert out.startswith("DENIED at REACH 1/3"), out  # the join passed: the card was raised
    sent = _proposed(box)[-1]["stages"]
    assert abs(sent[2]["rows"][0][1:][elbow] - reach_end[elbow]) > 0.02  # the roundoff, sent
    out = await box.upper_body(stages=_chain(lift_from=_moved(reach_end, right_elbow_joint=0.03)))
    assert out.startswith(
        "REFUSED: stage 3 (lift) must start where stage 1 (reach) ends: right_elbow_joint is "
        "0.03 rad off (stage join 0.02 rad)"
    ), out


async def test_a_held_pose_past_the_planners_clearance_is_refused_before_any_card(model, tmp_path):
    """A hold=True chain carries its LIFT pose through every later
    walk, and the planner's AGENT_RADIUS_M was justified by the body's half-WIDTH — so a lift
    that ends with the jaws past it (present_right's apex: the finger ends 0.55 m ahead of the
    centre by the model) is refused device-side like the join, before any card, the stage named,
    the number from the model and the clearance in words (refs/ publishes no radius). The same
    chain with hold=False hangs the arm and goes to the card; a lift tucked to the chest (the
    GRIP point 0.25 m ahead, solve_hands) carries; a chain that ends on the jaws parks nothing
    and goes up whatever its last arm stage reached; the stage-less upper_body(trajectory=,
    hold=True) and a saved motion held are checked the same way."""
    denied = _record(
        "denied", 1, denied_by="agent_deck_human", deny_reason="operator DECLINED: seen"
    )
    box = _chain_box(tmp_path, denied)
    apex = list(ub.load_motion("present_right")["q"][-1])
    far = _rows(_two_rows(REACH_END, apex), REACH_END)[-1][1:]
    reach = ub.forward_extent(far, model)
    assert reach["right"] > dt.CARRY_FORWARD_MAX_M > reach["left"]
    text = (
        "a held pose rides every walk, and this one ends with the right jaws "
        f"{reach['right']:.2f} m ahead of your centre — further than the planner clears around "
        "you: tuck the carry closer to your chest (or hold=False)"
    )
    assert "0.55 m ahead" in text  # the model's number, formatted as the refusal formats it
    out = await box.upper_body(stages=_chain(lift_to=apex), hold=True, summary="carry the bag")
    assert out == "REFUSED: stage 3 (lift): " + text, out
    assert not _proposed(box)  # before any card
    ev = [
        e for e in box.events.events if e["kind"] == "device_result" and e["tool"] == "upper_body"
    ]
    assert ev[-1]["ok"] is False and ev[-1]["refused"].startswith("stage 3 (lift): a held pose")
    # hold=False: the arm hangs with the object and rides no walk — the card goes up
    out = await box.upper_body(stages=_chain(lift_to=apex), hold=False, summary="carry the bag")
    assert out == "DENIED at REACH 1/3: operator DECLINED: seen", out
    assert _proposed(box)[-1]["hold"] is False
    # a tucked carry: the GRIP point at the chest, not the wrist (the finger ends reach past it)
    tuck = ub.solve_hands(
        {"right": [0.25, -0.15, 1.09]}, REACH_END, model, anchor="grip", lift_off_rad=0.2
    )["q"]
    assert ub.forward_extent(tuck, model)["right"] < dt.CARRY_FORWARD_MAX_M
    out = await box.upper_body(stages=_chain(lift_to=tuck, lift_s=1.5), hold=True, summary="carry")
    assert out == "DENIED at REACH 1/3: operator DECLINED: seen", out
    assert _proposed(box)[-1]["hold"] is True
    # a chain ending on the jaws: the facade parks nothing after the release (the arm relaxes),
    # so the hold holds nothing and the far pose is no carry
    stages = _chain(lift_to=apex) + [{"name": "release", "gripper": "right"}]
    out = await box.upper_body(stages=stages, hold=True, summary="hand it over")
    assert out.startswith("DENIED at REACH"), out
    assert len(_proposed(box)[-1]["stages"]) == 4
    # the stage-less path: one motion held, and a saved motion held
    one = ub.forward_extent(_rows(_two_rows(IDLE, apex), IDLE)[-1][1:], model)["right"]
    assert f"{one:.2f}" == f"{reach['right']:.2f}"
    n = len(_proposed(box))
    out = await box.upper_body(trajectory=_two_rows(IDLE, apex), hold=True, summary="present")
    assert out == "REFUSED: " + text, out
    out = await box.upper_body(motion="present_right", hold=True)
    assert out == "REFUSED: " + text, out
    assert len(_proposed(box)) == n
    out = await box.upper_body(trajectory=_two_rows(IDLE, apex), hold=False, summary="present")
    assert out.startswith("DENIED: operator DECLINED: seen"), out
    assert _proposed(box)[-1]["hold"] is False


def test_main_starts_the_tap_whenever_the_lane_serves_the_gripper(monkeypatch):
    """gripper() reads the jaw telemetry off the WireTap, so a device that LISTS the tool (the
    raw lane with a right gripper wire) starts the tap even when every sensor wire is empty —
    otherwise every call would refuse behind a listed tool (Codex). A device given no
    sensor wire whose lane does not serve the gripper runs no tap
    (tests/device/test_raw_oak.py's pin)."""
    import logging
    from types import SimpleNamespace

    from asena.device import server as srv
    from asena.device import tap as tapmod

    seen: dict = {}
    lanes = {"lanes": frozenset()}

    def fake_build_toolbox(cfg):
        seen["cfg"] = cfg
        return SimpleNamespace(toolset_name=cfg.toolset, lanes=lanes["lanes"])

    class Tap:
        def __init__(self, *wires, **kw):
            seen["wires"] = wires
            seen["kw"] = kw

        def start(self):
            return self

    monkeypatch.setattr(srv, "build_toolbox", fake_build_toolbox)
    monkeypatch.setattr(srv, "build_app", lambda box: None)
    monkeypatch.setattr(srv, "start_lane_beacon", lambda box, lane: None)
    monkeypatch.setattr(tapmod, "WireTap", Tap)
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: None)
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **kw: None))
    no_wire = (
        "--lidar-wire",
        "",
        "--body-wire",
        "",
        "--camera-wire",
        "",
        "--oak-wire",
        "",
        "--oak-depth-wire",
        "",
    )

    def run(*argv):
        seen.clear()
        monkeypatch.setattr(sys, "argv", ["asena.device.server", *argv])
        srv.main()
        return seen.get("cfg"), seen.get("wires")

    lanes["lanes"] = frozenset({"gripper", "walk"})
    cfg, wires = run("--toolset", "raw", *no_wire)
    assert wires == ("", "", "", "", "")  # the tap runs for the jaws alone
    assert seen["kw"] == {"gripper_wires": dict(cfg.gripper_wires)} and cfg.gripper_wires
    lanes["lanes"] = frozenset()
    cfg, wires = run(*no_wire)
    # the default toolset is raw; no wire and nothing served off one: no tap
    assert cfg.toolset == "raw" and wires is None
    cfg, wires = run("--toolset", "raw", *no_wire)
    assert wires is None  # a raw lane without the gripper (no right wire) runs none either
    cfg, wires = run("--toolset", "raw", *no_wire[:-2], "--oak-depth-wire", "tcp://h:6585")
    assert wires == ("", "", "", "", "tcp://h:6585")  # a sensor wire starts it as before


async def test_upper_body_stages_puts_the_grasp_line_on_the_reach_stage_only(model, tmp_path):
    """The grasp on a chain: judged where the arm stage BEFORE THE FIRST CLOSE ends —
    the pose the jaws close in — its line FIRST in that stage's summary and its picture that
    stage's preview, nothing on the others; without a close, the last arm stage. The result
    carries the grasp stage's block whether or not it played: the line was computed before any
    card. tests/device/test_grasp_preview.py's harness: the raw arm with the head camera's
    frame and calibration, a person who declines at the first look."""
    gp = importlib.import_module("test_grasp_preview")  # skips without PIL
    importlib.import_module("asena.sensors.head_oak_calib")._CACHE.clear()
    sol = ub.solve_hands({"right": gp.REACH_BODY}, IDLE, model, anchor="grip")
    reach = ub.trajectory_between(IDLE, sol["q"], 3.0, via=sol.get("via"), model_xml=model)
    grip = ub.hand_frames(sol["q"], model, frame="torso")["right"]["grip"]
    q_end = reach["q"][-1]
    lift_q = _moved(q_end, right_shoulder_pitch_joint=-0.15)
    lift = ub.trajectory_between(q_end, lift_q, 1.0, model_xml=model)
    stages = [
        {"name": "reach", "trajectory": reach},
        {"name": "close", "gripper": "right", "width_mm": 36},
        {"name": "lift", "trajectory": lift},
    ]
    box = gp._card_box(tmp_path)
    out = await box.upper_body(stages=stages, grasp={"target": grip}, summary="the bag")
    sent = gp._sent(box)
    reach_st, close_st, lift_st = sent["stages"]
    assert reach_st["summary"].startswith("grasp right: grip 0 mm from target (fingers +0, jaw 0")
    assert reach_st["summary"].endswith(" · jaws straddle it · the bag"), reach_st["summary"]
    assert reach_st["preview"]["kind"] == "grasp" and set(reach_st["preview"]) == gp.PREVIEW_KEYS
    assert close_st == {
        "kind": "gripper",
        "name": "close",
        "side": "right",
        "action": "close",
        "expect_width_mm": 36.0,
    }
    assert lift_st == {"kind": "arm", "name": "lift", "rows": lift_st["rows"], "summary": "the bag"}
    assert sent["summary"] == "the bag" and sent["hold"] is False
    # the result: that fixture's record carries no stage (today's plain DENIED), then the grasp
    # stage's block — not played, its line and the picture's words — and no block for the rest
    assert out.startswith(
        "DENIED: operator DECLINED: seen\nstage 1 reach: not played\ngrasp (right): where this "
        "motion ends, the grip is 0 mm from the target"
    ), out
    assert "\ncard picture: the live head-camera frame" in out
    assert "stage 2" not in out and "stage 3" not in out
    ev = next(
        e
        for e in reversed(box.events.events)
        if e["kind"] == "device_result" and e.get("tool") == "upper_body" and "stages" in e
    )
    assert ev["grasp"]["stage"] == 1 and ev["grasp"]["straddle"] is True
    assert (
        ev["grasp"]["picture"] is True
        and ev["grasp"]["line"] == reach_st["summary"][: -len(" · the bag")]
    )
    # no close in the chain: the last arm stage is the grasp stage
    box = gp._card_box(tmp_path / "b")
    await box.upper_body(stages=[stages[0], stages[2]], grasp={"target": grip}, summary="the bag")
    st = gp._sent(box)["stages"]
    assert st[0]["summary"] == "the bag" and "preview" not in st[0]
    assert st[1]["summary"].startswith("grasp right: grip ") and "preview" in st[1]
    # a chain that begins with the jaws: the arm stage before the close, wherever it stands
    box = gp._card_box(tmp_path / "c")
    await box.upper_body(
        stages=[{"name": "open", "gripper": "right"}, *stages], grasp={"target": grip}
    )
    st = gp._sent(box)["stages"]
    assert st[0] == {"kind": "gripper", "name": "open", "side": "right", "action": "open"}
    assert st[1]["summary"].startswith("grasp right: grip ") and "preview" in st[1]
    assert st[3]["summary"] == "" and "preview" not in st[3]


async def test_stage_pending_cards_are_not_no_answer_and_the_result_reports_each_stage(
    monkeypatch,
):
    """The stage cards after the first go up on the same slot with stage_pending, the chain's own
    pause (the keep bounds it, the facade denies the card when it ends): never NO ANSWER, as a
    walk's leg cards are not. `resolved` gains the chain's stages, the stage the card ended on and
    the outcome — for a chain's card only (a stage-less record keeps its three keys). Then the
    tool end to end, the model stubbed out: one block per stage that played, after the outcome
    and the decorations; a chain denied mid-way names the card and keeps the blocks of the stages
    that played; a stage stopped mid-play is ENDED EARLY with no block."""
    make_box = importlib.import_module("test_toolbox").make_box
    done = _fates((1.0, 2.0, 3.0), ("played 1.0 s", HOLDING_LINE, LIFT_DONE))
    probe = {
        "nav_upper_body": {"result": "proposed"},
        "pixel_proposal": [
            _record("approved", 1, t_resp=1.0),
            _record(
                "proposed", 2, True, stages=_fates((1.0, None, None), ("played 1.0 s", "", ""))
            ),
            _record("approved", 2, t_resp=2.0),
            _record("done_arrived", 3, t_resp=3.0, outcome=CHAIN_DONE, stages=done),
        ],
        "get_state": {"status": "ok", "soc": 80},
    }
    box = make_box(probe=probe)
    resolved: dict = {}
    out = await box._propose_and_wait("nav_upper_body", {}, "upper_body", 0.0, resolved)
    assert out.startswith("ARRIVED: " + CHAIN_DONE), out
    assert resolved == {
        "t": 5.0,
        "state": "done_arrived",
        "t_resp": 3.0,
        "stages": done,
        "stage": {"k": 3, "n": 3, "name": "lift", "kind": "arm"},
        "outcome": CHAIN_DONE,
    }
    # the flag is what is read: the same card without it is an unanswered card
    box = make_box(probe={**probe, "pixel_proposal": [_record("proposed", 2)]})
    out = await box._propose_and_wait("nav_upper_body", {}, "upper_body", 0.0, {})
    assert out.startswith("NO ANSWER after 0s"), out
    # a stage-less record: today's three keys, nothing more
    box = make_box(
        probe={
            **probe,
            "pixel_proposal": [
                {"status": "ok", "proposal": {"t": 1.0, "state": "denied", "t_resp": 4.0}}
            ],
        }
    )
    resolved = {}
    await box._propose_and_wait("nav_upper_body", {}, "upper_body", 0.0, resolved)
    assert resolved == {"t": 1.0, "state": "denied", "t_resp": 4.0}

    # the tool end to end: no model here — validate is the belt the mujoco tests exercise
    def validated(traj, model_xml=None, q_now=None, scene=None):
        return {"ok": True, "duration_s": float(traj["t"][-1]), "final_pose": list(traj["q"][-1])}

    monkeypatch.setattr(ub, "validate", validated)
    # the hold's reach check reads the model too: the lift as tucked
    monkeypatch.setattr(
        ub, "forward_extent", lambda q17, model_xml=None: {"left": 0.19, "right": 0.2}
    )
    polls = [
        _record("proposed", 1),
        _record("approved", 1, t_resp=1.0, stages=_fates((1.0, None, None))),
        _record("proposed", 2, True, stages=_fates((1.0, None, None), ("played 1.0 s", "", ""))),
        _record(
            "approved", 2, t_resp=2.0, stages=_fates((1.0, 2.0, None), ("played 1.0 s", "", ""))
        ),
        _record(
            "proposed", 3, True, stages=_fates((1.0, 2.0, None), ("played 1.0 s", HOLDING_LINE, ""))
        ),
        _record(
            "approved",
            3,
            t_resp=3.0,
            stages=_fates((1.0, 2.0, 3.0), ("played 1.0 s", HOLDING_LINE, "")),
        ),
        _record("done_arrived", 3, t_resp=3.0, outcome=CHAIN_DONE, stages=done),
    ]
    box = make_box(probe={**probe, "pixel_proposal": polls})
    out = await box.upper_body(stages=_chain(), hold=True, summary="pick up the bag")
    assert out == "\n".join(
        [
            "ARRIVED: " + CHAIN_DONE,
            "[soc=80%]",
            "stage 1 reach: played 1.0 s",
            "stage 2 close: " + HOLDING_LINE,
            "stage 3 lift: " + LIFT_DONE,
        ]
    ), out
    assert polls == [], "the card was followed to its end"
    [sent] = _proposed(box)
    assert sent["hold"] is True and sent["summary"] == "pick up the bag"
    assert [(s["kind"], s["name"]) for s in sent["stages"]] == list(
        (kind, name) for name, kind in CHAIN_A
    )
    assert sent["stages"][0]["rows"] == _rows(_two_rows(IDLE, REACH_END), None)
    assert sent["stages"][1] == {
        "kind": "gripper",
        "name": "close",
        "side": "right",
        "action": "close",
        "expect_width_mm": 36.0,
    }
    assert not {a for a, _ in box.probe.calls} & {"nav_leg", "nav_campaign_go"}, "never a GO"
    res = [e for e in box.events.events if e["kind"] == "proposal_resolved"]
    assert res[-1]["tool"] == "upper_body" and res[-1]["verdict"] == "go"
    assert "clear" not in res[-1], "no clear/not-clear field: a person's GO is the record"
    # denied while the close card waited (the keep expired): the card named, stage 1's block kept
    polls = [
        _record("proposed", 1),
        _record("approved", 1, t_resp=1.0, stages=_fates((1.0, None, None))),
        _record("proposed", 2, True, stages=_fates((1.0, None, None), ("played 1.0 s", "", ""))),
        _record(
            "denied",
            2,
            denied_by="keep_expired",
            deny_reason=KEEP_EXPIRED,
            t_resp=2.5,
            stages=_fates((1.0, None, None), ("played 1.0 s", "", "")),
        ),
    ]
    box = make_box(probe={**probe, "pixel_proposal": polls})
    out = await box.upper_body(stages=_chain())
    assert out == "DENIED at CLOSE 2/3: " + KEEP_EXPIRED + "\nstage 1 reach: played 1.0 s", out
    # stopped while the reach played: the facade's outcome names it; nothing played to the end
    polls = [
        _record("proposed", 1),
        _record("approved", 1, t_resp=1.0, stages=_fates((1.0, None, None))),
        _record("done_stopped", 1, t_resp=1.0, outcome=STOPPED_AT_REACH),
    ]
    box = make_box(probe={**probe, "pixel_proposal": polls})
    out = await box.upper_body(stages=_chain())
    assert out == "ENDED EARLY: " + STOPPED_AT_REACH + "\n[soc=80%]", out
    ev = [e for e in box.events.events if e["kind"] == "device_result" and "stages" in e]
    assert ev[-1]["stages"] == [
        {"name": "reach", "kind": "arm", "duration_s": 1.0},
        {"name": "close", "kind": "gripper", "duration_s": None, "action": "close"},
        {"name": "lift", "kind": "arm", "duration_s": 1.0},
    ]
    # the reflection gate holds for a chain as for one motion, before anything is checked
    box.phase = "reflection"
    assert await box.upper_body(stages=_chain()) == box._phase_block()


# ---- nudge(sideways_m), state()'s line, the once-each decorations, the gates, the runners ----

SIDEWAYS_ALONE = "REFUSED: sideways_m is used alone — turn or step first, then sidestep"
SIDEWAYS_BOUNDS = (
    "REFUSED: sideways_m must be 0.12 to 0.30 m (a shorter step does not happen; a longer one is "
    "a walk)"
)
STEPPED = "stepped 0.19 m left (asked 0.20); heading held within 1.3°; 0.03 m from the target"
#: the drive's snapshot of the right gripper as the facade's get_state passes it through
#: (tests/test_facade_grasp_chain.py::test_get_state_passes_the_drives_grippers_through)
SNAP = {
    "side": "right",
    "state": "HOLDING",
    "reason": "holding 36 mm at 0.50 Nm (expected ~36 mm)",
    "width_mm": 36.0,
    "hold_nm": 0.5,
    "homed": True,
    "frozen": False,
    "fault": None,
    "instance": "abc",
    "age_s": 0.02,
    "stale": False,
    "last_command": {"action": "close", "epoch": 3, "status": "ok", "reason": "", "t": 1.0},
}
#: the service's own words (gripper_core.py: the slip from a hold; the halt's freeze)
LOST = (
    "LOST: the jaws closed from the held width to 30 mm — the object slipped or was pulled out; "
    "holding the jaws closed"
)
FROZE_HALT = "halt: the motion was stopped; jaws damped, not holding"


def _arm_box(toolset: str, probe: dict | None = None):
    """build_toolbox's box on the arm named — its lanes as the server composes them — with the
    endpoints swapped for fakes (tests/device/test_no_tool_name_leaks.py's idiom)."""
    fk = importlib.import_module("fakes")
    box = build_toolbox(DeviceConfig(events_pub="", toolset=toolset))
    box.probe = fk.FakeEndpoint(probe or {})
    box.main = fk.FakeEndpoint({})
    box.events = fk.FakeEvents()
    return box


def _nudge_probe() -> dict:
    """A nudge proposed and, on the first poll, arrived (a dict reply answers every poll)."""
    return {
        "nudge": {"result": "proposed"},
        "pixel_proposal": {
            "status": "ok",
            "proposal": {"t": 3.0, "state": "done_arrived", "outcome": STEPPED, "src": "sidestep"},
        },
        "get_state": {"status": "ok", "soc": 80},
    }


def _nudges(box) -> list:
    return [p for a, p in box.probe.calls if a == "nudge"]


async def test_nudge_sideways_sends_only_when_nonzero_alone_and_within_bounds():
    """sideways_m rides the wire signed and only when non-zero — a plain nudge's params are byte
    for byte what they were — used alone and within the facade's bounds; the twin takes none of
    it; the reflection gate comes first."""
    sig = inspect.signature(Toolbox.nudge)
    assert list(sig.parameters) == ["self", "turn_deg", "forward_m", "sideways_m"]
    assert sig.parameters["sideways_m"].default == 0.0
    doc = " ".join((inspect.getdoc(Toolbox.nudge) or "").split())  # the schema, unwrapped
    for words in ("+ = your LEFT", "0.12 to", "0.30 m", "used ALONE", "takes no sideways_m"):
        assert words in doc, words
    assert "sideways_m" not in inspect.signature(Toolbox.twin_nudge).parameters
    assert "sideways" not in (inspect.getdoc(Toolbox.twin_nudge) or "")
    # the raw arm: signed, at both bounds
    box = _arm_box("raw", _nudge_probe())
    assert "walk" in box.lanes
    out = await box.nudge(sideways_m=0.2)
    assert out.startswith("ARRIVED: " + STEPPED), out
    assert _nudges(box) == [{"turn_deg": 0.0, "forward_m": 0.0, "sideways_m": 0.2}]
    assert (await box.nudge(0.0, 0.0, -0.12)).startswith("ARRIVED")
    assert _nudges(box)[-1] == {"turn_deg": 0.0, "forward_m": 0.0, "sideways_m": -0.12}
    assert (await box.nudge(sideways_m=0.30)).startswith("ARRIVED")
    assert _nudges(box)[-1] == {"turn_deg": 0.0, "forward_m": 0.0, "sideways_m": 0.3}
    # a plain nudge sends today's two keys only, a zero sideways_m included
    assert (await box.nudge(turn_deg=10.0)).startswith("ARRIVED")
    assert _nudges(box)[-1] == {"turn_deg": 10.0, "forward_m": 0.0}
    assert (await box.nudge(forward_m=0.5, sideways_m=0)).startswith("ARRIVED")
    assert _nudges(box)[-1] == {"turn_deg": 0.0, "forward_m": 0.5}
    n = len(_nudges(box))
    # alone: with a turn or a step it is refused before any card
    assert await box.nudge(turn_deg=10.0, sideways_m=0.2) == SIDEWAYS_ALONE
    assert await box.nudge(forward_m=0.3, sideways_m=0.2) == SIDEWAYS_ALONE
    assert await box.nudge(5.0, 0.25, -0.2) == SIDEWAYS_ALONE
    # the bounds: below the gait's step, beyond a sidestep, a NaN, a bool
    for bad in (0.1, 0.119, 0.31, -0.05, -0.5, 1.0, float("nan"), True):
        assert await box.nudge(sideways_m=bad) == SIDEWAYS_BOUNDS, bad
    assert len(_nudges(box)) == n, "a refusal proposes nothing"
    assert not [e for e in box.events.events if e["kind"] == "device_result" and e.get("refused")]
    # the reflection gate, before the arguments
    box.phase = "reflection"
    assert await box.nudge(sideways_m=0.2) == box._phase_block()
    assert await box.nudge(turn_deg=10.0) == box._phase_block()
    assert len(_nudges(box)) == n


def _state(grippers=None) -> dict:
    """The facade's get_state as state() reads it; `grippers` given rides as it came."""
    st = {
        "status": "ok",
        "map_pose": {"position": [1.0, 0.0], "heading_deg": 0.0},
        "soc": 80,
        "path_length": 2.5,
        "armed": True,
        "job_active": False,
        "guard_enabled": False,
        "last_result": None,
    }
    if grippers is not None:
        st["grippers"] = grippers
    return st


async def test_state_line_and_decorations_carry_the_gripper():
    """state() shows the jaws between its last-result clause and the decorations, only when the
    drive serves a gripper (a drive without grippers reports {}: no line); every reading the line
    prints. The decorations push a slip, a fault and a freeze ONCE each on the transition, read
    off the same get_state, the first sight seeding silently (a device restart re-announces
    nothing); a close that ended EMPTY is a result, not news."""
    make_box = importlib.import_module("test_toolbox").make_box
    st = _state({"right": dict(SNAP)})
    box = make_box(probe={"get_state": st})
    out = await box.state()
    assert " · grip R=HOLDING 36 mm 0.50 Nm · L=off" in out, out
    assert out.index("· last: None") < out.index("· grip R=") < out.index("\n[soc=80%]")
    # a drive without grippers: {} or no key at all — no line
    for st_none in (_state({}), _state()):
        box = make_box(probe={"get_state": st_none})
        out = await box.state()
        assert "grip" not in out and out.endswith("· last: None\n[soc=80%]"), out
    # every reading the line prints
    line = dt._grip_state_line
    right = {**SNAP, "state": "READY", "width_mm": 84.0, "reason": ""}
    assert line({"right": right}) == " · grip R=READY 84 mm · L=off"
    assert (
        line({"right": {**SNAP, "frozen": True}})
        == " · grip R=HOLDING 36 mm 0.50 Nm FROZEN · L=off"
    )
    assert line({"right": {**SNAP, "state": "FROZEN", "width_mm": 52.0, "frozen": True}}) == (
        " · grip R=FROZEN 52 mm · L=off"
    )
    assert line({"right": {**SNAP, "state": "FAULT", "width_mm": 12.0, "fault": "rotor 81 C"}}) == (
        " · grip R=FAULT 12 mm — rotor 81 C · L=off"
    )
    assert line({"right": {**SNAP, "state": "FAULT", "width_mm": None, "fault": None}}) == (
        " · grip R=FAULT not homed — holding 36 mm at 0.50 Nm (expected ~36 mm) · L=off"
    )
    assert line({"right": {**SNAP, "state": "OFF", "width_mm": None, "homed": False}}) == (
        " · grip R=OFF not homed · L=off"
    )
    assert line({"right": {**right, "stale": True, "age_s": 3.2}}) == (
        " · grip R=READY 84 mm (telemetry stale 3.2 s) · L=off"
    )
    unknown = {  # the drive's block before the service ever spoke (link.state)
        "side": "right",
        "state": "UNKNOWN",
        "stale": True,
        "age_s": None,
        "reason": "no telemetry from the gripper service",
        "last_command": None,
        "last_fire": None,
    }
    assert line({"right": unknown}) == " · grip R=UNKNOWN (no telemetry) · L=off"
    # a left the drive serves reads too (v1 never starts one: without it the line says off)
    left = {**SNAP, "side": "left", "state": "OFF", "width_mm": None, "homed": False}
    assert line({"right": right, "left": left}) == " · grip R=READY 84 mm · L=OFF not homed"
    assert line({"left": {**SNAP, "side": "left"}}) == " · grip R=off · L=HOLDING 36 mm 0.50 Nm"
    assert line({}) == "" and line(None) == "" and line("x") == "" and line({"right": {}}) == ""
    # a width that is not a number never formats
    assert line({"right": {**right, "width_mm": True}}) == " · grip R=READY not homed · L=off"

    # the decorations: once per transition, the first sight silent
    st = _state({"right": dict(SNAP)})
    box = make_box(probe={"get_state": st})
    assert "GRIPPER" not in await box._decorations()  # HOLDING first seen: seeds silently
    assert box._grip_seen == {"right": ("HOLDING", False)}
    st["grippers"]["right"] = {**SNAP, "state": "EMPTY", "width_mm": 30.0, "reason": LOST}
    d = await box._decorations()
    assert "GRIPPER right: the object slipped — " + LOST in d, d
    assert "GRIPPER" not in await box._decorations()  # once
    assert box._grip_seen == {"right": ("EMPTY", False)}
    # it rides state() like every decoration, after the line
    st["grippers"]["right"] = {**SNAP, "state": "FAULT", "width_mm": 12.0, "fault": "rotor 81 C"}
    out = await box.state()
    assert "grip R=FAULT 12 mm — rotor 81 C" in out, out
    assert "GRIPPER right FAULT: rotor 81 C — a person resets it" in out, out
    assert out.index("grip R=FAULT") < out.index("GRIPPER right FAULT")
    assert "GRIPPER" not in await box.state()
    # a fresh hold is not news; its freeze is, once
    st["grippers"]["right"] = dict(SNAP)
    assert "GRIPPER" not in await box._decorations()
    st["grippers"]["right"] = {**SNAP, "frozen": True, "reason": FROZE_HALT}
    d = await box._decorations()
    assert "GRIPPER right froze at 36 mm (a HALT/STOP): " + FROZE_HALT in d, d
    assert "GRIPPER" not in await box._decorations()
    assert box._grip_seen == {"right": ("HOLDING", True)}
    # the state FROZEN (a stop mid-motion), from READY
    st["grippers"]["right"] = dict(right)
    assert "GRIPPER" not in await box._decorations()
    st["grippers"]["right"] = {
        **right,
        "state": "FROZEN",
        "width_mm": 52.0,
        "frozen": True,
        "reason": FROZE_HALT,
    }
    d = await box._decorations()
    assert "GRIPPER right froze at 52 mm (a HALT/STOP): " + FROZE_HALT in d, d
    assert "GRIPPER" not in await box._decorations()
    # a close that ended EMPTY is the tool's result, not news
    st["grippers"]["right"] = dict(right)
    await box._decorations()
    st["grippers"]["right"] = {
        **right,
        "state": "EMPTY",
        "width_mm": 3.0,
        "reason": "closed to 3 mm: nothing between the jaws",
    }
    assert "GRIPPER" not in await box._decorations()
    # the slip is certified by its reason: the pair last seen may lag at GRASPING (the drive's
    # snapshot is one publish behind the service)
    st["grippers"]["right"] = {**right, "state": "GRASPING", "width_mm": 60.0}
    await box._decorations()
    st["grippers"]["right"] = {**SNAP, "state": "EMPTY", "width_mm": 30.0, "reason": LOST}
    assert "the object slipped" in await box._decorations()
    # a device restart: the first sight of slipped, faulted or frozen jaws re-announces nothing
    for g in (
        {**SNAP, "state": "EMPTY", "width_mm": 30.0, "reason": LOST},
        {**SNAP, "state": "FAULT", "fault": "rotor 81 C"},
        {**SNAP, "frozen": True, "reason": FROZE_HALT},
        {**right, "state": "FROZEN", "frozen": True, "reason": FROZE_HALT},
    ):
        fresh = make_box(probe={"get_state": _state({"right": g})})
        assert "GRIPPER" not in await fresh._decorations(), g["state"]
        assert "GRIPPER" not in await fresh._decorations()
    # a drive that serves no gripper: nothing seen, nothing pushed; a malformed block is skipped
    box = make_box(probe={"get_state": _state()})
    assert "GRIPPER" not in await box._decorations() and box._grip_seen == {}
    box = make_box(probe={"get_state": _state({"right": "READY", "left": None})})
    assert "soc=80%" in await box._decorations() and box._grip_seen == {}
    # _grip_news alone: the pair to remember is the snapshot's, the line the transition's
    assert dt._grip_news("right", None, SNAP) == (("HOLDING", False), None)
    assert dt._grip_news("right", ("HOLDING", False), SNAP) == (("HOLDING", False), None)
    assert dt._grip_news("right", ("FAULT", False), {**SNAP, "state": "FAULT"}) == (
        ("FAULT", False),
        None,
    )
    assert dt._grip_news(
        "right", ("HOLDING", True), {**SNAP, "state": "FROZEN", "frozen": True}
    ) == (
        ("FROZEN", True),
        "GRIPPER right froze at 36 mm (a HALT/STOP): holding 36 mm at 0.50 Nm (expected ~36 mm)",
    )


def test_motion_tools_and_the_codex_text_name_gripper():
    """The runners' gate and the Codex discipline text know the jaws: mcp__device__gripper is a
    motion tool (denied during reflection in the process the SDK asks — run_agent_codex derives
    its list from it), the discipline list names it among the device tools (the regex of
    tests/test_refs_head_camera.py) and among the motion tools that return when the motion ended."""
    sys.path.insert(0, str(REPO / "scripts/coding_agent"))
    run_agent = importlib.import_module("run_agent")
    codex = importlib.import_module("run_agent_codex")
    assert run_agent.MOTION_TOOLS == (
        "mcp__device__goto",
        "mcp__device__walk",
        "mcp__device__nudge",
        "mcp__device__upper_body",
        "mcp__device__gripper",
    )
    assert codex.MOTION_TOOLS == ("goto", "walk", "nudge", "upper_body", "gripper")
    served = _served(toolset="raw")
    assert set(codex.MOTION_TOOLS) <= served
    # the discipline text
    src = (REPO / "scripts/coding_agent/run_agent_codex.py").read_text()
    m = re.search(r"Call the device tools \(([^)]*)\)", src)
    assert m, "the tool discipline line"
    names = {n.strip() for n in m.group(1).replace("\n", " ").split(",")}
    assert "gripper" in names
    assert {"head_look", "point_to_3d", "walk", "upper_body", "nudge", "state"} <= names
    assert names <= served, names - served
    m2 = re.search(r"A motion tool \(([^)]*)\)", codex.CODEX_TOOL_DISCIPLINE)
    assert m2 and [n.strip() for n in m2.group(1).split(",")] == list(codex.MOTION_TOOLS)
    assert "the jaws stopped" in codex.CODEX_TOOL_DISCIPLINE
    # the SDK gate denies the jaws during reflection before any other rule is consulted
    sdk = pytest.importorskip("claude_agent_sdk")
    gate = run_agent.make_gate(None, REPO, phase={"name": "reflection"})
    for tool in run_agent.MOTION_TOOLS:
        res = asyncio.run(gate(tool, {}, None))
        assert isinstance(res, sdk.PermissionResultDeny) and "reflection" in res.message, tool
