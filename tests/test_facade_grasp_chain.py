"""The facade's side of a grasp: nav_upper_body(stages) turns ONE
agent call into one card per stage on ONE slot t; the chain's rows live in the facade's private
store, not on the record; a stage-less card's record stays byte-identical to an arm card's; the chain
is served in the coding-agent lane only; every card waits for a person's GO; get_state passes the
drive's gripper telemetry through.

Harness: tests/test_upper_body_trajectories.py's facade (built by __new__ with a fake drive) plus
the lane beacon as tests/test_walk_corridor.py sets it.
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import test_drive_keep_window as keep_window
from test_facade_grasp_picture import PV, TODAYS_KEYS
from test_upper_body_trajectories import ROWS, _facade

from capra.nav.map.occupancy import OCCUPIED, UNKNOWN, OccupancyGrid

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))

nav_facade = importlib.import_module("nav_facade")
NF = nav_facade.NavFacade

#: the plain GO (tests/test_facade_grasp_picture.py's _go): no card identity
CLASSIC_GO = {"x": 0.0, "y": 0.0, "turn_deg": 0, "execute": True, "stamp": True,
              "approved_by": "deck_human"}


def _go(f, **params) -> dict:
    """The deck's go() (capra/web/static/g1_agent_deck.html): x/y/turn 0, execute, stamp,
    approved_by — and the identity of the card it saw:
    stage_k (p.stage ? p.stage.k : undefined) and t_stage (p.t_stage), each sent only when the
    record carries it, as JSON.stringify drops an undefined. `params` override (a stale GO)."""
    p = f._pixel_proposal
    seen = {"stage_k": (p.get("stage") or {}).get("k"), "t_stage": p.get("t_stage")}
    seen = {k: v for k, v in seen.items() if v is not None}
    return f.dispatch("nav_leg", {**CLASSIC_GO, **seen, **params})

#: the record of a chain's card: the keys, then the stage fields (no leg/leg_pending)
STAGE_KEYS = TODAYS_KEYS + ["stages", "stage", "stage_pending", "keep_s", "t_stage"]
#: the drive's refusal of an upper_body_traj whose `over` names a keep that is gone
KEEP_GONE = "the kept pose is gone (its keep ended): not played from relaxed arms"
_END = ROWS[1][1:]  # the reach's final pose (17 joints)
#: a lift that starts where the reach ends and raises joints 9 and 10 by 0.2 rad (11 deg)
LIFT = [[0.0] + _END, [2.0] + _END[:9] + [1.75, 1.75] + _END[11:]]
#: a lift whose row 0 is 0.40 rad off the reach's end at joint 9: outside the 0.3 rad belt
LIFT_OFF = [
    [0.0] + _END[:9] + [1.95, 1.55] + _END[11:],
    [2.0] + _END[:9] + [1.95, 1.55] + _END[11:],
]


def _stages(lift=LIFT) -> list[dict]:
    """Chain A: reach (an arm stage, the grasp side on it), close (the right jaws), lift."""
    return [
        {
            "kind": "arm",
            "name": "reach",
            "rows": ROWS,
            "side": "right",
            "summary": "reach for the bag",
        },
        {
            "kind": "gripper",
            "name": "close",
            "side": "right",
            "action": "close",
            "hold_nm": 0.5,
            "expect_width_mm": 36,
        },
        {"kind": "arm", "name": "lift", "rows": lift},
    ]


def _lane_facade():
    f = _facade()
    f._lane_st = {"name": "coding_agent", "t": time.time()}
    return f


def test_a_stage_less_record_is_byte_identical_to_todays():
    # no lane needed: the stage-less call is not gated (the arms without the tool never call it)
    for extra in ({}, {"preview": None}, {"stages": None}):
        f = _facade()
        f._chain = {"t": 1.0, "stages": [], "hold": False, "summary": ""}  # a stale store
        r = f.dispatch("nav_upper_body", {"rows": ROWS, "summary": "tuck", **extra})
        assert r["result"] == "proposed"
        p = f._pixel_proposal
        assert list(p) == TODAYS_KEYS
        want = {
            "status": "ok",
            "x": 0.0,
            "y": 0.0,
            "range_m": 0.0,
            "turn_deg": 0.0,
            "src": "upper_body",
            "route": {
                "status": "upper_body",
                "reason": "upper body: 2 rows over 2.0 s, largest joint move 37° — tuck",
                "waypoints": [],
                "length_m": 0.0,
            },
            "rows": ROWS,
            "hold": False,
            "t": p["t"],
            "state": "proposed",
        }
        assert json.dumps(p) == json.dumps(want)
        assert f._chain is None  # a stage-less card is a chain of one: nothing stored
    # with a picture: the record, the block last
    f = _facade()
    f.dispatch("nav_upper_body", {"rows": ROWS, "hold": True, "preview": copy.deepcopy(PV)})
    p = f._pixel_proposal
    assert list(p) == TODAYS_KEYS + ["preview"] and p["preview"] == PV and p["hold"] is True
    assert "hold the final pose" in p["route"]["reason"]
    # the row belt is one helper now, its three texts unchanged
    f = _facade()
    bad = f.dispatch("nav_upper_body", {"rows": [[0.0] * 18]})
    assert bad["message"] == "rows must be 2..64 entries of [t_s, 17 targets]"
    bad = f.dispatch("nav_upper_body", {"rows": [list(ROWS[0]), [2.0, "x"] + ROWS[1][2:]]})
    assert bad["message"] == "rows must be numeric"
    bad = f.dispatch("nav_upper_body", {"rows": [list(ROWS[0]), [2.0, 6.0] + ROWS[1][2:]]})
    assert bad["message"] == "rows must be finite and joint targets within ±π rad"
    assert f._pixel_proposal == {} and f._chain is None


def test_a_chain_proposes_stage_1_with_the_stage_fields_and_the_lane_gate():
    f = _lane_facade()
    r = f.dispatch(
        "nav_upper_body", {"stages": _stages(), "hold": True, "summary": "pick up the bag"}
    )
    assert r["result"] == "proposed" and r["route"]["status"] == "upper_body"
    assert r["route"]["reason"].startswith("REACH 1/3 ·")
    assert r["reason"] == "shadow mode — upper-body motion proposed to the operator's deck"
    p = f._pixel_proposal
    assert list(p) == STAGE_KEYS
    assert p["stage"] == {"k": 1, "n": 3, "name": "reach", "kind": "arm", "side": "right"}
    assert p["route"] == {
        "status": "upper_body",
        "reason": "REACH 1/3 · upper body: 2 rows over 2.0 s, largest joint move 37° — reach for "
        "the bag",
        "waypoints": [],
        "length_m": 0.0,
    }
    # the record mirrors stage 1: its rows, NO hold (a parked reach pose must never be re-tucked
    # on a later walk; only the last arm stage carries the tool's hold), no preview
    assert p["rows"] == ROWS and p["hold"] is False and p["src"] == "upper_body"
    assert p["state"] == "proposed" and p["stage_pending"] is False
    assert p["keep_s"] == NF.STAGE_KEEP_S == 30.0 and p["t_stage"] == p["t"]
    pending = {"state": "pending", "t_resp": None, "outcome": ""}
    assert p["stages"] == [
        {"k": 1, "name": "reach", "kind": "arm", "side": "right", **pending},
        {
            "k": 2,
            "name": "close",
            "kind": "gripper",
            "side": "right",
            "action": "close",
            "hold_nm": 0.5,
            **pending,
        },
        {"k": 3, "name": "lift", "kind": "arm", **pending},
    ]
    json.dumps(p)  # the probe sends it as JSON; the deck and the recorder read it there
    assert f.dispatch("pixel_proposal", {})["proposal"] == p
    # the chain itself lives in the private store, keyed by the card's t
    c = f._chain
    assert c["t"] == p["t"] and c["hold"] is True and c["summary"] == "pick up the bag"
    assert [s["k"] for s in c["stages"]] == [1, 2, 3]
    assert c["stages"][0]["rows"] == ROWS and c["stages"][0]["hold"] is False
    assert c["stages"][2]["rows"] == LIFT and c["stages"][2]["hold"] is True
    assert c["stages"][1] == {
        "k": 2,
        "kind": "gripper",
        "name": "close",
        "side": "right",
        "action": "close",
        "hold_nm": 0.5,
        "expect_width_mm": 36.0,
    }
    # a stage's own summary stands; the chain's stands in for a stage without one
    assert c["stages"][0]["summary"] == "reach for the bag"
    assert c["stages"][2]["summary"] == "pick up the bag"
    # the later cards' texts, as the runner writes them at a flip
    assert (
        f._stage_text(c["stages"][2])
        == "upper body: 2 rows over 2.0 s, largest joint move 11°, hold the final pose — pick up "
        "the bag"
    )
    assert f._stage_text(c["stages"][1]) == "close at 0.50 Nm (expect ~36 mm)"
    assert f._stage_text({"kind": "gripper", "action": "close"}) == "close until the jaws stop"
    assert f._stage_text({"kind": "gripper", "action": "open", "width_mm": 80.0}) == "open to 80 mm"
    assert f._stage_text({"kind": "gripper", "action": "open"}) == "open fully"
    assert f._stage_text({"kind": "gripper", "action": "release"}) == "open fully"
    # a second proposal while the card waits re-attaches, as today — chain or not
    assert f.dispatch("nav_upper_body", {"stages": _stages()})["result"] == "pending"
    assert f.dispatch("nav_upper_body", {"rows": ROWS})["result"] == "pending"
    assert f._chain is c

    # the picture rides the stage it belongs to: on the record while that stage is current
    f = _lane_facade()
    st = _stages()
    st[0]["preview"] = copy.deepcopy(PV)
    f.dispatch("nav_upper_body", {"stages": st})
    p = f._pixel_proposal
    assert list(p) == TODAYS_KEYS + ["preview"] + STAGE_KEYS[len(TODAYS_KEYS) :]
    assert p["preview"] == PV and f._chain["stages"][0]["preview"] == PV
    assert f._chain["stages"][2]["preview"] is None
    # a gripper stage first: the card carries no rows and no hold; its name defaults to the action
    f = _lane_facade()
    f.dispatch(
        "nav_upper_body",
        {
            "stages": [{"kind": "gripper", "side": "right", "action": "open", "width_mm": 80}]
            + _stages()
        },
    )
    p = f._pixel_proposal
    assert p["rows"] == [] and p["hold"] is False
    assert p["stage"] == {
        "k": 1,
        "n": 4,
        "name": "open",
        "kind": "gripper",
        "side": "right",
        "action": "open",
        "width_mm": 80.0,
    }
    assert p["route"]["reason"] == "OPEN 1/4 · open to 80 mm"

    # the lane gate: no beacon, a stale one (older than LANE_TTL_S) and another lane all refuse
    silent = _facade()
    stale = _facade()
    stale._lane_st = {"name": "coding_agent", "t": time.time() - 200.0}
    other = _facade()
    other._lane_st = {"name": "other_lane", "t": time.time()}
    for f, beacon in ((silent, "silent"), (stale, "silent"), (other, "other_lane")):
        r = f.dispatch("nav_upper_body", {"stages": _stages()})
        assert r["status"] == "error"
        assert r["message"] == (
            f"stage chains are served in the coding-agent lane only (lane beacon: {beacon})"
        )
        assert f._pixel_proposal == {} and f._chain is None
    # the belts, each with its named text; nothing proposed, nothing stored
    close = _stages()[1]
    cases = [
        (_stages() * 2 + _stages()[:1], "give 2 to 6 stages"),  # seven
        (_stages()[:1], "give 2 to 6 stages"),  # one
        ("reach,close,lift", "give 2 to 6 stages"),
        (
            _stages(lift=LIFT_OFF),
            "stage 3 (lift) must start where stage 1 (reach) ends: joint 9 is 0.40 rad off "
            "(belt 0.3 rad)",
        ),
        (
            [_stages()[0], {**close, "side": "up"}, _stages()[2]],
            "stage 2 (close): side must be right or left",
        ),
        (
            [_stages()[0], {**close, "action": "squeeze"}, _stages()[2]],
            "stage 2 (close): action must be open, close or release",
        ),
        (
            [_stages()[0], {**close, "expect_width_mm": float("nan")}, _stages()[2]],
            "stage 2 (close): expect_width_mm must be a finite number",
        ),
        (
            [_stages()[0], {**close, "hold_nm": True}, _stages()[2]],
            "stage 2 (close): hold_nm must be a finite number",
        ),
        (
            [{**_stages()[0], "preview": {**copy.deepcopy(PV), "kind": "walk"}}, close],
            "preview refused at stage 1: kind must be 'grasp'",
        ),
        (
            [_stages()[0], close, {**_stages()[2], "rows": [[0.0] * 18]}],
            "stage 3 (lift): rows must be 2..64 entries of [t_s, 17 targets]",
        ),
        (
            [_stages()[0], close, {**_stages()[2], "side": "both"}],
            "stage 3 (lift): side must be 'left' or 'right'",
        ),
        ([_stages()[0], {**close, "kind": "jaw"}], "stage 2: kind must be 'arm' or 'gripper'"),
        (
            [_stages()[0], "close"],
            "stage 2: each stage is an object with kind, name and its fields",
        ),
        (
            [{**_stages()[0], "name": " "}, close],
            "stage 1: name must be a short word (reach, close, lift, ...)",
        ),
    ]
    for stages, says in cases:
        f = _lane_facade()
        r = f.dispatch("nav_upper_body", {"stages": stages, "hold": True})
        assert r == {"status": "error", "message": says}, (stages, r)
        assert f._pixel_proposal == {} and f._chain is None
    # a join is checked between consecutive ARM stages across the gripper stage between them,
    # and never against a gripper stage; a join inside the belt passes
    at_belt = [[0.0] + _END[:9] + [1.84, 1.55] + _END[11:], LIFT[1]]
    f = _lane_facade()
    assert f.dispatch("nav_upper_body", {"stages": _stages(lift=at_belt)})["result"] == "proposed"


def test_get_state_passes_the_drives_grippers_through():
    f = _lane_facade()
    f._path_total = 0.0
    snap = {
        "right": {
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
    }
    base = f.drive.state
    f.drive.state = lambda: {**base(), "grippers": snap}
    st = f.get_state()
    assert st["grippers"] == snap  # the drive's block as it came: the device and the deck read it
    assert st["job_active"] is False and "last_result" in st and "last_halt" in st
    assert f.dispatch("get_state", {})["grippers"] == snap
    json.dumps(st)
    # a drive that serves no gripper (started without --grippers) reports {}, as does a null
    for none in ({}, {"grippers": None}, {"grippers": {}}):
        f.drive.state = lambda none=none: {**base(), **none}
        assert f.get_state()["grippers"] == {}
    # a drive that is down still answers as today (its error, no grippers key)
    f.drive.state = lambda: {"status": "error", "message": "drive unreachable"}
    assert f.get_state() == {"status": "error", "message": "drive unreachable"}


def test_the_probe_serves_nav_gripper_and_the_chain_constants_match_the_drive_and_the_service():
    assert "nav_gripper" in nav_facade.PROBE_OK and "nav_upper_body" in nav_facade.PROBE_OK
    assert "nav_gripper" not in nav_facade.NAV_WRITE  # proposes only; the GO is nav_leg's
    assert NF.STAGE_MAX == 6 and NF.STAGE_KEEP_S == 30.0 and NF.KEEP_EXPIRY_GRACE_S == 2.0
    assert NF.GRIP_WAIT_S == 12.0 and NF.GRIPPER_SIDES == ("right", "left")
    assert NF.GRIPPER_ACTIONS == ("open", "close", "release")
    assert NF._chain is None
    # the join belt IS the drive's row-0 gate at a splice: one number, not two that drift
    ds = importlib.import_module("drive_server")
    assert NF.STAGE_JOIN_TOL_RAD == ds.UB_START_TOL == 0.3
    # the states a gripper stage waits out are the service's own MOTION_STATES
    gc = importlib.import_module("gripper_core")
    assert NF.GRIP_MOTION_STATES == tuple(gc.MOTION_STATES)
    # the outcomes a jaw stage may settle in, by action: the service's own settled states, one
    # table per action, every served action in it — anything else settled is a stop
    assert NF.GRIP_OUTCOMES == {
        "close": ("HOLDING", "EMPTY"),
        "open": ("READY",),
        "release": ("READY",),
    }
    assert set(NF.GRIP_OUTCOMES) == set(NF.GRIPPER_ACTIONS)
    for states in NF.GRIP_OUTCOMES.values():
        assert set(states) <= set(gc.STATES) - set(gc.MOTION_STATES) - {"OFF", "FAULT", "FROZEN"}
    # open/close ride the drive's token-gated verb; release is the tokenless tap — the drive's
    # verb set has no 'release', so a release stage can never be sent as one
    assert set(NF.GRIPPER_ACTIONS) - {"release"} <= ds.GRIPPER_VERBS
    assert "release" not in ds.GRIPPER_VERBS and "gripper_release" not in ds.DRIVE_TOKEN_REQUIRED


@pytest.mark.parametrize("stages", [None, []])
def test_an_absent_or_empty_stages_list_reads_as_it_should(stages):
    f = _lane_facade()
    r = f.dispatch("nav_upper_body", {"rows": ROWS, "stages": stages})
    if stages is None:  # an explicit null is a stage-less card
        assert r["result"] == "proposed" and list(f._pixel_proposal) == TODAYS_KEYS
    else:  # an empty chain is a chain, and too short
        assert r == {"status": "error", "message": "give 2 to 6 stages"}


# ---- the GO, the stage runner and the watcher (facade step 2 of 3) -------------------------


class FakeDrive2:
    """The drive as docs/WIRE.md describes it. upper_body_traj takes keep_s: the job
    plays PLAY_S, then KEEPS (job {type upper_body, tag, phase, keep_left_s}) for the keep it
    granted (clamped to KEEP_CAP_S, echoed in accepted.keep_s); a matching upper_body_traj over
    a keeping job splices (spliced True, the old job's result {done, keep_ended 'superseded'}
    becomes last_result), and one naming a kept job (`over`) that is not keeping is refused
    KEEP_GONE; the keep's end writes {done, keep_ended 'expired', kept_s}.
    gripper -> {ok, queued, epoch} with last_command {epoch, status, t} written AT THE REPLY (the
    real link's ordering: the service replies 1-3 ms after the request, before
    anything moves), the snapshot flipping to GRASPING/MOVING on the service's next telemetry
    LAG_S later (its t_wall the publish time; the old frame stands, stamp and all, until then)
    and settling JAW_S after the accept; gripper_release -> {ok, sent, seq} at once and the
    link's last_fire {action 'release', seq, t_sent, t_ack None} — the service acknowledges it
    `ack_s` later (the real link fires and retries in the background:
    delayed delivery), t_ack landing then and only then the jaws moving: RELEASING (after LAG_S)
    then READY; `ack_never` leaves it unacknowledged; `release_moves` False models jaws already
    open (the service moves nothing, the old READY frame is re-published);
    upper_body_release {over?} -> {released, keep_ended}, ending a keep only when one carries
    the named tag (the drive's rule); stop -> the job gone {stopped}, a jaw motion in
    flight FROZEN (a hold keeps holding, frozen True), last_command untouched, the drive's halt
    fired (last_fire {action 'halt'}). move_delta (the sidestep) ->
    {ok, accepted {dx, dy, dtheta_deg}}, job {type move_delta} for PLAY_S, then last_result
    {arrived | delta_as, err_m, err_yaw_deg, traveled_m, ...} as MoveDeltaJob._finish writes it.
    Knobs: refuse (by action, or by ('upper_body_traj', tag)), end_as, close_as, expire_now,
    sticky, grip_refuse, delta_as, ack_s, ack_never, release_moves."""

    PLAY_S = 0.3
    JAW_S = 0.3
    #: the service's telemetry lag behind its reply: the frame carrying the motion state is its
    #: next publish (PUB_EVERY 4 at LOOP_HZ 200: up to 20 ms later)
    LAG_S = 0.03
    KEEP_CAP_S = 30.0
    #: the delayed delivery the review reproduced: the service acknowledges the release this
    #: much later (a busy second: an enable); READY frames before it must not count
    ACK_LATE_S = 0.3

    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()
        self.job = None
        self.last_result = None
        self.refuse = {}
        self.end_as = "done"  # how a play's job ends: done | stopped | halt
        self.close_as = "HOLDING"  # what a close settles as: HOLDING | EMPTY
        self.expire_now = False  # the keep ends now, 'expired'
        self.sticky = False  # the keep never ends by itself (the facade's backstop)
        self.grip_refuse = None  # the service refuses the next open/close with this reason
        self.delta_as = "arrived"  # how a move_delta ends: arrived | stall | timeout | stopped
        self.epoch = 0
        self.jaw = None  # a jaw motion in flight: (verb, t_done, epoch, width_mm)
        self.lag = None  # the motion state not yet published: (t_publish, state)
        self.delta = None  # a sidestep in flight: (t_done, dy)
        self.ack_s = 0.0  # the service's reply to a fired release lands this much after the tap
        self.ack_never = False  # the release is never acknowledged (the service is away)
        self.release_moves = True  # False: the jaws are open already, the service moves nothing
        self.ack_at = None  # a fired release awaiting its ack: (t_ack,)
        self.fire = None  # the link's last_fire record, as the drive relays it
        self.seq = 6  # the drive's gripper stamp
        self.grip = {
            "side": "right",
            "state": "READY",
            "reason": "",
            "width_mm": 84.0,
            "hold_nm": 0.5,
            "homed": True,
            "frozen": False,
            "fault": None,
            "instance": "i1",
            "age_s": 0.02,
            "stale": False,
            "last_command": None,
            "t_wall": round(time.time(), 3),  # the frame's publish time (gripper_server.py)
        }

    def _done(self, j, now, ended):
        kept = 0.0 if j["t_keep0"] is None else round(now - j["t_keep0"], 2)
        return {
            "status": "done",
            "tag": j["tag"],
            "elapsed_s": round(now - j["t0"], 2),
            "held": bool(j["hold"]),
            "final_pose": list(j["rows"][-1][1:]),
            "keep_s": j["keep_s"],
            "kept_s": kept,
            "keep_ended": ended,
            "note": "",
        }

    def _tick(self):
        now = time.time()
        j = self.job
        if j is not None:
            if j["phase"] == "playing" and now >= j["t_end"]:
                if self.end_as != "done":
                    self.job, self.last_result = None, {"status": self.end_as, "source": "deck"}
                elif j["keep_s"] > 0:
                    j["phase"], j["t_keep0"] = "keeping", now
                else:
                    self.job, self.last_result = None, self._done(j, now, None)
            elif j["phase"] == "keeping" and (
                self.expire_now or (not self.sticky and now - j["t_keep0"] >= j["keep_s"])
            ):
                self.job, self.last_result = None, self._done(j, now, "expired")
        d = self.delta
        if d is not None and now >= d[0]:
            self.delta = None
            dy = d[1]
            if self.delta_as == "arrived":
                self.last_result = {
                    "status": "arrived",
                    "err_m": 0.03,
                    "err_yaw_deg": -1.3,
                    "traveled_m": round(abs(dy) - 0.01, 3),
                    "commanded": {"dx": 0.0, "dy": dy, "dtheta_deg": 0.0},
                    "iters": 1,
                    "elapsed_s": 1.2,
                }
            else:
                self.last_result = {
                    "status": self.delta_as,
                    "err_m": 0.12,
                    "err_yaw_deg": 0.4,
                    "traveled_m": 0.08,
                    "commanded": {"dx": 0.0, "dy": dy, "dtheta_deg": 0.0},
                    "iters": 3,
                    "elapsed_s": 4.0,
                }
        g = self.grip
        ack = self.ack_at
        if ack is not None and now >= ack[0]:
            # the service took the release and replied ok: the link's record gets its t_ack, and
            # the jaws move from here (the old frame stands until the service's next publish)
            self.ack_at = None
            self.fire = {**self.fire, "t_ack": round(now, 3)}
            if self.release_moves:
                self.jaw = ("release", now + self.JAW_S, None, 91.0)
                self.lag = (now + self.LAG_S, "RELEASING")
        lag = self.lag
        if lag is not None and now >= lag[0]:
            # the service's next publish: the frame that carries the motion state
            self.lag = None
            g.update(state=lag[1], frozen=False, t_wall=round(now, 3))
        elif lag is None:
            g["t_wall"] = round(now, 3)  # published at 50 Hz: a fresh frame on every read
        # (a lag still pending: the last published frame stands, its t_wall with it)
        jaw = self.jaw
        if jaw is not None and now >= jaw[1]:
            verb, _, _, width = jaw
            self.jaw = self.lag = None
            if verb == "close" and self.close_as == "HOLDING":
                g.update(
                    state="HOLDING",
                    width_mm=36.0,
                    hold_nm=0.5,
                    reason="holding 36 mm at 0.50 Nm (expected ~36 mm)",
                )
            elif verb == "close":
                g.update(
                    state="EMPTY",
                    width_mm=3.0,
                    hold_nm=0.1,
                    reason="closed to 3 mm: nothing between the jaws",
                )
            elif verb == "open":
                g.update(state="READY", width_mm=width, reason="")
            else:
                g.update(state="READY", width_mm=91.0, reason="released: jaws open")
            g["t_wall"] = round(now, 3)

    def call(self, action, params=None, **kw):
        p = dict(params or {})
        with self.lock:
            self.calls.append((action, p))
            self._tick()
            now = time.time()
            why = self.refuse.get(action)
            if action == "upper_body_traj" and not why:
                why = self.refuse.get((action, p.get("tag")))
            if why:
                return {"status": "error", "message": why}
            if action == "upper_body_traj":
                old = self.job
                spliced = old is not None and old["phase"] == "keeping"
                if old is not None and not spliced:
                    return {
                        "status": "error",
                        "message": "a motion job is already active (stop it first)",
                    }
                # `over` names the kept job to splice over: refused unless it is STILL keeping
                # (the drive's own rule, checked under its lock)
                over = p.get("over")
                if over is not None and not (spliced and old["tag"] == over):
                    return {"status": "error", "message": KEEP_GONE}
                if spliced:
                    self.last_result = self._done(old, now, "superseded")
                else:
                    self.last_result = None
                keep = min(float(p.get("keep_s") or 0.0), self.KEEP_CAP_S)
                self.job = {
                    "tag": p.get("tag"),
                    "phase": "playing",
                    "hold": bool(p.get("hold")),
                    "keep_s": keep,
                    "rows": p["rows"],
                    "t0": now,
                    "t_end": now + self.PLAY_S,
                    "t_keep0": None,
                }
                return {
                    "status": "ok",
                    "spliced": spliced,
                    "accepted": {
                        "rows": len(p["rows"]),
                        "duration_s": float(p["rows"][-1][0]),
                        "hold": bool(p.get("hold")),
                        "keep_s": keep,
                    },
                }
            if action == "move_delta":
                if self.job is not None or self.delta is not None:
                    return {
                        "status": "error",
                        "message": "a motion job is already active (stop it first)",
                    }
                dx, dy = float(p.get("dx") or 0.0), float(p.get("dy") or 0.0)
                self.last_result = None
                self.delta = (now + self.PLAY_S, dy)
                return {
                    "status": "ok",
                    "accepted": {"dx": dx, "dy": dy, "dtheta_deg": float(p.get("dtheta_deg") or 0)},
                }
            if action == "gripper":
                self.epoch += 1
                # the link writes last_command when the service REPLIES — before anything moves;
                # the snapshot shows the motion only on the service's next publish (LAG_S)
                status, reason = "ok", ""
                if self.grip_refuse:
                    status, reason, self.grip_refuse = "refused", self.grip_refuse, None
                else:
                    self.jaw = (
                        p["verb"],
                        now + self.JAW_S,
                        self.epoch,
                        float(p.get("width_mm") or 91),
                    )
                    self.lag = (now + self.LAG_S, "GRASPING" if p["verb"] == "close" else "MOVING")
                self.grip["last_command"] = {
                    "action": p["verb"],
                    "epoch": self.epoch,
                    "status": status,
                    "reason": reason,
                    "t": round(now, 3),
                }
                return {
                    "status": "ok",
                    "side": p.get("side", "right"),
                    "queued": p["verb"],
                    "epoch": self.epoch,
                    "message": "sent to the gripper service; its outcome is in get_state "
                    "grippers.right.last_command",
                }
            if action == "gripper_release":
                # fire-and-forget on the drive: the reply comes back at once with the stamp; the
                # link records the fire and, when the service replies ok, its t_ack (_tick)
                self.seq += 1
                self.fire = {"action": "release", "seq": self.seq, "t_sent": round(now, 3),
                             "t_ack": None}
                self.ack_at = None if self.ack_never else (now + self.ack_s,)
                return {"status": "ok", "side": p.get("side", "right"), "sent": "release",
                        "seq": self.seq}
            if action == "upper_body_release":
                j = self.job
                keeping = j is not None and j["phase"] == "keeping"
                over = p.get("over")
                if over is not None and not (keeping and j["tag"] == over):
                    return {"status": "ok", "released": False, "keep_ended": False,
                            "reason": "no keep of that tag"}
                if keeping:
                    self.job, self.last_result = None, self._done(j, now, "released")
                return {"status": "ok", "released": True, "keep_ended": keeping}
            if action == "stop":
                had = self.job is not None or self.delta is not None
                self.job = self.delta = None
                if had:
                    self.last_result = {"status": "stopped"}
                # the drive's halt tier reaches the service: a motion in flight (published or
                # still on the lag) freezes where it is, a hold keeps holding frozen — and
                # last_command stays as the reply left it (the link never rewrites it)
                if self.jaw is not None or self.grip["state"] in NF.GRIP_MOTION_STATES:
                    self.grip.update(
                        state="FROZEN",
                        frozen=True,
                        reason="halt: the motion was stopped; jaws damped, not holding",
                        t_wall=round(now, 3),
                    )
                    self.jaw = self.lag = None
                elif self.grip["state"] == "HOLDING":
                    self.grip.update(frozen=True, t_wall=round(now, 3))
                # the drive's halt tier is a fire too: the link's record is now the halt's (a
                # release still awaiting its ack is superseded by the service's seq order)
                self.seq += 1
                self.fire = {"action": "halt", "seq": self.seq, "t_sent": round(now, 3),
                             "t_ack": round(now, 3)}
                self.ack_at = None
                return {"status": "ok", "stopped_job": had}
            return {"status": "ok"}

    def state(self):
        with self.lock:
            self._tick()
            j = self.job
            now = time.time()
            job = None
            if j is not None:
                left = None
                if j["phase"] == "keeping":
                    left = round(max(0.0, j["t_keep0"] + j["keep_s"] - now), 2)
                job = {
                    "type": "upper_body",
                    "tag": j["tag"],
                    "phase": j["phase"],
                    "hold": j["hold"],
                    "elapsed_s": round(now - j["t0"], 2),
                    "keep_s": j["keep_s"],
                    "keep_left_s": left,
                }
            elif self.delta is not None:
                job = {
                    "type": "move_delta",
                    "phase": "walk",
                    "target": [0.0, self.delta[1]],
                    "commanded": {"dx": 0.0, "dy": self.delta[1], "dtheta_deg": 0.0},
                    "iters": 0,
                }
            return {
                "status": "ok",
                "job_active": j is not None or self.delta is not None,
                "job": job,
                "last_result": None if self.last_result is None else dict(self.last_result),
                "grippers": {"right": {**self.grip, "last_fire": self.fire}},
                "odom": {"fresh": True, "velocity": [0.0, 0.0, 0.0], "yaw_speed": 0.0},
            }

    def verbs(self):
        return [a for a, _ in self.calls]


def _chain_facade():
    """The lane facade over FakeDrive2, with spies on the campaign stop, the stillness wait and
    the announcements."""
    f = _lane_facade()
    f.drive = FakeDrive2()
    f.stopped = []
    f.stills = []
    f.said = []
    f._stop_campaign = lambda why: f.stopped.append(why)
    f._wait_still = lambda *a, **k: f.stills.append(time.time())
    f._announce = lambda key, text, gap=8.0: f.said.append((key, text, gap))
    return f


def _wait(pred, timeout: float = 5.0) -> None:
    t0 = time.time()
    while not pred() and time.time() - t0 < timeout:
        time.sleep(0.03)
    assert pred()


def _stage_k(f, k: int, state: str = "proposed"):
    return lambda: (
        f._pixel_proposal.get("state") == state
        and (f._pixel_proposal.get("stage") or {}).get("k") == k
    )


def _tag(f, k: int, name: str) -> str:
    """The tag the facade gives arm stage k of the chain on the CURRENT card's slot (a chain's t
    is fixed for all its stages): NF._stage_tag's 'stage:<chain_id>:<k>:<name>'."""
    return NF._stage_tag(f._pixel_proposal["t"], k, name)


HOLDING_LINE = "HOLDING right 36 mm at 0.50 Nm (holding 36 mm at 0.50 Nm (expected ~36 mm))"


def _to_close(f, stages=None, **extra):
    """Propose chain A, GO the reach and wait for the CLOSE 2/3 card."""
    r = f.dispatch(
        "nav_upper_body",
        {"stages": stages or _stages(), "hold": True, "summary": "pick up the bag", **extra},
    )
    assert r["result"] == "proposed"
    go = _go(f)
    assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
    _wait(_stage_k(f, 2))
    return go


def test_go_plays_stage_1_then_raises_close_on_the_same_t_and_the_reach_keeps():
    f = _chain_facade()
    st = _stages()
    st[0]["preview"] = copy.deepcopy(PV)
    f.dispatch("nav_upper_body", {"stages": st, "hold": True, "summary": "pick up the bag"})
    t = f._pixel_proposal["t"]
    go = _go(f)
    assert go["status"] == "ok" and go["leg"]["reason"] == "upper-body motion started"
    assert go["execute"] == {
        "status": "ok",
        "accepted": {"rows": 2, "duration_s": 2.0, "hold": False, "keep_s": 30.0},
    }
    # the drive call: the chain's tag, the keep asked for (the last stage asks for none), and
    # NO hold on a reach that is not the last arm stage
    assert f.drive.calls == [
        ("upper_body_traj",
         {"rows": ROWS, "hold": False, "tag": _tag(f, 1, "reach"), "keep_s": 30.0})
    ]
    p = f._pixel_proposal
    assert p["state"] == "approved" and p["approved_by"] == "deck_human"
    assert p["stage_pending"] is False and p["stages"][0]["t_resp"] == p["t_resp"]
    assert p["stages"][1]["t_resp"] is None
    # stage 1 of a chain takes over like today's arm card: the campaign stopped, stillness waited
    assert f.stopped == ["upper-body motion took over"] and len(f.stills) == 1
    # the reach plays, then KEEPS: the next card goes up on the SAME t while the arm stays
    _wait(_stage_k(f, 2))
    p = f._pixel_proposal
    now = time.time()
    assert p["t"] == t and p["state"] == "proposed" and p["stage_pending"] is True
    assert p["stage"] == {
        "k": 2,
        "n": 3,
        "name": "close",
        "kind": "gripper",
        "side": "right",
        "action": "close",
        "hold_nm": 0.5,
    }
    assert p["t_stage"] > t and p["t_ping"] == p["t_stage"]
    job = f.drive.state()["job"]
    assert (
        job["type"] == "upper_body" and job["phase"] == "keeping"
        and job["tag"] == _tag(f, 1, "reach")
    )
    assert 28.0 < p["t_keep_until"] - now <= 30.0 + 0.5
    assert p["route"]["reason"] == (
        "CLOSE 2/3 · close at 0.50 Nm (expect ~36 mm) · arm held at the reach pose: GO before it "
        "relaxes · gripper right READY 84 mm"
    )
    assert p["route"]["status"] == "upper_body" and p["src"] == "upper_body"
    # the record mirrors the CURRENT stage: no rows, no hold for the jaws; the reach's picture
    # rides the close card (the jaws the arm holds under the keep)
    assert p["rows"] == [] and p["hold"] is False and p["preview"] == PV
    assert p["stages"][0] == {
        "k": 1,
        "name": "reach",
        "kind": "arm",
        "side": "right",
        "state": "done",
        "t_resp": p["t_resp"],
        "outcome": "played 2.0 s",
    }
    assert p["stages"][1]["state"] == "pending" and p["stages"][2]["state"] == "pending"
    assert p["keep_s"] == 30.0 and "outcome" not in p
    assert f.said[-1] == ("prop", "CLOSE 2/3: awaiting approval.", 6.0)
    json.dumps(p)
    # raising the next card sends nothing: it waits for its own GO
    assert f.drive.verbs() == ["upper_body_traj"]


def test_go_on_close_queues_the_jaw_motion_and_raises_lift_with_the_holding_line():
    f = _chain_facade()
    _to_close(f)
    t = f._pixel_proposal["t"]
    go = _go(f)
    assert go["status"] == "ok" and go["leg"]["reason"] == "upper-body motion started"
    assert go["execute"] == {"status": "ok", "accepted": {"queued": "close", "epoch": 1}}
    assert f.drive.calls[-1] == (
        "gripper",
        {"side": "right", "verb": "close", "hold_nm": 0.5, "expect_width_mm": 36.0},
    )
    p = f._pixel_proposal
    assert p["state"] == "approved" and p["stage_pending"] is False
    assert p["stages"][1]["t_resp"] == p["t_resp"] and p["stage"]["k"] == 2
    # a stage >= 2 runs under the live keep: no campaign stop, no stillness wait (they would eat
    # the keep, and nothing walks)
    assert f.stopped == ["upper-body motion took over"] and len(f.stills) == 1
    _wait(_stage_k(f, 3))
    p = f._pixel_proposal
    assert p["t"] == t and p["state"] == "proposed" and p["stage_pending"] is True
    assert p["stage"] == {"k": 3, "n": 3, "name": "lift", "kind": "arm"}
    assert p["route"]["reason"] == (
        "LIFT 3/3 · upper body: 2 rows over 2.0 s, largest joint move 11°, hold the final pose — "
        "pick up the bag · arm held at the reach pose: GO before it relaxes · gripper right "
        "HOLDING 36 mm"
    )
    assert "right HOLDING 36 mm" in p["route"]["reason"]
    assert p["stages"][1] == {
        "k": 2,
        "name": "close",
        "kind": "gripper",
        "side": "right",
        "action": "close",
        "hold_nm": 0.5,
        "state": "done",
        "t_resp": p["t_resp"],
        "outcome": HOLDING_LINE,
    }
    # the lift's own rows and the tool's hold (the LAST arm stage carries it); the reach's
    # picture leaves with the close card; the keep still runs, counted down from the drive
    assert p["rows"] == LIFT and p["hold"] is True and "preview" not in p
    assert f.drive.state()["job"]["phase"] == "keeping"
    assert p["t_keep_until"] - time.time() < 30.0
    assert f.said[-1] == ("prop", "LIFT 3/3: awaiting approval.", 6.0)


def test_go_on_lift_splices_and_the_chain_ends_done_arrived():
    f = _chain_facade()
    _to_close(f)
    _go(f)
    _wait(_stage_k(f, 3))
    t = f._pixel_proposal["t"]
    go = _go(f)
    assert go["execute"]["status"] == "ok" and go["execute"]["accepted"]["keep_s"] == 0.0
    # `over` names the kept job the lift splices over: the drive refuses the motion unless that
    # job is still keeping under its own lock (a stage-less motion and stage 1 send none)
    assert f.drive.calls[-1] == (
        "upper_body_traj",
        {"rows": LIFT, "hold": True, "tag": _tag(f, 3, "lift"), "keep_s": 0.0,
         "over": _tag(f, 1, "reach")},
    )
    assert "over" not in f.drive.calls[0][1]
    # the splice: the reach's keep ended 'superseded', the lift plays on
    assert f.drive.last_result["keep_ended"] == "superseded"
    assert f.drive.last_result["tag"] == _tag(f, 1, "reach")
    assert f.drive.last_result["kept_s"] > 0
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    p = f._pixel_proposal
    assert p["t"] == t and p["stage"]["k"] == 3
    assert p["outcome"] == (
        "chain 3/3 done — reach played 2.0 s · close " + HOLDING_LINE + " · lift played 2.0 s "
        "(pose armed for later motions)"
    )
    assert p["outcome"].startswith("chain 3/3 done")
    assert [s["state"] for s in p["stages"]] == ["done", "done", "done"]
    assert p["stages"][2]["outcome"] == "played 2.0 s (pose armed for later motions)"
    # a chain that ends on an arm stage never releases: its hold parks as today's motion's
    assert f.drive.verbs() == ["upper_body_traj", "gripper", "upper_body_traj"]
    assert f.drive.last_result["tag"] == _tag(f, 3, "lift") and f.drive.last_result["held"] is True


def test_a_stage_less_card_plays_through_the_runner_with_todays_texts():
    f = _chain_facade()
    f.dispatch("nav_upper_body", {"rows": ROWS, "hold": True})
    assert f._chain is None
    go = _go(f)
    assert go["leg"]["reason"] == "upper-body motion started"
    assert go["execute"]["accepted"]["hold"] is True
    assert f.drive.calls == [
        ("upper_body_traj", {"rows": ROWS, "hold": True, "tag": "upper_body", "keep_s": 0.0})
    ]
    assert f.stopped == ["upper-body motion took over"] and len(f.stills) == 1
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    p = f._pixel_proposal
    assert list(p) == TODAYS_KEYS + ["approved_by", "t_resp", "t_done", "outcome"]
    assert p["outcome"].startswith("upper-body motion played (")
    assert "pose armed for later motions — the arms relax between motions" in p["outcome"]
    assert p["outcome"].endswith(f"); drive final_pose {[round(float(v), 2) for v in ROWS[1][1:]]}")
    # ...and its stop text, verbatim
    f = _chain_facade()
    f.drive.end_as = "halt"
    f.dispatch("nav_upper_body", {"rows": ROWS})
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped")
    assert f._pixel_proposal["outcome"] == (
        "upper-body motion did not finish (halt); the pose is NOT held"
    )


def test_deny_on_a_stage_card_ends_the_chain_with_the_reason():
    f = _chain_facade()
    _to_close(f)
    r = f.dispatch(
        "pixel_proposal_respond",
        {"decision": "deny", "reason": "the bag moved", "denied_by": "agent_deck_human"},
    )
    p = r["proposal"]
    assert p["state"] == "denied" and p["deny_reason"] == "operator DECLINED: the bag moved"
    assert p["denied_by"] == "agent_deck_human" and p["stage"]["k"] == 2
    time.sleep(0.6)  # the old watcher exits; nothing is sent to the drive (the keep runs out)
    assert f._pixel_proposal == p and f.drive.verbs() == ["upper_body_traj"]
    assert f.drive.state()["job"]["phase"] == "keeping"
    # a GO after the deny is not the card's: nothing plays
    try:
        _go(f)
    except Exception:  # noqa: BLE001 — the stub facade cannot plan a real leg
        pass
    assert f.drive.verbs() == ["upper_body_traj"]


def test_keep_expiry_auto_denies_the_waiting_card_without_a_drive_stop():
    f = _chain_facade()
    _to_close(f)
    t = f._pixel_proposal["t"]
    f.drive.expire_now = True  # the drive's keep ends: its job goes, keep_ended 'expired'
    _wait(lambda: f._pixel_proposal["state"] == "denied")
    p = f._pixel_proposal
    assert p["t"] == t and p["denied_by"] == "keep_expired" and p["stage"]["k"] == 2
    assert p["deny_reason"].startswith("keep window expired (")
    assert (
        " s) — the arm relaxed to SONIC's idle; the chain ended at CLOSE 2/3; gripper right "
        in (p["deny_reason"])
    )
    assert "CLOSE 2/3" in p["deny_reason"] and "gripper right READY 84 mm" in p["deny_reason"]
    assert p["t_resp"] >= p["t_stage"] and p["stages"][0]["state"] == "done"
    assert "stop" not in f.drive.verbs() and f.drive.verbs() == ["upper_body_traj"]
    # a late GO on the denied card plays nothing
    try:
        _go(f)
    except Exception:  # noqa: BLE001
        pass
    assert f.drive.verbs() == ["upper_body_traj"]

    # the facade's own backstop: a drive whose keep never ends (or does not answer) still
    # denies the card KEEP_EXPIRY_GRACE_S after the countdown it showed
    f = _chain_facade()
    f.drive.sticky = True
    f.drive.KEEP_CAP_S = 0.4
    f.KEEP_EXPIRY_GRACE_S = 0.2
    _to_close(f)
    p = f._pixel_proposal
    assert 0.0 < p["t_keep_until"] - time.time() <= 0.4
    _wait(lambda: f._pixel_proposal["state"] == "denied", 3.0)
    p = f._pixel_proposal
    assert p["denied_by"] == "keep_expired" and p["deny_reason"].startswith("keep window expired")
    assert "stop" not in f.drive.verbs()

    # a keep ended by a deck STOP while the card waits (the drive's job gone, its result
    # 'stopped', no tag): the card is denied at once, the reason says so
    f = _chain_facade()
    _to_close(f)
    f.drive.call("stop", {})
    f.drive.calls.clear()
    _wait(lambda: f._pixel_proposal["state"] == "denied")
    p = f._pixel_proposal
    assert p["denied_by"] == "keep_expired"
    assert p["deny_reason"].startswith("the arm's keep ended (stopped) — the arm relaxed")
    assert "the chain ended at CLOSE 2/3" in p["deny_reason"] and not f.drive.calls


def test_a_keep_gone_before_the_next_card_denies_at_once_and_a_late_go_is_refused():
    # the keep expires DURING the close (a slow close): the LIFT card is never raised as if the
    # arm were held — the chain ends at LIFT 3/3 with the reason and the jaws' state. (The GO
    # lands under a LIVE keep — a GO after the keep's end is refused by the belt, see
    # test_a_go_on_a_jaw_card_whose_keep_is_gone_moves_no_jaws — and the keep ends while the
    # jaws settle.)
    f = _chain_facade()
    _to_close(f)
    go = _go(f)  # the close: the card is 'approved', the jaws settle for JAW_S
    assert go["execute"]["status"] == "ok"
    f.drive.expire_now = True
    _wait(lambda: f._pixel_proposal["state"] == "denied")
    p = f._pixel_proposal
    assert p["denied_by"] == "keep_expired" and p["stage"]["k"] == 3
    assert p["deny_reason"].startswith("keep window expired (")
    assert "the chain ended at LIFT 3/3; gripper right HOLDING 36 mm" in p["deny_reason"]
    assert p["stages"][1]["state"] == "done" and p["stages"][1]["outcome"] == HOLDING_LINE
    assert p["stages"][2]["state"] == "pending"
    # a GO on a LATER arm stage whose keep is gone by the time it lands is refused by the
    # facade: the drive would play it from SONIC's relaxed idle
    f = _chain_facade()
    _to_close(f)
    _go(f)
    _wait(_stage_k(f, 3))
    # a stop lands between the LIFT card and its GO: the keep is gone, nothing holds the reach
    f.drive.job = None
    f.drive.last_result = {"status": "stopped"}
    go = _go(f)
    assert go["execute"]["status"] == "error" and go["leg"]["reason"] == "upper-body motion refused"
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "keep_expired"
    assert p["deny_reason"] == (
        "the reach pose is no longer held (its keep ended) — LIFT 3/3 would play from relaxed "
        "arms; the chain ended"
    )
    assert f.drive.verbs() == ["upper_body_traj", "gripper"]
    # the window the facade's check cannot close: the keep runs out in the round trip between
    # that check and the submit. The wire's `over` makes the DRIVE refuse (under its own lock)
    # instead of admitting a fresh job from relaxed arms: denied with the drive's word, no job
    f = _chain_facade()
    _to_close(f)
    _go(f)
    _wait(_stage_k(f, 3))
    real_state = f.drive.state
    main = threading.current_thread()

    def state_then_expire():
        st = real_state()
        if threading.current_thread() is main and (st.get("job") or {}).get("phase") == "keeping":
            f.drive.expire_now = True  # the pre-check saw a keep; it is gone at the submit
        return st

    f.drive.state = state_then_expire
    go = _go(f)
    assert go["leg"]["reason"] == "upper-body motion refused"
    assert go["execute"] == {"status": "error", "message": KEEP_GONE}
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "drive"
    assert p["deny_reason"] == "drive refused at LIFT 3/3: " + KEEP_GONE
    assert f.drive.calls[-1][1]["over"] == _tag(f, 1, "reach") and f.drive.job is None
    assert f.drive.last_result["keep_ended"] == "expired"


def test_a_go_on_a_jaw_card_whose_keep_is_gone_moves_no_jaws():
    """The keep ends between the CLOSE card and its GO: the waiting watcher denies only on its
    next 0.2 s poll, and the deck's countdown is a facade-clock estimate that can still read a
    second when the drive has already relaxed the arm. A GO landing in that window must not
    send `gripper` — the drive admits a jaw motion with no job, and the jaws would close while
    SONIC relaxes the arm (the tuck relaxed 1-4 s after the stream stopped in the rope test).
    The arm stages had this belt (plus the drive's `over`); the jaw stages get the same one. The waiting watcher is switched off where the GO path alone is under
    test."""
    # the keep expired
    f = _chain_facade()
    f._watch_waiting = lambda *a, **k: None
    _to_close(f)
    f.drive.expire_now = True
    assert f.drive.state()["job"] is None  # the drive ticked on that read: the job is gone
    go = _go(f)
    assert go["leg"]["reason"] == "upper-body motion refused"
    assert go["execute"]["status"] == "error"
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "keep_expired" and p["stage"]["k"] == 2
    assert (
        p["deny_reason"]
        == go["execute"]["message"]
        == (
            "the reach pose is no longer held (its keep ended) — CLOSE 2/3 would close the jaws on "
            "relaxing arms; the chain ended"
        )
    )
    assert f.drive.verbs() == ["upper_body_traj"] and f.drive.grip["state"] == "READY"
    # a deck STOP ended the keep (the drive's job gone, its result 'stopped', no tag)
    f = _chain_facade()
    f._watch_waiting = lambda *a, **k: None
    _to_close(f)
    f.drive.call("stop", {})
    f.drive.calls.clear()
    go = _go(f)
    assert go["execute"]["status"] == "error"
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "keep_expired"
    assert "CLOSE 2/3 would close the jaws on relaxing arms" in p["deny_reason"]
    assert not f.drive.calls
    # a RELEASE stage (chain B) under a keep that expired: the object would drop from SONIC's
    # idle pose, not where the arm presented it
    f = _chain_facade()
    f._watch_waiting = lambda *a, **k: None
    f.drive.grip.update(state="HOLDING", width_mm=36.0)
    chain_b = [
        {"kind": "arm", "name": "present", "rows": ROWS},
        {"kind": "gripper", "name": "release", "side": "right", "action": "release"},
    ]
    f.dispatch("nav_upper_body", {"stages": chain_b})
    _go(f)
    _wait(_stage_k(f, 2))
    f.drive.expire_now = True
    go = _go(f)
    assert go["execute"]["status"] == "error"
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "keep_expired"
    assert p["deny_reason"] == (
        "the present pose is no longer held (its keep ended) — RELEASE 2/2 would open the jaws "
        "on relaxing arms; the chain ended"
    )
    assert f.drive.verbs() == ["upper_body_traj"] and f.drive.grip["state"] == "HOLDING"
    # with the watcher ON, the race itself: however the expiry and the GO interleave, the
    # jaws never move and the card ends denied keep_expired (by one atom or the other)
    for _ in range(4):
        f = _chain_facade()
        _to_close(f)
        f.drive.expire_now = True
        go = _go(f)
        assert go["execute"]["status"] == "error", go
        _wait(lambda: f._pixel_proposal["state"] == "denied")
        p = f._pixel_proposal
        assert p["denied_by"] == "keep_expired" and p["stage"]["k"] == 2
        assert f.drive.verbs() == ["upper_body_traj"]


def test_a_go_while_the_drive_does_not_answer_is_denied_by_the_drive_not_the_keep():
    """The keep belt reads the drive: a lost reply (status 'error') is not the keep gone. The
    card is denied with the drive's word — as a lost reply at the submit is — never as
    'keep_expired' with a reason saying the keep ended while it is running."""
    f = _chain_facade()
    _to_close(f)
    _go(f)
    _wait(_stage_k(f, 3))
    real_state = f.drive.state
    f.drive.state = lambda: {
        "status": "error",
        "message": "get_state -> ipc:///tmp/x: Resource temporarily unavailable",
    }
    go = _go(f)
    f.drive.state = real_state
    assert go["leg"]["reason"] == "upper-body motion refused"
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "drive"
    assert (
        p["deny_reason"]
        == go["execute"]["message"]
        == (
            "drive server unreachable at LIFT 3/3 (get_state -> ipc:///tmp/x: Resource temporarily "
            "unavailable); the chain ended"
        )
    )
    assert "keep" not in p["deny_reason"]
    assert f.drive.verbs() == ["upper_body_traj", "gripper"]
    assert f.drive.state()["job"]["phase"] == "keeping"  # the keep runs on, as the reason allows


def test_a_halt_between_the_watchers_drive_read_and_its_flip_denies_instead_of_raising():
    """A halt landing after _raise_next read the drive (the keep alive) and before its flip: the
    halt's atom saw the card 'approved' and denied nothing, its stop ended the keep. The card
    must NOT go up saying 'GO before it relaxes' — a GO on it (the epoch read after the bump)
    would run the close on a drive the halt stopped, the jaws closing on a relaxed arm. The
    watcher carries the GO's epoch and denies under the lock, as the halt would have."""
    f = _chain_facade()
    f.dispatch("nav_upper_body", {"stages": _stages(), "hold": True})
    t = f._pixel_proposal["t"]
    real_state = f.drive.state
    raise_orig = f._raise_next
    seen = []

    def raise_hooked(t_slot, k, outcome, seq0):
        seen.append("raise")
        return raise_orig(t_slot, k, outcome, seq0)

    def racy_state():
        st = real_state()
        if seen and seen[-1] == "raise":  # _raise_next's own read, on the watcher thread
            seen.append("halt")
            f.dispatch("nav_halt", {"why": "person too close"})  # lands before the flip
        return st

    f._raise_next = raise_hooked
    f.drive.state = racy_state
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "denied")
    assert seen == ["raise", "halt"]
    p = f._pixel_proposal
    assert p["t"] == t and p["denied_by"] == "nav_halt"
    assert p["deny_reason"] == "HALT — person too close" and p["stage"]["k"] == 2
    assert p["stage_pending"] is False and "t_keep_until" not in p
    assert p["stages"][0]["state"] == "done" and p["stages"][0]["outcome"] == "played 2.0 s"
    assert p["stages"][1]["state"] == "pending"
    # the halt's two stops ended the keep; nothing else reached the drive, and a GO in what was
    # the window plays nothing (the card is denied, not proposed)
    assert f.drive.verbs() == ["upper_body_traj", "stop", "stop"] and f.drive.job is None
    try:
        _go(f)
    except Exception:  # noqa: BLE001 — the stub facade cannot plan a real leg
        pass
    assert f.drive.verbs() == ["upper_body_traj", "stop", "stop"]
    time.sleep(0.5)
    assert f._pixel_proposal == p  # no watcher touched the denied card


def test_halt_mid_chain_denies_the_pending_card_and_a_late_go_is_refused():
    f = _chain_facade()
    _to_close(f)
    t = f._pixel_proposal["t"]
    r = f.dispatch("nav_halt", {"why": "person too close"})
    assert r["status"] == "ok" and "proposal_denied" in r["did"]
    p = f._pixel_proposal
    assert p["t"] == t and p["state"] == "denied" and p["denied_by"] == "nav_halt"
    assert p["deny_reason"] == "HALT — person too close" and p["stage"]["k"] == 2
    # the drive stop (twice, as every halt) ended the keep; the jaws got the drive's halt tier
    assert f.drive.verbs() == ["upper_body_traj", "stop", "stop"]
    assert f.drive.job is None and f.drive.last_result == {"status": "stopped"}
    time.sleep(0.5)
    assert f._pixel_proposal == p  # the old watcher touched nothing
    # a GO that raced the halt — approved before the epoch bump, submitted after — is refused
    # by the gate and the card denied by the halt, not played
    f2 = _chain_facade()
    _to_close(f2)
    run_stage = f2._run_stage

    def halt_lands_after_the_approval(t_slot, k, seq0):
        with f2._go_lock:  # the halt's epoch bump, between this GO's approval and its submit
            f2._halt_seq += 1
        return run_stage(t_slot, k, seq0)

    f2._run_stage = halt_lands_after_the_approval
    go = _go(f2)  # the deck's GO for the CLOSE card, its identity on it
    assert go["execute"] == {"status": "error", "message": "halted before submit"}
    p = f2._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "nav_halt"
    assert p["deny_reason"] == "HALT — halted before submit"
    assert f2.drive.verbs() == ["upper_body_traj"]


def test_stop_mid_stage_stamps_done_stopped_naming_the_chain():
    f = _chain_facade()
    f.drive.end_as = "stopped"  # a deck STOP lands while the reach plays
    f.dispatch("nav_upper_body", {"stages": _stages(), "hold": True})
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped")
    p = f._pixel_proposal
    assert (
        p["outcome"]
        == "REACH 1/3 did not finish (stopped); the chain ended; gripper right READY 84 mm"
    )
    assert p["stage"]["k"] == 1 and p["stages"][0]["state"] == "pending"
    assert f.drive.verbs() == ["upper_body_traj"]
    # a HALT result at a later stage names that stage
    f = _chain_facade()
    _to_close(f)
    _go(f)
    _wait(_stage_k(f, 3))
    f.drive.end_as = "halt"
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped")
    p = f._pixel_proposal
    assert p["outcome"] == (
        "LIFT 3/3 did not finish (halt); the chain ended; gripper right HOLDING 36 mm"
    )


def test_a_drive_refusal_at_a_later_stage_denies_naming_the_stage():
    f = _chain_facade()
    _to_close(f)
    _go(f)
    _wait(_stage_k(f, 3))
    why = "row 0 must start at the kept pose (0.40 rad off); kept: [0.0, 0.35]"
    f.drive.refuse[("upper_body_traj", _tag(f, 3, "lift"))] = why
    go = _go(f)
    assert go["status"] == "ok" and go["leg"]["reason"] == "upper-body motion refused"
    assert go["execute"] == {"status": "error", "message": why}
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "drive"
    assert p["deny_reason"] == "drive refused at LIFT 3/3: " + why
    # a refused splice leaves the keep running (the drive's rule; the fake's refusal touches no
    # job) and sends no stop
    assert f.drive.state()["job"]["phase"] == "keeping"
    assert f.drive.verbs() == ["upper_body_traj", "gripper", "upper_body_traj"]
    # the stage-less card keeps today's text
    f = _chain_facade()
    f.drive.refuse["upper_body_traj"] = "upper-body motion only while standing still"
    f.dispatch("nav_upper_body", {"rows": ROWS})
    _go(f)
    p = f._pixel_proposal
    assert p["denied_by"] == "drive"
    assert p["deny_reason"] == "drive refused: upper-body motion only while standing still"
    # the gripper SERVICE refusing a stage (last_command 'refused') ends the chain, done_stopped
    f = _chain_facade()
    _to_close(f)
    f.drive.grip_refuse = "not homed: home first"
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped")
    p = f._pixel_proposal
    assert (
        p["outcome"]
        == "CLOSE 2/3: the gripper service refused (not homed: home first); the chain ended"
    )
    assert p["stage"]["k"] == 2 and p["stages"][1]["state"] == "pending"


def test_an_empty_close_does_not_end_the_chain_and_the_next_card_says_so():
    f = _chain_facade()
    f.drive.close_as = "EMPTY"
    _to_close(f)
    _go(f)
    _wait(_stage_k(f, 3))
    p = f._pixel_proposal
    assert p["state"] == "proposed" and p["stage"]["k"] == 3
    assert p["route"]["reason"].endswith(
        "· arm held at the reach pose: GO before it relaxes · gripper right EMPTY 3 mm"
    )
    assert p["stages"][1]["state"] == "done"
    assert p["stages"][1]["outcome"] == "EMPTY right — closed to 3 mm: nothing between the jaws"
    assert f.drive.state()["job"]["phase"] == "keeping"


def test_chain_b_release_ends_the_keep_with_upper_body_release():
    f = _chain_facade()
    f.drive.grip.update(
        state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm (expected ~36 mm)"
    )
    chain_b = [
        {"kind": "arm", "name": "present", "rows": ROWS, "summary": "hand the bag over"},
        {"kind": "gripper", "name": "release", "side": "right", "action": "release"},
    ]
    r = f.dispatch("nav_upper_body", {"stages": chain_b, "hold": True})
    # the tool's hold is dropped on a chain that ends on the jaws: its keep ends through
    # upper_body_release, which parks nothing (the arms relax after a hand-off), so neither the
    # wire, the record nor the card claims a hold that could never take effect
    assert r["route"]["reason"] == (
        "PRESENT 1/2 · upper body: 2 rows over 2.0 s, largest joint move 37° — hand the bag over"
    )
    assert f._chain["hold"] is True and f._chain["stages"][0]["hold"] is False
    assert f._pixel_proposal["hold"] is False
    t = f._pixel_proposal["t"]
    _go(f)
    assert f.drive.calls == [
        ("upper_body_traj",
         {"rows": ROWS, "hold": False, "tag": _tag(f, 1, "present"), "keep_s": 30.0})
    ]
    _wait(_stage_k(f, 2))
    p = f._pixel_proposal
    assert p["route"]["reason"] == (
        "RELEASE 2/2 · open fully · arm held at the present pose: GO before it relaxes · "
        "gripper right HOLDING 36 mm"
    )
    assert p["stage"] == {
        "k": 2,
        "n": 2,
        "name": "release",
        "kind": "gripper",
        "side": "right",
        "action": "release",
    }
    go = _go(f)
    assert go["execute"] == {"status": "ok", "accepted": {"sent": "release", "seq": 7}}
    assert f.drive.calls[-1] == ("gripper_release", {"side": "right"})
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    # the jaws settled READY, then the keep of the present ended through upper_body_release
    # NAMING the present's keep (`over`): the arms relax, the jaws
    # untouched (no stop tier)
    assert f.drive.calls[-1] == ("upper_body_release", {"over": _tag(f, 1, "present")})
    assert f.drive.verbs() == ["upper_body_traj", "gripper_release", "upper_body_release"]
    assert f.drive.job is None and f.drive.last_result["keep_ended"] == "released"
    assert f.drive.last_result["held"] is False
    p = f._pixel_proposal
    assert p["t"] == t
    assert p["outcome"] == (
        "chain 2/2 done — present played 2.0 s · release right READY at 91 mm (released: jaws open)"
    )
    assert [s["state"] for s in p["stages"]] == ["done", "done"]


def test_the_chain_end_release_is_sent_only_while_the_slot_is_still_this_card():
    # the slot moves on while the release stage's jaws settle: the late release is NOT sent (it
    # would un-park the hold of a newer card that already played), and the slot is untouched
    f = _chain_facade()
    f.drive.grip.update(state="HOLDING", width_mm=36.0)
    chain_b = [
        {"kind": "arm", "name": "present", "rows": ROWS},
        {"kind": "gripper", "name": "release", "side": "right", "action": "release"},
    ]
    f.dispatch("nav_upper_body", {"stages": chain_b})
    _go(f)
    _wait(_stage_k(f, 2))
    _go(f)
    assert f.drive.verbs() == ["upper_body_traj", "gripper_release"]
    f._pixel_proposal = {"state": "proposed", "t": 12345.0, "src": "goto"}
    time.sleep(1.0)
    assert f.drive.verbs() == ["upper_body_traj", "gripper_release"]
    assert f._pixel_proposal == {"state": "proposed", "t": 12345.0, "src": "goto"}
    assert f.drive.state()["job"]["phase"] == "keeping"  # the present's keep runs its window


def test_a_chain_that_begins_with_the_jaws_waits_for_its_arm_card_like_a_leg():
    f = _chain_facade()
    f.LEG_GO_WAIT_S = 0.6
    stages = [{"kind": "gripper", "side": "right", "action": "open", "width_mm": 80}] + _stages()
    f.dispatch("nav_upper_body", {"stages": stages})
    go = _go(f)
    assert f.drive.calls == [("gripper", {"side": "right", "verb": "open", "width_mm": 80.0})]
    assert go["execute"]["accepted"] == {"queued": "open", "epoch": 1}
    assert f.stopped == ["upper-body motion took over"] and len(f.stills) == 1
    _wait(_stage_k(f, 2))
    p = f._pixel_proposal
    # no arm stage before it: nothing is held, no countdown, no clause
    assert p["route"]["reason"] == (
        "REACH 2/4 · upper body: 2 rows over 2.0 s, largest joint move 37° — reach for the bag · "
        "gripper right READY 80 mm"
    )
    assert "t_keep_until" not in p and p["rows"] == ROWS
    assert p["stages"][0]["outcome"] == "right READY at 80 mm"
    _wait(lambda: f._pixel_proposal["state"] == "denied", 3.0)
    p = f._pixel_proposal
    assert p["denied_by"] == "stage_timeout"
    assert p["deny_reason"] == "no GO within 1 s — the chain ended at REACH 2/4"


def test_the_watcher_never_stamps_a_slot_whose_t_moved():
    f = _chain_facade()
    f.dispatch("nav_upper_body", {"stages": _stages(), "hold": True})
    _go(f)
    f._pixel_proposal = {"state": "proposed", "t": 12345.0, "src": "goto"}
    time.sleep(1.2)
    assert f._pixel_proposal == {"state": "proposed", "t": 12345.0, "src": "goto"}
    # the store emptied under an approved card (a newer stage-less proposal reset it): the
    # runner refuses the next stage instead of guessing
    f = _chain_facade()
    _to_close(f)
    f._chain = None
    go = _go(f)
    assert (
        go["execute"]["status"] == "error" and "no chain for this card" in go["execute"]["message"]
    )
    p = f._pixel_proposal
    assert p["state"] == "done_stopped" and p["outcome"].startswith("no chain for this card")
    assert f.drive.verbs() == ["upper_body_traj"]


def _gripper_card(f, action="close", **fields):
    t = time.time()
    f._pixel_proposal = {
        "status": "ok",
        "x": 0.0,
        "y": 0.0,
        "range_m": 0.0,
        "turn_deg": 0.0,
        "src": "gripper",
        "route": {
            "status": "gripper",
            "reason": "GRIPPER right · …",
            "waypoints": [],
            "length_m": 0.0,
        },
        "gripper": {
            "side": "right",
            "action": action,
            "width_mm": None,
            "hold_nm": None,
            "expect_width_mm": None,
            **fields,
        },
        "t": t,
        "state": "proposed",
    }
    return t


def test_nav_gripper_card_go_runs_the_verb():
    f = _chain_facade()
    t = _gripper_card(f, "close", hold_nm=0.5, expect_width_mm=36)
    # a walk GO over the pending jaw card is refused, not hijacked
    r = f.dispatch("nav_leg", {"x": 1.5, "y": 0.0, "turn_deg": 0, "execute": True, "stamp": True})
    assert r == {
        "status": "error",
        "message": "the pending proposal is a gripper motion; DISMISS it before walking somewhere",
    }
    r = f.dispatch("nav_leg", {"x": 0.0, "y": 0.0, "turn_deg": 30, "execute": True, "stamp": True})
    assert r["status"] == "error" and "DISMISS" in r["message"] and not f.drive.calls
    go = _go(f)
    assert go == {
        "status": "ok",
        "leg": {
            "turn_deg": 0.0,
            "n_wp": 0,
            "length_m": 0.0,
            "arrived": False,
            "reason": "gripper motion started",
        },
        "execute": {"status": "ok", "accepted": {"queued": "close", "epoch": 1}},
    }
    assert f.drive.calls == [
        ("gripper", {"side": "right", "verb": "close", "hold_nm": 0.5, "expect_width_mm": 36.0})
    ]
    # the jaws take over from a walk; nothing waits for stillness (the drive refuses a jaw
    # motion while the base moves)
    assert f.stopped == ["gripper motion took over"] and f.stills == []
    p = f._pixel_proposal
    assert p["state"] == "approved" and p["t"] == t and "stage" not in p
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    p = f._pixel_proposal
    assert p["outcome"] == HOLDING_LINE and p["t"] == t
    # a standalone card never releases the arms: a parked hold (a tuck) must survive a jaw card
    assert f.drive.verbs() == ["gripper"]

    # release: the tokenless tap, then READY
    f = _chain_facade()
    f.drive.grip.update(state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm")
    _gripper_card(f, "release")
    go = _go(f)
    assert go["leg"]["reason"] == "gripper motion started"
    assert f.drive.calls == [("gripper_release", {"side": "right"})]
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    assert f._pixel_proposal["outcome"] == "right READY at 91 mm (released: jaws open)"
    assert f.drive.verbs() == ["gripper_release"]

    # open to a width
    f = _chain_facade()
    _gripper_card(f, "open", width_mm=80)
    _go(f)
    assert f.drive.calls == [("gripper", {"side": "right", "verb": "open", "width_mm": 80.0})]
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    assert f._pixel_proposal["outcome"] == "right READY at 80 mm"

    # the service refuses: done_stopped, the standalone card's text
    f = _chain_facade()
    f.drive.grip_refuse = "not homed: home first"
    _gripper_card(f, "close")
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped")
    assert f._pixel_proposal["outcome"] == (
        "GRIPPER: the gripper service refused (not homed: home first)"
    )

    # the drive refuses (no gripper on it, disarmed,...): denied by the drive, today's text
    f = _chain_facade()
    f.drive.refuse["gripper"] = "not armed"
    _gripper_card(f, "close")
    go = _go(f)
    assert (
        go["leg"]["reason"] == "gripper motion refused" and go["execute"]["message"] == "not armed"
    )
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "drive"
    assert p["deny_reason"] == "drive refused: not armed"

    # a sidestep card, hand-built: a walk GO over it names it; its own GO is the drive's
    # move_delta with the record's sideways_m (the proposer, nudge(sideways_m), is tested below)
    f = _chain_facade()
    f._pixel_proposal = {
        "status": "ok",
        "x": 0.0,
        "y": 0.0,
        "range_m": 0.2,
        "turn_deg": 0.0,
        "src": "sidestep",
        "sideways_m": 0.2,
        "route": {"status": "sidestep", "reason": "SIDESTEP 0.20 m to your LEFT", "waypoints": []},
        "t": time.time(),
        "state": "proposed",
    }
    r = f.dispatch("nav_leg", {"x": 1.0, "y": 0.0, "turn_deg": 0, "execute": True, "stamp": True})
    assert r["message"] == "the pending proposal is a sidestep; DISMISS it before walking somewhere"
    assert f._pixel_proposal["state"] == "proposed" and not f.drive.calls
    r = _go(f)
    assert r["leg"]["reason"] == "sidestep started" and r["execute"]["status"] == "ok"
    assert f.drive.calls == [("move_delta", {"dx": 0.0, "dy": 0.2, "dtheta_deg": 0.0})]
    assert f.stopped == ["sidestep took over"] and len(f.stills) == 1
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    assert f._pixel_proposal["outcome"].startswith("stepped 0.19 m left (asked 0.20)")


def test_the_grip_line_reads_every_settled_state_off_the_snapshot():
    f = _chain_facade()
    g = dict(f.drive.grip)
    assert (
        f._grip_line(
            {
                **g,
                "state": "HOLDING",
                "width_mm": 36.0,
                "reason": "holding 36 mm at 0.50 Nm (expected ~36 mm)",
            }
        )
        == HOLDING_LINE
    )
    assert f._grip_line(
        {
            **g,
            "state": "EMPTY",
            "width_mm": 3.0,
            "reason": "closed to 3 mm: nothing between the jaws",
        }
    ) == ("EMPTY right — closed to 3 mm: nothing between the jaws")
    assert f._grip_line(
        {**g, "state": "READY", "width_mm": 91.0, "reason": "released: jaws open"}
    ) == ("right READY at 91 mm (released: jaws open)")
    assert f._grip_line(
        {
            **g,
            "state": "FROZEN",
            "width_mm": 52.0,
            "reason": "halt: the motion was stopped; jaws damped, not holding",
        }
    ) == ("FROZEN right — halt: the motion was stopped; jaws damped, not holding")
    assert (
        f._grip_line({**g, "state": "FAULT", "fault": "rotor 81 C"}) == "FAULT right — rotor 81 C"
    )
    assert (
        f._grip_line({"side": "right", "state": "OFF", "width_mm": None}) == "OFF right at no width"
    )
    assert f._grip_brief({**g, "state": "HOLDING", "width_mm": 36.4}) == "right HOLDING 36 mm"
    assert f._grip_brief({"side": "right", "state": "OFF", "width_mm": None}) == "right OFF"
    assert f._grip_brief({"side": "right", "state": "UNKNOWN", "width_mm": True}) == "right UNKNOWN"


FROZE = "the jaws froze (halt: the motion was stopped; jaws damped, not holding)"


class QueuedDrive(FakeDrive2):
    """The link's worker was busy when the drive queued our command (an operator's verb ahead of
    it, a previous one waiting out SUBMIT_TIMEOUT_S): the service handles it — and the link writes
    last_command, its `t` the PUT time (link.py submit()) — only at the watcher's SECOND poll,
    while READY frames kept publishing with fresh stamps; the motion state rides the next publish
    after that (LAG_S) and the jaws settle JAW_S after it. The poll itself lands the reply, so the
    race is the same on every run: at that poll the READY frame is stamped ~0.2 s past
    last_command.t, far beyond JAW_POSTDATE_S."""

    def __init__(self):
        super().__init__()
        self.queued = None  # (last_command, jaw): held back until the service handles the verb
        self.polls = 0

    def call(self, action, params=None, **kw):
        with self.lock:
            prev = self.grip.get("last_command")
        r = super().call(action, params, **kw)
        if action == "gripper" and r.get("status") == "ok":
            with self.lock:
                self.queued = (self.grip["last_command"], self.jaw)
                self.grip["last_command"] = prev
                self.jaw = self.lag = None
                self.polls = 0
        return r

    def state(self):
        with self.lock:
            if self.queued is not None:
                self.polls += 1
                if self.polls == 2:
                    now = time.time()
                    lc, (verb, _, epoch, width) = self.queued
                    self.queued = None
                    self.grip["last_command"] = lc  # its t: the put time, a poll period ago
                    self.jaw = (verb, now + self.JAW_S, epoch, width)
                    self.lag = (now + self.LAG_S, "GRASPING" if verb == "close" else "MOVING")
                    self.grip["t_wall"] = round(now, 3)  # the READY frame published just now
        return super().state()


def test_a_close_is_never_judged_off_the_pre_command_frame():
    """The watcher's first poll, ~1-3 ms after the GO, reads last_command 'ok' beside the
    PRE-close frame: the drive writes last_command when the service replies, the motion state
    rides the service's next publish up to 20 ms later. The close was declared settled at 'right
    READY at 84 mm' and the LIFT card raised 0.00 s after the GO while the jaws were still
    closing. Settled is
    read only off a frame that postdates the command (t_wall past last_command.t by
    JAW_POSTDATE_S) or after a motion state was seen."""
    assert nav_facade.JAW_POSTDATE_S == 0.025
    for lag in (0.02, 0.05):  # the service's publish period, and a slow one
        for _ in range(3):
            f = _chain_facade()
            f.drive.LAG_S = lag
            _to_close(f)
            _go(f)
            t_go = f._pixel_proposal["t_resp"]
            _wait(_stage_k(f, 3))
            p = f._pixel_proposal
            assert p["stages"][1]["outcome"] == HOLDING_LINE, (lag, p["stages"][1])
            assert p["route"]["reason"].endswith("gripper right HOLDING 36 mm")
            # the LIFT card went up only once the jaws had settled, never on the first poll
            assert p["t_stage"] - t_go >= FakeDrive2.JAW_S
            assert f.drive.grip["state"] == "HOLDING"
    # an open to a width from READY: the same race read the OLD width off the old frame
    f = _chain_facade()
    _gripper_card(f, "open", width_mm=80)
    _go(f)
    t_go = f._pixel_proposal["t_resp"]
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    p = f._pixel_proposal
    assert p["outcome"] == "right READY at 80 mm" and p["t_done"] - t_go >= FakeDrive2.JAW_S
    # the rule itself: a frame stamped less than JAW_POSTDATE_S after the command is not judged,
    # one stamped past it is; a frame or a command without a stamp never postdates
    g = dict(f.drive.grip)
    assert f._jaws_postdate({**g, "t_wall": 100.0}, 99.98) is False
    assert f._jaws_postdate({**g, "t_wall": 100.0}, 99.97) is True
    assert f._jaws_postdate({**g, "t_wall": None}, 99.0) is False
    assert f._jaws_postdate({**g, "t_wall": 100.0}, None) is False
    assert f._jaws_postdate({**g, "t_wall": "100"}, 99.0) is False
    # last_command.t is the link's QUEUE time, not the reply's: a command that waited in the
    # link's worker queue has READY frames stamped far past t + JAW_POSTDATE_S before the service
    # ever handled it, and a poll landing between the reply and the next publish read one as
    # settled. The frames are dated against the first poll that showed the command judged as
    # well (the reply precedes it): the same one extra poll, never the pre-command frame
    for _ in range(3):
        f = _chain_facade()
        f.drive = QueuedDrive()
        _to_close(f)
        _go(f)
        t_go = f._pixel_proposal["t_resp"]
        _wait(_stage_k(f, 3))
        p = f._pixel_proposal
        assert p["stages"][1]["outcome"] == HOLDING_LINE, p["stages"][1]
        assert f.drive.queued is None and f.drive.polls == 2
        assert p["t_stage"] - t_go >= 0.2 + FakeDrive2.JAW_S
        assert f.drive.grip["state"] == "HOLDING"


def test_a_stop_after_the_service_took_the_jaws_ends_done_stopped_without_a_release():
    """A deck STOP (the drive's halt tier) landing after the service accepted a close or a
    release: last_command stays 'ok', the jaws freeze damped. The card is done_stopped naming
    the freeze — never done_arrived 'FROZEN right — …', which the device maps to 'ARRIVED: …' — and chain B's end sends no upper_body_release: the stop ended the
    keep, the person's stop stands. A FAULT latched after the accept ends the same way."""
    # a standalone close, stopped 0.15 s in: the frame FROZEN, last_command untouched
    f = _chain_facade()
    _gripper_card(f, "close", hold_nm=0.5, expect_width_mm=36)
    _go(f)
    time.sleep(0.15)
    f.drive.call("stop", {})
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped" and p["outcome"] == f"GRIPPER: {FROZE}"
    g = f.drive.grip
    assert g["state"] == "FROZEN" and g["last_command"]["status"] == "ok"
    assert f.drive.verbs() == ["gripper", "stop"]
    # chain B: the present's keep, then the release stopped while the jaws open
    f = _chain_facade()
    f.drive.grip.update(state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm")
    chain_b = [
        {"kind": "arm", "name": "present", "rows": ROWS},
        {"kind": "gripper", "name": "release", "side": "right", "action": "release"},
    ]
    f.dispatch("nav_upper_body", {"stages": chain_b})
    _go(f)
    _wait(_stage_k(f, 2))
    t = f._pixel_proposal["t"]
    _go(f)
    time.sleep(0.15)
    f.drive.call("stop", {})
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped" and p["stage"]["k"] == 2 and p["t"] == t
    assert p["outcome"] == f"RELEASE 2/2: {FROZE}; the chain ended"
    assert p["stages"][1]["state"] == "pending" and "upper_body_release" not in f.drive.verbs()
    assert f.drive.verbs() == ["upper_body_traj", "gripper_release", "stop"]
    time.sleep(0.5)
    assert f.drive.verbs() == ["upper_body_traj", "gripper_release", "stop"]
    # a stop that came BEFORE the release ran (the service supersedes the tap by its seq): the
    # jaws still hold, frozen — a stop too, not 'HOLDING right 36 mm' as the release's outcome
    f = _chain_facade()
    f.drive.grip.update(state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm")
    _gripper_card(f, "release")
    _go(f)
    time.sleep(0.05)  # the watcher's first poll has read the unfrozen hold (the pre-tap frame)
    with f.drive.lock:
        f.drive.jaw = f.drive.lag = None  # the tap never ran
    f.drive.call("stop", {})
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped"
    assert p["outcome"] == "GRIPPER: the jaws froze (holding 36 mm at 0.50 Nm)"
    assert f.drive.grip["state"] == "HOLDING" and f.drive.grip["frozen"] is True
    # a hold frozen BEFORE the tap (an earlier stop) is not the tap's stop: the release unfreezes
    # and opens the jaws, and the card waits for that
    f = _chain_facade()
    f.drive.grip.update(state="HOLDING", width_mm=36.0, frozen=True)
    _gripper_card(f, "release")
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_arrived"
    assert p["outcome"] == "right READY at 91 mm (released: jaws open)"
    # a mid-chain close stopped: the chain ends there, the LIFT card never goes up
    f = _chain_facade()
    _to_close(f)
    _go(f)
    time.sleep(0.15)
    f.drive.call("stop", {})
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped" and p["stage"]["k"] == 2
    assert p["outcome"] == f"CLOSE 2/3: {FROZE}; the chain ended"
    assert f.drive.verbs() == ["upper_body_traj", "gripper", "stop"]
    # a FAULT latched after the accept (a temperature or CAN guard): the gripper faulted
    f = _chain_facade()
    _gripper_card(f, "close")
    _go(f)
    time.sleep(0.15)
    with f.drive.lock:
        f.drive.grip.update(state="FAULT", fault="rotor 81 C", reason="rotor 81 C")
        f.drive.jaw = f.drive.lag = None
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped"
    assert p["outcome"] == "GRIPPER: the gripper faulted (rotor 81 C)"
    # the outcomes stay outcomes: HOLDING, EMPTY and READY are done_arrived, as before
    assert f._jaws_stopped({**f.drive.grip, "state": "HOLDING", "frozen": False}, "close") is None
    assert f._jaws_stopped({**f.drive.grip, "state": "HOLDING", "frozen": True}, "close") is None
    assert f._jaws_stopped({**f.drive.grip, "state": "EMPTY"}, "close") is None
    assert f._jaws_stopped({**f.drive.grip, "state": "READY"}, "release") is None
    assert f._jaws_stopped({**f.drive.grip, "state": "FROZEN", "reason": ""}, "open") == (
        "the jaws froze (a stop froze the jaws)"
    )


def test_a_release_is_judged_only_from_a_frame_after_the_tap():
    """A release from jaws already READY (or whose first poll still reads the old state) was
    done on the first poll — the old frame's READY, the old width, no motion seen. It is judged
    off a frame published after the tap (t_wall past the call time + JAW_POSTDATE_S, both the
    Thor's wall clock) or after a motion state was seen: the settled READY at the released
    width, with the service's own reason."""
    for state0, width0 in (("READY", 84.0), ("HOLDING", 36.0)):
        f = _chain_facade()
        f.drive.grip.update(state=state0, width_mm=width0)
        _gripper_card(f, "release")
        _go(f)
        t_go = f._pixel_proposal["t_resp"]
        _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
        p = f._pixel_proposal
        assert p["outcome"] == "right READY at 91 mm (released: jaws open)", state0
        assert p["t_done"] - t_go >= FakeDrive2.JAW_S
    # the frame's stamp is what dates it: a service that moves nothing (the jaws already open)
    # re-publishes the READY frame, and it is judged only once its stamp passes the tap by the
    # postdate — one extra poll, never the first
    f = _chain_facade()
    _gripper_card(f, "release")
    f.drive.release_moves = False  # the jaws are open already: the service moves nothing
    _go(f)
    t_go = time.time()
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    p = f._pixel_proposal
    assert p["outcome"] == "right READY at 84 mm"
    assert 0.1 <= p["t_done"] - t_go < 1.0


def test_a_settled_state_that_is_not_the_actions_outcome_is_a_stop():
    """The stop check named FROZEN, FAULT and a frozen hold; every other settled state after the
    service took the command ended done_arrived through _grip_line's fallback — the drive's kill
    tier (gripper kill: reason 'kill', OFF once limp) and a service restarted mid-motion (a fresh
    instance publishes OFF) both read as a SUCCESS, 'ARRIVED: OFF right at no width (kill)' to
    the device, and mid-chain the LIFT card went up over limp jaws. A settled
    state that is not one of the action's outcomes (close → HOLDING | EMPTY; open, release →
    READY) is a stop, done_stopped."""

    def limp(f):
        with f.drive.lock:
            f.drive.grip.update(
                state="OFF", reason="kill", frozen=False, width_mm=None, homed=False
            )
            f.drive.jaw = f.drive.lag = None

    # a standalone close whose snapshot flips to OFF 'kill' after the accept (last_command 'ok')
    f = _chain_facade()
    _gripper_card(f, "close", hold_nm=0.5, expect_width_mm=36)
    _go(f)
    time.sleep(0.15)
    limp(f)
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped"
    assert p["outcome"] == "GRIPPER: the gripper went limp (kill)"
    assert f.drive.grip["last_command"]["status"] == "ok"
    # mid-chain: the chain ends there — no LIFT card over limp jaws, no release
    f = _chain_facade()
    _to_close(f)
    _go(f)
    time.sleep(0.15)
    limp(f)
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped" and p["stage"]["k"] == 2
    assert p["outcome"] == "CLOSE 2/3: the gripper went limp (kill); the chain ended"
    assert p["stages"][1]["state"] == "pending"
    time.sleep(0.5)
    assert f.drive.verbs() == ["upper_body_traj", "gripper"]
    # a close that settles READY (a person's release or open superseded it): no grasp
    f = _chain_facade()
    _gripper_card(f, "close", hold_nm=0.5, expect_width_mm=36)
    _go(f)
    time.sleep(0.15)
    with f.drive.lock:
        f.drive.grip.update(state="READY", reason="released: jaws open", width_mm=91.0)
        f.drive.jaw = f.drive.lag = None
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped"
    assert p["outcome"] == "GRIPPER: the jaws ended READY (released: jaws open)"
    # the rule itself, by action: the complement of the outcome table
    g = dict(f.drive.grip)
    assert f._jaws_stopped({**g, "state": "OFF", "reason": "kill"}, "close") == (
        "the gripper went limp (kill)"
    )
    assert f._jaws_stopped({**g, "state": "OFF", "reason": ""}, "release") == (
        "the gripper went limp (the motor is off)"
    )
    assert f._jaws_stopped({**g, "state": "READY", "reason": ""}, "close") == (
        "the jaws ended READY (no reason from the service)"
    )
    assert f._jaws_stopped({**g, "state": "EMPTY", "reason": "closed to 3 mm"}, "open") == (
        "the jaws ended EMPTY (closed to 3 mm)"
    )
    assert f._jaws_stopped(
        {**g, "state": "HOLDING", "frozen": False, "reason": "holding 36 mm"}, "release"
    ) == ("the jaws ended HOLDING (holding 36 mm)")
    assert f._jaws_stopped({**g, "state": "UNKNOWN", "reason": ""}, "open") == (
        "the jaws ended UNKNOWN (no reason from the service)"
    )
    # the named stops keep their words; the outcomes stay outcomes
    assert f._jaws_stopped({**g, "state": "FROZEN", "reason": "halt"}, "close") == (
        "the jaws froze (halt)"
    )
    assert f._jaws_stopped({**g, "state": "FAULT", "fault": "rotor 81 C"}, "release") == (
        "the gripper faulted (rotor 81 C)"
    )
    for action, states in NF.GRIP_OUTCOMES.items():
        for state in states:
            assert f._jaws_stopped({**g, "state": state, "frozen": False}, action) is None
    assert f._jaws_stopped({**g, "state": "HOLDING", "frozen": True}, "close") is None


class DeadAfterAccept(FakeDrive2):
    """The gripper service fell silent right after it took the command: its last frame stands,
    stamp and all (it never postdates the command), age_s grows and the drive marks the snapshot
    stale past STALE_S (1 s on the link; shorter here so the card ends within the test)."""

    STALE_S = 0.3

    def __init__(self):
        super().__init__()
        self.dead_t = None

    def call(self, action, params=None, **kw):
        r = super().call(action, params, **kw)
        if action == "gripper" and r.get("status") == "ok":
            with self.lock:
                self.dead_t = time.time()
                self.jaw = self.lag = None  # nothing is ever published again
        return r

    def _tick(self):
        super()._tick()
        if self.dead_t is not None:
            self.grip["t_wall"] = round(self.dead_t - 0.004, 3)
            self.grip["age_s"] = round(time.time() - self.dead_t, 2)
            self.grip["stale"] = time.time() - self.dead_t > self.STALE_S


def test_jaws_that_never_settle_name_stale_telemetry():
    """Telemetry stopping right after the accept: the last frame never postdates the command, the
    watcher rightly never settles and the card ends on the GRIP_WAIT_S path — whose text named
    only the last state, 'did not settle within 12 s (READY)', while the snapshot it read said
    stale True: a silent service and slow jaws read the same to the person.
    A stale snapshot adds the remedy nav_gripper's own pre-check gives; fresh telemetry (jaws
    merely slow) keeps the text as it was."""
    remedy = " — the person restarts the service (just groot-gripper-service motion)"
    f = _chain_facade()
    f.drive = DeadAfterAccept()
    f.GRIP_WAIT_S = 0.7
    _gripper_card(f, "close", hold_nm=0.5, expect_width_mm=36)
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] != "approved", 4.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped"
    assert p["outcome"].startswith(
        "GRIPPER: the jaws did not settle within 1 s (READY); telemetry stale for "
    )
    assert p["outcome"].endswith(f" s{remedy}") and f.drive.grip["stale"] is True
    # mid-chain: the chain ended there, the LIFT card never went up
    f = _chain_facade()
    f.drive = DeadAfterAccept()
    f.GRIP_WAIT_S = 0.7
    _to_close(f)
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] != "approved", 4.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped" and p["stage"]["k"] == 2
    assert p["outcome"].startswith("CLOSE 2/3: the jaws did not settle within 1 s (READY); ")
    assert p["outcome"].endswith(f"{remedy}; the chain ended")
    # jaws merely slow, telemetry fresh: today's text
    f = _chain_facade()
    f.drive.JAW_S = 5.0
    f.GRIP_WAIT_S = 1.0
    _gripper_card(f, "close", hold_nm=0.5, expect_width_mm=36)
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] != "approved", 4.0)
    assert f._pixel_proposal["outcome"] == "GRIPPER: the jaws did not settle within 1 s (GRASPING)"


# ---- nav_gripper (the standalone card) and nudge(sideways_m) (facade step 3 of 3) -----------

#: the standalone jaw card's record, key for key
GRIPPER_KEYS = ["status", "x", "y", "range_m", "turn_deg", "src", "route", "gripper", "t", "state"]
#: the sidestep card's record: a nudge's keys plus the signed step and the strafe's endpoint
SIDESTEP_KEYS = [
    "status",
    "x",
    "y",
    "range_m",
    "turn_deg",
    "src",
    "sideways_m",
    "leg_target",
    "route",
    "t",
    "state",
]
NO_GRIPPER = (
    "no right gripper on the drive (--grippers right); the gripper units are not in groot-up "
    "yet — the person starts the service"
)
NOT_ANSWERING = (
    "the right gripper service is not answering (no fresh telemetry): the person starts it "
    "(just groot-gripper-service motion)"
)
NOT_HOMED = (
    "the right gripper is not homed — the person homes it each session (just groot-gripper home)"
)


def test_nav_gripper_proposes_a_standalone_card_and_go_runs_it():
    f = _chain_facade()
    r = f.dispatch(
        "nav_gripper",
        {
            "side": "right",
            "action": "close",
            "hold_nm": 0.5,
            "expect_width_mm": 36,
            "summary": "the bag's neck",
        },
    )
    reason = (
        "GRIPPER right · CLOSE at 0.50 Nm (expect ~36 mm) — from 84 mm READY; HOLDING if the jaws "
        "stop above the empty width + 4 mm · the bag's neck"
    )
    assert r == {
        "result": "proposed",
        "route": {"status": "gripper", "reason": reason},
        "reason": "shadow mode — gripper motion proposed to the operator's deck",
    }
    p = f._pixel_proposal
    t = p["t"]
    assert list(p) == GRIPPER_KEYS
    assert p == {
        "status": "ok",
        "x": 0.0,
        "y": 0.0,
        "range_m": 0.0,
        "turn_deg": 0.0,
        "src": "gripper",
        "route": {"status": "gripper", "reason": reason, "waypoints": [], "length_m": 0.0},
        "gripper": {
            "side": "right",
            "action": "close",
            "width_mm": None,
            "hold_nm": 0.5,
            "expect_width_mm": 36.0,
        },
        "t": t,
        "state": "proposed",
    }
    assert f._chain is None and f.said == [("prop", "Awaiting approval.", 10.0)]
    json.dumps(p)
    assert f.dispatch("pixel_proposal", {})["proposal"] == p
    # a second proposal re-attaches while the card waits, as every card
    assert f.dispatch("nav_gripper", {"side": "right", "action": "open"})["result"] == "pending"
    assert f.dispatch("nav_upper_body", {"rows": ROWS})["result"] == "pending"
    # GO: the drive's gripper verb, the campaign stopped, no stillness wait (the drive refuses a
    # jaw motion while the base moves), then the snapshot line — and never an arm release
    go = _go(f)
    assert go["leg"]["reason"] == "gripper motion started"
    assert go["execute"] == {"status": "ok", "accepted": {"queued": "close", "epoch": 1}}
    assert f.drive.calls == [
        ("gripper", {"side": "right", "verb": "close", "hold_nm": 0.5, "expect_width_mm": 36.0})
    ]
    assert f.stopped == ["gripper motion took over"] and f.stills == []
    p = f._pixel_proposal
    assert p["state"] == "approved" and p["approved_by"] == "deck_human" and p["t"] == t
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    p = f._pixel_proposal
    assert p["outcome"] == HOLDING_LINE and p["t"] == t
    assert list(p) == GRIPPER_KEYS + ["approved_by", "t_resp", "t_done", "outcome"]
    assert f.drive.verbs() == ["gripper"]

    # release, from a hold: the tokenless tap, then READY
    f = _chain_facade()
    f.drive.grip.update(state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm")
    r = f.dispatch("nav_gripper", {"side": "right", "action": "release"})
    assert r["route"]["reason"] == "GRIPPER right · RELEASE — open fully — from 36 mm HOLDING"
    assert f._pixel_proposal["gripper"] == {
        "side": "right",
        "action": "release",
        "width_mm": None,
        "hold_nm": None,
        "expect_width_mm": None,
    }
    _go(f)
    assert f.drive.calls == [("gripper_release", {"side": "right"})]
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    assert f._pixel_proposal["outcome"] == "right READY at 91 mm (released: jaws open)"

    # open to a width, open fully (the side defaults to the served side), a close without a
    # torque, a release before homing (allowed: it opens from any state; the width unknown)
    f = _chain_facade()
    r = f.dispatch("nav_gripper", {"side": "right", "action": "open", "width_mm": 80})
    assert r["route"]["reason"] == "GRIPPER right · OPEN to 80 mm — from 84 mm READY"
    _go(f)
    assert f.drive.calls == [("gripper", {"side": "right", "verb": "open", "width_mm": 80.0})]
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    assert f._pixel_proposal["outcome"] == "right READY at 80 mm"
    f = _chain_facade()
    r = f.dispatch("nav_gripper", {"action": "open"})
    assert r["route"]["reason"] == "GRIPPER right · OPEN fully — from 84 mm READY"
    assert f._pixel_proposal["gripper"]["side"] == "right"
    f = _chain_facade()
    r = f.dispatch("nav_gripper", {"side": "right", "action": "close"})
    assert r["route"]["reason"] == (
        "GRIPPER right · CLOSE until the jaws stop — from 84 mm READY; HOLDING if the jaws stop "
        "above the empty width + 4 mm"
    )
    f = _chain_facade()
    f.drive.grip.update(state="OFF", homed=False, width_mm=None)
    r = f.dispatch("nav_gripper", {"side": "right", "action": "release"})
    assert r["route"]["reason"] == (
        "GRIPPER right · RELEASE — open fully — from an unknown width OFF"
    )

    # the early refusals, off the drive's snapshot: a card the person approves that the service
    # then refuses teaches nothing. Nothing proposed, nothing stored.
    silent = {
        "side": "right",
        "state": "UNKNOWN",
        "stale": True,
        "age_s": None,
        "reason": "no telemetry from the gripper service",
        "last_command": None,
    }
    grip = dict(FakeDrive2().grip)
    cases = [
        ({}, "close", NO_GRIPPER),
        (None, "open", NO_GRIPPER),
        ({"right": {**grip, "stale": True, "age_s": 3.2}}, "close", NOT_ANSWERING),
        ({"right": silent}, "open", NOT_ANSWERING),
        ({"right": silent}, "release", NOT_ANSWERING),
        (
            {"right": {**grip, "state": "FAULT", "fault": "rotor 81 C"}},
            "release",
            "right gripper FAULT: rotor 81 C — a person resets it, then homes",
        ),
        ({"right": {**grip, "state": "OFF", "homed": False, "width_mm": None}}, "close", NOT_HOMED),
        ({"right": {**grip, "state": "OFF", "homed": False, "width_mm": None}}, "open", NOT_HOMED),
        (
            {"right": {**grip, "state": "HOLDING", "width_mm": 36.0}},
            "close",
            "already holding — release first",
        ),
    ]
    for grippers, action, says in cases:
        f = _chain_facade()
        base = f.drive.state
        f.drive.state = lambda base=base, grippers=grippers: {**base(), "grippers": grippers}
        r = f.dispatch("nav_gripper", {"side": "right", "action": action, "hold_nm": 0.5})
        assert r == {"status": "error", "message": says}, (grippers, action, r)
        assert f._pixel_proposal == {} and f._chain is None and not f.drive.calls
    # the drive itself away
    f = _chain_facade()
    f.drive.state = lambda: {"status": "error", "message": "drive unreachable"}
    r = f.dispatch("nav_gripper", {"side": "right", "action": "close"})
    assert r == {"status": "error", "message": "drive unreachable"} and f._pixel_proposal == {}
    # the belts before the snapshot: the lane, the side, the action, the numbers
    silent_f = _facade()
    stale_f = _facade()
    stale_f._lane_st = {"name": "coding_agent", "t": time.time() - 200.0}
    other = _facade()
    other._lane_st = {"name": "other_lane", "t": time.time()}
    for f, beacon in ((silent_f, "silent"), (stale_f, "silent"), (other, "other_lane")):
        r = f.dispatch("nav_gripper", {"side": "right", "action": "close"})
        assert r == {
            "status": "error",
            "message": "gripper cards are served in the coding-agent lane only "
            f"(lane beacon: {beacon})",
        }
        assert f._pixel_proposal == {}
    for params, says in (
        ({"side": "up", "action": "open"}, "side must be right or left"),
        ({"side": "right", "action": "squeeze"}, "action must be open, close or release"),
        ({"side": "right"}, "action must be open, close or release"),
        (
            {"side": "right", "action": "close", "hold_nm": float("nan")},
            "hold_nm must be a finite number",
        ),
        ({"side": "right", "action": "open", "width_mm": True}, "width_mm must be a finite number"),
        (
            {"side": "right", "action": "close", "expect_width_mm": "36"},
            "expect_width_mm must be a finite number",
        ),
    ):
        f = _chain_facade()
        assert f.dispatch("nav_gripper", params) == {"status": "error", "message": says}, params
        assert f._pixel_proposal == {} and not f.drive.calls
    # a pending card holds the verb before the snapshot is even read (a dead drive included)
    f = _chain_facade()
    f._pixel_proposal = {"state": "proposed", "t": time.time()}
    f.drive.state = lambda: {"status": "error", "message": "drive unreachable"}
    assert f.dispatch("nav_gripper", {"side": "right", "action": "close"})["result"] == "pending"
    # the service refusing at GO still ends as the standalone text (the early belts are a
    # courtesy, not the authority)
    f = _chain_facade()
    f.drive.grip_refuse = "busy: homing"
    f.dispatch("nav_gripper", {"side": "right", "action": "close"})
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped")
    assert f._pixel_proposal["outcome"] == "GRIPPER: the gripper service refused (busy: homing)"
    # nav_gripper is served on the probe and never on the write port
    assert "nav_gripper" in nav_facade.PROBE_OK and "nav_gripper" not in nav_facade.NAV_WRITE


def _grid(edits=(), wall_y=1.0) -> OccupancyGrid:
    """An 80x80 body-frame grid (half 2.0 m, 0.05 m cells, i = x, j = y) with a wall from body
    y = +wall_y on (to the robot's LEFT); `edits` are (x, y, state) cells."""
    state = np.zeros((80, 80), dtype=np.uint8)
    state[:, int(round((wall_y + 2.0) / 0.05)) :] = OCCUPIED
    for x, y, s in edits:
        state[int(round((x + 2.0) / 0.05)), int(round((y + 2.0) / 0.05))] = s
    return OccupancyGrid(state=state, res=0.05, half=2.0)


class _Tmap:
    """The terrain map as the sidestep reads it: to_occupancy(pose, half, res) -> the grid."""

    def __init__(self, grid):
        self.grid = grid
        self.asked = []

    def to_occupancy(self, pose, half=None, res=None):
        self.asked.append((tuple(pose), half, res))
        return self.grid


def _sidestep_facade(grid=None, pose=(0.0, 0.0, 0.79, 0.0)):
    f = _chain_facade()
    f._base_pose = lambda st=None: pose
    f._tmap = _Tmap(_grid() if grid is None else grid)
    f._tmap_lock = threading.Lock()
    f._tmap_t = time.time()
    return f


def test_walk_go_over_a_pending_gripper_or_sidestep_card_is_refused_with_dismiss():
    f = _chain_facade()
    f.dispatch("nav_gripper", {"side": "right", "action": "close", "hold_nm": 0.5})
    for params in ({"x": 1.5, "y": 0.0, "turn_deg": 0}, {"x": 0.0, "y": 0.0, "turn_deg": 30}):
        r = f.dispatch("nav_leg", {**params, "execute": True, "stamp": True})
        assert r == {
            "status": "error",
            "message": "the pending proposal is a gripper motion; DISMISS it before walking "
            "somewhere",
        }
    assert f._pixel_proposal["state"] == "proposed" and not f.drive.calls
    f = _sidestep_facade()
    assert f.nudge({"sideways_m": 0.2})["result"] == "proposed"
    for params in ({"x": 1.0, "y": 0.0, "turn_deg": 0}, {"x": 0.0, "y": 0.0, "turn_deg": -20}):
        r = f.dispatch("nav_leg", {**params, "execute": True, "stamp": True})
        assert r == {
            "status": "error",
            "message": "the pending proposal is a sidestep; DISMISS it before walking somewhere",
        }
    assert f._pixel_proposal["state"] == "proposed" and not f.drive.calls
    # the DISMISS itself lands as on every card
    r = f.dispatch(
        "pixel_proposal_respond",
        {"decision": "deny", "reason": "not now", "denied_by": "agent_deck_human"},
    )
    assert r["proposal"]["state"] == "denied"
    assert r["proposal"]["deny_reason"] == "operator DECLINED: not now" and not f.drive.calls


def test_sidestep_proposes_with_the_strip_check_and_go_sends_move_delta():
    f = _sidestep_facade()
    r = f.nudge({"sideways_m": 0.2})
    reason = (
        "SIDESTEP 0.20 m to your LEFT — heading held (±4°) · strip beside you clear 0.80 m in the "
        "map (0 cells unseen — the lidar is blind inside 0.55 m: look at the floor by the left "
        "foot)"
    )
    assert r == {
        "result": "proposed",
        "sideways_m": 0.2,
        "route": {"status": "sidestep", "reason": reason},
        "reason": "shadow mode — sidestep proposed to the operator's deck",
    }
    p = f._pixel_proposal
    assert list(p) == SIDESTEP_KEYS
    assert p == {
        "status": "ok",
        "x": 0.0,
        "y": 0.0,
        "range_m": 0.2,
        "turn_deg": 0.0,
        "src": "sidestep",
        "sideways_m": 0.2,
        "leg_target": [0.0, -0.2],
        "route": {
            "status": "sidestep",
            "reason": reason,
            "waypoints": [],
            "length_m": 0.2,
            "min_clearance_m": 0.8,
        },
        "t": p["t"],
        "state": "proposed",
    }
    json.dumps(p)
    # read from stillness, on the walk's grid (body frame, 2 m half, 5 cm cells) in the pose the
    # endpoint is computed in; announced like every card
    assert len(f.stills) == 1 and f._tmap.asked == [((0.0, 0.0, 0.0), 2.0, 0.05)]
    assert f.said == [("prop", "Awaiting approval.", 10.0)]
    # the endpoint follows the heading: facing +y (90°) at (1, 2), a step LEFT lands at world
    # (0.8, 2.0) — in the agent frame (y negated) [0.8, -2.0]
    f = _sidestep_facade(pose=(1.0, 2.0, 0.79, math.pi / 2))
    f.nudge({"sideways_m": 0.2})
    lt = f._pixel_proposal["leg_target"]
    assert lt[0] == pytest.approx(0.8, abs=0.011) and lt[1] == pytest.approx(-2.0, abs=0.011)

    # the strip: an OCCUPIED cell beside the robot, then a wall too close along the strip (clear
    # where the robot stands, not where it would end) — refused with where; UNKNOWN cells are
    # counted on the card, never refused (map memory; the person looks at the floor)
    f = _sidestep_facade(_grid([(0.0, 0.15, OCCUPIED)]))
    assert f.nudge({"sideways_m": 0.2}) == {
        "result": "reselect",
        "reason": "the strip to your LEFT is blocked in the map: 0.00 m of clearance at 0.15 m "
        "(the robot needs 0.35 m)",
    }
    assert f._pixel_proposal == {}
    f = _sidestep_facade(_grid(wall_y=0.5))
    assert f.nudge({"sideways_m": 0.2}) == {
        "result": "reselect",
        "reason": "the strip to your LEFT is blocked in the map: 0.30 m of clearance at 0.20 m "
        "(the robot needs 0.35 m)",
    }
    f = _sidestep_facade(_grid([(0.0, 0.05, UNKNOWN), (0.0, 0.1, UNKNOWN)]))
    r = f.nudge({"sideways_m": 0.2})
    assert r["result"] == "proposed" and "(2 cells unseen — the lidar" in r["route"]["reason"]
    # an obstacle-free window: the EDT's 1e3 sentinel is clamped to the window the map rendered
    # (2 m half) — the card and the record never claim a kilometre of clearance
    f = _sidestep_facade(
        OccupancyGrid(state=np.zeros((80, 80), dtype=np.uint8), res=0.05, half=2.0)
    )
    r = f.nudge({"sideways_m": 0.2})
    assert r["result"] == "proposed"
    assert "strip beside you clear 2.00 m in the map (0 cells unseen" in r["route"]["reason"]
    assert f._pixel_proposal["route"]["min_clearance_m"] == 2.0
    # no map, a stale map: the sidestep needs it (it reads memory, not a live sweep)
    f = _sidestep_facade()
    f._tmap = None
    assert f.nudge({"sideways_m": 0.2}) == {
        "result": "reselect",
        "reason": "no terrain map — the sidestep needs the map",
    }
    f = _sidestep_facade()
    f._tmap_t = time.time() - 5.0
    r = f.nudge({"sideways_m": 0.2})
    assert r["result"] == "reselect" and r["reason"].startswith("map stale by 5.0s")
    assert r["reason"].endswith("— the sidestep needs the map") and f._pixel_proposal == {}

    # GO: the drive's move_delta with dx 0, the signed dy and dtheta_deg 0.0 PRESENT (the drive
    # enforces the yaw only when it is asked for); from stillness, the campaign stopped
    f = _sidestep_facade()
    f.nudge({"sideways_m": 0.2})
    t = f._pixel_proposal["t"]
    go = _go(f)
    assert go == {
        "status": "ok",
        "leg": {
            "turn_deg": 0.0,
            "n_wp": 0,
            "length_m": 0.2,
            "arrived": False,
            "reason": "sidestep started",
        },
        "execute": {"status": "ok", "accepted": {"dx": 0.0, "dy": 0.2, "dtheta_deg": 0.0}},
    }
    assert f.drive.calls == [("move_delta", {"dx": 0.0, "dy": 0.2, "dtheta_deg": 0.0})]
    assert f.stopped == ["sidestep took over"] and len(f.stills) == 2
    p = f._pixel_proposal
    assert p["state"] == "approved" and p["approved_by"] == "deck_human" and p["t"] == t
    assert f.drive.state()["job"]["type"] == "move_delta"
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    p = f._pixel_proposal
    assert p["outcome"] == (
        "stepped 0.19 m left (asked 0.20); heading held within 1.3°; 0.03 m from the target"
    )
    assert p["t"] == t and list(p) == SIDESTEP_KEYS + ["approved_by", "t_resp", "t_done", "outcome"]
    assert f.drive.verbs() == ["move_delta"]
    # to the RIGHT, and a stall: done_stopped with the drive's word and the residual
    f = _sidestep_facade()
    f.drive.delta_as = "stall"
    f.nudge({"sideways_m": -0.2})
    _go(f)
    assert f.drive.calls == [("move_delta", {"dx": 0.0, "dy": -0.2, "dtheta_deg": 0.0})]
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped")
    assert f._pixel_proposal["outcome"] == "sidestep did not finish (stall); 0.12 m from the target"
    # a deck STOP mid-step: the job gone, {stopped} — no residual to report
    f = _sidestep_facade()
    f.nudge({"sideways_m": 0.2})
    _go(f)
    f.drive.call("stop", {})
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped")
    assert f._pixel_proposal["outcome"] == "sidestep did not finish (stopped)"
    # the drive refuses: stamped as a refused turn is (done_stopped, the drive's word)
    f = _sidestep_facade()
    f.drive.refuse["move_delta"] = "not armed"
    f.nudge({"sideways_m": 0.2})
    go = _go(f)
    assert go["leg"]["reason"] == "sidestep refused"
    assert go["execute"] == {"status": "error", "message": "not armed"}
    p = f._pixel_proposal
    assert p["state"] == "done_stopped" and p["outcome"] == "not armed" and p["denied_by"] is None
    # a halt that raced the GO: refused by the gate, the card denied by the halt, nothing sent
    f = _sidestep_facade()
    f.nudge({"sideways_m": 0.2})

    def halt_lands_while_the_go_waits_for_stillness(*a, **k):
        with f._go_lock:  # the halt's epoch bump, after this GO's approval, before its submit
            f._halt_seq += 1

    f._wait_still = halt_lands_while_the_go_waits_for_stillness
    go = f.dispatch(
        "nav_leg",
        {
            "x": 0.0,
            "y": 0.0,
            "turn_deg": 0,
            "execute": True,
            "stamp": True,
            "approved_by": "deck_human",
        },
    )
    assert go["execute"] == {"status": "error", "message": "halted before submit"}
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "nav_halt"
    assert p["deny_reason"] == "HALT — halted before submit" and not f.drive.calls
    # the watcher never stamps a slot whose t moved
    f = _sidestep_facade()
    f.nudge({"sideways_m": 0.2})
    _go(f)
    f._pixel_proposal = {"state": "proposed", "t": 12345.0, "src": "goto"}
    time.sleep(0.8)
    assert f._pixel_proposal == {"state": "proposed", "t": 12345.0, "src": "goto"}


def test_sidestep_bounds_and_alone():
    assert NF.SIDESTEP_MIN_M == 0.12 and NF.SIDESTEP_MAX_M == 0.30 and NF.SIDESTEP_WATCH_S == 30.0
    bounds = (
        "sideways_m must be 0.12..0.30 m (a shorter step does not happen: the drive's arrival "
        "tolerance is 0.10 m; a longer one is a walk)"
    )
    alone = "sideways_m is used alone — turn or step first, then sidestep"
    # the belts come before the map and before stillness: a facade without a map
    f = _chain_facade()
    f._tmap = None
    for params, says in (
        ({"sideways_m": 0.05}, bounds),
        ({"sideways_m": 0.11}, bounds),
        ({"sideways_m": 0.5}, bounds),
        ({"sideways_m": -0.31}, bounds),
        ({"sideways_m": float("nan")}, bounds),
        ({"sideways_m": 0.2, "turn_deg": 30}, alone),
        ({"sideways_m": 0.2, "forward_m": 0.3}, alone),
        ({"sideways_m": 0.05, "turn_deg": 30}, alone),  # alone is judged first
        ({"sideways_m": "abc"}, "need a numeric sideways_m"),
    ):
        assert f.nudge(params) == {"result": "reselect", "reason": says}, params
        assert f._pixel_proposal == {} and f.stills == []
    assert f.nudge({"sideways_m": 0.2}) == {
        "result": "reselect",
        "reason": "no terrain map — the sidestep needs the map",
    }
    # the bounds are inclusive, both ways
    for dy in (0.12, 0.30, -0.12, -0.30):
        f = _sidestep_facade()
        assert f.nudge({"sideways_m": dy})["result"] == "proposed", dy
    # RIGHT: a negative value; the endpoint mirrors; the strip beside the right foot is read
    f = _sidestep_facade()
    r = f.nudge({"sideways_m": -0.2})
    assert r["route"]["reason"] == (
        "SIDESTEP 0.20 m to your RIGHT — heading held (±4°) · strip beside you clear 1.00 m in the "
        "map (0 cells unseen — the lidar is blind inside 0.55 m: look at the floor by the right "
        "foot)"
    )
    p = f._pixel_proposal
    assert p["sideways_m"] == -0.2 and p["range_m"] == 0.2 and p["leg_target"] == [0.0, 0.2]
    f = _sidestep_facade(_grid([(0.0, -0.15, OCCUPIED)]))
    r = f.nudge({"sideways_m": -0.2})
    assert r["reason"].startswith("the strip to your RIGHT is blocked in the map: 0.00 m of")
    # a pending card re-attaches, as every nudge does
    f = _sidestep_facade()
    f._pixel_proposal = {"state": "proposed", "t": time.time()}
    r = f.nudge({"sideways_m": 0.2})
    assert r["result"] == "pending" and "t_ping" in f._pixel_proposal
    # sideways_m 0 or absent is today's nudge, untouched (the plain nudge never sends it)
    f = _chain_facade()
    r = f.nudge({"turn_deg": -45.0, "sideways_m": 0})
    assert r["result"] == "proposed" and f._pixel_proposal["route"]["status"] == "turn_only"
    f = _chain_facade()
    r = f.nudge({"sideways_m": 0.0})
    assert r["result"] == "reselect" and "nothing to do" in r["reason"]


# ---- regressions ---------------------------------------------------------------


class _GateLock:
    """A _go_lock one chosen thread waits at a gate to take: that thread pauses just before the
    approval atom, as a GO delayed on the wire would; every other thread takes it as usual."""

    def __init__(self):
        self._lock = threading.Lock()
        self.gate = threading.Event()
        self.gate.set()
        self.paused = None  # the thread that waits at the gate
        self.at_gate = threading.Event()

    def __enter__(self):
        if threading.current_thread() is self.paused:
            self.at_gate.set()
            self.gate.wait()
        self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()


STALE_GO = (
    "the card changed before GO: this GO was for stage {was} of 3, the card shows stage {now} — "
    "look at the card and GO again"
)


def test_a_stale_go_never_approves_a_newer_stage():
    """(A) Two GOs racing: one pauses before _go_lock, the other plays REACH and the watcher
    raises CLOSE on the same t; resumed, the stale GO — for stage 1 — is refused and queues
    nothing (it used to pass the t/state check and queue 'gripper close' for a card nobody
    looked at). The deck's GO names the card it saw (stage_k, t_stage)."""
    f = _chain_facade()
    gate = _GateLock()
    f._go_lock = gate
    f.dispatch("nav_upper_body", {"stages": _stages(), "hold": True, "summary": "pick up the bag"})
    p1 = f._pixel_proposal
    t, t_stage1 = p1["t"], p1["t_stage"]
    assert p1["stage"]["k"] == 1 and p1["stage_pending"] is False and t_stage1 == t
    out = []
    stale = threading.Thread(
        target=lambda: out.append(_go(f, stage_k=1, t_stage=t_stage1)), daemon=True
    )
    gate.paused = stale
    gate.gate.clear()
    stale.start()
    assert gate.at_gate.wait(2.0)  # the stale GO sits before the atom
    # the other GO for the same first card: approved, REACH plays and keeps, CLOSE goes up
    go = _go(f)
    assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
    _wait(_stage_k(f, 2))
    p2 = f._pixel_proposal
    assert p2["t"] == t and p2["stage_pending"] is True and p2["t_stage"] != t_stage1
    assert f.drive.verbs() == ["upper_body_traj"]
    gate.gate.set()  # the stale GO resumes: same t, state 'proposed' — and the wrong stage
    stale.join(3.0)
    assert out == [{"status": "error", "message": STALE_GO.format(was=1, now=2)}]
    assert f.drive.verbs() == ["upper_body_traj"]  # nothing queued
    p = f._pixel_proposal
    assert p["state"] == "proposed" and p["stage"]["k"] == 2 and p["stage_pending"] is True
    assert p["t_stage"] == p2["t_stage"] and p["approved_by"] == "deck_human"
    # the GO the deck sends for the card it shows runs CLOSE
    go = _go(f)
    assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
    assert f.drive.verbs() == ["upper_body_traj", "gripper"]
    f._go_lock = threading.Lock()


def test_a_later_stage_card_must_be_named_and_a_first_card_takes_the_classic_go():
    """(A) The rule: a stage_pending card (stage >= 2) takes only a GO carrying stage_k == stage.k
    and t_stage == record.t_stage; a first card, a stage-less arm card, a gripper or a sidestep
    card takes a GO without them (the plain GO), but given, they must match. The device's
    tool never sends GO."""
    f = _chain_facade()
    _to_close(f)
    p = f._pixel_proposal
    assert p["stage_pending"] is True and p["stage"]["k"] == 2
    # the plain GO, no identity: refused, nothing queued, the card untouched
    r = f.dispatch("nav_leg", dict(CLASSIC_GO))
    assert r == {"status": "error", "message": STALE_GO.format(was="?", now=2)}
    # the right stage, the wrong t_stage (the card was re-raised since): refused
    r = _go(f, t_stage=p["t_stage"] - 1.0)
    assert r == {"status": "error", "message": STALE_GO.format(was=2, now=2)}
    # only one of the two: refused
    r = f.dispatch("nav_leg", {**CLASSIC_GO, "stage_k": 2})
    assert r == {"status": "error", "message": STALE_GO.format(was=2, now=2)}
    r = f.dispatch("nav_leg", {**CLASSIC_GO, "t_stage": p["t_stage"]})
    assert r == {"status": "error", "message": STALE_GO.format(was="?", now=2)}
    # unreadable values never match
    r = f.dispatch("nav_leg", {**CLASSIC_GO, "stage_k": "two", "t_stage": p["t_stage"]})
    assert r == {"status": "error", "message": STALE_GO.format(was="?", now=2)}
    # a fraction is not a stage number either (int(2.7) read as stage 2 and
    # matched the CLOSE card)
    r = f.dispatch("nav_leg", {**CLASSIC_GO, "stage_k": 2.7, "t_stage": p["t_stage"]})
    assert r == {"status": "error", "message": STALE_GO.format(was="?", now=2)}
    assert f.drive.verbs() == ["upper_body_traj"] and f._pixel_proposal == p
    # the deck's GO for this card: accepted (t_stage back from JSON, the same double)
    ts_wire = json.loads(json.dumps(p["t_stage"]))
    go = f.dispatch("nav_leg", {**CLASSIC_GO, "stage_k": 2, "t_stage": ts_wire})
    assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
    assert f.drive.verbs() == ["upper_body_traj", "gripper"]
    # a FIRST card takes the plain GO (stage_pending False) — and a wrong stage_k, given, is
    # refused
    f = _chain_facade()
    f.dispatch("nav_upper_body", {"stages": _stages(), "hold": True})
    r = f.dispatch("nav_leg", {**CLASSIC_GO, "stage_k": 2})
    assert r == {"status": "error", "message": STALE_GO.format(was=2, now=1)}
    # a bool is not a stage number (int(True) read as stage 1 and matched):
    # refused, nothing sent
    r = f.dispatch("nav_leg", {**CLASSIC_GO, "stage_k": True})
    assert r == {"status": "error", "message": STALE_GO.format(was="?", now=1)}
    assert f.drive.verbs() == []
    go = f.dispatch("nav_leg", dict(CLASSIC_GO))
    assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
    assert f.drive.calls[0][1]["tag"] == _tag(f, 1, "reach")
    # a stage-less arm card, a gripper card, a sidestep card: the plain GO, as today; a
    # stage_k given on a card that has no stage matches nothing
    f = _chain_facade()
    f.dispatch("nav_upper_body", {"rows": ROWS})
    r = f.dispatch("nav_leg", {**CLASSIC_GO, "stage_k": 1})
    assert r["status"] == "error" and r["message"].startswith("the card changed before GO")
    go = f.dispatch("nav_leg", dict(CLASSIC_GO))
    assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
    f = _chain_facade()
    _gripper_card(f, "close")
    go = f.dispatch("nav_leg", dict(CLASSIC_GO))
    assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
    # the helper itself, on the shapes the atom sees
    f = _chain_facade()
    card = {"stage": {"k": 2, "n": 3}, "stage_pending": True, "t_stage": 1000.5}
    assert f._go_names_this_card(card, {"stage_k": 2, "t_stage": 1000.5}) is None
    assert f._go_names_this_card(card, {"stage_k": 2.0, "t_stage": 1000.5000001}) is None
    assert f._go_names_this_card(card, {}) == STALE_GO.format(was="?", now=2)
    assert f._go_names_this_card(card, {"stage_k": 1, "t_stage": 1000.5}) == STALE_GO.format(
        was=1, now=2
    )
    # a stage number is an INTEGRAL number, t_stage a finite one: a bool, a fraction, a word or a
    # numeric string never names a stage — '?', never a match
    unreadable = STALE_GO.format(was="?", now=2)
    for bad in ({"stage_k": 2.7, "t_stage": 1000.5}, {"stage_k": "2", "t_stage": 1000.5},
                {"stage_k": True, "t_stage": 1000.5}, {"stage_k": 2, "t_stage": "1000.5"},
                {"stage_k": 2, "t_stage": True}, {"stage_k": 2, "t_stage": float("nan")}):
        assert f._go_names_this_card(card, bad) == unreadable, bad
    card1 = {"stage": {"k": 1, "n": 3}, "stage_pending": False, "t_stage": 1000.5}
    assert f._go_names_this_card(card1, {"stage_k": True}) == STALE_GO.format(was="?", now=1)
    assert f._go_names_this_card(card1, {"stage_k": 1.5}) == STALE_GO.format(was="?", now=1)
    assert f._go_names_this_card(card1, {"stage_k": 1.0}) is None
    assert f._go_names_this_card({"t": 1.0, "state": "proposed"}, {}) is None
    # the deck sends exactly these two fields, from the card it shows
    deck = (REPO / "capra/web/static/g1_agent_deck.html").read_text()
    go_src = deck[deck.index("async function go()") :]
    go_src = go_src[: go_src.index("async function deny()")]
    assert "stage_k: p.stage ? p.stage.k : undefined, t_stage: p.t_stage" in go_src
    assert go_src.count("navCall('nav_leg'") == 1


def test_an_old_watchers_release_never_ends_a_newer_keep():
    """(B) Chain B's release stage settles while a NEWER card's arm job reaches its keep (the slot
    check passed, the RPC is a step later): the chain-end release names the present's keep
    (`over`) and the drive ends nothing else — the newer keep stays. The card's own outcome is
    the jaws' and stands."""
    f = _chain_facade()
    f.drive.grip.update(state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm")
    chain_b = [
        {"kind": "arm", "name": "present", "rows": ROWS},
        {"kind": "gripper", "name": "release", "side": "right", "action": "release"},
    ]
    f.dispatch("nav_upper_body", {"stages": chain_b})
    _go(f)
    _wait(_stage_k(f, 2))
    real_call = f.drive.call
    newer = NF._stage_tag(time.time() + 1.0, 1, "lift2")  # a newer card's chain: its own slot t

    def newer_keep_under_the_release(action, params=None, **kw):
        if action == "upper_body_release":
            # between the watcher's slot check and its RPC: a newer card's lift spliced over
            # the present and reached ITS keep
            with f.drive.lock:
                f.drive.job = {
                    "tag": newer, "phase": "keeping", "hold": True, "keep_s": 30.0,
                    "rows": LIFT, "t0": time.time() - 1.0, "t_end": time.time() - 0.7,
                    "t_keep0": time.time() - 0.5,
                }
        return real_call(action, params, **kw)

    f.drive.call = newer_keep_under_the_release
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    assert f.drive.calls[-1] == ("upper_body_release", {"over": _tag(f, 1, "present")})
    assert f.drive.verbs() == ["upper_body_traj", "gripper_release", "upper_body_release"]
    j = f.drive.state()["job"]
    assert j["tag"] == newer and j["phase"] == "keeping"  # the newer keep stays
    p = f._pixel_proposal
    assert p["outcome"] == (
        "chain 2/2 done — present played 2.0 s · release right READY at 91 mm (released: jaws open)"
    )
    # a chain that has no arm stage before its jaws has no keep of its own: no release is sent
    f = _chain_facade()
    f.LEG_GO_WAIT_S = 5.0
    stages = [
        {"kind": "gripper", "name": "open", "side": "right", "action": "open", "width_mm": 80},
        {"kind": "gripper", "name": "release", "side": "right", "action": "release"},
    ]
    f.dispatch("nav_upper_body", {"stages": stages})
    _go(f)
    _wait(_stage_k(f, 2))
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    assert f.drive.verbs() == ["gripper", "gripper_release"]
    # FakeDrive2 keeps the drive's rule: a named release ends only that keep
    d = FakeDrive2()
    # another chain's present — the same stage number and name, another slot t — is another
    # word
    mine = NF._stage_tag(1759050000.5, 1, "present")
    other = NF._stage_tag(1759050031.5, 1, "present")
    d.call("upper_body_traj", {"rows": ROWS, "tag": mine, "keep_s": 30.0})
    time.sleep(FakeDrive2.PLAY_S + 0.05)
    assert d.state()["job"]["phase"] == "keeping"
    assert d.call("upper_body_release", {"over": other}) == {
        "status": "ok", "released": False, "keep_ended": False, "reason": "no keep of that tag"
    }
    assert d.state()["job"]["phase"] == "keeping"
    assert d.call("upper_body_release", {"over": mine}) == {
        "status": "ok", "released": True, "keep_ended": True
    }
    assert d.state()["job"] is None and d.last_result["keep_ended"] == "released"


def test_a_release_is_judged_only_after_the_service_acknowledged_it():
    """(C) The drive fires a release and replies at once; the link retries until the service
    acknowledges it. READY frames fresh past the tap but BEFORE the ack (delayed delivery: the
    ack lands 0.3 s later) must not count — the watcher used to report READY at the old width
    0.2 s after the tap with the release undelivered. It requires last_fire {action 'release',
    the reply's seq, t_ack} and then a frame past t_ack + JAW_POSTDATE_S (or a motion state
    seen since); GRIP_WAIT_S bounds it, named when the ack never comes."""
    late = FakeDrive2.ACK_LATE_S
    for state0, width0 in (("READY", 84.0), ("HOLDING", 36.0)):
        f = _chain_facade()
        f.drive.grip.update(state=state0, width_mm=width0)
        f.drive.ack_s = late
        _gripper_card(f, "release")
        go = _go(f)
        seq = go["execute"]["accepted"]["seq"]
        t_go = f._pixel_proposal["t_resp"]
        _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
        p = f._pixel_proposal
        assert p["outcome"] == "right READY at 91 mm (released: jaws open)", state0
        assert p["t_done"] - t_go >= late + FakeDrive2.JAW_S - 0.02, (state0, p["t_done"] - t_go)
        lf = f.drive.state()["grippers"]["right"]["last_fire"]
        assert lf["action"] == "release" and lf["seq"] == seq and lf["t_ack"] is not None
    # jaws already open (the service moves nothing) and the ack late: the re-published READY
    # frame is judged only once it postdates the ACK, not the tap
    f = _chain_facade()
    f.drive.ack_s = late
    f.drive.release_moves = False
    _gripper_card(f, "release")
    _go(f)
    t_go = f._pixel_proposal["t_resp"]
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    p = f._pixel_proposal
    assert p["outcome"] == "right READY at 84 mm"
    assert late - 0.02 <= p["t_done"] - t_go < late + 1.0
    # never acknowledged: bounded by GRIP_WAIT_S and named — not 'did not settle (READY)'
    f = _chain_facade()
    f.GRIP_WAIT_S = 1.0
    f.drive.ack_never = True
    _gripper_card(f, "release")
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped", 3.0)
    assert f._pixel_proposal["outcome"] == "GRIPPER: the release was not acknowledged within 1 s"
    # chain B, the release never acknowledged: the chain ends done_stopped, no upper_body_release
    # — the present's keep runs its window (a terminal jaw stage must not release the arm over a
    # release that never happened)
    f = _chain_facade()
    f.GRIP_WAIT_S = 1.0
    f.drive.ack_never = True
    f.drive.grip.update(state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm")
    chain_b = [
        {"kind": "arm", "name": "present", "rows": ROWS},
        {"kind": "gripper", "name": "release", "side": "right", "action": "release"},
    ]
    f.dispatch("nav_upper_body", {"stages": chain_b})
    _go(f)
    _wait(_stage_k(f, 2))
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped", 3.0)
    p = f._pixel_proposal
    assert p["outcome"] == (
        "RELEASE 2/2: the release was not acknowledged within 1 s; the chain ended"
    )
    assert f.drive.verbs() == ["upper_body_traj", "gripper_release"]
    assert f.drive.state()["job"]["phase"] == "keeping" and f.drive.grip["state"] == "HOLDING"
    # a stop after an unacknowledged tap: a stop, judged off the frames after the tap as before
    # (the drive's halt is now the link's last fire)
    f = _chain_facade()
    f.drive.ack_s = late
    f.drive.grip.update(state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm")
    _gripper_card(f, "release")
    _go(f)
    time.sleep(0.1)
    f.drive.call("stop", {})
    _wait(lambda: f._pixel_proposal["state"] != "approved", 3.0)
    p = f._pixel_proposal
    assert p["state"] == "done_stopped"
    assert p["outcome"] == "GRIPPER: the jaws froze (holding 36 mm at 0.50 Nm)"
    assert f.drive.state()["grippers"]["right"]["last_fire"]["action"] == "halt"
    # a fire of another seq (an operator's release before ours) is not our ack
    f = _chain_facade()
    f.GRIP_WAIT_S = 1.0
    real_call = f.drive.call

    def other_seq(action, params=None, **kw):
        r = real_call(action, params, **kw)
        if action == "gripper_release":
            with f.drive.lock:
                f.drive.fire = {**f.drive.fire, "seq": r["seq"] - 1}
        return r

    f.drive.call = other_seq
    _gripper_card(f, "release")
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_stopped", 3.0)
    assert f._pixel_proposal["outcome"] == "GRIPPER: the release was not acknowledged within 1 s"


def test_a_motion_frame_counts_toward_a_release_only_once_it_postdates_the_ack():
    """The poll that first shows the release's t_ack may carry a frame
    published BEFORE the ack — jaws already moving under an operator's verb when the service
    acknowledged the release. Counted as 'seen since the ack', the next non-moving frame (that
    verb's HOLDING, stamped within JAW_POSTDATE_S of the ack, the release not applied yet) was
    judged the settle one frame early: 'the jaws ended HOLDING', a stop over a release that then
    opened them. Motion counts only off a frame that postdates the ack; the settle is the READY
    that follows. A motion frame past the ack still lets a stamp-less settled frame count."""
    f = _chain_facade()
    t_cmd = time.time()
    t_ack = t_cmd + 0.05
    lf = {"action": "release", "seq": 7, "t_sent": round(t_cmd, 3), "t_ack": t_ack}
    base = {"side": "right", "hold_nm": 0.5, "frozen": False, "fault": None, "age_s": 0.02,
            "stale": False, "last_command": None, "last_fire": lf}
    frames = [
        # poll 1: the ack is in; the frame predates it — the jaws closing under another verb
        {**base, "state": "GRASPING", "width_mm": 50.0, "reason": "", "t_wall": t_ack - 0.02},
        # poll 2: that close landed HOLDING, stamped 10 ms past the ack (< JAW_POSTDATE_S): the
        # release is acknowledged, not applied yet
        {**base, "state": "HOLDING", "width_mm": 36.0, "reason": "holding 36 mm at 0.50 Nm",
         "t_wall": t_ack + 0.01},
        # poll 3: the release runs; poll 4: settled open
        {**base, "state": "RELEASING", "width_mm": 40.0, "reason": "", "t_wall": t_ack + 0.21},
        {**base, "state": "READY", "width_mm": 91.0, "reason": "released: jaws open",
         "t_wall": t_ack + 0.41},
    ]
    polls = []

    def snap(side):
        polls.append(side)
        return dict(frames[min(len(polls) - 1, len(frames) - 1)])

    f._grip_snap = snap
    g, refused, unacked = f._watch_jaws("right", "release", None, t_cmd, seq=7)
    assert (refused, unacked) == (None, None)
    assert g["state"] == "READY" and g["width_mm"] == 91.0, g  # not poll 2's HOLDING
    assert polls == ["right"] * 4
    # the motion clause is alive: a motion frame past the ack, then a settled frame WITHOUT a
    # stamp (nothing to postdate by) — READY counts off the motion seen since the ack
    f = _chain_facade()
    frames[:] = [
        {**base, "state": "RELEASING", "width_mm": 60.0, "reason": "", "t_wall": t_ack + 0.1},
        {**base, "state": "READY", "width_mm": 91.0, "reason": "released: jaws open"},
    ]
    polls.clear()
    f._grip_snap = snap
    g, refused, unacked = f._watch_jaws("right", "release", None, t_cmd, seq=7)
    assert (refused, unacked) == (None, None) and g["state"] == "READY" and len(polls) == 2
    # a motion frame that predates the ack, then the same stamp-less READY: never settled (the
    # frame cannot be dated past the ack), bounded by GRIP_WAIT_S
    f = _chain_facade()
    f.GRIP_WAIT_S = 0.7
    frames[:] = [
        {**base, "state": "RELEASING", "width_mm": 60.0, "reason": "", "t_wall": t_ack - 0.02},
        {**base, "state": "READY", "width_mm": 91.0, "reason": "released: jaws open"},
    ]
    polls.clear()
    f._grip_snap = snap
    assert f._watch_jaws("right", "release", None, t_cmd, seq=7) == (None, None, None)
    assert len(polls) >= 3


def test_the_strip_reads_every_cell_to_the_exact_endpoint_in_both_directions():
    """(E) The lateral strip is read in every cell it crosses, the exact endpoint included. A fixed
    0.05 m grid from 0 toward dy skipped a rightward endpoint's cell (−0.12 sampled to −0.10: an
    occupied cell 0.32 m from the endpoint passed as 0.36 m of clearance) and, rounding the
    count, overshot a leftward one into a cell the strip never reaches."""

    def grid_with(*cells, unknown=()):
        state = np.zeros((80, 80), dtype=np.uint8)
        for i, j in cells:
            state[i, j] = OCCUPIED
        for i, j in unknown:
            state[i, j] = UNKNOWN
        return OccupancyGrid(state=state, res=0.05, half=2.0)

    blocked = (
        "the strip to your {side} is blocked in the map: {clear:.2f} m of clearance at {at:.2f} m "
        "(the robot needs 0.35 m)"
    )
    # RIGHT, −0.12 m: the endpoint lies in cell j=37 (y −0.15..−0.10); an obstacle at [44, 32]
    # (x 0.20, y −0.40) is 0.32 m from that cell and 0.36 m from the cell before it (j=38)
    f = _sidestep_facade(grid_with((44, 32)))
    assert f.nudge({"sideways_m": -0.12}) == {
        "result": "reselect",
        "reason": blocked.format(side="RIGHT", clear=0.32, at=0.12),
    }
    assert f._pixel_proposal == {}
    # LEFT, +0.12 m: the endpoint's cell j=42 (y 0.10..0.15); an obstacle at [44, 47] is 0.32 m
    # from it — named where the strip ENTERS that cell (its 0.10 m edge; the rightward endpoint
    # above is the first sample in its cell, so it is named at 0.12 m)
    f = _sidestep_facade(grid_with((44, 47)))
    assert f.nudge({"sideways_m": 0.12}) == {
        "result": "reselect",
        "reason": blocked.format(side="LEFT", clear=0.32, at=0.10),
    }
    # LEFT, +0.13 m: the strip ends in cell 42; an obstacle at [44, 48] is 0.36 m from it and
    # 0.32 m from cell 43, which the strip never reaches — proposed, not refused
    f = _sidestep_facade(grid_with((44, 48)))
    r = f.nudge({"sideways_m": 0.13})
    assert r["result"] == "proposed", r
    assert r["route"]["reason"].startswith(
        "SIDESTEP 0.13 m to your LEFT — heading held (±4°) · strip beside you clear 0.36 m"
    )
    assert f._pixel_proposal["route"]["min_clearance_m"] == pytest.approx(0.36, abs=0.005)
    # RIGHT, −0.13 m mirrored: cells 40..37; an obstacle at [44, 31] is 0.36 m from cell 37
    f = _sidestep_facade(grid_with((44, 31)))
    r = f.nudge({"sideways_m": -0.13})
    assert r["result"] == "proposed", r
    assert "to your RIGHT" in r["route"]["reason"] and "clear 0.36 m" in r["route"]["reason"]
    # the endpoint's own cell occupied, either way: 0.00 m, named where the strip enters that
    # cell (a rightward endpoint is the first sample in its cell; a leftward one follows the
    # cell's lower edge)
    for dy, cell, at in (
        (-0.12, (40, 37), 0.12),
        (0.12, (40, 42), 0.10),
        (-0.27, (40, 34), 0.27),
        (0.27, (40, 45), 0.25),
    ):
        f = _sidestep_facade(grid_with(cell))
        side = "LEFT" if dy > 0 else "RIGHT"
        assert f.nudge({"sideways_m": dy}) == {
            "result": "reselect",
            "reason": blocked.format(side=side, clear=0.0, at=at),
        }, dy
    # grid-aligned endpoints read as before (a boundary sample lands in the upper cell)
    f = _sidestep_facade(grid_with((40, 37)))
    assert f.nudge({"sideways_m": -0.15}) == {
        "result": "reselect",
        "reason": blocked.format(side="RIGHT", clear=0.0, at=0.15),
    }
    f = _sidestep_facade(grid_with((40, 43)))
    assert f.nudge({"sideways_m": 0.15}) == {
        "result": "reselect",
        "reason": blocked.format(side="LEFT", clear=0.0, at=0.15),
    }
    # a cell is counted once: the endpoint shares the last edge's cell
    f = _sidestep_facade(grid_with(unknown=((40, 41), (40, 42))))
    r = f.nudge({"sideways_m": 0.12})
    assert r["result"] == "proposed" and "(2 cells unseen — the lidar" in r["route"]["reason"]
    f = _sidestep_facade(grid_with(unknown=((40, 39), (40, 38), (40, 37))))
    r = f.nudge({"sideways_m": -0.12})
    assert r["result"] == "proposed" and "(3 cells unseen — the lidar" in r["route"]["reason"]



# ---- the stage tag names its chain -------------------------------
#
# Under 'stage:k:name' the first arm stages of two chains, both called 'present', were ONE word
# to the drive: an old chain's delayed chain-end release named it and ended the NEWER chain's
# keep (released True, keep_ended True, the replacement job removed, its card still up), and the
# regression tests, using different names, missed it. The tag now carries the chain's slot t
# (NF._stage_tag). The run below is Codex's, through FakeDrive2 and through the REAL
# DriveServer.handle() with its executor (tests/test_drive_keep_window.py's server, fakes under
# it), plus the mirror for the splice's `over`.

#: chain 1: a present, then a release (chain B's shape); chain 2 the same — its present starts
#: where chain 1's ends (it splices over the kept arm) and carries the same number and name
CHAIN_1 = [{"kind": "arm", "name": "present", "rows": ROWS},
           {"kind": "gripper", "name": "release", "side": "right", "action": "release"}]
CHAIN_2 = [{"kind": "arm", "name": "present", "rows": LIFT},
           {"kind": "gripper", "name": "release", "side": "right", "action": "release"}]
#: the same presents for the real drive, whose executor plays rows + UB_TAIL_S in wall time
PRESENT_1 = [[0.0] + ROWS[0][1:], [0.5] + ROWS[1][1:]]
PRESENT_2 = [[0.0] + _END, [0.5] + LIFT[1][1:]]
NO_KEEP_OF_THAT_TAG = {"status": "ok", "released": False, "keep_ended": False,
                       "reason": "no keep of that tag"}


def test_a_stage_tag_names_its_chain_by_the_cards_slot_t():
    """The stage tag is 'stage:<chain_id>:<k>:<name>', chain_id the chain's slot t as the record
    prints it (the JSON digits of record.t): one helper builds every tag the facade sends or
    compares, two chains never share one, and the stage-less card keeps 'upper_body' byte for
    byte."""
    t1, t2 = 1759050000.123456, 1759050031.987654
    assert NF._stage_tag(t1, 1, "present") == "stage:1759050000.123456:1:present"
    assert NF._stage_tag(t1, 1, "present") == f"stage:{json.dumps(t1)}:1:present"
    assert NF._stage_tag(t2, 1, "present") != NF._stage_tag(t1, 1, "present")
    assert NF._stage_tag(t1, 2, "present") != NF._stage_tag(t1, 1, "present")
    assert NF._stage_tag(1, 1, "reach") == NF._stage_tag(1.0, 1, "reach") == "stage:1.0:1:reach"
    # through the runner: every word of chain A rides ITS slot's chain_id — the reach's tag, the
    # lift's tag and the lift's `over` — and a second chain with the same stage names rides its
    # own: another word for 'stage 1 reach'
    f = _chain_facade()
    f.dispatch("nav_upper_body", {"stages": _stages()})
    t = f._pixel_proposal["t"]
    _go(f)
    assert f.drive.calls[0][1]["tag"] == f"stage:{t!r}:1:reach" == _tag(f, 1, "reach")
    _wait(_stage_k(f, 2))
    _go(f)
    _wait(_stage_k(f, 3))
    _go(f)
    _wait(lambda: f._pixel_proposal["state"] == "done_arrived")
    verb, lift = f.drive.calls[-1]
    assert verb == "upper_body_traj" and f._pixel_proposal["t"] == t
    assert lift["tag"] == f"stage:{t!r}:3:lift" and lift["over"] == f"stage:{t!r}:1:reach"
    f.dispatch("nav_upper_body", {"stages": _stages()})
    t_b = f._pixel_proposal["t"]
    assert t_b != t
    _go(f)
    assert f.drive.calls[-1][1]["tag"] == f"stage:{t_b!r}:1:reach" != f"stage:{t!r}:1:reach"
    # the stage-less card: today's word, no `over`
    f = _chain_facade()
    f.dispatch("nav_upper_body", {"rows": ROWS})
    _go(f)
    assert f.drive.calls[0][1]["tag"] == "upper_body" and "over" not in f.drive.calls[0][1]
    # ONE builder (the source pin): no other 'stage:' word is spelled in the facade, and every
    # tag site — the request's tag, the splice's and the release's `over`, the watchers'
    # comparisons — asks the helper with the card's slot
    src = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()
    builder = 'f"stage:{float(t_slot)!r}:{k}:{name}"'
    assert re.findall(r'f"stage:[^"]*"', src) == [builder]
    assert "stage:{k}" not in src.replace(builder, "")
    assert src.count("self._stage_tag(t_slot, ") == 5


def _release_delayed_past_chain_2(f, chain_2: list, seen: dict) -> None:
    """Hook f.drive.call so the FIRST upper_body_release — the old chain's chain-end release,
    between its watcher's slot check and its RPC — first proposes chain_2 through the facade,
    GOes its present and waits until the drive KEEPS it, then lets the release through; `seen`
    gets chain 2's t, the drive's reply, and any error the hook's thread hit."""
    real_call = f.drive.call

    def hook(action, params=None, **kw):
        if action == "upper_body_release" and "t2" not in seen:
            try:
                r = f.dispatch("nav_upper_body", {"stages": chain_2})
                assert r["result"] == "proposed", r
                seen["t2"] = f._pixel_proposal["t"]
                go = _go(f)
                assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
                _wait(lambda: (f.drive.state().get("job") or {}).get("phase") == "keeping")
            except BaseException as e:  # noqa: BLE001 — surfaced to the test thread
                seen["error"] = repr(e)
                raise
            seen["release"] = real_call(action, params, **kw)
            return seen["release"]
        return real_call(action, params, **kw)

    f.drive.call = hook


def test_a_repeated_stage_name_across_chains_never_lets_an_old_release_end_the_newer_keep():
    """Codex's run: chain 1 [present, release] — its release settles while the slot still shows
    its card, then its chain-end release is delayed; in that window chain 2 [present, release],
    its first arm stage ALSO 'present', stage 1, is proposed, approved, splices over chain 1's
    kept arm and reaches ITS keep. Under 'stage:k:name' both jobs were 'stage:1:present' and the
    old release ended chain 2's keep — released True, keep_ended True, the replacement job
    removed. Now the old release returns released False / keep_ended False, chain 2 keeps, its
    RELEASE card stands, and a stale stage-2 submit naming chain 1's present is refused while
    chain 2 keeps (the mirror for the splice's `over`)."""
    f = _chain_facade()
    f.drive.grip.update(state="HOLDING", width_mm=36.0, reason="holding 36 mm at 0.50 Nm")
    f.dispatch("nav_upper_body", {"stages": CHAIN_1})
    t1 = f._pixel_proposal["t"]
    _go(f)
    _wait(_stage_k(f, 2))
    seen: dict = {}
    _release_delayed_past_chain_2(f, CHAIN_2, seen)
    _go(f)  # chain 1's release: the jaws settle, then the delayed chain-end release
    _wait(lambda: "release" in seen or "error" in seen)
    assert "error" not in seen, seen
    t2 = seen["t2"]
    tag1, tag2 = NF._stage_tag(t1, 1, "present"), NF._stage_tag(t2, 1, "present")
    # THE FINDING: the old release, naming chain 1's present, ends nothing — chain 2's present
    # keeps on (under the old word this read released True / keep_ended True, the job gone)
    assert seen["release"] == NO_KEEP_OF_THAT_TAG
    j = f.drive.state()["job"]
    assert j is not None and j["phase"] == "keeping" and j["tag"] == tag2
    # because the two presents are two words: the same stage number and name, another chain
    assert t2 != t1 and tag1 != tag2
    assert tag1.split(":")[2:] == tag2.split(":")[2:] == ["1", "present"]
    assert [c for c in f.drive.calls if c[0] == "upper_body_release"] == [
        ("upper_body_release", {"over": tag1})
    ]
    assert f.drive.last_result["tag"] == tag1 and f.drive.last_result["keep_ended"] == "superseded"
    # chain 2's RELEASE card is up on ITS t, under its kept present, and stands
    _wait(_stage_k(f, 2))
    p = f._pixel_proposal
    assert p["t"] == t2 and p["stage"]["k"] == 2 and p["state"] == "proposed"
    assert "arm held at the present pose: GO before it relaxes" in p["route"]["reason"]
    time.sleep(0.5)
    assert f._pixel_proposal["state"] == "proposed" and f.drive.state()["job"]["tag"] == tag2
    # the mirror: a stale stage-2 submit of chain 1 over its present — refused, chain 2 keeps on
    stale = f.drive.call("upper_body_traj", {"rows": LIFT, "hold": True, "keep_s": 0.0,
                                             "tag": NF._stage_tag(t1, 2, "lift"), "over": tag1})
    assert stale == {"status": "error", "message": KEEP_GONE}
    j = f.drive.state()["job"]
    assert j["tag"] == tag2 and j["phase"] == "keeping"


class _AckLink(keep_window.FakeLink):
    """The keep-window harness's gripper link over a service that takes a release at once: the
    link's last_fire carries t_ack (the real link's record C), and every snapshot is a
    fresh READY frame (t_wall now) — the jaws of a chain whose release stage settles."""

    def __init__(self, side="right"):
        super().__init__(side)
        self.last_fire = None

    def fire(self, action, params=None):
        super().fire(action, params)
        now = time.time()
        self.last_fire = {"action": action, "seq": (params or {}).get("seq"), "t_sent": now,
                          "t_ack": now}

    def state(self):
        return {**super().state(), "reason": "", "homed": True, "frozen": False, "fault": None,
                "age_s": 0.01, "last_command": None, "t_wall": time.time(),
                "last_fire": self.last_fire}


class RealDrive:
    """The facade's drive client over a REAL DriveServer.handle(): the keep-window harness's
    server (tests/test_drive_keep_window.py's _server — no sockets; fakes for odometry, the
    SONIC link and the gripper link) with its REAL executor on a thread at PUB_HZ on the wall
    clock (the keep-window tests tick it by hand under a fake clock; the facade's watchers poll
    in real time). call() and state() serialize on one lock as the drive's REP thread does. The
    executor is stopped through the floor check it runs every tick (the floor itself is off in
    the harness: _floor_check_t inf)."""

    class _Stop(Exception):
        pass

    def __init__(self, ds):
        self.s = keep_window._server(ds, link=_AckLink())
        self.calls = []
        self.lock = threading.Lock()
        self._stopping = threading.Event()

        def floor_or_stop(t0, job):
            if self._stopping.is_set():
                raise RealDrive._Stop
            return job

        self.s._check_battery_floor = floor_or_stop
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.s._executor()
        except RealDrive._Stop:
            pass

    def stop(self):
        self._stopping.set()
        self.thread.join(2.0)

    def call(self, action, params=None, **kw):
        p = dict(params or {})
        with self.lock:
            self.calls.append((action, p))
            return self.s.handle(action, dict(p))

    def state(self):
        with self.lock:
            return self.s.handle("get_state", {})

    def verbs(self):
        return [a for a, _ in self.calls]


def _arm_the_drive(ds, monkeypatch) -> None:
    """tests/test_drive_keep_window.py's _arm_state, for a facade test: fresh measured joints at
    the pinned pose, no held pose, no slew reference, the keep cap at its prior."""
    monkeypatch.setitem(ds.UB_SEED_POLICY, "unslewed_fallback", False)
    for k, v in (("why", ""), ("last_log", 0.0), ("hold_blocked_since", None)):
        monkeypatch.setitem(ds.UB_REGRAB, k, v)
    pinned = list(ds.UPPER_BODY_POSE)
    monkeypatch.setitem(ds.UB_MEASURED, "read",
                        lambda: keep_window._lowstate_body(pinned, time.time()))
    monkeypatch.setattr(ds, "UB_KEEP_MAX_S", 15.0)
    ds.UB_HOLD["pose"] = None
    ds.UB_SENT["pose"], ds.UB_SENT["t"] = None, None


def _real_drive_facade(ds):
    """_chain_facade over the real drive."""
    f = _lane_facade()
    f.drive = RealDrive(ds)
    f.stopped, f.stills, f.said = [], [], []
    f._stop_campaign = lambda why: f.stopped.append(why)
    f._wait_still = lambda *a, **k: f.stills.append(time.time())
    f._announce = lambda key, text, gap=8.0: f.said.append((key, text, gap))
    return f


def test_the_repeated_name_regression_through_the_real_drive_handler_and_executor(monkeypatch):
    """The same run through the REAL facade, the REAL DriveServer.handle() and its REAL executor
    (fakes under them) — Codex's harness: the drive's own words answer the old release (no keep
    of that tag), keep the newer present streaming, and refuse the stale stage-2 splice naming
    the tag it keeps and the one it was given."""
    ds = importlib.import_module("drive_server")
    _arm_the_drive(ds, monkeypatch)
    f = _real_drive_facade(ds)
    s = f.drive.s
    try:
        chain_1 = [{**CHAIN_1[0], "rows": PRESENT_1}, CHAIN_1[1]]
        chain_2 = [{**CHAIN_2[0], "rows": PRESENT_2}, CHAIN_2[1]]
        r = f.dispatch("nav_upper_body", {"stages": chain_1})
        assert r["result"] == "proposed", r
        t1 = f._pixel_proposal["t"]
        go = _go(f)
        assert go["status"] == "ok" and go["execute"]["status"] == "ok", go
        tag1 = NF._stage_tag(t1, 1, "present")
        assert isinstance(s.job, ds.UpperBodyJob) and s.job.tag == tag1
        _wait(_stage_k(f, 2))
        assert s.job.phase == "keeping"
        seen: dict = {}
        _release_delayed_past_chain_2(f, chain_2, seen)
        go = _go(f)
        assert go["execute"]["status"] == "ok", go
        assert go["execute"]["accepted"]["sent"] == "release", go
        _wait(lambda: "release" in seen or "error" in seen, timeout=10.0)
        assert "error" not in seen, seen
        t2 = seen["t2"]
        tag2 = NF._stage_tag(t2, 1, "present")
        # THE FINDING: the drive's reply to the old release is 'no keep of that tag' and the
        # newer present keeps on (under the old word: released True, keep_ended True, the
        # replacement job removed)
        assert seen["release"] == NO_KEEP_OF_THAT_TAG
        job = s.job
        assert isinstance(job, ds.UpperBodyJob) and job.phase == "keeping" and job.tag == tag2
        assert tag1 != tag2 and tag1.split(":")[2:] == tag2.split(":")[2:] == ["1", "present"]
        assert job.cancelled is False and ds.UB_HOLD["pose"] is None
        assert s.last_result["tag"] == tag1 and s.last_result["keep_ended"] == "superseded"
        # the mirror: a stale stage-2 submit of chain 1 over its present — refused with the
        # drive's words, the keep untouched
        stale = f.drive.call("upper_body_traj", {
            "rows": [[0.0] + LIFT[1][1:], [0.5] + LIFT[1][1:]], "hold": True, "keep_s": 0.0,
            "tag": NF._stage_tag(t1, 2, "lift"), "over": tag1})
        assert stale == {"status": "error", "message": (
            f"the drive keeps '{tag2}', not '{tag1}': not played over another pose")}
        assert s.job is job and job.phase == "keeping"
        # chain 2's RELEASE card stands on its t, its present held
        _wait(_stage_k(f, 2))
        p = f._pixel_proposal
        assert p["t"] == t2 and p["stage"]["k"] == 2 and p["state"] == "proposed"
        assert "arm held at the present pose: GO before it relaxes" in p["route"]["reason"]
        time.sleep(0.5)
        assert f._pixel_proposal["state"] == "proposed" and s.job is job
        assert job.phase == "keeping"
        # chain 2's own word ends its keep (as its release stage would)
        r = f.drive.call("upper_body_release", {"over": tag2})
        assert r == {"status": "ok", "released": True, "keep_ended": True}
        assert (s.job is None or s.job.recover) and job.keep_ended == "released"
    finally:
        f.drive.stop()
