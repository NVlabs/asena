""": the grasp card's picture on the facade (backends/g1_mujoco/nav_facade.py
_valid_preview and nav_upper_body). The device server's upper_body(grasp=) sends the block as
params.preview; the facade stores it in the proposal record, where the deck draws it and the bag
keeps it (/nav/proposal), and it rides every later state of the card. A block outside its shape
refuses the card; a card without one keeps today's record, key for key.

Harness: tests/test_upper_body_trajectories.py's facade (built by __new__ with a fake drive).
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import time

import pytest
from test_upper_body_trajectories import ROWS, _facade

from capra.device import tools

nav_facade = importlib.import_module("nav_facade")

#: a block as the device server builds it (tests/device/test_grasp_preview.py: the reach
#: through the stock-slot calibration, the gripper reporting no width)
PV = {
    "kind": "grasp",
    "v": 1,
    "side": "right",
    "w": 1280,
    "h": 800,
    "calib_id": "71cd0f0a1984",
    "text": "grasp right: grip 0 mm from target · jaws straddle it",
    "target_px": [899.18, 296.17],
    "grip_px": [899.24, 296.16],
    "tip_px": [896.56, 260.3],
    "wrist_px": [900.74, 517.47],
    "jaw_open": [
        [862.48, 272.81],
        [863.51, 289.4],
        [864.43, 306.24],
        [865.38, 327.31],
        [866.14, 348.66],
        [942.48, 334.01],
        [940.95, 309.12],
        [939.09, 284.67],
        [937.35, 265.22],
        [935.41, 246.14],
    ],
    "jaw_closed": [
        [896.56, 260.3],
        [897.97, 278.08],
        [899.24, 296.16],
        [900.58, 318.82],
        [901.67, 341.84],
        [901.67, 341.84],
        [900.58, 318.82],
        [899.24, 296.16],
        [897.97, 278.08],
        [896.56, 260.3],
    ],
    "approach": [
        [900.74, 517.47],
        [903.1, 445.03],
        [902.67, 372.12],
        [899.55, 301.02],
        [894.12, 233.68],
        [886.92, 171.44],
    ],
    "width_mm": None,
    "waist_moved_deg": 0.0,
    "cam": {"t": 1759000000.0, "waist": [-0.0136, 0.0262, 0.1345], "quat": [1.0, 0.0, 0.0, 0.0]},
}
#: nav_upper_body's record without a picture, key for key and in order
TODAYS_KEYS = [
    "status",
    "x",
    "y",
    "range_m",
    "turn_deg",
    "src",
    "route",
    "rows",
    "hold",
    "t",
    "state",
]


def _go(f) -> dict:
    return f.dispatch(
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


def _wait_state(f, state: str, timeout: float = 5.0) -> None:
    t0 = time.time()
    while f._pixel_proposal.get("state") != state and time.time() - t0 < timeout:
        time.sleep(0.05)
    assert f._pixel_proposal.get("state") == state


def test_facade_stores_a_valid_preview_and_keeps_it_through_go_done_and_deny():
    f = _facade()
    sent = copy.deepcopy(PV)
    r = f.dispatch("nav_upper_body", {"rows": ROWS, "summary": "grasp right", "preview": sent})
    assert r["result"] == "proposed"
    p = f._pixel_proposal
    assert list(p) == TODAYS_KEYS + ["preview"] and p["preview"] == PV
    # a copy: what the caller does with its dict later never reaches the record
    sent["grip_px"][0] = -1.0
    assert f._pixel_proposal["preview"] == PV
    # the deck and the recorder read it where they read the card: pixel_proposal
    assert f.dispatch("pixel_proposal", {})["proposal"]["preview"] == PV
    json.dumps(f._pixel_proposal)  # the probe sends it as JSON
    # GO: approved, then the drive's play ends: done_arrived, the picture still on the card
    assert _go(f)["execute"]["status"] == "ok"
    assert f._pixel_proposal["state"] == "approved" and f._pixel_proposal["preview"] == PV
    _wait_state(f, "done_arrived")
    assert f._pixel_proposal["preview"] == PV

    # DENY: the person declined on the picture, and the record keeps what they saw
    f = _facade()
    f.dispatch("nav_upper_body", {"rows": ROWS, "preview": copy.deepcopy(PV)})
    r = f.dispatch("pixel_proposal_respond", {"decision": "deny", "reason": "jaws miss the bag"})
    assert r["proposal"]["state"] == "denied" and r["proposal"]["preview"] == PV

    # the drive refuses the play: stamped denied, the picture kept
    f = _facade()
    f.drive.refuse = "upper-body motion only while standing still"
    f.dispatch("nav_upper_body", {"rows": ROWS, "preview": copy.deepcopy(PV)})
    _go(f)
    p = f._pixel_proposal
    assert p["state"] == "denied" and p["denied_by"] == "drive" and p["preview"] == PV


def _bad(**kw) -> dict:
    pv = copy.deepcopy(PV)
    for k, v in kw.items():
        if v is _DROP:
            pv.pop(k)
        else:
            pv[k] = v
    return pv


_DROP = object()


@pytest.mark.parametrize(
    "pv, says",
    [
        (_bad(jaw_open=[[900.0, 300.0]] * 300), "bytes of JSON (at most 4096)"),
        (_bad(grip_px=[math.nan, 296.0]), "every number must be finite"),
        (_bad(waist_moved_deg=math.inf), "every number must be finite"),
        (_bad(frame=12), "unknown key(s) frame"),
        (_bad(kind="walk"), "kind must be 'grasp'"),
        (_bad(approach=[[900.0, 300.0]] * 17), "approach must be a list of at most 16"),
        (_bad(tip_px=["896", 260.0]), "tip_px must be null or [u, v]"),
        (_bad(jaw_closed=[[900.0, True]]), "jaw_closed's points must be [u, v]"),
        (_bad(text="x" * 121), "text must be text of at most 120 characters"),
        (_bad(calib_id=None), "calib_id must be text"),
        (_bad(target_px=_DROP), "missing key(s) target_px"),
        (_bad(side="both"), "side must be 'left' or 'right'"),
        (_bad(v=2), "v must be 1"),
        (_bad(v=True), "v must be 1"),
        (_bad(w=0), "w must be the frame's size"),
        (_bad(grip_px=[2561.0, 296.0]), "grip_px must be null or [u, v]"),
        (_bad(jaw_open=[[900.0, -801.0]]), "jaw_open's points must be [u, v]"),
        (_bad(width_mm=-3.0), "width_mm must be null or a width >= 0"),
        ([PV], "it must be an object"),
        # an int past a float's range is 1.2 KB of JSON and overflowed
        # math.isfinite out of the validator; now it is refused like any other bad number
        (_bad(width_mm=10**400), "width_mm must be null or a width >= 0"),
        (_bad(grip_px=[10**400, 296.0]), "grip_px must be null or [u, v]"),
        (_bad(cam=_DROP), "missing key(s) cam"),
        (_bad(cam={"t": 1.0}), "cam must be {t, waist, quat}"),
        (_bad(cam={"t": "now", "waist": [0, 0, 0], "quat": None}), "cam.t must be a time"),
        (_bad(cam={"t": 1.0, "waist": [0, 0], "quat": None}), "cam.waist must be the three"),
        (_bad(cam={"t": 1.0, "waist": [0, 0, 0], "quat": [1, 0, 0]}), "cam.quat must be null"),
    ],
    ids=[
        "oversize",
        "nan",
        "inf",
        "unknown_key",
        "wrong_kind",
        "too_many_points",
        "non_numeric",
        "bool",
        "long_text",
        "calib_id",
        "missing_key",
        "side",
        "version",
        "version_bool",
        "size",
        "off_frame_point",
        "off_frame_line",
        "width",
        "not_an_object",
        "huge_int",
        "huge_int_pixel",
        "no_cam",
        "cam_shape",
        "cam_t",
        "cam_waist",
        "cam_quat",
    ],
)
def test_facade_refuses_bad_preview(pv, says):
    f = _facade()
    r = f.dispatch("nav_upper_body", {"rows": ROWS, "summary": "grasp", "preview": pv})
    assert r["status"] == "error" and r["message"].startswith("preview refused: "), r
    assert says in r["message"], r["message"]
    assert f._pixel_proposal == {}  # nothing proposed: the card went nowhere


def test_records_without_a_preview_have_todays_key_set():
    for extra in ({}, {"preview": None}):
        f = _facade()
        r = f.dispatch("nav_upper_body", {"rows": ROWS, "summary": "tuck", **extra})
        assert r["result"] == "proposed"
        p = f._pixel_proposal
        assert list(p) == TODAYS_KEYS
        # the same bytes as a stage-less arm card's record (the time is the call's)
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


def test_the_block_the_device_builds_passes_and_the_bounds_agree():
    """The device server builds its block inside the facade's bounds (tools._grasp_preview), so a
    real card is never refused for its picture; the two sides' limits are one contract."""
    assert (tools.PREVIEW_LINE_MAX, tools.PREVIEW_TEXT_MAX) == (
        nav_facade.PREVIEW_LINE_MAX,
        nav_facade.PREVIEW_TEXT_MAX,
    )

    class Calib:
        width, height, calib_id = 1280, 800, "c" * 300

    gm = {
        "side": "left",
        "grip": [640.0, 400.0],
        "tip": [5000.0, 400.0],
        "wrist": None,
        "pad_open": [PV["jaw_open"][:5], PV["jaw_open"][5:]],
        "pad_closed": [[[1.0, 2.0]] * 9, [[1.0, 2.0]] * 9],
        "approach": [[0.0, 0.0], [0.0, -900.0]],
        "width_mm": None,
        "waist_moved_deg": 12.345,
    }
    pv = tools._grasp_preview(gm, [math.nan, 1.0], Calib(), "t" * 500)
    stored, why = nav_facade._valid_preview(pv)
    assert pv["cam"] == {
        "t": 0.0,
        "waist": [0.0, 0.0, 0.0],
        "quat": None,
    }  # none given: the zero pose
    pv2 = tools._grasp_preview(gm, None, Calib(), "t", tools._grasp_cam([0.1, 0.2, 0.3, 9], {}))
    assert pv2["cam"]["waist"] == [0.1, 0.2, 0.3] and pv2["cam"]["quat"] is None
    assert nav_facade._valid_preview(pv2)[1] == ""
    assert why == "" and stored == pv and list(pv) == list(nav_facade.PREVIEW_KEYS)
    stored, why = nav_facade._valid_preview(copy.deepcopy(PV))
    assert why == "" and stored == PV and len(json.dumps(PV).encode()) < 1000
    assert nav_facade._valid_preview(None) == (None, "")
