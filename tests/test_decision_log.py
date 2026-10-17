"""Latched decisions (asena/web/g1_real_viewer.py::DecisionLog).

The plan panel was carrying two things with opposite requirements down one
channel: live geometry, where the latest frame wins, and decisions, which an
operator needs to READ. Every verdict was overwritten by the next 10 Hz frame,
and every attempt to hold one by pausing the publisher broke something else.

A decision is a record: it is latched, and the panel draws the newest one.
"""

from __future__ import annotations

from asena.web.g1_real_viewer import DecisionLog


def _dec(dec="clear", n_orig=4, n_enf=4):
    return {"kind": "decision", "t": 1.0, "decision": dec,
            "original": [[0.1 * k, 0.0] for k in range(n_orig)],
            "enforced": [[0.1 * k, 0.0] for k in range(n_enf)],
            "clearance_m": [0.5, 0.4]}


def _live():
    return {"kind": "live", "t": 1.0}


def test_live_frames_are_not_latched():
    """Otherwise the log fills with 10 Hz geometry and the decisions are lost
    among it — which is the original problem in a different shape."""
    log = DecisionLog()
    for _ in range(50):
        log.offer(_live(), b"x")
    assert log.newest() is None


def test_a_decision_is_latched():
    log = DecisionLog()
    log.offer(_dec("truncated"), b"payload")
    assert log.newest()[1] == b"payload"
    assert log.newest()[0]["decision"] == "truncated"


def test_the_latest_verdict_survives_a_flood_of_live_frames():
    """The original failure: a verdict overwritten by the next live frame.

    The panel now draws a LIVE map with the LATEST decision's trajectories over
    it, so the two never compete for one frame — which is why pinning, stepping
    and a LIVE button all went away."""
    log = DecisionLog()
    log.offer(_dec(), b"the-decision")
    for _ in range(100):
        log.offer(_live(), b"live")
    assert log.newest()[1] == b"the-decision"


def test_newest_tracks_the_most_recent_decision():
    log = DecisionLog()
    assert log.newest() is None
    for k in range(4):
        log.offer(_dec(f"d{k}"), f"p{k}".encode())
    assert log.newest()[1] == b"p3"
    assert log.newest()[0]["decision"] == "d3"


def test_the_ring_buffer_keeps_the_newest():
    log = DecisionLog(keep=3)
    for k in range(5):
        log.offer(_dec(), f"p{k}".encode())
    assert log.newest()[1] == b"p4"




# --------------------------------------------------------------------------- #
# the two layers, merged once
# --------------------------------------------------------------------------- #
def test_the_merged_view_takes_the_map_from_LIVE_and_the_verdict_from_the_DECISION():
    """The panel is a live map with the latest verdict over it. The renderer
    and /api/frame each built that merge themselves and drifted: the image drew
    a guard marker while the caption reported `guard: None`, because the guard
    rides live frames and the trajectories come from the decision."""
    from asena.web.g1_real_viewer import merge_plan_view
    live = ({"kind": "live", "t": 100.0, "grid_n": 140, "memory": True,
             "guard": {"action": "replan"}, "n_remembered": 7}, b"planes")
    dec = ({"kind": "decision", "t": 90.0, "decision": "truncated",
            "original": [[1, 0]], "enforced": []}, b"old-planes")
    meta, planes = merge_plan_view(live, dec)
    assert planes == b"planes", "map must come from the LIVE frame"
    assert meta["memory"] is True and meta["n_remembered"] == 7
    assert meta["guard"]["action"] == "replan", "guard rides live frames"
    assert meta["decision"] == "truncated" and meta["original"] == [[1, 0]]
    assert meta["decision_age_s"] >= 0


def test_a_decision_with_no_live_frame_still_draws():
    """Before the first live frame arrives, a verdict is all there is."""
    from asena.web.g1_real_viewer import merge_plan_view
    dec = ({"kind": "decision", "t": 5.0, "grid_n": 40, "decision": "clear"},
           b"decision-planes")
    meta, planes = merge_plan_view(None, dec)
    assert planes == b"decision-planes" and meta["grid_n"] == 40


def test_live_only_carries_no_stale_verdict():
    from asena.web.g1_real_viewer import merge_plan_view
    meta, _ = merge_plan_view(({"kind": "live", "grid_n": 40}, b"p"), None)
    assert "decision" not in meta and "decision_age_s" not in meta
