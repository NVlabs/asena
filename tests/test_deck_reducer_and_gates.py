"""The viewer's reducer and the deck's gates. The
reducer is module-level and pure (its task kinds are tested in
tests/test_deck_task_lane.py); REC stop needs the gate token, and the STACK
tab never forces a unit."""
from __future__ import annotations

from capra.web import g1_real_viewer as v


def test_reducer_tracks_the_phase_and_the_last_escalation():
    st: dict = {}
    v.reduce_mission(st, {"kind": "phase", "phase": "reflection"})
    assert st["phase"] == "reflection"
    v.reduce_mission(st, {"kind": "escalation", "why": "blocked"})
    assert st["escalation"] == "blocked"
    v.reduce_mission(st, {"kind": "escalation", "reason": "battery low"})
    assert st["escalation"] == "battery low", "the newest escalation, by either key"
    v.reduce_mission(st, {"kind": "phase", "phase": "idle"})
    assert st == {"phase": "idle", "escalation": "battery low"}, "nothing else is invented"


def test_rec_stop_needs_the_token_and_the_stack_tab_never_forces():
    src = open("capra/web/g1_real_viewer.py").read()
    i = src.index('if cmd == "stop":\n            ref = _record_auth(payload)')
    assert "return JSONResponse(ref, status_code=403)" in src[i:i + 300], \
        "stopping the recording needs the human-held token"
    assert '"state": dict(_mission_state)' in src
    assert '"force": False}))' in src, "the browser never forces a unit"
    assert '"force": True' not in src
