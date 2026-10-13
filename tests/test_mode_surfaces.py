"""The drift check reports the derived mode beside the
sync, running and guard rows; every card waits for a held GO; the deck derives its
MODE pill from GET /api/mode, which nothing can POST."""
from __future__ import annotations

import re
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/g1"))


# ---- the drift check ----------------------------------------------------------

def test_drift_has_the_sync_running_guard_and_mode_rows(monkeypatch):
    import deploy_check as dc
    src = (REPO / "scripts/g1/deploy_check.py").read_text()
    body = src[src.index("def main("):]
    rows = re.findall(r'\("(\w+)", \*check_(\w+)\(', body)
    assert rows == [(r, r) for r in ("sync", "running", "guard", "mode")], rows
    import mode_check
    monkeypatch.setattr(mode_check, "check",
                        lambda h: {"mode": "MIXED", "why": "a device server serves 'raw' but no "
                                                           "device unit is running"})
    ok, why = dc.check_mode("h")
    assert not ok and "MIXED" in why
    monkeypatch.setattr(mode_check, "check", lambda h: {"mode": "down", "why": "x"})
    assert dc.check_mode("h")[0] is True
    monkeypatch.setattr(mode_check, "check", lambda h: {"mode": "coding_agent", "why": ""})
    assert dc.check_mode("h") == (True, "coding_agent")


# ---- the attendant protocol ----------------------------------------------------

def test_attendant_protocol_says_every_card_waits_for_a_held_go():
    txt = " ".join((REPO / "refs/attendant_protocol.md").read_text().split())
    assert "There is no automatic approval" in txt and "HOLD the GO button" in txt
    assert "A DENY needs a reason" in txt and "AUTO" not in txt


# ---- the mode pill -------------------------------------------------------------

def test_mode_pill_is_derived_not_asserted():
    v = (REPO / "capra/web/g1_real_viewer.py").read_text()
    assert '@app.get("/api/mode")' in v and "mode_check.check" in v
    assert '@app.post("/api/mode")' not in v, "the pill reads the mode; nothing sets it"
    deck = (REPO / "capra/web/static/g1_agent_deck.html").read_text()
    assert 'id="modepill"' in deck and "fetch('/api/mode'" in deck
    assert "d.mode === 'coding_agent' ? 'ok' : d.mode === 'MIXED' ? 'bad' : 'warn'" in deck


def test_get_api_mode_answers_mode_check_for_the_robot_the_deck_reads(monkeypatch):
    from fastapi.testclient import TestClient

    import capra.web.g1_real_viewer as v

    asked = []
    derived = {"mode": "coding_agent", "arm": "raw", "units": ["device"],
               "device_toolset": "raw", "pending_proposal": None, "why": ""}
    stub = types.ModuleType("mode_check")
    stub.check = lambda host: asked.append(host) or dict(derived)
    monkeypatch.setitem(sys.modules, "mode_check", stub)

    class _Tap:
        _host = "10.0.0.7"

        def __init__(self):
            self.decisions = v.DecisionLog()

        def get_latest(self, topic):
            return None

        def snapshot(self):
            return ({}, [], {})

        def ages(self):
            return {}

        def stats(self):
            return {}

    c = TestClient(v.build_app(_Tap()))
    r = c.get("/api/mode")
    assert r.status_code == 200 and r.json() == derived
    assert asked == ["10.0.0.7"]
    assert c.post("/api/mode", json={"mode": "coding_agent"}).status_code == 405
