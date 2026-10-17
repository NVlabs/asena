"""The device's phase gate as a caller on the robot meets it: a token holder on loopback (the
`just groot-mode` reset, the Codex harness) may set either phase; nothing else is a phase; and
without the token nothing is accepted. Moved here from the deck's MODE-door tests when that door
was removed — the gate stays."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _device(monkeypatch):
    sys.path.insert(0, str(REPO / "tests/device"))
    from fakes import FakeEndpoint, FakeEvents
    from fastapi.testclient import TestClient

    from asena.device import server as srv
    from asena.device.config import DeviceConfig

    monkeypatch.setattr(srv, "_phase_token", lambda: "T")
    box = srv.build_toolbox(DeviceConfig(events_pub=""))
    box.probe = FakeEndpoint({})
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    return box, TestClient(srv.build_app(box), client=("127.0.0.1", 1))


def test_the_device_accepts_idle_from_loopback_with_token_only(monkeypatch):
    """`idle` is the least-privileged phase and `reflection` only CLOSES motion, so a token holder
    on the Thor may set either (a stale reflection gate is cleared the way the recipe does it;
    the Codex harness sets reflection). The old `mission` window is no phase any
    more; without the token nothing is accepted."""
    box, c = _device(monkeypatch)
    box.phase = "reflection"
    ok = c.post("/phase", json={"params": {"phase": "idle", "token": "T"}})
    assert ok.status_code == 200, ok.text
    assert box.phase == "idle"
    r = c.post("/phase", json={"params": {"phase": "mission", "token": "T"}})
    assert r.status_code == 400 and "unknown phase" in r.json()["message"]
    assert box.phase == "idle"
    r = c.post("/phase", json={"params": {"phase": "reflection", "token": "T"}})
    assert r.status_code == 200, r.text
    assert box.phase == "reflection"
    assert box.events.events[-1] == {"kind": "phase", "phase": "reflection"}
    bad = c.post("/phase", json={"params": {"phase": "idle", "token": "nope"}})
    assert bad.status_code == 403
    assert box.phase == "reflection", "a refused call must not apply"
