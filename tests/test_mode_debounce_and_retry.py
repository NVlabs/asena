"""Each test here is a
behaviour that was green-tested but dead in production, or a record
semantic that silently lied. They go through the REAL paths this time."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/g1"))


def test_recorder_mode_lane_debounces_a_single_down(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "flight_recorder", REPO / "scripts/g1/flight_recorder.py")
    fr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fr)
    seq = iter([{"mode": "coding_agent"}, {"mode": "coding_agent"}, {"mode": "down"},
                {"mode": "coding_agent"}, {"mode": "coding_agent"}, {"mode": "platform"},
                {"mode": "platform"}])
    monkeypatch.setattr(fr, "_read_mode", lambda host: next(seq))

    class _Mc:
        rows = []
        def write(self, topic, schema, msg, t_ns):
            self.rows.append(msg["mode"])
    mc = _Mc()
    stop = threading.Event()
    n = {"i": 0}
    def wait(_):
        n["i"] += 1
        if n["i"] >= 7:
            stop.set()
    stop.wait = wait
    fr._mode_lane(mc, stop, "h", period_s=0.0)
    assert mc.rows == ["coding_agent", "platform"], mc.rows


def test_mode_check_retries_a_busy_hop(monkeypatch):
    import mode_check as mc
    calls = {"n": 0}
    def once(host):
        calls["n"] += 1
        return None if calls["n"] == 1 else {"status": "ok", "units": {}}
    monkeypatch.setattr(mc, "_read_supervisor_once", once)
    assert mc.read_supervisor("h") == {"status": "ok", "units": {}}
    assert calls["n"] == 2
