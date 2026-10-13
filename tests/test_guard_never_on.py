"""The in-flight guard is NEVER enabled — a platform invariant.

Held as MECHANISM at the boundary every client shares, not as a preflight: no
verb turns it on (the set_guard RPC is gone); the pre-076 persistence flag is
retired at startup; deploy_check carries an independent witness row.
Observe-only (verdicts recorded and drawn) stays.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "g1"))
from nav_facade import NavFacade  # noqa: E402


def _facade():
    import collections
    f = NavFacade.__new__(NavFacade)
    f._guard_events = collections.deque(maxlen=16)
    return f


def test_no_verb_turns_the_guard_on(tmp_path, monkeypatch):
    """The set_guard RPC is gone: an ON request is an unknown action, flips no
    state and persists nothing."""
    monkeypatch.setattr(NavFacade, "_GUARD_ON_FLAG", str(tmp_path / "flag"))
    NavFacade.guard_enabled = False
    for on in (True, False):
        out = _facade().dispatch("set_guard", {"on": on})
        assert out["status"] == "error" and "unknown action" in out["message"], out
    assert NavFacade.guard_enabled is False, "the refusal must not flip state"
    assert not (tmp_path / "flag").exists(), "no persistence of an ON request"


def test_a_stale_on_flag_is_retired_at_startup_not_honored(tmp_path):
    """Pre-076, /tmp/capra_guard_on resurrected the guard across facade
    restarts. Now it is observed, logged, removed — and guard_enabled is
    False on every path out."""
    flag = tmp_path / "capra_guard_on"
    flag.write_text("set_guard on at 0\n")
    NavFacade.guard_enabled = True                 # simulate an out-of-band set
    found = NavFacade._retire_guard_flag(str(flag))
    assert found is True
    assert NavFacade.guard_enabled is False
    assert not flag.exists()
    assert NavFacade._retire_guard_flag(str(flag)) is False   # idempotent


def test_init_calls_the_retirement_with_the_flag(monkeypatch):
    """The pin test_leg_go keeps ('_GUARD_ON_FLAG' read at startup) must
    now mean RETIRED, not honored: __init__ must route through
    _retire_guard_flag and never assign guard_enabled = True."""
    import inspect
    src = inspect.getsource(NavFacade.__init__)
    assert "_retire_guard_flag(self._GUARD_ON_FLAG)" in src
    assert "guard_enabled = True" not in src


def test_the_on_path_is_absent_from_the_whole_facade():
    """No line of the facade may assign guard_enabled = True outside the
    test seam (class attr stays False; tests set it in-process)."""
    import inspect

    import nav_facade
    src = inspect.getsource(nav_facade)
    assigns = [ln.strip() for ln in src.splitlines()
               if "guard_enabled = True" in ln and not ln.strip().startswith("#")]
    assert assigns == [], assigns


# ---- deploy_check's independent witness row ---------------------------------

def test_deploy_check_flags_an_enabled_guard_as_drift(monkeypatch):
    import deploy_check as dc
    monkeypatch.setattr(dc, "_sh", lambda cmd, timeout=30.0:
                        (0, json.dumps({"guard_enabled": True}), ""))
    ok, why = dc.check_guard("h")
    assert not ok and "GUARD ENABLED" in why and "forbidden in every mode" in why


def test_deploy_check_accepts_observe_only_and_an_idle_facade(monkeypatch):
    import deploy_check as dc
    monkeypatch.setattr(dc, "_sh", lambda cmd, timeout=30.0:
                        (0, json.dumps({"guard_enabled": False}), ""))
    ok, why = dc.check_guard("h")
    assert ok and "observe-only" in why
    monkeypatch.setattr(dc, "_sh", lambda cmd, timeout=30.0: (0, "DOWN\n", ""))
    ok, why = dc.check_guard("h")
    assert ok and "not running" in why


def test_deploy_check_reports_the_guard_row(monkeypatch, capsys):
    """The row must appear in the human-read report whenever the robot is
    reachable — this is the pre-run witness."""
    import deploy_check as dc
    monkeypatch.setattr(dc, "local_head", lambda repo=".": ("a" * 40, False))
    monkeypatch.setattr(dc, "check_sync", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(dc, "check_running", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(dc, "check_guard", lambda *a, **k: (True, "observe-only"))
    # the mode row reaches the ROBOT: stubbed, or this unit test fails whenever
    # the live stack drifts
    monkeypatch.setattr(dc, "check_mode", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(sys, "argv", ["deploy_check.py"])
    assert dc.main() == 0
    assert "guard" in capsys.readouterr().out
