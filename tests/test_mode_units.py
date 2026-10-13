"""The operator unit and its guard.

The coding agent's device server is the one operator unit (two states:
coding_agent | none). It is GUARDED: a stop or restart of the RUNNING device
is refused while a proposal is APPROVED (the robot may be walking), whichever
door the stop came through (groot-mode, a deck STACK button, a restart). A
stopped device restarts without asking the facade, and platform units are
never guarded. The guard lives in the supervisor's _stop, the one place units
are torn down (tests/test_stack_supervisor_stop.py covers its kill scope).
"""
from __future__ import annotations

import importlib.util
import json
import signal
from pathlib import Path

import pytest

pytest.importorskip("zmq")

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "stack_supervisor", REPO / "backends/g1_real/stack_supervisor.py")
sup_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sup_mod)

UNITS = sup_mod._units()


# ---- the operator unit -------------------------------------------------------

def test_the_device_is_the_one_guarded_operator_unit():
    assert [n for n, u in UNITS.items() if u.get("guarded")] == ["device"]
    for n, u in UNITS.items():
        assert "family" not in u, f"{n}: no operator families, one guarded unit"
        assert "device" not in u.get("excludes", []), f"{n} would swap the device out"


def test_the_device_unit_is_the_raw_arm():
    """The one device unit serves the coding agent's toolset; its match_extra
    keeps a hand-launched full-arm server from being mistaken for it."""
    assert UNITS["device"]["match_extra"] == "--toolset raw"
    assert "--toolset" in UNITS["device"]["argv"] and "raw" in UNITS["device"]["argv"]


# ---- the guard, through the real _start / _stop / handle ---------------------

class _Sup(sup_mod.Supervisor):
    """The REAL _start, _stop, _operator_guard and handle; which units run (pidfile-owned) and
    the facade's probe are faked, and nothing is spawned or signalled (_quiet, _spawn_stub)."""

    def __init__(self, *, owned=("device",), proposal=None, facade_up=True):
        import tempfile
        super().__init__(Path(tempfile.mkdtemp()))
        self._owned = set(owned)
        self._proposal = {} if proposal is None else proposal
        self._facade_up = facade_up
        self.asked = 0

    def _owned_pid(self, name):
        return 4242 if name in self._owned else None

    def _external_pid(self, name):
        return None

    def _facade_running(self):
        return self._facade_up

    def _facade_proposal(self):
        self.asked += 1
        return self._proposal


def _quiet(monkeypatch) -> list:
    """Record the group signals; a signalled unit is gone at its first liveness check."""
    sent = []
    # the owned unit (4242) and a child spawned here (777) each lead a group of their own; the
    # supervisor's own group (pid 0) is 1
    monkeypatch.setattr(sup_mod.os, "getpgid", lambda pid: {4242: 777, 777: 778}.get(pid, 1))
    monkeypatch.setattr(sup_mod.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))

    def _kill(pid, sig):
        raise OSError("gone")
    monkeypatch.setattr(sup_mod.os, "kill", _kill)
    monkeypatch.setattr(sup_mod.time, "sleep", lambda s: None)
    return sent


def _spawn_stub(monkeypatch) -> None:
    """A spawn is a child (pid 777) that stays up past the start's survival window."""
    class _P:
        pid = 777

        def poll(self):
            return None
    monkeypatch.setattr(sup_mod.subprocess, "Popen", lambda *a, **k: _P())
    monkeypatch.setattr(sup_mod.time, "monotonic", iter([0.0, 10.0, 20.0, 30.0]).__next__)


def test_every_door_to_stopping_the_running_device_meets_the_guard(monkeypatch):
    """A STACK-row `stop` or `restart` of the serving device used to tear it
    down under a walk with no refusal; a restart must not go on to start."""
    sent = _quiet(monkeypatch)
    sup = _Sup(proposal={"state": "approved", "t": 1.0})
    started = []
    monkeypatch.setattr(sup, "_start", lambda name: started.append(name) or {"status": "ok"})
    for req in ({"action": "stop", "unit": "device"}, {"action": "restart", "unit": "device"}):
        rep = sup.handle(req)
        assert rep["status"] == "error" and "APPROVED" in rep["message"], req
        assert "HALT" in rep["message"]
    assert started == [] and sent == [], "nothing stopped, nothing started on a refusal"
    # force is the human saying otherwise
    rep = sup.handle({"action": "stop", "unit": "device", "force": True})
    assert rep["status"] == "ok" and sent == [(777, signal.SIGINT)]


def test_a_hung_facade_probe_refuses_rather_than_guesses(monkeypatch):
    sent = _quiet(monkeypatch)
    sup = _Sup(facade_up=True)
    sup._proposal = None                       # the facade runs, its probe does not answer
    out = sup._stop("device")
    assert out["status"] == "error" and "probe did not answer" in out["message"]
    assert sent == []


def test_probe_is_skipped_when_the_facade_is_down(monkeypatch):
    sup = _Sup(facade_up=False)
    sup._facade_proposal = lambda: (_ for _ in ()).throw(AssertionError("probe read"))
    assert sup._operator_guard("device", "stop") is None


def test_platform_unit_swaps_never_consult_the_guard(monkeypatch):
    """theta|insta, lidar|slamlane keep their behaviour exactly: the sibling is
    stopped for the shared port, the facade is never asked, nothing reads as a
    mode switch."""
    sent = _quiet(monkeypatch)
    _spawn_stub(monkeypatch)
    sup = _Sup(owned=("insta",), proposal={"state": "approved"})
    out = sup._start("theta")
    assert out["status"] == "ok" and out["stopped"] == ["insta"], out
    assert sent == [(777, signal.SIGINT)] and sup.asked == 0
    assert "mode_switch" not in out
    assert sup._stop("theta")["status"] == "ok" and sup.asked == 0
    assert sent[-1] == (778, signal.SIGINT), "the child the swap started, stopped unguarded"


def test_facade_proposal_error_reply_is_no_proposal(monkeypatch):
    sup = _Sup()
    real = sup_mod.Supervisor._facade_proposal

    class _Sock:
        def __init__(self, reply): self._r = reply
        def setsockopt(self, *a): pass
        def connect(self, *a): pass
        def send_json(self, *a): pass
        def recv_json(self): return self._r
        def close(self, **k): pass

    class _Ctx:
        def __init__(self, reply): self._r = reply
        def socket(self, *a): return _Sock(self._r)
    monkeypatch.setattr(sup_mod.zmq.Context, "instance",
                        classmethod(lambda cls: _Ctx({"status": "error", "message": "x"})))
    assert real(sup) == {}
    monkeypatch.setattr(sup_mod.zmq.Context, "instance",
                        classmethod(lambda cls:
                                    _Ctx({"status": "ok", "proposal": {"state": "proposed"}})))
    assert real(sup) == {"state": "proposed"}
    assert json.dumps(real(sup))  # a plain record, as the guard and the deck read it


# ---- the doors on the Mac ------------------------------------------------------

def test_stack_ctl_passes_force_only_on_stop_and_restart():
    src = (REPO / "scripts/g1/stack_ctl.py").read_text()
    assert '"--force"' in src
    assert 'action in ("stop", "restart")' in src


def test_stack_ctl_surfaces_the_note():
    src = (REPO / "scripts/g1/stack_ctl.py").read_text()
    assert "r.get('note')" in src or 'r.get("note")' in src


def test_the_guards_advice_names_a_recipe_that_exists():
    sup = _Sup()
    sup._proposal = {"state": "approved"}
    msg = sup._operator_guard("device", "stop")["message"]
    assert "`just groot-proposal-clear`" in msg
    just = (REPO / "just/g1-real.just").read_text()
    assert "\ngroot-proposal-clear:" in just
