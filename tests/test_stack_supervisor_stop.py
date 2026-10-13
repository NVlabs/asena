"""The supervisor's kill scope.

force-stopping an ADOPTED process used os.killpg on a process group the
supervisor did not create. The adopted stream orphan's group was not what it
seemed, the group kill took down the Thor's entire tmux server — and with it
the human-launched SONIC session, the one process the supervisor's own
docstring promises never to touch. The robot lost its whole-body controller
while standing.

Two rules, both pinned here: externals get exactly ONE process signalled,
and no group is ever signalled that the supervisor itself belongs to.
"""
from __future__ import annotations

import signal

import pytest

pytest.importorskip("zmq")

import importlib.util
from pathlib import Path

import capra  # noqa: F401  (path sanity)

_spec = importlib.util.spec_from_file_location(
    "stack_supervisor",
    Path(__file__).resolve().parents[1] / "backends/g1_real/stack_supervisor.py")
sup_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sup_mod)


class _Sup(sup_mod.Supervisor):
    """Bypass __init__ — only _stop and its collaborators are under test.
    `units` is a read-only property upstream, so shadow it per-class."""

    units = {"lidar": {"stop_grace_s": 0.1}}

    def __init__(self, external_pid=None):
        self.procs = {}
        self._ext = external_pid

    def _owned_pid(self, name):
        return None

    def _external_pid(self, name):
        return self._ext

    def _pidfile(self, name):
        class _F:
            def unlink(self, missing_ok=False): pass
        return _F()


def test_an_adopted_process_is_signalled_alone_never_its_group(monkeypatch):
    sent = []
    monkeypatch.setattr(sup_mod.os, "kill",
                        lambda pid, sig: sent.append(("kill", pid, sig)))
    monkeypatch.setattr(sup_mod.os, "killpg",
                        lambda pgid, sig: sent.append(("killpg", pgid, sig)))
    # getpgid must be patched too: on the OLD code path the real call raised
    # ProcessLookupError for the fake pid and the test passed VACUOUSLY.
    monkeypatch.setattr(sup_mod.os, "getpgid", lambda pid: 777)
    monkeypatch.setattr(sup_mod.time, "sleep", lambda s: None)

    s = _Sup(external_pid=4242)
    out = s._stop("lidar", force=True)
    assert out["status"] == "ok"
    assert all(k[0] == "kill" for k in sent if k[2] != 0), (
        f"an adopted pid was group-killed: {sent}")
    assert ("killpg", 4242, signal.SIGINT) not in sent


def test_the_supervisors_own_group_is_never_signalled(monkeypatch):
    """Even for an OWNED child, if the bookkeeping ever says the target group
    is the supervisor's own, refuse rather than commit suicide-by-broadcast."""
    class _P:
        pid = 5151
        def poll(self): return None

    sent = []
    monkeypatch.setattr(sup_mod.os, "killpg",
                        lambda pgid, sig: sent.append(("killpg", pgid, sig)))
    monkeypatch.setattr(sup_mod.os, "getpgid", lambda pid: 999)  # both map to 999
    monkeypatch.setattr(sup_mod.time, "sleep", lambda s: None)

    s = _Sup()
    s.procs["lidar"] = _P()
    out = s._stop("lidar")
    assert out["status"] == "error"
    assert "own process group" in out["message"]
    assert not sent, f"signalled its own group anyway: {sent}"


# --------------------------------------------------------------------------- #
# _start: exclusion must see every ownership state, and death must be an error
# --------------------------------------------------------------------------- #
class _FakeProc:
    def __init__(self, pid=9001, dies=False, code=1):
        self.pid = pid
        self._dies = dies
        self._code = code
        self._polls = 0

    def poll(self):
        if not self._dies:
            return None
        self._polls += 1
        return self._code if self._polls > 1 else None


class _StartSup(_Sup):
    # Neutral names: production theta/lidar are now INDEPENDENT units with no
    # excludes; the exclusion machinery under test here still guards the
    # genuinely exclusive pairs (drive/drive_motion on:5562, each gripper
    # pair on its CAN bus).
    units = {
        "lane_a": {"argv": ["py", "-u", "backend.py", "--variant-a"],
                   "about": "", "match": "backend.py",
                   "match_extra": "--variant-a", "excludes": ["lane_b"],
                   "stop_grace_s": 0.1},
        "lane_b": {"argv": ["py", "-u", "backend.py", "--variant-b"],
                   "about": "", "match": "backend.py",
                   "match_extra": "--variant-b", "excludes": ["lane_a"],
                   "stop_grace_s": 0.1},
    }
    _SURVIVE_S = 0.05

    def __init__(self, owned=None, external=None, spawn=None):
        self.procs = {}
        self._owned = owned or {}
        self._extmap = external or {}
        import tempfile
        self._spawn = spawn or (lambda: _FakeProc())
        self.stopped = []
        self.log_dir = Path(tempfile.mkdtemp(prefix="stacksup-test-"))

    def _owned_pid(self, name):
        return self._owned.get(name)

    def _external_pid(self, name):
        return self._extmap.get(name)

    def _stop(self, name, force=False, _swap=False):
        self.stopped.append((name, force))
        self._owned.pop(name, None)
        self.procs.pop(name, None)
        return {"status": "ok"}

    def tail(self, name, n=40):
        return {"lines": ["boom: address already in use"]}


def _patch_spawn(monkeypatch, sup):
    class _PF:
        def unlink(self, missing_ok=False): pass
        def write_text(self, t): pass
    monkeypatch.setattr(_StartSup, "_pidfile", lambda self, n: _PF())
    monkeypatch.setattr(sup_mod.subprocess, "Popen",
                        lambda *a, **k: sup._spawn())
    monkeypatch.setattr(sup_mod, "open", lambda *a, **k: __import__("io").BytesIO(),
                        raising=False)
    import builtins
    monkeypatch.setattr(builtins, "open", lambda *a, **k: __import__("io").BytesIO())
    monkeypatch.setattr(sup_mod.time, "sleep", lambda s: None)


def test_starting_a_unit_stops_a_pidfile_owned_sibling(monkeypatch):
    """After a supervisor restart the sibling lives only in its pidfile —
    invisible to the old exclusion loop, which then spawned the new unit onto
    the sibling's bound ports. The crash-and-claim-fight that followed is what
    read as 'theta and lidar shutting each other down'."""
    sup = _StartSup(owned={"lane_b": 4321})
    _patch_spawn(monkeypatch, sup)
    out = sup._start("lane_a")
    assert ("lane_b", False) in sup.stopped, "pidfile-owned sibling not stopped"
    assert out["status"] == "ok"
    assert "lane_b" in out.get("stopped", [])


def test_starting_a_unit_refuses_when_the_sibling_is_external(monkeypatch):
    """An external sibling belongs to whoever launched it — refuse by name
    rather than spawn onto its ports."""
    sup = _StartSup(external={"lane_b": 7777})
    _patch_spawn(monkeypatch, sup)
    out = sup._start("lane_a")
    assert out["status"] == "error"
    assert "lane_b" in out["message"] and "7777" in out["message"]
    assert not sup.stopped, "an external sibling was killed"


def test_a_start_that_dies_immediately_is_an_error_with_evidence(monkeypatch):
    """'ok, pid N' for a child that died 100 ms later is how casualties got
    blamed on the NEXT click ('starting facade shut down theta')."""
    sup = _StartSup(spawn=lambda: _FakeProc(dies=True, code=1))
    _patch_spawn(monkeypatch, sup)
    out = sup._start("lane_b")
    assert out["status"] == "error", out
    assert "exited immediately" in out["message"]
    assert any("address already in use" in ln for ln in out.get("log", []))


def test_a_deliberate_stop_does_not_leave_an_exit_badge(monkeypatch):
    """After a stop (a button, or a theta<->lidar handover) the dead Popen
    used to stay in self.procs, and status() reported its exit code forever —
    'lidar ... exit 0' in red, for a unit that was stopped ON PURPOSE. The
    exit badge must mean one thing only: died without being asked."""
    class _Dead:
        pid = 6001
        def poll(self): return 0

    sup = _Sup()
    sup.procs["lidar"] = _Dead()
    monkeypatch.setattr(sup_mod.time, "sleep", lambda s: None)
    # pid resolution: dead popen -> owned None -> not force -> "not running"
    out = sup._stop("lidar")
    assert out["status"] == "ok"
    assert "lidar" not in sup.procs, "the corpse stayed in procs"


def test_an_unrequested_death_still_shows_its_exit_code():
    """The badge itself must survive: a child that died on its own (theta's
    USB dropping) keeps reporting its exit code until acted on."""
    class _Dead:
        pid = 6002
        def poll(self): return 1

    sup = _StartSup()
    sup.procs["lane_a"] = _Dead()
    st = sup.status()
    assert st["lane_a"]["running"] is False
    assert st["lane_a"]["exit"] == 1


# --------------------------------------------------------------------------- #
# the guard: only the device unit is guarded, and only while it runs
# --------------------------------------------------------------------------- #
def test_only_the_device_unit_is_guarded_and_no_unit_swaps_it_out():
    units = sup_mod._units()
    assert [n for n, u in units.items() if u.get("guarded")] == ["device"]
    assert all("family" not in u for u in units.values())
    assert "excludes" not in units["device"]
    assert not any("device" in u.get("excludes", []) for u in units.values())


class _GuardSup(sup_mod.Supervisor):
    """The REAL _stop and _operator_guard; process ownership and the facade's probe faked."""

    units = {"device": {"guarded": True, "stop_grace_s": 0.1},
             "theta": {"stop_grace_s": 0.1}}

    def __init__(self, proposal=None, facade_up=True):
        self.procs = {}
        self._proposal = {} if proposal is None else proposal
        self._facade_up = facade_up
        self.asked = 0

    def _owned_pid(self, name):
        return None

    def _external_pid(self, name):
        return None

    def _pidfile(self, name):
        class _F:
            def unlink(self, missing_ok=False): pass
        return _F()

    def _facade_running(self):
        return self._facade_up

    def _facade_proposal(self):
        self.asked += 1
        return self._proposal


class _Live:
    pid = 5151

    def poll(self):
        return None


def _signals(monkeypatch) -> list:
    """Record group signals; the child is gone at the first liveness check."""
    sent = []
    monkeypatch.setattr(sup_mod.os, "getpgid", lambda pid: 777 if pid == 5151 else 1)
    monkeypatch.setattr(sup_mod.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))

    def _kill(pid, sig):
        raise OSError("gone")
    monkeypatch.setattr(sup_mod.os, "kill", _kill)
    monkeypatch.setattr(sup_mod.time, "sleep", lambda s: None)
    return sent


def test_a_running_device_is_not_stopped_while_a_proposal_is_approved(monkeypatch):
    sent = _signals(monkeypatch)
    s = _GuardSup(proposal={"state": "approved"})
    s.procs["device"] = _Live()
    out = s._stop("device")
    assert out["status"] == "error" and "APPROVED" in out["message"]
    assert not sent and "device" in s.procs
    # force is the human saying otherwise
    out = s._stop("device", force=True)
    assert out["status"] == "ok" and sent == [(777, signal.SIGINT)]


def test_a_hung_facade_probe_refuses_rather_than_guesses(monkeypatch):
    sent = _signals(monkeypatch)
    s = _GuardSup(proposal=None)
    s._proposal = None                       # the facade runs, its probe does not answer
    s.procs["device"] = _Live()
    out = s._stop("device")
    assert out["status"] == "error" and "probe did not answer" in out["message"]
    assert not sent


def test_a_stopped_device_restarts_without_asking_the_facade(monkeypatch):
    _signals(monkeypatch)
    s = _GuardSup(proposal={"state": "approved"})
    started = []
    monkeypatch.setattr(s, "_start", lambda name: started.append(name) or {"status": "ok"})
    monkeypatch.setattr(s, "status", lambda: {})
    rep = s.handle({"action": "restart", "unit": "device"})
    assert rep["status"] == "ok" and started == ["device"]
    assert s.asked == 0, "a unit that is not running is never guarded"


def test_platform_units_are_never_guarded(monkeypatch):
    sent = _signals(monkeypatch)
    s = _GuardSup(proposal={"state": "approved"})
    s.procs["theta"] = _Live()
    assert s._stop("theta")["status"] == "ok"
    assert s.asked == 0 and sent == [(777, signal.SIGINT)]


def test_status_reports_the_guard_and_the_host_gauges_only(monkeypatch):
    s = _GuardSup()
    monkeypatch.setattr(s, "units", {n: {**u, "about": n} for n, u in _GuardSup.units.items()})
    rep = s.handle({"action": "status"})
    assert rep["units"]["device"]["guarded"] is True
    assert rep["units"]["theta"]["guarded"] is False
    assert "last_mode_switch" not in rep
    assert set(rep["host"]) == {"temp_c", "temp_zone", "cpu_pct", "gpu_pct",
                                "mem_used_gb", "mem_total_gb"}
