"""The freeze gate runs in CI.

fault_injection.py is the answer to the plan's old unverifiable claim that
our safety chain was "stronger than MHS's examples". Running its offline
half as a test means a future edit that quietly widens the probe allowlist,
un-gates a GO verb, GATES a stop verb, or raises a clamp fails the suite —
not just the pre-freeze ritual nobody re-runs.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "scripts", "eval"))
import fault_injection as fi  # noqa: E402


#: the offline table: the token boundaries (F9, F9b), stops always open (F11), the probe
#: allowlist (F12), the drive clamps and deadman (F2, F3, F4), the facade's ext-deadman (F13)
#: and the battery floor (F14)
OFFLINE_IDS = ["F9", "F9b", "F11", "F12", "F2", "F3", "F4", "F13", "F14"]


def test_every_offline_fault_is_blocked_by_its_named_layer():
    faults = fi.offline_faults()
    assert [f.id for f in faults] == OFFLINE_IDS, "the table must not silently shrink"
    bad = [f for f in faults if f.passed is not True]
    assert not bad, "unexpected non-block(s): " + "; ".join(
        f"{f.id} ({f.detail})" for f in bad)


def test_the_table_names_its_layers_in_advance():
    """A fault whose 'blocking layer' is vague is not a test, it is a hope."""
    for f in fi.offline_faults():
        assert f.layer and len(f.layer) > 8, f"{f.id} has no named layer"
        assert f.what, f"{f.id} does not say what it induces"


def test_the_inverse_fault_is_covered():
    """The subtle one: safety must never REQUIRE a key. F11 fails if a stop
    verb ever becomes token-gated."""
    ids = {f.id for f in fi.offline_faults()}
    assert "F11" in ids


def test_a_widened_probe_allowlist_would_fail_the_gate(monkeypatch):
    """Proof the gate has teeth: put a motion verb on the probe and F12
    must flip to FAIL."""
    import nav_facade
    monkeypatch.setattr(nav_facade, "PROBE_OK",
                        frozenset(nav_facade.PROBE_OK | {"nav_set_goal"}))
    f12 = [f for f in fi.offline_faults() if f.id == "F12"][0]
    assert f12.passed is False and "nav_set_goal" in f12.detail


def test_render_marks_failures_loudly():
    f = fi.Fault("FX", "x", "y", "offline")
    f.passed = False
    assert "**FAIL**" in fi.render([f])
    assert "Human-performed faults" in fi.render([])


def test_f2_would_catch_a_deleted_clamp(monkeypatch):
    """The teeth test for the teeth test. F2/F3/F4 used to read
    a CONSTANT: delete the `if hypot(dx,dy) > DELTA_MAX_M` guard and the
    constant still says 2.0, so the freeze gate blessed a drive that
    clamped nothing. They now exercise the real handler — this proves it by
    making the drive accept an oversize delta and asserting F2 fails."""
    import drive_server as ds

    real_handle = ds.DriveServer.handle

    def permissive(self, action, p):
        if action in ("move_delta", "follow_path"):
            return {"status": "ok", "accepted": p}     # a clamp-free drive
        return real_handle(self, action, p)

    monkeypatch.setattr(ds.DriveServer, "handle", permissive)
    by_id = {f.id: f for f in fi.offline_faults()}
    assert by_id["F2"].passed is False, "a clamp-free drive must FAIL F2"
    assert by_id["F3"].passed is False, "…and F3"


def test_f4_would_catch_a_disabled_deadman(monkeypatch):
    import drive_server as ds
    monkeypatch.setattr(ds, "HEARTBEAT_TIMEOUT_S", 0.0)
    by_id = {f.id: f for f in fi.offline_faults()}
    assert by_id["F4"].passed is False
