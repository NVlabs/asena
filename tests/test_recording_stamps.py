"""Every recording says what it was.

The bag's session meta carries the derived MODE, the served arm, the git
commit AND tag; a /session/mode lane records the operator mode over the life
of the tape; the deck's human acts are stamped into the tape through the
device."""
from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/g1"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts/g1" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Mc:
    def __init__(self):
        self.rows = []

    def write(self, topic, schema, msg, t_ns):
        self.rows.append((topic, msg))


# ---- the stamp names the version ---------------------------------------------

def test_stamp_carries_tag_and_describe():
    src = (REPO / "scripts/g1/stamp_sync.py").read_text()
    assert '"tag": _sh(["git", "describe", "--tags", "--exact-match", "HEAD"])' in src
    assert '"describe": _sh(["git", "describe", "--tags", "--always", "--dirty"])' in src


# ---- the mode lane writes on change only --------------------------------------

def test_mode_lane_records_changes_not_polls(monkeypatch):
    fr = _load("flight_recorder")
    plat = {"mode": "platform", "arm": None, "units": [], "device_toolset": None,
            "pending_proposal": None, "why": ""}
    agent = {"mode": "coding_agent", "arm": "raw", "units": ["device"],
             "device_toolset": "raw", "pending_proposal": None, "why": ""}
    # debounced: a change is written once seen TWICE
    seq = iter([plat, plat, agent, agent])
    monkeypatch.setattr(fr, "_read_mode", lambda host: next(seq))
    mc = _Mc(); stop = threading.Event()
    calls = {"n": 0}
    def wait(_):
        calls["n"] += 1
        if calls["n"] >= 4:
            stop.set()
    stop.wait = wait
    fr._mode_lane(mc, stop, "h", period_s=0.0)
    topics = [t for t, _ in mc.rows]
    assert topics == ["/session/mode", "/session/mode"]
    assert mc.rows[1][1]["mode"] == "coding_agent"


def test_read_mode_reuses_mode_check_derivation():
    src = (REPO / "scripts/g1/flight_recorder.py").read_text()
    assert "import mode_check" in src and "mode_check.derive(" in src
    assert 'spawn(_mode_lane' in src


def test_session_meta_carries_the_mode_and_the_tag():
    src = (REPO / "scripts/g1/flight_recorder.py").read_text()
    i = src.index("def _session_meta")
    body = src[i:src.index("\ndef ", i + 10)]
    assert 'out["mode"] = _read_mode(host)' in body
    assert '"--exact-match"' in body, "the Mac's meta names the tag too"


# ---- the deck's human acts are stamped through the device ----------------------

def test_the_decks_human_acts_stamp_through_the_device():
    v = (REPO / "asena/web/g1_real_viewer.py").read_text()
    assert "def _device_note(" in v
    for kind in ("task_verdict", "human_note"):
        assert f'_device_note, "{kind}"' in v, kind
