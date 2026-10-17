"""The viewer pins that outlived the earlier deck —
one device host for the SUB and the HTTP lane, the process epoch on the
mission lane, the background tap gated off under test, and the clock the
device's /tools answer carries.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VIEWER = (REPO / "asena/web/g1_real_viewer.py").read_text()


def test_one_device_host_for_the_sub_and_the_http_gate():
    """#3: the SUB used ASENA_DEVICE_HOST while seed/gate used tap._host."""
    assert 'os.environ.get("ASENA_DEVICE_HOST") or getattr(tap, "_host"' in VIEWER
    assert 'f"tcp://{_dev_host}:5581"' in VIEWER
    assert "tap._host}:5580" not in VIEWER


def test_the_process_epoch_rides_the_mission_lane():
    """#40: the sequences restart at 0 with the viewer; a deck holding the
    old `since` went silent until the new count passed it."""
    assert VIEWER.count("_same_epoch(first)") == 1, "the /ws/mission handshake honours it"
    assert VIEWER.count('"epoch": _epoch') >= 2, "/api/mission/recent and /ws/mission carry it"


def test_the_taps_are_gated_and_tests_turn_them_off():
    """#21: every app build spawned a daemon thread looping connect()/sleep."""
    assert 'os.environ.get("ASENA_VIEWER_TAPS", "1") != "0"' in VIEWER
    assert VIEWER.count("if _taps_on:") == 1, "one tap: the mission lane's SUB"
    conftest = (REPO / "tests/conftest.py").read_text()
    assert 'os.environ.setdefault("ASENA_VIEWER_TAPS", "0")' in conftest


def test_the_device_tools_answer_carries_its_clock():
    src = (REPO / "asena/device/server.py").read_text()
    i = src.index('@app.get("/tools")')
    assert '"now": time.time()' in src[i:i + 1200]
