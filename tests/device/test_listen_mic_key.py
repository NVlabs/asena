"""The listen tool reads mic_capture's transcript key, and the drive's mic waits out the
robot's own voice before it records."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_device_reads_mic_captures_key():
    dev = (ROOT / "capra/device/tools.py").read_text()
    assert "g.get('text')" in dev and "g.get('heard')" not in dev
    drv = (ROOT / "backends/g1_real/sonic/drive_server.py").read_text()
    assert "_speak_until\", 0.0)) - time.monotonic()" in drv, \
        "the mic waits out the robot's own voice before recording"
