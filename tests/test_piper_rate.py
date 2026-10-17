"""Piper synthesizes at 22.05 kHz; the audiohub plays raw PCM AS 16 kHz.

Raw PCM carries no rate header, so an unresampled stream came out 38 % slow
and ~5.5 semitones FLAT. It survived an A/B by ear because the 0.8
length-scale (1.25x faster) almost exactly cancelled the TEMPO error — but
nothing cancels pitch: formants a major third down is "ryan is not quite
clear", it is why lessac "read male on this speaker", and 48 kHz being
"garbled" was the same arithmetic taken too far to pass for a voice.
Confirmed by ear at the corrected rate, twice, across a reboot.
"""
from __future__ import annotations

from pathlib import Path

SRC = (Path(__file__).resolve().parents[1]
       / "backends/g1_real/sonic/drive_server.py").read_text()


def test_piper_output_is_resampled_to_the_wire_rate() -> None:
    i = SRC.index("def _piper_pcm")
    body = SRC[i:SRC.index("def _play_pcm")]
    assert "16000 / 22050" in body, "the resample is gone"
    assert "interp" in body


def test_the_speed_is_no_longer_compensating_for_the_bug() -> None:
    """0.8 was tuned by ear UNDER the rate bug, to fix the tempo half of it.
    With the rate corrected, 0.8 is just 25 % rushed."""
    assert 'ASENA_PIPER_SPEED", "1.0"' in SRC
    assert '"voice": "ryan", "speed": 1.0' in SRC
