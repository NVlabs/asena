"""Bring-up ends in the coding_agent mode by default and starts the motion-permitted drive unit
(drive_motion: motion permitted once ARMED on the deck), never the telemetry-only one."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECIPE = (REPO / "just/g1-real.just").read_text()


def test_bring_up_defaults_to_the_coding_agent_and_starts_drive_motion():
    assert 'groot-up mode="coding_agent":' in RECIPE
    assert "stack_ctl.py restart facade drive_motion;" in RECIPE
    assert "restart facade drive;" not in RECIPE, "the telemetry-only unit is no longer the default"
    # the line strips a `mode=` prefix first (just passes `mode=none` as the positional), so
    # both spellings hand the mode on, or leave platform
    assert (
        'm="{{mode}}"; m="${m#mode=}"; if [ "$m" != "none" ]; then just groot-mode "$m"; fi'
        in RECIPE
    )
