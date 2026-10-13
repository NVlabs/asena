"""Bring-up itself starts no operator (it hands the mode to
groot-mode, coding_agent by default; mode=none ends in `platform`); the operator
is chosen by ONE recipe.

Static pins on the justfiles — the recipes are what the human types at 2 a.m.,
and the plan's v1 review showed the swap firing from four doors nobody had
listed. These make the door list a test."""
from __future__ import annotations

import os
import re

REPO = os.path.join(os.path.dirname(__file__), "..", "..")


def _recipe(src: str, name: str) -> str:
    m = re.search(rf"^{re.escape(name)}(\s[^\n]*)?:\s*\n((?:[ \t].*\n?)*)", src, re.M)
    assert m, f"recipe {name} not found"
    return m.group(0)


def test_groot_up_starts_no_operator_itself_and_hands_the_mode_to_groot_mode():
    """Bring-up ends in the coding_agent mode by default, but the operator unit
    is started by `groot-mode` (the one door), never by groot-up's own lines;
    `mode=none` keeps the platform end state. The drive unit is
    drive_motion — motion permitted once ARMED on the deck, not at bring-up."""
    src = open(os.path.join(REPO, "just/g1-real.just")).read()
    body = _recipe(src, "groot-up")
    starts = re.findall(r"stack_ctl\.py (?:start|restart) ([^;\n|&]+)", body)
    assert starts and not any("device" in s.split() for s in starts), \
        "groot-up must not start the operator unit itself — that is groot-mode's door"
    assert "restart facade drive device" not in body, \
        "groot-up must not start the FULL device arm — that is a mode choice"
    assert "restart facade drive_motion;" in body
    assert "mode_check.py" in body and 'groot-mode "$m"' in body
    assert 'groot-up mode="coding_agent"' in src
    # speech-to-text is a platform unit, started best effort (a '-' line)
    assert "@-uv run python scripts/g1/stack_ctl.py start stt" in body
    # `m` is {{mode}} with a `mode=` prefix stripped (just passes
    # `mode=none` as the positional), so both spellings leave platform
    assert 'm="{{mode}}"; m="${m#mode=}"; if [ "$m" != "none" ]' in body, \
        "mode=none leaves platform"


def test_groot_mode_is_the_one_door_and_verifies_what_is_served():
    src = open(os.path.join(REPO, "just/g1-real.just")).read()
    body = _recipe(src, "groot-mode")
    table = body[body.index('case "{{mode}}" in'):body.index("esac")]
    arms = re.findall(r"^\s*([a-z_]+)\)", table, re.M)
    assert arms == ["coding_agent", "none"], arms
    assert re.search(r'coding_agent\) start="device"', table), "the operator unit is the device"
    assert "mode_check.py" in body and "--expect" in body
    assert "/tools" in body, "verify the SERVED arm, not the asked one"
    assert "REFUSED" in body, "the supervisor's refusal must be surfaced"


def test_groot_device_is_a_wrapper_on_the_supervisor_unit():
    src = open(os.path.join(REPO, "just/g1-real.just")).read()
    body = _recipe(src, "groot-device")
    # the comment may NAME the retired launcher; the recipe must not RUN it
    assert "scripts/g1/spawn_device.py" not in body, "no more launches outside the supervisor"
    assert "stack_ctl.py restart" in body, "a re-run after a sync must load the new code"
    assert "unit=device" in body


def test_recording_and_token_recipes_exist():
    src = open(os.path.join(REPO, "just/g1-real.just")).read()
    for r in ("groot-tag name:", "groot-bags-pull:", "groot-token-pull:"):
        assert r in src, r
    assert "chmod 600" in _recipe(src, "groot-token-pull")
