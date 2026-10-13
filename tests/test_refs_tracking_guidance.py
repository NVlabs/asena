"""The arm-tracking advice in the refs and the solver's docstrings follows the
measured plays.

Advice to over-command ("use gain 1.3–1.4") made the agent over-command a tuck by about 4 cm.
Measured: the arm joints reach
86–111 % of a commanded excursion. No ref and no upper_body docstring may recommend a gain above
1.1 again; a larger gain may only be named as history (a motion built with it, or its overshoot).
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAX_GAIN = 1.1
#: a gain above MAX_GAIN may appear only as a record of what happened, never as advice
HISTORY_WORDS = ("overshot", "overshoots", "built with")
STALE = ("50–70 %", "50-70 %", "50–70%", "50-70%", "1.3–1.4", "1.3-1.4", "ask for more than you")
GAIN = re.compile(r"\bgain\b[^\d\n]{0,16}?(\d+(?:\.\d+)?)(?:\s*[–-]\s*(\d+(?:\.\d+)?))?")


def _texts() -> dict[str, str]:
    files = sorted((REPO / "refs").rglob("*.md")) + sorted((REPO / "refs").rglob("*.py"))
    files.append(REPO / "capra/device/upper_body.py")
    return {str(p.relative_to(REPO)): " ".join(p.read_text().split()) for p in files}


def test_no_ref_recommends_a_gain_above_one_point_one():
    bad = []
    for name, text in _texts().items():
        for m in GAIN.finditer(text):
            top = max(float(v) for v in m.groups() if v)
            window = text[max(0, m.start() - 80) : m.end() + 80].lower()
            if top > MAX_GAIN and not any(w in window for w in HISTORY_WORDS):
                bad.append(f"{name}: …{text[max(0, m.start() - 40) : m.end() + 40]}…")
    assert not bad, "gain advice above 1.1:\n" + "\n".join(bad)


def test_the_withdrawn_tracking_figures_are_gone():
    hits = [(n, s) for n, t in _texts().items() for s in STALE if s in t]
    assert not hits, f"stale tracking guidance: {hits}"


def test_the_refs_carry_the_measured_tracking_and_the_default_gain():
    robot = " ".join((REPO / "refs/robot.md").read_text().split())
    assert "86 % to 111 %" in robot and "gain 1.3 overshot" in robot
    assert "gain=1.0" in robot  # the worked example
    doc = " ".join((REPO / "capra/device/upper_body.py").read_text().split())
    assert "keep it at 1.0" in doc and "86–111 %" in doc
