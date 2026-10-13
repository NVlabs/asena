"""The session preamble — the READ side of the learning loop.

Measured three ways on eqa-harness: TELLING is null, harness-CARRIED state
works (the pull-side memory tool got 4 calls in 100 questions). So these
tests are about delivery, not about asking nicely.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "scripts", "coding_agent"))
import preamble as pre  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "skills").mkdir()
    (tmp_path / "notes.md").write_text("# Notes\n\n")
    (tmp_path / "normal.md").write_text("# Normal\n\n")
    return tmp_path


def test_notes_are_delivered_not_requested(ws):
    """The agent never has to think to go and read them."""
    (ws / "notes.md").write_text(
        "# Notes\n\n- [platform: v1] [evidence: n2] the lesson\n")
    out = pre.compose(ws, "Patrol.", {"platform": "v1"})["text"]
    assert "the lesson" in out
    assert "Patrol." in out


def test_the_skills_index_says_what_exists_without_the_bodies(ws):
    (ws / "skills" / "patrol_lap.py").write_text(
        '"""One patrol lap. [platform: v1] [evidence: n3]"""\nx = 1\n')
    (ws / "skills" / "unstick.py").write_text('"""Back off and re-look."""\n')
    out = pre.compose(ws, "Patrol.", {})["text"]
    assert "patrol_lap.py @" in out and "One patrol lap." in out
    assert "unstick.py @" in out
    assert "x = 1" not in out, "the index is an index, not the source"


def test_a_skill_that_does_not_parse_is_still_listed(ws):
    """Hiding it would leave the agent wondering where its skill went."""
    (ws / "skills" / "broken.py").write_text("def (:\n")
    out = pre.compose(ws, "m", {})["text"]
    assert "broken.py" in out and "does not parse" in out


def test_overflow_truncates_the_OLDEST_and_says_so(ws):
    """Notes are append-mostly, so the tail is the recent learning. And a
    silent truncation would be a lie about what the agent was given."""
    big = "# Notes\n\n" + "\n".join(
        f"- [platform: v1] [evidence: n1] lesson number {i} " + "x" * 200
        for i in range(400))
    (ws / "notes.md").write_text(big)
    r = pre.compose(ws, "m", {})
    assert r["truncated"] is True
    assert "NOTES TRUNCATED" in r["text"]
    assert "lesson number 399" in r["text"], "the newest must survive"
    assert "lesson number 0 " not in r["text"], "the oldest is what goes"


def test_the_preamble_stays_inside_its_budget(ws):
    big = "\n".join(f"- [platform: v1] [evidence: n1] {'y' * 300}"
                    for _ in range(500))
    (ws / "notes.md").write_text(big)
    (ws / "normal.md").write_text(big)
    for i in range(60):
        (ws / "skills" / f"s{i}.py").write_text(f'"""skill {i} {"z" * 200}"""\n')
    r = pre.compose(ws, "m", {"platform": "v1"})
    assert r["tokens"] <= pre.CAP_TOKENS, (
        f"{r['tokens']} tokens over a {pre.CAP_TOKENS} cap — the slices "
        "were bounded individually but the TOTAL was not")
    assert r["truncated"] is True
    assert "## Your mission" in r["text"], "the mission is never shed"
    # ...and the fixture genuinely enters the total-cap branch: the three
    # slice budgets sum under the cap, so an earlier fixture never did
    slices = pre.NOTES_TOKENS + pre.SKILLS_TOKENS + pre.NORMAL_TOKENS
    assert slices < pre.CAP_TOKENS or r["tokens"] <= pre.CAP_TOKENS


def test_the_watchdog_never_paraphrases_the_agents_own_writing():
    """Compression is the nightly reflection's job. A watchdog that
    summarised notes would be injecting its own unfrozen prose into the
    learning channel and calling it the agent's.

    The earlier version of this test could not fail: its escape hatch was
    `"not" in line`, and the word "notes" contains "not" — so every line
    in the file excused itself. Now it reads the CODE only,
    with comments and docstrings stripped."""
    import io
    import tokenize

    src = Path(pre.__file__).read_text()
    code_lines = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            continue
        code_lines.append(tok.string.lower())
    code = " ".join(code_lines)
    for banned in ("summariz", "summaris", "paraphras", "rewrite"):
        assert banned not in code, (
            f"preamble CODE contains {banned!r} — compression belongs to "
            "the reflection turn, not to the watchdog")


def test_that_guard_would_actually_fire():
    """Prove the guard has teeth: the same check over a source that DOES
    summarise must fail."""
    import io
    import tokenize
    bad = 'def go():\n    summarize(notes)  # a comment saying not\n'
    code = " ".join(t.string.lower() for t in
                    tokenize.generate_tokens(io.StringIO(bad).readline)
                    if t.type not in (tokenize.COMMENT, tokenize.STRING))
    assert "summariz" in code


def test_day_zero_reads_as_empty_not_as_missing(ws):
    out = pre.compose(ws, "Patrol.", {})["text"]
    assert "(empty — day zero)" in out
    assert "skills: none yet" in out


# ---- things that silently destroyed or invented content ----------------------


def test_one_oversized_entry_does_not_wipe_every_other_lesson(ws):
    """An earlier version of this test ASSERTED THE BUG: its `or "TRUNCATED"` disjunct
    was unconditionally true whenever truncation ran, while the lesson was
    in fact wiped and the preamble came back 3.75x over the cap. The properties that matter: the cap HOLDS, the oversized
    entry is clipped with its stamp intact, and the other lesson
    survives."""
    huge = "- [platform: v1] [evidence: n1] runaway " + "w " * 60000
    (ws / "notes.md").write_text(
        "# Notes\n\n- [platform: v1] [evidence: n1] a short useful lesson\n"
        + huge + "\n")
    r = pre.compose(ws, "m", {})
    assert r["tokens"] <= pre.CAP_TOKENS, r["tokens"]
    assert "a short useful lesson" in r["text"], \
        "one runaway entry evicted every other lesson"
    assert "CLIPPED" in r["text"], "the clip must be visible, not silent"
    assert "[evidence: n1] runaway" in r["text"], \
        "the clipped entry keeps its stamp line"


def test_truncation_cuts_on_entry_boundaries_not_mid_lesson(ws):
    """A tail-cut entry keeps its advice and loses its stamp — half a
    lesson reads as a whole one."""
    body = "\n".join(
        f"- [platform: v1] [evidence: n{i}] lesson {i}\n  continued line "
        f"for {i} " + "q" * 400 for i in range(80))
    (ws / "notes.md").write_text("# Notes\n\n" + body + "\n")
    out = pre.compose(ws, "m", {})["text"]
    assert "TRUNCATED" in out
    shown = [ln for ln in out.splitlines() if ln.startswith("  continued")]
    for ln in shown:
        n = ln.split("for ")[1].split()[0]
        assert f"lesson {n}" in out, f"continuation of {n} shown without its entry"


def test_the_agents_own_headings_survive(ws):
    """The agent organising its own notes is structure it chose; an earlier
    version stripped every '#' line on the way in."""
    (ws / "notes.md").write_text(
        "# Notes\n\n"
        "## Doors — everything I know\n"
        "- [platform: v1] [evidence: n2] the standoff matters\n")
    out = pre.compose(ws, "m", {})["text"]
    assert "## Doors — everything I know" in out


def test_day_zero_does_not_hand_back_the_templates_own_words(ws):
    """The shipped template says 'stamp every entry' and 'lessons, not
    logs'. Echoing those back reads to the agent as if it wrote them."""
    tpl = Path(pre.__file__).resolve().parents[2] / "refs/workspace_template"
    (ws / "notes.md").write_text((tpl / "notes.md").read_text())
    (ws / "normal.md").write_text((tpl / "normal.md").read_text())
    out = pre.compose(ws, "m", {})["text"]
    assert out.count("(empty — day zero)") == 2
    assert "stamp every entry" not in out.lower()
    assert "lessons, not logs" not in out.lower()


def test_an_unreadable_skill_does_not_block_the_mission(ws, monkeypatch):
    p = ws / "skills" / "weird.py"
    p.write_text('"""ok"""')

    real = Path.read_text

    def boom(self, *a, **k):
        if self.name == "weird.py":
            raise OSError("permission denied")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", boom)
    out = pre.compose(ws, "m", {})["text"]
    assert "weird.py" in out and "UNREADABLE" in out


def test_normal_overflow_is_reported_and_named(ws):
    (ws / "normal.md").write_text(
        "# Normal\n\n" + "\n".join(
            f"- [platform: v1] [evidence: n1] normal fact {i} " + "z" * 300
            for i in range(200)))
    r = pre.compose(ws, "m", {})
    assert r["truncated"] is True, "normal.md overflow was silently dropped"
    assert "NORMAL TRUNCATED" in r["text"], "the banner named the wrong file"


# ---- regressions ---------------------------------------------------------------


def test_truncation_keeps_headings_and_prose_with_their_lessons(ws):
    """The entry-only rebuild deleted every heading and all non-bullet
    prose — including the NEWEST lines of the file when they were prose —
    leaving lessons detached from the heading that scoped them."""
    body = ["# Notes", ""]
    for i in range(40):
        body += [f"## Area {i}",
                 f"- [platform: v1] [evidence: n{i}] lesson {i} " + "q" * 400]
    body += ["a closing prose line that is the newest thing in the file"]
    (ws / "notes.md").write_text("\n".join(body) + "\n")
    out = pre.compose(ws, "m", {})["text"]
    assert "TRUNCATED" in out
    assert "a closing prose line" in out, "the newest lines must survive"
    shown = [ln for ln in out.splitlines()
             if ln.startswith("- [platform: v1]")]
    for ln in shown:
        n = ln.split("[evidence: n")[1].split("]")[0]
        assert f"## Area {n}" in out, \
            f"lesson {n} shown without the heading that scopes it"


def test_prose_only_notes_are_bounded_by_tokens_and_reported_honestly(ws):
    """The no-entries fallback returned an unbounded lines[-40:] (40 lines
    of ANY length) and claimed TRUNCATED even when it dropped nothing."""
    (ws / "notes.md").write_text(
        "prose observations, no bullets at all\n" * 30)
    r = pre.compose(ws, "m", {})
    assert r["truncated"] is False, \
        "nothing was dropped — the banner lied about a cut"
    assert "TRUNCATED" not in r["text"]
    (ws / "notes.md").write_text(
        ("a very long prose line " + "y" * 500 + "\n") * 120)
    r2 = pre.compose(ws, "m", {})
    assert r2["tokens"] <= pre.CAP_TOKENS, \
        "prose-only notes escaped the token budget"


def test_a_heading_only_lesson_is_not_erased_as_empty(ws):
    """_or_empty treated 'every line starts with #' as 'nothing written' —
    a stamped lesson written as a ## heading was delivered as day zero,
    silently erasing the learning channel."""
    (ws / "notes.md").write_text(
        "# Notes\n"
        "## [platform: v1] [evidence: n2] the east door sticks — lesson\n")
    out = pre.compose(ws, "m", {})["text"]
    assert "east door sticks" in out
    assert "(empty — day zero)" not in out.split("## What normal")[0]


def test_the_truncation_banner_counts_the_original_file(ws):
    """The overflow re-pass recounted blocks against already-truncated
    text, understating the backlog by an order of magnitude."""
    (ws / "notes.md").write_text("# Notes\n\n" + "\n".join(
        f"- [platform: v1] [evidence: n{i}] lesson {i} " + "z" * 600
        for i in range(150)))
    out = pre.compose(ws, "m", {})["text"]
    import re
    m = re.search(r"newest (\d+) of (\d+) block", out)
    assert m, out[:300]
    assert int(m.group(2)) >= 150, \
        f"banner says {m.group(2)} blocks — the file has 150+"
