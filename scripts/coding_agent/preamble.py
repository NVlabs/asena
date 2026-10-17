"""The session preamble — the READ side of the learning loop.

TELLING an agent to read its notes does nothing, while state the harness
CARRIES into the prompt works (measured: a pull-side memory tool got 4 calls
in 100 questions). So the agent is not asked to go read its notes. They are
put in front of it, every task, in a fixed order that also happens to be
prompt-cache friendly.

Nothing here summarises the agent's own writing. Compression is the
reflection's job — a watchdog that altered notes would be injecting
unfrozen prose into the learning channel and calling it the agent's.

TRUNCATION RULES (each clause guards against a real failure):
  * cut on BLOCK boundaries — an entry, or a run of headings/prose —
    walking newest-first, so a lesson never loses the stamp on its first
    line and a heading is never separated from nothing (a cut on entries
    alone deletes every heading and all prose, including the newest lines
    in the file);
  * one oversized block is CLIPPED (stamp line kept, token-bounded head,
    an explicit "[clipped]" marker) — kept whole, it defeats the cap
    entirely and wedges every later task at ~700k tokens;
  * the banner counts the ORIGINAL file's blocks, and `truncated` is True
    only when something was actually dropped or clipped;
  * compose() guarantees the TOTAL is under CAP_TOKENS, shedding notes
    first and never the task text.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:          # direct-script use
    sys.path.insert(0, str(_HERE))
# top-level, not inside the overflow branch: a sibling import that runs
# only on the truncation path goes untried until the notes get big, and
# then fails there
import workspace_git  # noqa: E402

#: total budget for the composed preamble
CAP_TOKENS = 8000
#: the notes tail is the biggest slice; the rest is bounded below it
NOTES_TOKENS = 5000
SKILLS_TOKENS = 1500
NORMAL_TOKENS = 1000


def _est(text: str) -> int:
    """The repo's own estimator (tiktoken when present, char fallback) so
    the budget here means the same thing it means everywhere else."""
    from asena.utils.helpers import estimate_message_tokens
    return estimate_message_tokens({"role": "user", "content": text})


def _blocks(text: str) -> list[str]:
    """The file as an ordered list of BLOCKS: each entry span is one block,
    and each contiguous run of non-span lines (headings, prose, anything
    the entry parser does not claim) is one block. Every line belongs to
    exactly one block, so nothing can be silently dropped by not matching
    the entry shape."""
    lines = text.splitlines()
    spans = workspace_git.entry_spans(text)
    in_span = {i for a, b in spans for i in range(a, b)}
    out: list[str] = []
    cur: list[str] = []
    i = 0
    starts = {a: b for a, b in spans}
    while i < len(lines):
        if i in starts:
            if cur:
                out.append("\n".join(cur))
                cur = []
            out.append("\n".join(lines[i:starts[i]]))
            i = starts[i]
        else:
            if lines[i].strip() or cur:
                cur.append(lines[i])
            i += 1
        # close a prose run at a span boundary
        if i in in_span and cur:
            out.append("\n".join(cur))
            cur = []
    if cur:
        out.append("\n".join(cur))
    return [b.rstrip() for b in out if b.strip()]


def _clip(block: str, budget: int, what: str) -> str:
    """Token-bounded HEAD of one oversized block. The first line stays —
    for an entry that is the [platform:][evidence:] stamp."""
    lines = block.splitlines()
    keep = [lines[0]]
    for ln in lines[1:]:
        trial = "\n".join([*keep, ln])
        if _est(trial) > budget:
            break
        keep.append(ln)
    # even the first line can be oversized (one 700k-token "line" wedges
    # every task): bound it by characters as a last resort
    if _est(keep[0]) > budget:
        keep = [keep[0][: max(200, budget * 3)] + " …"]
    dropped = len(lines) - len(keep)
    return "\n".join(keep) + f"\n[{what} entry CLIPPED here — {dropped} more " \
                             "line(s) in the file; compact it in tonight's " \
                             "reflection]"


def _tail_to_budget(text: str, budget: int,
                    what: str = "NOTES") -> tuple[str, bool]:
    """Keep the NEWEST whole blocks that fit; clip rather than drop when a
    single block is itself over budget. Returns (text, truncated) where
    truncated is True only if something was dropped or clipped."""
    if _est(text) <= budget:
        return text, False
    blocks = _blocks(text)
    if not blocks:
        return "", False
    kept: list[str] = []
    for j, blk in enumerate(reversed(blocks)):
        trial = "\n".join([blk, *kept])
        if _est(trial) > budget:
            if not kept:
                # the newest block ALONE is over budget: clip it — but to
                # half the budget when older blocks exist, so one runaway
                # entry cannot evict every other lesson (at the full budget
                # it would wipe them all AND still blow the cap)
                room = budget if j == len(blocks) - 1 else budget // 2
                kept = [_clip(blk, room, what)]
                continue
            break
        kept.insert(0, blk)
    banner = (f"[{what} TRUNCATED: showing the newest {len(kept)} of "
              f"{len(blocks)} block(s) — compact this file in tonight's "
              "reflection]")
    body = "\n".join(kept)
    # the banner itself must not push us over
    while _est(banner + "\n" + body) > budget and len(kept) > 1:
        kept.pop(0)
        body = "\n".join(kept)
    return banner + "\n" + body, True


def skills_index(workspace: Path, budget: int = SKILLS_TOKENS) -> str:
    """One line per skill: name, first docstring line, hash. The agent gets
    to KNOW what it has without reading every file. Newest first, so what
    the budget hides really is the oldest (an alphabetical order would hide
    the z-named skills and CALL them oldest)."""
    import ast
    import hashlib
    skills = sorted((workspace / "skills").glob("*.py"),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    if not skills:
        return "skills: none yet"
    total = len(skills)
    lines = []
    for p in skills:
        try:
            src = p.read_text(errors="replace")
        except OSError as exc:
            lines.append(f"  {p.name} — UNREADABLE ({exc.__class__.__name__})")
            continue
        try:
            doc = (ast.get_docstring(ast.parse(src)) or "").splitlines()
            first = doc[0] if doc else "(no docstring)"
        except SyntaxError:
            first = "(does not parse — fix or delete)"
        sha = hashlib.sha256(src.encode()).hexdigest()[:8]
        lines.append(f"  {p.name} @{sha} — {first[:88]}")
    out = "skills you have written (newest first):\n" + "\n".join(lines)
    while _est(out) > budget and len(lines) > 1:
        lines.pop()
        out = (f"skills you have written (newest {len(lines)} of {total}; "
               "the oldest are hidden):\n" + "\n".join(lines))
    return out


def compose(workspace: Path, mission_text: str, mechanical: dict) -> dict:
    """Return {text, tokens, truncated}. Fixed order, cache-friendly, and
    the TOTAL is guaranteed under CAP_TOKENS — notes are shed first, the
    task text never."""
    notes_raw = ((workspace / "notes.md").read_text()
                 if (workspace / "notes.md").exists() else "")
    normal_raw = ((workspace / "normal.md").read_text()
                  if (workspace / "normal.md").exists() else "")
    notes_txt, t_notes = _tail_to_budget(notes_raw, NOTES_TOKENS, "NOTES")
    normal_txt, t_normal = _tail_to_budget(normal_raw, NORMAL_TOKENS,
                                           "NORMAL")
    truncated = t_notes or t_normal

    def _or_empty(text: str, name: str) -> str:
        """Empty means "the agent has written nothing here yet": the file
        equals the shipped template (whitespace-normalised), or nothing is
        left after removing the template's own title heading. The agent's
        OWN headings are content — a stamped lesson written as a '##' line
        must never be delivered as "(empty — day zero)", which would
        silently erase the whole learning channel."""
        tpl = _HERE.parents[1] / "refs/workspace_template" / name

        def norm(t: str) -> str:
            return " ".join(t.split())

        body = norm(text)
        if not body:
            return "(empty — day zero)"
        if tpl.exists():
            tpl_text = tpl.read_text()
            if body == norm(tpl_text) or not norm(text.replace(tpl_text, "")):
                return "(empty — day zero)"
            title = tpl_text.splitlines()[0].strip().lower()
            rest = [ln for ln in text.splitlines()
                    if ln.strip() and ln.strip().lower() != title]
            if not rest:
                return "(empty — day zero)"
        return text.strip()

    mech = "\n".join(f"{k}: {v}" for k, v in mechanical.items()
                     if v is not None)
    parts = [
        "## Tonight\n" + mech,
        "## Your notes\n" + _or_empty(notes_txt, "notes.md"),
        "## " + skills_index(workspace),
        "## What normal looks like here\n" + _or_empty(normal_txt,
                                                       "normal.md"),
        "## Your mission\n" + mission_text.strip(),
    ]
    text = "\n\n".join(parts)
    total = _est(text)
    if total > CAP_TOKENS:
        # shed from the ORIGINAL notes with a tighter budget (a re-pass
        # over already-truncated text would understate the banner's counts
        # and could not go lower than the first pass did)
        tighter = max(400, NOTES_TOKENS - (total - CAP_TOKENS))
        notes_txt, _ = _tail_to_budget(notes_raw, tighter, "NOTES")
        truncated = True
        parts[1] = "## Your notes\n" + _or_empty(notes_txt, "notes.md")
        text = "\n\n".join(parts)
        total = _est(text)
    return {"text": text, "tokens": total, "truncated": truncated}
