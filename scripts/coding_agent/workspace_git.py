"""The workspace as a git repo the agent cannot rewrite.

The work tree is `workspace/` and the git dir lives outside it
(run_agent.workspace_gitdir) — deliberately apart. The agent edits files;
the watchdog (the harness) owns history. That separation is what makes
three claims true by construction rather than by good behaviour: day zero
is reproducible, "what did it learn in its last task" is a diff, and a bad
task can be reverted with the history intact.

TWO RULES (breaking either loses data):

1. **Never edit the agent's files by string replacement.** An unstamped
   entry that happens to be a substring of a stamped one takes the other
   entry's words with it, and the deleted fragment lands in no
   quarantine file. Edits here work on LINE SPANS of the original text,
   so what is cut is exactly what is preserved.
2. **Never report a commit you did not verify.** With `check=False` on
   every git call, a stale `index.lock` produces a plausible SHA (the
   PREVIOUS head), the task is recorded as committed, and the next
   day-zero reset destroys it. Commits are verified by comparing HEAD.
"""
from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

#: The stamp the workspace templates ask for (refs/workspace_template/).
#: `evidence` and `mission` are both accepted: the templates say "evidence",
#: the commit message names the task "mission", and quarantining an agent's
#: writing over which synonym it used would be pedantry with data loss
#: attached.
STAMP = re.compile(r"\[platform:\s*\S+\]\s*\[(?:evidence|mission):\s*\S+",
                   re.I)
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


class GitError(RuntimeError):
    """A git operation failed. Callers must not treat this as success."""


#: The harness runs git as the operator over a tree the jailed agent writes: no hook,
#: no fsmonitor, and no descent into a repository planted in the tree, whose own config would run
#: as the operator. `-c` values reach the child gits too.
HARDEN = ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
          "-c", "diff.ignoreSubmodules=all")


def git(gitdir: Path, tree: Path, *args: str, check: bool = True):
    r = subprocess.run(
        ["git", *HARDEN, f"--git-dir={gitdir}", f"--work-tree={tree}", *args],
        capture_output=True, text=True, cwd=str(tree))
    if check and r.returncode != 0:
        raise GitError(f"git {' '.join(args[:2])}: {r.stderr.strip()[:300]}")
    return r


def head(gitdir: Path, tree: Path) -> str | None:
    r = git(gitdir, tree, "rev-parse", "HEAD", check=False)
    return r.stdout.strip() if r.returncode == 0 else None


def init(gitdir: Path, tree: Path) -> bool:
    """Init on first use and tag day0. Raises if the gitdir is unusable —
    a half-initialised repo would make every task report 'nothing to
    commit' forever."""
    if (gitdir / "HEAD").exists():
        if head(gitdir, tree) is None:
            raise GitError(
                f"{gitdir} has a HEAD but no reachable commit — a partial "
                "init or a restored logbook. Move it aside; do not run a "
                "night against a repo that cannot record it.")
        if git(gitdir, tree, "rev-parse", "--verify", "-q", "refs/tags/day0^{commit}",
               check=False).returncode != 0:
            raise GitError(
                f"{gitdir} has commits but no day0 tag — day_zero would "
                "have nothing to reset to. Tag the intended baseline "
                "day0 by hand, or move the repo aside.")
        return False
    gitdir.parent.mkdir(parents=True, exist_ok=True)
    tree.mkdir(parents=True, exist_ok=True)
    _init_bare(gitdir, tree)
    git(gitdir, tree, "add", "-A", check=False)
    git(gitdir, tree, "commit", "-q", "--allow-empty", "-m",
        "day zero: the workspace as the agent found it")
    git(gitdir, tree, "tag", "-f", "day0")
    return True


def _init_bare(gitdir: Path, tree: Path) -> None:
    subprocess.run(["git", *HARDEN, "init", "--bare", "-q", str(gitdir)], check=True)
    git(gitdir, tree, "config", "user.name", "capra-watchdog")
    git(gitdir, tree, "config", "user.email", "watchdog@capra.local")
    # a reflog on the bare repo is the safety net under every reset
    git(gitdir, tree, "config", "core.logAllRefUpdates", "true")


#: what adopt() carries over: history as data. Everything else in a gitdir can make git run a
#: program (config, hooks, info/attributes, commondir, worktrees, objects/info/alternates).
_ADOPT = (
    re.compile(r"objects/[0-9a-f]{2}/[0-9a-f]{38}(?:[0-9a-f]{24})?"),
    re.compile(r"objects/pack/pack-[0-9a-f]+\.(?:pack|idx|rev|mtimes|keep)"),
    re.compile(r"refs/.+"),
    re.compile(r"logs/(?:HEAD|refs/.+)"),
    re.compile(r"packed-refs"),
)
_HEAD = re.compile(r"(?:ref: refs/heads/[^\s]+|[0-9a-f]{40}(?:[0-9a-f]{24})?)\n?")


def adopt(old: Path, new: Path, tree: Path) -> Path:
    """Move a workspace's history out of a directory another user could write.

    A fresh bare repo at `new` receives the old gitdir's objects, refs, reflogs and HEAD as plain
    files; git never runs inside `old` and nothing that executes comes along. A symlink or any
    other non-regular file among them means the old gitdir was tampered with: refused, for a
    person to inspect. The result is fsck'd and must carry day0. `old` is renamed aside, never
    deleted; returns where it went."""
    import shutil

    if new.exists():
        raise GitError(f"{new} already exists — refusing to adopt {old} over it")
    if old.is_symlink():
        raise GitError(f"{old} is a symlink — it was tampered with; inspect it by hand")
    head_txt = (old / "HEAD").read_text() if (old / "HEAD").is_file() else ""
    if (old / "HEAD").is_symlink() or not _HEAD.fullmatch(head_txt):
        raise GitError(f"{old}/HEAD is not a plain ref — inspect {old} by hand")
    take: list[Path] = []
    for top in ("objects", "refs", "logs", "packed-refs"):
        base = old / top
        if not base.exists() and not base.is_symlink():
            continue
        for p in [base, *(sorted(base.rglob("*")) if base.is_dir() else [])]:
            if p.is_symlink():
                raise GitError(f"{p} is a symlink — {old} was tampered with; inspect it")
            if p.is_dir():
                continue
            if not any(rx.fullmatch(p.relative_to(old).as_posix()) for rx in _ADOPT):
                continue
            if not p.is_file():
                raise GitError(f"{p} is not a regular file — {old} was tampered with; inspect it")
            take.append(p)
    tmp = new.with_name(new.name + ".adopting")
    if tmp.exists():
        shutil.rmtree(tmp)
    _init_bare(tmp, tree)
    for p in take:
        dst = tmp / p.relative_to(old)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
    (tmp / "HEAD").write_text(head_txt if head_txt.endswith("\n") else head_txt + "\n")
    fsck = git(tmp, tree, "fsck", "--no-dangling", "--no-progress", check=False)
    if fsck.returncode != 0:
        raise GitError(f"the adopted history does not fsck: {fsck.stderr.strip()[:300]}")
    init(tmp, tree)  # raises unless HEAD resolves and day0 is tagged
    tmp.rename(new)
    aside = old.with_name(f"{old.name}.moved-{time.strftime('%Y%m%d-%H%M%S')}")
    old.rename(aside)
    return aside


# ---- entry parsing (line spans, fence-aware) --------------------------------


#: a heading ends an entry only when UNINDENTED and markdown-shaped —
#: otherwise an indented `# comment` inside an entry tears the entry in
#: half, quarantining its head and orphaning its body outside every span
HEADING = re.compile(r"^#{1,6}\s")


def _fence_spans(lines: list[str]) -> set[int]:
    """Line indexes inside fenced code blocks, CommonMark-ish.

    A close fence must use the SAME character as its opener with at least
    its length — a single boolean toggle would end a block at any
    fence-LOOKING line, so a snippet quoting a fence would split its own
    entry and the lint would cut a stamped entry's middle out to scratch.
    An UNCLOSED fence is treated as literal text (the opener rescinded),
    not as "the rest of the file is one opaque entry" — which would bypass
    the stamp lint for everything after one stray fence line."""
    inside: set[int] = set()
    opener: tuple[str, int, int] | None = None    # (char, len, open_line)
    pending: set[int] = set()
    for i, ln in enumerate(lines):
        m = FENCE.match(ln)
        mark = m.group(1) if m else None
        if opener is None:
            if mark:
                opener = (mark[0], len(mark), i)
                pending = {i}
        else:
            pending.add(i)
            if mark and mark[0] == opener[0] and len(mark) >= opener[1]:
                inside |= pending
                opener, pending = None, set()
    # unclosed: the pending lines are NOT protected
    return inside


def entry_spans(text: str) -> list[tuple[int, int]]:
    """[(start, end)) line spans of top-level entries.

    An entry is a `- ` bullet and the lines under it, up to the next
    top-level bullet or unindented heading. Fenced code blocks are OPAQUE:
    a pasted diff or a snippet full of `- ` lines is part of its entry,
    not a pile of new ones."""
    lines = text.splitlines()
    fenced = _fence_spans(lines)
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, ln in enumerate(lines):
        if i in fenced:
            continue
        if ln.startswith("- "):
            if start is not None:
                spans.append((start, i))
            start = i
        elif HEADING.match(ln) and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(lines)))
    return spans


def entries(text: str) -> list[str]:
    lines = text.splitlines()
    return ["\n".join(lines[a:b]).rstrip() for a, b in entry_spans(text)]


def lint_stamps(tree: Path) -> dict:
    """Quarantine unstamped entries to scratch. Returns a report.

    Refuses WITHOUT DATA LOSS: the entry is moved, never dropped, and what
    is written to the quarantine is byte-identical to what was cut, because
    both come from the same line span.
    """
    moved: list[str] = []
    checked = 0
    for name in ("notes.md", "normal.md"):
        f = tree / name
        if not f.exists():
            continue
        text = f.read_text()
        lines = text.splitlines(keepends=True)
        spans = entry_spans(text)
        checked += len(spans)
        bad = [(a, b) for a, b in spans
               if not STAMP.search("".join(lines[a:b]))]
        if not bad:
            continue
        drop = {i for a, b in bad for i in range(a, b)}
        cut = ["".join(lines[a:b]).rstrip() for a, b in bad]
        keep = "".join(ln for i, ln in enumerate(lines) if i not in drop)
        # NEVER OVERWRITABLE: a span-derived name collides whenever two
        # lints cut the same line numbers in the same second, silently
        # replacing the earlier quarantine. uuid + an exists-bump makes
        # losing a quarantine impossible.
        import uuid
        base = (f"unstamped-{name.split('.')[0]}-"
                f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}")
        q = tree / "scratch" / f"{base}.md"
        n = 0
        while q.exists():
            n += 1
            q = tree / "scratch" / f"{base}-{n}.md"
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text("# quarantined: no [platform:]/[evidence:] stamp\n"
                     "# nothing was deleted — stamp these and move them back\n\n"
                     + "\n\n".join(cut) + "\n")
        f.write_text(keep)
        moved.extend(cut)
    return {"checked": checked, "quarantined": len(moved),
            "detail": [m.splitlines()[0][:80] for m in moved if m.splitlines()]}


def skills_unstamped(tree: Path) -> list[str]:
    """Skills whose docstring carries no stamp — ineligible for graduation:
    a skill written against one platform tag may be wrong against the next."""
    out = []
    for p in sorted((tree / "skills").glob("*.py")):
        try:
            head_txt = p.read_text(errors="replace")[:900]
        except OSError:
            out.append(p.name)
            continue
        if not STAMP.search(head_txt):
            out.append(p.name)
    return out


# ---- history ----------------------------------------------------------------


def commit(gitdir: Path, tree: Path, mission_id: str, tag: str,
           bag: str = "", session: str = "") -> dict:
    """Commit whatever the agent wrote, and PROVE it landed.

    Raises GitError rather than returning a plausible-looking SHA: a
    reported-but-absent commit is how a task's writing gets destroyed by
    the next reset.
    """
    lint = lint_stamps(tree)
    before = head(gitdir, tree)
    git(gitdir, tree, "add", "-A")
    st = git(gitdir, tree, "status", "--porcelain").stdout
    if not st.strip():
        return {"commit": before, "files": 0, "stamps": lint, "empty": True}
    msg = (f"mission {mission_id}\n\nplatform: {tag}\n"
           f"bag: {bag or '-'}\nsession: {session or '-'}\n")
    r = git(gitdir, tree, "commit", "-q", "-m", msg, check=False)
    after = head(gitdir, tree)
    if after is None or after == before:
        raise GitError(
            "the commit did not land "
            f"(git said: {r.stderr.strip()[:200] or 'nothing'}). Refusing to "
            "report a commit that does not exist — a later reset would "
            "destroy this mission's writing believing it was saved.")
    return {"commit": after[:7], "files": len(st.strip().splitlines()),
            "stamps": lint, "empty": False}


def day_zero(gitdir: Path, tree: Path, take: str = "") -> dict:
    """The reset: back to the tagged empty workspace.

    TAGS FIRST, AND VERIFIES THE TAG. A bare reset orphans everything the
    agent learned — the commits survive in the object store but fall out
    of the log, so the history since day zero becomes unreachable by name.
    Every reset is a named take whose end state keeps a tag, and the
    reset does not run unless that tag verifiably points at the head it
    claims to preserve.

    CLEANS FOR REAL. `clean -fd` leaves ignored files and nested git
    repos, so a `.gitignore` (or a `git init`) the agent wrote would be a
    memory channel that survives the wipe. `-ffdx` removes both.
    """
    n = take or time.strftime("take-%Y%m%d-%H%M%S")
    name = f"{n}-end"
    chk = git(gitdir, tree, "check-ref-format", "--normalize",
              f"refs/tags/{name}", check=False)
    if chk.returncode != 0:
        raise GitError(
            f"take name {n!r} is not a valid git ref — refusing to reset, "
            "because the tag that preserves this take would fail silently "
            "and the week would become unreachable. Use letters, digits, "
            "dashes.")
    cur = head(gitdir, tree)
    if cur is None:
        raise GitError("no HEAD — nothing to preserve or reset")
    # A tag preserves COMMITS. Tagging HEAD over a dirty tree "preserves"
    # the last commit while the reset destroys the uncommitted writing —
    # and the returned dict would claim it was saved.
    dirty = git(gitdir, tree, "status", "--porcelain",
                check=False).stdout.strip()
    if dirty:
        raise GitError(
            "the workspace has uncommitted changes:\n" + dirty[:500]
            + "\ncommit the workspace (workspace_git.commit) before resetting "
            "it — a tag cannot preserve what was never committed.")
    if git(gitdir, tree, "rev-parse", "--verify", "-q", name,
           check=False).returncode == 0:
        raise GitError(
            f"tag {name} already exists — pick a new take name rather than "
            "force-moving it off the take it already preserves.")
    git(gitdir, tree, "tag", name)
    try:
        got = git(gitdir, tree, "rev-parse", "--verify", "-q",
                  f"{name}^{{commit}}", check=False).stdout.strip()
        if got != cur:
            raise GitError(f"tag {name} does not point at HEAD — refusing "
                           "to reset")
        git(gitdir, tree, "reset", "--hard", "refs/tags/day0")
        # PATHSPEC IS ABSOLUTE AND EXPLICIT. `git clean` resolves a
        # relative pathspec against the process CWD, so what the reset
        # erases would depend on where the watchdog was started from.
        git(gitdir, tree, "clean", "-ffdxq", "--", str(Path(tree).resolve()))
        # `git clean` never removes the work tree's own top-level.git,
        # however many -f's — so a `git init` the agent ran at the ROOT would
        # be a memory channel through the reset. Remove it explicitly, then
        # re-clean what it was hiding.
        rogue = Path(tree) / ".git"
        if rogue.exists():
            import shutil
            shutil.rmtree(rogue, ignore_errors=True)
            git(gitdir, tree, "clean", "-ffdxq", "--",
                str(Path(tree).resolve()))
        left = git(gitdir, tree, "status", "--porcelain", "--ignored",
                   check=False).stdout.strip()
        if left:
            raise GitError("day zero left content behind:\n" + left[:500])
    except Exception:
        # a failed reset must not burn the take name forever
        git(gitdir, tree, "tag", "-d", name, check=False)
        raise
    return {"take": n, "preserved_head": cur[:7], "tag": name}


def diff_since(gitdir: Path, tree: Path, ref: str) -> str:
    return git(gitdir, tree, "diff", "--stat", ref, "--", check=False).stdout
