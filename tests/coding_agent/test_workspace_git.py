"""Workspace-as-git (§10).

The property that matters is structural: the work tree is the agent's and
the history is not. Everything else here — day zero, the diff, the
regression revert — is downstream of that separation actually holding.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "scripts", "coding_agent"))
import workspace_git as wg  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    tree = tmp_path / "workspace"
    (tree / "skills").mkdir(parents=True)
    (tree / "scratch").mkdir()
    (tree / "notes.md").write_text("# Notes\n\n(empty — day zero)\n")
    gitdir = tmp_path / "logbook" / "workspace.git"
    wg.init(gitdir, tree)
    return gitdir, tree


def test_the_git_dir_is_not_inside_the_work_tree(ws):
    """The whole point: the agent can edit any file it likes and still
    cannot rewrite, re-tag, or amend its own history."""
    gitdir, tree = ws
    assert not str(gitdir).startswith(str(tree))
    assert not (tree / ".git").exists(), \
        "a .git inside the work tree would hand history to the agent"


def test_a_commit_records_what_the_agent_wrote(ws):
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n- [platform: v1] [evidence: n1-lap2] doors read best "
        "square-on from the standoff\n")
    r = wg.commit(gitdir, tree, "n1-lap2", "v1", bag="deck-x.mcap")
    assert r["files"] == 1 and not r["empty"]
    log = wg.git(gitdir, tree, "log", "--oneline").stdout
    assert "n1-lap2" in log


def test_day_zero_is_reproducible(ws):
    """The on-camera reset. If this is not exact, 'we wiped the workspace'
    is a story rather than a demonstration."""
    gitdir, tree = ws
    (tree / "notes.md").write_text("# Notes\n\n- [platform: v1] "
                                   "[evidence: n3] a whole week of learning\n")
    (tree / "skills" / "lap.py").write_text('"""x [platform: v1] '
                                            '[evidence: n2]"""\n')
    wg.commit(gitdir, tree, "n3-lap1", "v1")
    r = wg.day_zero(gitdir, tree, take="take-1")
    assert "a whole week" not in (tree / "notes.md").read_text()
    assert not (tree / "skills" / "lap.py").exists()
    # ...and the week it erased is still reachable BY NAME. A bare
    # reset --hard orphans it: the commits survive in the object store but
    # fall out of the log, so the week you just filmed becomes unfindable.
    assert r["tag"] == "take-1-end"
    log = wg.git(gitdir, tree, "log", "--oneline", "take-1-end").stdout
    assert "n3-lap1" in log
    assert "a whole week" in wg.git(gitdir, tree, "show",
                                    "take-1-end:notes.md").stdout


def test_unstamped_notes_are_quarantined_not_deleted(ws):
    """Refusing without data loss: an unstamped entry is MOVED to scratch.
    Dropping the agent's writing to enforce bookkeeping would be its own
    kind of dishonest, and it would teach the agent that notes evaporate."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- [platform: v1] [evidence: n1] a stamped lesson\n"
        "- an unstamped lesson that still cost something to learn\n")
    r = wg.lint_stamps(tree)
    assert r["quarantined"] == 1 and r["checked"] == 2
    kept = (tree / "notes.md").read_text()
    assert "a stamped lesson" in kept and "an unstamped lesson" not in kept
    q = list((tree / "scratch").glob("unstamped-*.md"))
    assert q and "an unstamped lesson" in q[0].read_text()


def test_multiline_entries_survive_the_lint(ws):
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- [platform: v1] [evidence: n1] a lesson\n"
        "  with a second line that carries the detail\n")
    r = wg.lint_stamps(tree)
    assert r["quarantined"] == 0
    assert "second line" in (tree / "notes.md").read_text()


def test_unstamped_skills_are_named_for_the_promoter(ws):
    """A skill written against one platform tag may be wrong against the
    next, so an unstamped skill is ineligible for graduation."""
    gitdir, tree = ws
    (tree / "skills" / "good.py").write_text(
        '"""Lap. [platform: v1] [evidence: n2-lap1]"""\n')
    (tree / "skills" / "bare.py").write_text('"""Lap."""\n')
    assert wg.skills_unstamped(tree) == ["bare.py"]


def test_an_empty_mission_still_reports_cleanly(ws):
    gitdir, tree = ws
    r = wg.commit(gitdir, tree, "n1-lap1", "v1")
    assert r["empty"] and r["files"] == 0 and r["commit"]


# ---- data loss: each of these destroyed the agent's memory -------


def test_an_unstamped_entry_that_is_a_substring_does_not_eat_the_stamped_one(ws):
    """The str.replace lint removed EVERY occurrence of the bad entry's
    text, so a short unstamped entry took a longer stamped one's words with
    it — and the deleted fragment appeared in no quarantine file. Gone from
    notes.md AND from scratch/, which is the worst outcome in the system."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- recheck the standoff\n"
        "- recheck the standoff before the door read [platform: v1] "
        "[evidence: n2-lap1]\n")
    r = wg.lint_stamps(tree)
    kept = (tree / "notes.md").read_text()
    assert r["quarantined"] == 1
    assert ("- recheck the standoff before the door read [platform: v1] "
            "[evidence: n2-lap1]" in kept), "the STAMPED entry must survive whole"
    q = list((tree / "scratch").glob("unstamped-*.md"))[0].read_text()
    assert "- recheck the standoff" in q, "and what was cut must be preserved"


def test_a_fenced_code_block_is_not_shredded(ws):
    """A pasted diff or snippet is part of its entry, not a pile of new
    unstamped ones."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- [platform: v1] [evidence: n2] the planner refuses like this:\n"
        "```\n"
        "- no route (goal_blocked)\n"
        "- explore toward it first\n"
        "```\n")
    r = wg.lint_stamps(tree)
    assert r["quarantined"] == 0, "the fence content is not entries"
    assert "no route (goal_blocked)" in (tree / "notes.md").read_text()


def test_an_entry_with_a_blank_line_is_removed_exactly_once(ws):
    """It used to be quarantined but not removed — duplicating content."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- an unstamped lesson\n"
        "\n"
        "  with a continuation after a blank line\n"
        "- [platform: v1] [evidence: n1] a stamped one\n")
    wg.lint_stamps(tree)
    kept = (tree / "notes.md").read_text()
    assert "an unstamped lesson" not in kept
    assert "with a continuation" not in kept
    assert kept.count("a stamped one") == 1


def test_the_harness_stamp_form_is_accepted(ws):
    """The reflection turn injects [mission: ...]; the brief says
    [evidence: ...]. Quarantining the agent's writing over which synonym
    the harness used would be pedantry with data loss attached."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n- [platform: v1] [mission: n2-lap3] a real lesson\n")
    assert wg.lint_stamps(tree)["quarantined"] == 0


# ---- a commit that did not happen must not be reported as one ----------------


def test_a_failed_commit_raises_instead_of_returning_the_old_head(ws):
    """Every git call was check=False, so a stale index.lock produced a
    plausible SHA (the PREVIOUS head) and the night was recorded as
    committed — then the next day-zero destroyed it."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n- [platform: v1] [evidence: n1] tonight's real lesson\n")
    (gitdir / "index.lock").write_text("")        # a killed watchdog
    try:
        with pytest.raises(wg.GitError) as e:
            wg.commit(gitdir, tree, "n1-lap1", "v1")
        assert "did not land" in str(e.value) or "commit" in str(e.value)
    finally:
        (gitdir / "index.lock").unlink(missing_ok=True)


def test_a_half_initialised_gitdir_is_refused_not_adopted(ws, tmp_path):
    """A HEAD with no reachable commit used to make init() return False and
    every mission report 'nothing to commit' forever."""
    broken = tmp_path / "broken.git"
    broken.mkdir()
    (broken / "HEAD").write_text("ref: refs/heads/main\n")
    with pytest.raises(wg.GitError):
        wg.init(broken, tmp_path / "workspace")


# ---- day zero must actually be zero -------------------------------------------


def test_day_zero_removes_ignored_files_and_nested_repos(ws):
    """`clean -fd` leaves ignored files and directories containing .git —
    so a .gitignore (or a git init) the agent wrote was a memory channel
    that survived the on-camera wipe AND the wiped-workspace ablation arm,
    while being invisible to the diff."""
    gitdir, tree = ws
    (tree / ".gitignore").write_text("secret_memory/\n")
    (tree / "secret_memory").mkdir()
    (tree / "secret_memory" / "everything.md").write_text("a week of learning")
    nested = tree / "skills" / "vendored"
    nested.mkdir(parents=True)
    (nested / ".git").mkdir()
    (nested / "note.txt").write_text("also survives")
    wg.commit(gitdir, tree, "n5-lap1", "v1")
    wg.day_zero(gitdir, tree, take="take-1")
    assert not (tree / "secret_memory").exists(), \
        "an ignored directory survived day zero"
    assert not nested.exists(), "a nested git repo survived day zero"
    assert not (tree / ".gitignore").exists()


def test_day_zero_refuses_a_take_name_that_cannot_be_tagged(ws):
    """An invalid refname made `git tag` fail silently and the reset ran
    anyway — the week became unreachable by every ref, and the returned
    dict claimed a tag that did not exist."""
    gitdir, tree = ws
    (tree / "notes.md").write_text("# Notes\n\n- [platform: v1] "
                                   "[evidence: n1] a week of work\n")
    wg.commit(gitdir, tree, "n1", "v1")
    for bad in ("take 2", "monday's take", "take~1", "retake:2"):
        with pytest.raises(wg.GitError):
            wg.day_zero(gitdir, tree, take=bad)
    assert "a week of work" in (tree / "notes.md").read_text(), \
        "a refused reset must not have reset anything"


def test_day_zero_refuses_to_reuse_a_take_name(ws):
    """-f force-moved the earlier take's end tag off its own commits."""
    gitdir, tree = ws
    (tree / "notes.md").write_text("# Notes\n\n- [platform: v1] "
                                   "[evidence: n1] take one\n")
    wg.commit(gitdir, tree, "n1", "v1")
    wg.day_zero(gitdir, tree, take="take-1")
    (tree / "notes.md").write_text("# Notes\n\n- [platform: v1] "
                                   "[evidence: n2] take two\n")
    wg.commit(gitdir, tree, "n2", "v1")
    with pytest.raises(wg.GitError):
        wg.day_zero(gitdir, tree, take="take-1")
    assert "take one" in wg.git(gitdir, tree, "show",
                                "take-1-end:notes.md").stdout


def test_both_halves_of_the_stamp_are_required(ws):
    """The contract is [platform:] AND [evidence:]/[mission:]. Relaxing the
    regex to accept either half alone used to leave every test green — the
    evidence pointer is what makes a lesson auditable back to a bag."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- [platform: v1] a lesson with no evidence pointer\n"
        "- [evidence: n2-lap1] a lesson with no platform tag\n"
        "- [platform: v1] [evidence: n2-lap1] a properly stamped lesson\n")
    r = wg.lint_stamps(tree)
    assert r["quarantined"] == 2, "both half-stamped entries must be caught"
    kept = (tree / "notes.md").read_text()
    assert "properly stamped" in kept
    assert "no evidence pointer" not in kept
    assert "no platform tag" not in kept


def test_the_clean_pathspec_is_absolute_in_source(ws, tmp_path, monkeypatch):
    """git() pins cwd=tree, so a behavioural CWD test cannot fail. The property that
    holds the line is textual: every clean call passes an ABSOLUTE
    pathspec, so it stays correct even if git()'s cwd pinning is ever
    removed. The behavioural half still runs as a smoke check."""
    import inspect
    src = inspect.getsource(wg.day_zero)
    assert 'Path(tree).resolve()' in src, \
        "the clean pathspec is no longer forced absolute"
    gitdir, tree = ws
    (tree / "junk.txt").write_text("untracked")
    monkeypatch.chdir(tmp_path)
    wg.commit(gitdir, tree, "n1", "v1")
    wg.day_zero(gitdir, tree, take="take-cwd")
    assert not (tree / "junk.txt").exists()


# ---- fences, headings, the reset's blind spots ---------------------------------


def test_a_fence_quoted_inside_a_fence_does_not_split_the_entry(ws):
    """The boolean toggle ended a block at any fence-LOOKING line, so a
    snippet quoting a fence cut a stamped entry's middle out to scratch."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- [platform: v1] [evidence: n2] markdown lessons render like:\n"
        "````\n"
        "```\n"
        "- this inner bullet is DISPLAY, not an entry\n"
        "```\n"
        "````\n"
        "  and that is the whole lesson\n")
    r = wg.lint_stamps(tree)
    assert r["quarantined"] == 0, r
    assert "inner bullet is DISPLAY" in (tree / "notes.md").read_text()


def test_an_unclosed_fence_does_not_swallow_the_rest_of_the_file(ws):
    """fenced=True to EOF made everything after one stray fence line one
    opaque 'entry' — a single stamp anywhere marked ALL of it stamped."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- [platform: v1] [evidence: n1] a stamped lesson\n"
        "```\n"
        "- an unstamped lesson hiding behind a stray fence\n")
    r = wg.lint_stamps(tree)
    assert r["quarantined"] == 1, "the stray fence must not shield it"
    assert "hiding behind" not in (tree / "notes.md").read_text()


def test_an_indented_hash_comment_stays_inside_its_entry(ws):
    """Any '#' line tore the entry in half: the head quarantined, the body
    orphaned outside every span and never checked again."""
    gitdir, tree = ws
    (tree / "notes.md").write_text(
        "# Notes\n\n"
        "- an unstamped lesson\n"
        "  # with an indented comment line\n"
        "  and a body under it\n")
    wg.lint_stamps(tree)
    kept = (tree / "notes.md").read_text()
    assert "indented comment" not in kept and "body under it" not in kept
    q = list((tree / "scratch").glob("unstamped-*.md"))[0].read_text()
    assert "body under it" in q, "the WHOLE entry moves together"


def test_day_zero_refuses_a_dirty_tree(ws):
    """A tag preserves COMMITS: tagging HEAD over a dirty tree 'preserved'
    yesterday while the reset destroyed tonight's uncommitted writing —
    and the dict claimed it was saved."""
    gitdir, tree = ws
    wg.commit(gitdir, tree, "n1", "v1")
    (tree / "notes.md").write_text("# Notes\n\n- tonight's UNCOMMITTED work\n")
    with pytest.raises(wg.GitError, match="uncommitted"):
        wg.day_zero(gitdir, tree, take="take-9")
    assert "UNCOMMITTED work" in (tree / "notes.md").read_text()
    # ...and the refused take name is not burned
    assert wg.git(gitdir, tree, "rev-parse", "--verify", "-q",
                  "take-9-end", check=False).returncode != 0


def test_a_dotgit_at_the_workspace_root_does_not_survive_day_zero(ws):
    """git clean never removes the work tree's own top-level .git — a
    `git init` the agent ran at the ROOT was a memory channel through the
    reset and the ablation arm alike."""
    import subprocess
    gitdir, tree = ws
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    (tree / ".git" / "smuggled.txt").write_text("a week of memory")
    wg.commit(gitdir, tree, "n1", "v1")
    wg.day_zero(gitdir, tree, take="take-root")
    assert not (tree / ".git").exists(), "the rogue repo survived the wipe"


def test_a_failed_commit_is_detected_by_head_comparison(ws, monkeypatch):
    """An earlier test passed on git's own error text (index.lock), never
    reaching the HEAD-comparison branch. Drive THAT branch: commit 'runs'
    but lands nothing."""
    gitdir, tree = ws
    (tree / "notes.md").write_text("# Notes\n\n- [platform: v1] "
                                   "[evidence: n1] a lesson\n")
    real = wg.git

    def fake(gd, tr, *args, check=True):
        if args and args[0] == "commit":
            import subprocess as sp
            return sp.CompletedProcess(args, 0, stdout="", stderr="")
        return real(gd, tr, *args, check=check)

    monkeypatch.setattr(wg, "git", fake)
    with pytest.raises(wg.GitError, match="did not land"):
        wg.commit(gitdir, tree, "n1", "v1")


def test_init_refuses_a_repo_without_day0(tmp_path):
    """Commits but no day0 tag: day_zero would have nothing to reset to."""
    import subprocess
    gitdir = tmp_path / "g.git"
    tree = tmp_path / "workspace"
    tree.mkdir()
    subprocess.run(["git", "init", "--bare", "-q", str(gitdir)], check=True)
    wg.git(gitdir, tree, "config", "user.name", "x")
    wg.git(gitdir, tree, "config", "user.email", "x@x")
    wg.git(gitdir, tree, "commit", "-q", "--allow-empty", "-m", "not day0")
    with pytest.raises(wg.GitError, match="day0"):
        wg.init(gitdir, tree)
