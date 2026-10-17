"""deploy_check — the identity question, not the correctness question.

Three copies of every file drift independently: the Mac's repo, the
Thor's rsynced checkout (no .git to interrogate — the sync stamp is the
only record), and the jail's root-staged copy. Once the third
was a day stale, carrying a coordinate frame that a later fix had
corrected, while the whole suite stayed green because it read the first.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "scripts", "g1"))
import deploy_check as dc  # noqa: E402

HEAD = "a" * 40
OLD = "b" * 40


def _stub(monkeypatch, stamp: dict | None, *, rev_count="3"):
    """Fake the two shell surfaces: ssh (the stamp) and git (rev-list)."""
    def fake(cmd, timeout=30.0):
        if cmd[0] == "ssh":
            if stamp is None:
                return 255, "", "ssh: connect to host: timed out"
            return 0, json.dumps(stamp), ""
        if cmd[:2] == ["git", "rev-list"]:
            return 0, rev_count, ""
        return 0, "", ""
    monkeypatch.setattr(dc, "_sh", fake)


def test_a_matching_stamp_is_clean(monkeypatch):
    _stub(monkeypatch, {"commit": HEAD, "dirty": False,
                        "synced_at": "2026-08-30T12:00:00Z"})
    ok, why = dc.check_sync("h", "/r", HEAD, dirty=False)
    assert ok, why


def test_a_behind_robot_says_HOW_far_behind(monkeypatch):
    """'Behind' is a reflex; 'seven commits behind' is a conversation
    about what else went out untested."""
    _stub(monkeypatch, {"commit": OLD, "dirty": False}, rev_count="7")
    ok, why = dc.check_sync("h", "/r", HEAD, dirty=False)
    assert not ok
    assert "7 commit(s) behind" in why and OLD[:12] in why
    assert "groot-sync-all" in why, "say what to do about it"


def test_a_robot_synced_from_a_dirty_tree_is_drift(monkeypatch):
    """It matches the commit AND matches no commit: what is on the robot
    included uncommitted work, so it cannot be reproduced."""
    _stub(monkeypatch, {"commit": HEAD, "dirty": True,
                        "synced_at": "2026-08-30T12:00:00Z"})
    ok, why = dc.check_sync("h", "/r", HEAD, dirty=False)
    assert not ok and "DIRTY" in why


def test_uncommitted_local_changes_are_drift_even_when_the_sha_matches(
        monkeypatch):
    """The exact state after editing and running the tests but not
    syncing — the robot is a commit you are no longer running."""
    _stub(monkeypatch, {"commit": HEAD, "dirty": False})
    ok, why = dc.check_sync("h", "/r", HEAD, dirty=True)
    assert not ok and "NOT on it" in why


def test_an_unreachable_robot_reports_once_not_three_times(monkeypatch,
                                                           capsys):
    """Printing 'ssh failed' under sync, running, guard AND mode reads as four
    independent findings when it is one cable."""
    _stub(monkeypatch, None)
    monkeypatch.setattr(dc, "local_head", lambda repo=".": (HEAD, False))
    monkeypatch.setattr(sys, "argv", ["deploy_check.py"])
    code = dc.main()
    out = capsys.readouterr().out
    assert code == 1
    assert out.count("DRIFT") == 1, out
    assert "cannot read the sync stamp" in out


def test_nothing_running_is_not_a_failure(monkeypatch):
    """The stack is down between sessions by design; calling that drift
    would cry wolf on every idle robot."""
    monkeypatch.setattr(dc, "_sh",
                        lambda cmd, timeout=30.0: (0, "1000\n---\n", ""))
    ok, why = dc.check_running("h", "/r")
    assert ok and "nothing is holding stale code" in why


def test_a_process_older_than_the_sync_is_still_running_old_code(
        monkeypatch):
    """A synced file that no process re-read is not deployed. This is the
    step that makes `groot-sync-all` + 'looks fine' a lie."""
    monkeypatch.setattr(
        dc, "_sh", lambda cmd, timeout=30.0:
        (0, "2000\n---\n"
            "1500|/x/python -u stack_supervisor.py --port 5564\n"
            "2500|/y/python -u -m asena.device.server --port 5580\n", ""))
    ok, why = dc.check_running("h", "/r")
    assert not ok
    # NAMED, not counted (round-6 follow-up): '2 of 4' sent the human to
    # the robot to learn the stale pair was the supervisor, whose code
    # had not even changed
    assert "STALE: stack_supervisor" in why
    assert "fresh: asena.device.server" in why
    assert "Restart" in why


def test_the_process_probe_cannot_match_its_own_command_line():
    """`pgrep -f asena.device.server` matches the ssh command that CONTAINS
    that pattern, and the self-matched subshell is gone by the time
    `stat /proc/$p` runs — so the loop exited non-zero and the check
    reported 'could not read process start times' on a healthy robot.
    (The same self-match made an earlier `pkill -f` kill the ssh session
    that issued it.) The bracket trick makes the pattern not match its
    own literal text."""
    import inspect
    src = inspect.getsource(dc.check_running)
    cmd = src[src.index("pgrep"):src.index("done")]
    assert "[c]apra" in cmd and "[s]tack" in cmd, \
        "the pgrep pattern must not match the command line carrying it"
    assert "|| " in cmd and "echo 0" in cmd, \
        "a pid that vanished between pgrep and stat is normal, not fatal"


def test_a_vanished_pid_does_not_void_the_whole_check(monkeypatch):
    """The failure seen on the real robot: one unreadable /proc entry
    turned a healthy answer into 'could not read'."""
    monkeypatch.setattr(
        dc, "_sh",
        lambda cmd, timeout=30.0: (1, "2000\n---\n2500\n", "stat: no such"))
    ok, why = dc.check_running("h", "/r")
    assert ok, why
    assert "1 process(es)" in why


def test_only_a_missing_stamp_makes_the_answer_unknowable(monkeypatch):
    monkeypatch.setattr(dc, "_sh",
                        lambda cmd, timeout=30.0: (0, "\n---\n2500\n", ""))
    ok, why = dc.check_running("h", "/r")
    assert not ok and "no sync stamp" in why


def test_dirtiness_is_scoped_to_the_trees_the_sync_carries(monkeypatch):
    """An in-flight docs/TEAM_HANDOVER.md edit changes nothing on the robot. A drift
    check that cries DIRTY over unrelated open work gets ignored — which
    is exactly how the jail ran stale for a day. First real run of
    groot-drift reported DIRTY for precisely this."""
    calls = []

    def fake(cmd, timeout=30.0):
        calls.append(cmd)
        if cmd[:3] == ["git", "-C", "."] and "rev-parse" in cmd:
            return 0, HEAD, ""
        return 0, "", ""
    monkeypatch.setattr(dc, "_sh", fake)
    _, dirty = dc.local_head(".")
    assert not dirty
    status = next(c for c in calls if "status" in c)
    assert "--" in status and "asena" in status, \
        "git status must be scoped to the synced trees"
    assert "docs/TEAM_HANDOVER.md" not in status and "docs" not in status


def test_the_scope_lists_match_the_stamp_writer():
    """deploy_check judges against the stamp stamp_sync writes; if their
    SYNCED_PATHS drift apart, dirtiness in a tree is either invisible or
    a false alarm — and the content epoch hashes the wrong world."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                    "scripts", "g1"))
    import stamp_sync
    assert tuple(stamp_sync.SYNCED_PATHS) == tuple(dc.SYNCED_PATHS)


def test_a_unit_is_only_accused_by_its_own_trees(monkeypatch):
    """The fourth false STALE in two days: syncing scripts/eval advanced a
    TREE-WIDE epoch and accused the device server, which loads none of it.
    Per-tree epochs: asena/ changed after the supervisor started but the
    supervisor loads backends/, so only an asena-loading unit is stale."""
    stamp = json.dumps({
        "content_at": 3000,
        "trees": {"asena": {"hash": "a", "at": 3000},
                  "refs": {"hash": "b", "at": 1000},
                  "backends/g1_real": {"hash": "c", "at": 1000},
                  "scripts/eval": {"hash": "d", "at": 3000}}})
    body = ("2000|/x/python -u stack_supervisor.py --port 5564\n"
            "2000|/y/python -u -m asena.device.server --port 5580\n")
    monkeypatch.setattr(dc, "_sh",
                        lambda cmd, timeout=30.0: (0, stamp + "\n---\n" + body, ""))
    ok, why = dc.check_running("h", "/r")
    assert not ok
    assert "STALE: asena.device.server" in why, why
    assert "stack_supervisor" not in why.split("fresh:")[0].replace(
        "STALE: asena.device.server", ""), \
        "the supervisor loads backends/, which did not change — no accusation"


def test_unit_epochs_beat_tree_epochs(monkeypatch):
    """Five units flagged STALE for edits in files they never
    load (drive_server for a supervisor edit sharing its tree; the viewer
    for static/ HTML it serves from disk without restart). The stamp's
    per-unit epochs — hashed over what each unit actually loads — are
    authoritative when present."""
    stamp = json.dumps({
        "content_at": 3000,
        "trees": {"backends/g1_real": {"hash": "x", "at": 3000}},
        "units": {"drive_server": {"hash": "a", "at": 1000},
                  "stack_supervisor": {"hash": "b", "at": 3000}}})
    body = ("2000|/x/python -u stack_supervisor.py --port 5564\n"
            "2000|/y/python -u sonic/drive_server.py --wire thor\n")
    monkeypatch.setattr(dc, "_sh",
                        lambda cmd, timeout=30.0: (0, stamp + "\n---\n" + body, ""))
    ok, why = dc.check_running("h", "/r")
    assert not ok
    assert "STALE: stack_supervisor" in why, why
    assert "drive_server" in why.split("fresh:")[1], \
        "drive_server's own watch paths did not change — no accusation"


def test_the_watch_lists_agree_across_writer_and_reader():
    """Every unit deploy_check names must have a watch list in
    stamp_sync, or its epoch silently falls back to the blunt tree."""
    import stamp_sync
    repo = os.path.join(os.path.dirname(__file__), "..", "..")
    for u in ("asena.device.server", "stack_supervisor", "g1_real_viewer",
              "nav_facade", "drive_server", "stream_server"):
        assert u in stamp_sync.UNIT_WATCH, u
        for w in stamp_sync.UNIT_WATCH[u]:
            assert os.path.exists(os.path.join(repo, w)), \
                f"{u} watches {w}, which does not exist"


def test_the_mode_row_resolves_the_ssh_alias_for_tcp(monkeypatch):
    """groot-drift passes the SSH alias; mode_check speaks ZMQ/HTTP. The
    first live run read 'supervisor unreachable' beside a 'running' row that
    showed it up — the alias was handed to a socket."""
    monkeypatch.setattr(dc, "_sh", lambda cmd, timeout=30.0:
                        (0, "user unitree\nhostname 192.168.123.166\nport 22\n", "")
                        if cmd[:2] == ["ssh", "-G"] else (0, "", ""))
    assert dc._tcp_host("thor") == "192.168.123.166"
    assert dc._tcp_host("192.168.123.166") == "192.168.123.166"
    assert dc._tcp_host("robot.example.org") == "robot.example.org"
