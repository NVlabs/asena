"""deploy_check — is the robot running the code I think it is?

A stale copy of a module can run on the robot for a day while every test
is green: the tests test the repo's copy. The Thor's checkout is populated
by rsync, not git, so it has no history to ask, and the Mac's repo and the
Thor's checkout drift independently and silently.

This answers it in one command:

    just groot-drift

  sync    the Thor's checkout vs the Mac's HEAD, from the .sync-stamp.json
          every `groot-sync-*` writes (the only record that exists —
          there is no .git on the robot to interrogate)
  running whether the processes holding that code have been restarted
          since it landed — a synced file that no process re-read is
          still not deployed
  guard   the facade's in-flight guard is never enabled
  mode    the operator mode, derived (mode_check)

Exit 0 = the robot is running this checkout. Non-zero = it is not, with
the specific reason. NOT a test of correctness; a test of identity.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys


def _sh(cmd: list[str], timeout: float = 30.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout:.0f}s"
    except OSError as exc:
        return 1, "", str(exc)


#: the trees `groot-sync-all` actually carries (mirror of the recipes in
#: just/g1-real.just). Dirtiness OUTSIDE them — a doc edit — does
#: not change one byte on the robot, and a drift check that cries DIRTY over
#: unrelated open work gets ignored. The `_groot-stamp` recipe scopes its
#: `dirty` the same way.
SYNCED_PATHS = ("asena", "backends/g1_real", "backends/g1_mujoco",
                "scripts/g1", "scripts/eval", "scripts/coding_agent", "refs")

#: the Thor workspace (ASENA_HOME) and the repo in it (ASENA_ROOT), as the recipes read them
ASENA_HOME = os.environ.get("ASENA_HOME", "/home/unitree/asena")


def local_head(repo: str = ".") -> tuple[str, bool]:
    """(HEAD sha, dirty-in-the-synced-trees). A dirty synced tree matters:
    the stamp records it, and a robot synced from uncommitted work cannot
    be reproduced from any commit."""
    _, head, _ = _sh(["git", "-C", repo, "rev-parse", "HEAD"])
    _, st, _ = _sh(["git", "-C", repo, "status", "--porcelain", "--",
                    *SYNCED_PATHS])
    return head, bool(st.strip())


def check_sync(host: str, root: str, head: str,
               dirty: bool) -> tuple[bool, str]:
    rc, out, err = _sh(["ssh", "-o", "ConnectTimeout=10", "-o",
                        "BatchMode=yes", host,
                        f"cat {root}/.sync-stamp.json"])
    if rc != 0:
        return False, f"cannot read the sync stamp ({err or 'ssh failed'})"
    try:
        stamp = json.loads(out)
    except ValueError:
        return False, f"the sync stamp is not JSON: {out[:120]}"
    got = str(stamp.get("commit", ""))
    if got != head:
        # HOW FAR behind, not just "behind": one commit is a reflex, ten
        # is a conversation about what else went out untested.
        rc2, cnt, _ = _sh(["git", "rev-list", "--count", f"{got}..{head}"])
        behind = f"{cnt} commit(s) behind" if rc2 == 0 and cnt else \
            "on a different commit"
        return False, (f"the robot has {got[:12]}, this checkout is "
                       f"{head[:12]} — {behind}. Run `just groot-sync-all`.")
    if stamp.get("dirty"):
        return False, (f"synced from a DIRTY tree at {head[:12]} "
                       f"({stamp.get('synced_at')}) — what is on the robot "
                       "matches no commit and cannot be reproduced")
    if dirty:
        return False, (f"the robot matches {head[:12]}, but this checkout "
                       "has uncommitted changes that are NOT on it")
    return True, f"robot == {head[:12]} ({stamp.get('synced_at')})"


def check_running(host: str, root: str) -> tuple[bool, str]:
    """A synced file that no process re-read is still not deployed.

    Compares each long-running unit's start time against the stamp's
    mtime. Nothing running is not a failure — the stack is down between
    sessions by design — it is reported as such.

    TWO TRAPS:

    * `pgrep -f asena.device.server` MATCHES ITS OWN ssh command line,
      because the pattern is right there in the command being run. The
      bracket trick ([c]apra) makes the pattern not match the literal
      text of itself. The same self-match makes a `pkill -f` kill the
      ssh session that issued it (exit 255).
    * that self-matched subshell is GONE by the time `stat /proc/$p`
      runs, so a loop that fails on it exits non-zero and the whole check
      reports "could not read process start times" on a perfectly
      healthy robot. A vanished pid is normal and skipped; only a missing
      stamp is a real inability to answer.
    """
    _, out, _ = _sh(
        ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", host,
         # the whole STAMP, so each unit is judged against the epoch of
         # the trees IT loads: a tree-wide epoch flags the device server
         # for a scripts/eval sync it holds none of — and a drift check
         # that cries wolf gives the real drift cover
         f"cat {root}/.sync-stamp.json 2>/dev/null; echo ---; "
         "for p in $(pgrep -f '[c]apra\\.device\\.server|[s]tack_supervisor"
         "|[g]1_real_viewer|[n]av_facade|[d]rive_server|[s]tream_server' "
         "2>/dev/null); do echo \"$(stat -c %Y /proc/$p 2>/dev/null || "
         "echo 0)|$(tr '\\0' ' ' < /proc/$p/cmdline 2>/dev/null "
         "| cut -c1-240)\"; done"],
        30.0)
    head, _, tail = out.partition("---")
    #: which synced trees each unit actually LOADS — the stamp's per-tree
    #: epochs only accuse a unit when one of ITS trees changed
    # every long-running unit that loads synced code is listed: one left
    # out — the deck, the facade (the safety-ladder holder!), the drive
    # server, a sensor lane — is invisible to the staleness check entirely
    UNIT_TREES = {"asena.device.server": ("asena", "refs"),
                  "stack_supervisor": ("backends/g1_real",
                                       "backends/g1_mujoco"),
                  "g1_real_viewer": ("asena",),
                  "nav_facade": ("backends/g1_mujoco", "asena"),
                  "drive_server": ("backends/g1_real",),
                  "stream_server": ("backends/g1_real",)}
    trees, units, synced = {}, {}, None
    try:
        stamp = json.loads(head.strip())
        synced = float(stamp.get("content_at")
                       or stamp.get("synced_at_epoch") or 0) or None
        trees = {k: float(v.get("at") or 0)
                 for k, v in (stamp.get("trees") or {}).items()}
        # per-UNIT epochs (stamp_sync.UNIT_WATCH) are authoritative when
        # present: tree granularity cries wolf — drive_server flagged for
        # a supervisor edit sharing its tree, the viewer for static/ HTML
        # it serves from disk per request
        units = {k: float(v.get("at") or 0)
                 for k, v in (stamp.get("units") or {}).items()}
    except (ValueError, AttributeError):
        try:
            synced = float(head.strip())      # pre-epoch stamp: bare mtime
        except ValueError:
            pass
    if synced is None and not trees and not units:
        return False, "no sync stamp to compare process ages against"

    def unit_epoch(name: str) -> float:
        if name in units:
            return units[name]
        mine = UNIT_TREES.get(name)
        if trees and mine:
            eps = [trees[t] for t in mine if t in trees]
            if eps:
                return max(eps)
        return synced or max(trees.values(), default=0.0)

    def _name(cmd: str) -> str:
        """the unit, not the interpreter path — 'which process is stale'
        must be answerable from the verdict line (a bare '2 of 4' count
        sends the human to the robot to find out which pair is stale)"""
        for tag in ("asena.device.server", "stack_supervisor",
                    "g1_real_viewer", "nav_facade", "drive_server",
                    "stream_server"):
            if tag in cmd:
                return tag
        # a bash -c / tmux WRAPPER whose payload got cut off is named as
        # a wrapper, not as a separate stale unit named 'bash' (pure noise)
        return (cmd.split() or ["?"])[0].rsplit("/", 1)[-1] + "(wrapper)"

    procs = []
    for line in tail.splitlines():
        ts, _, cmd = line.partition("|")
        try:
            t = float(ts)
        except ValueError:
            continue
        if t:
            procs.append((t, _name(cmd)))
    if not procs:
        return True, ("no device server / supervisor running — nothing is "
                      "holding stale code (the stack is down between "
                      "sessions by design)")
    stale = sorted({n for t, n in procs if t < unit_epoch(n)})
    if stale:
        fresh = sorted({n for t, n in procs if t >= unit_epoch(n)})
        return False, (f"STALE: {', '.join(stale)} (started before the "
                       "last sync — still running the previous code)"
                       + (f"; fresh: {', '.join(fresh)}" if fresh else "")
                       + ". Restart the stale unit(s) if their code "
                       "changed in this sync.")
    return True, (f"{len(procs)} process(es) "
                  f"({', '.join(sorted({n for _, n in procs}))}), all "
                  "started after the sync")


#: the facade's read-only probe (asena/device/config.py facade_probe)
FACADE_PROBE = "tcp://127.0.0.1:5566"
#: the runtime venv's python on the Thor (ASENA_PY, as the recipes read it)
THOR_PY = os.environ.get("ASENA_PY", f"{ASENA_HOME}/.venv/bin/python")


def check_guard(host: str) -> tuple[bool, str]:
    """The in-flight guard is never enabled, in ANY deployment mode.
    The facade refuses the ON path itself; this row is the independent
    witness a human reads before every run. A facade that is not running
    has nothing to assert — that is the idle stack, not drift."""
    probe = (
        "import json,zmq,sys\n"
        "c=zmq.Context(); s=c.socket(zmq.REQ); s.RCVTIMEO=3000; s.SNDTIMEO=3000\n"
        "s.LINGER=0; s.connect(__PROBE__)\n"
        "try:\n"
        "  s.send_json({'action':'get_state','params':{}}); r=s.recv_json()\n"
        "except zmq.error.Again: print('DOWN'); sys.exit(0)\n"
        "print(json.dumps({'guard_enabled': (r.get('state') or r).get('guard_enabled')}))\n"
    ).replace("__PROBE__", repr(FACADE_PROBE))
    rc, out, err = _sh(["ssh", host, f"{THOR_PY} - <<'PY'\n{probe}PY"],
                       timeout=20.0)
    if rc != 0:
        return False, f"could not query the facade probe ({err.strip()[:80]})"
    line = out.strip().splitlines()[-1] if out.strip() else ""
    if line == "DOWN":
        return True, "facade not running — nothing to assert (idle stack)"
    try:
        g = json.loads(line).get("guard_enabled")
    except (ValueError, AttributeError):
        return False, f"unreadable get_state reply: {line[:80]}"
    if g:
        return False, ("GUARD ENABLED — forbidden in every mode. "
                       "Restart the facade: this state cannot be produced by "
                       "the current code, so the running unit is stale or "
                       "the class attribute was set out-of-band.")
    return True, "guard observe-only (never enabled)"


def _tcp_host(host: str) -> str:
    """The drift check is given the SSH alias (e.g. `thor`); ZMQ/HTTP need an
    address. Resolve through ssh's own config so the two never disagree."""
    if "." in host or host.replace(".", "").isdigit():
        return host
    rc, out, _ = _sh(["ssh", "-G", host], timeout=5.0)
    for line in out.splitlines():
        if line.startswith("hostname "):
            return line.split(None, 1)[1].strip()
    return host


def check_mode(host: str) -> tuple[bool, str]:
    """The operator mode, derived: MIXED is drift — a device unit
    serving another toolset, or an unowned server; down is 'nothing to
    assert'."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mode_check  # noqa: PLC0415
    d = mode_check.check(_tcp_host(host))
    if d["mode"] == "MIXED":
        return False, f"MIXED — {d['why']} (just groot-mode <mode>)"
    if d["mode"] == "down":
        return True, "supervisor unreachable — nothing to assert (idle stack)"
    return True, f"{d['mode']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_HOST", "thor"),
                    help="the Thor's ssh alias (default: ASENA_THOR_HOST, else thor)")
    ap.add_argument("--root", default=os.environ.get("ASENA_ROOT", f"{ASENA_HOME}/asena"),
                    help="the repo on the Thor (default: ASENA_ROOT, else $ASENA_HOME/asena)")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()

    head, dirty = local_head(a.repo)
    rows = [("sync", *check_sync(a.host, a.root, head, dirty))]
    # the process checks need a reachable robot; if sync could not even
    # read the stamp, do not print three variations of "ssh failed" as if
    # they were three findings
    if rows[0][1] or "cannot read the sync stamp" not in rows[0][2]:
        rows.append(("running", *check_running(a.host, a.root)))
        rows.append(("guard", *check_guard(a.host)))
        rows.append(("mode", *check_mode(a.host)))
    for name, ok, why in rows:
        print(f"  [{'OK  ' if ok else 'DRIFT'}] {name:8s} {why}")
    bad = [n for n, ok, _ in rows if not ok]
    if bad:
        print(f"\nthe robot is NOT running this checkout ({', '.join(bad)})")
        return 1
    print("\nthe robot is running this checkout")
    return 0


if __name__ == "__main__":
    sys.exit(main())
