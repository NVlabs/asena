#!/usr/bin/env python3
"""stamp_sync — write the Thor's .sync-stamp.json with a CONTENT EPOCH.

Called by `just _groot-stamp` (so by every groot-sync-*). A stamp of
commit+time alone is not enough: process start times compared against the
stamp's mtime flag every running process as STALE on every stamp refresh,
even when the sync carried zero changed bytes — and a drift check that
cries wolf gives the real drift cover.

So `content_hash` is a digest of the synced trees as they will land
on the robot (tracked content + uncommitted edits within SYNCED_PATHS),
and `content_at` only advances when that hash CHANGES. deploy_check
compares process starts against content_at: a stamp refresh that shipped
identical bytes accuses nobody.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

#: mirror of deploy_check.SYNCED_PATHS / the groot-sync-* recipes
SYNCED_PATHS = ("capra", "backends/g1_real", "backends/g1_mujoco",
                "scripts/g1", "scripts/eval", "scripts/coding_agent", "refs")

#: what each long-running unit actually LOADS — per-unit epochs, because
#: tree granularity cries wolf (drive_server flagged for a
#: stack_supervisor.py edit in the same tree; the viewer flagged for
#: static/ HTML it serves from DISK per request, no restart needed).
#: Paths may be files or directories; deploy_check reads the same names.
UNIT_WATCH = {
    "capra.device.server": ["capra/device", "capra/nav", "refs"],
    "stack_supervisor": ["backends/g1_real/stack_supervisor.py"],
    "g1_real_viewer": ["capra/web/g1_real_viewer.py"],
    "nav_facade": ["backends/g1_mujoco", "capra/nav"],
    "drive_server": ["backends/g1_real/sonic"],
    "stream_server": ["backends/g1_real/stream"],
}


def _sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True,
                          timeout=30).stdout.strip()


def tree_hash(repo: str, path: str) -> str:
    """Digest of ONE synced tree as it will land on the robot: HEAD's
    tree plus any dirty file under it. Porcelain is parsed with -z: the
    plain form double-quotes paths with spaces/unicode and lists renames
    as two names on one line — those would hash as the constant
    '<unreadable>', so an edit to such a file would never advance the
    epoch."""
    h = hashlib.sha256()
    h.update(_sh(["git", "-C", repo, "rev-parse",
                  f"HEAD:{path}"]).encode() + b"\0")
    raw = subprocess.run(["git", "-C", repo, "status", "--porcelain",
                          "-z", "--", path],
                         capture_output=True, text=True,
                         timeout=30).stdout
    entries = [e for e in raw.split("\0") if e]
    fps = []
    i = 0
    while i < len(entries):
        e = entries[i]
        st, fp = e[:2], e[3:]
        fps.append(fp)
        if "R" in st or "C" in st:          # rename/copy: next record is
            i += 1                          # the source path
            if i < len(entries):
                fps.append(entries[i])
        i += 1
    for fp in sorted(fps):
        h.update(fp.encode() + b"\0")
        try:
            with open(fp, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
        except OSError:
            h.update(b"<unreadable>")
    return h.hexdigest()


def content_hash(repo: str = ".") -> str:
    h = hashlib.sha256()
    for p in SYNCED_PATHS:
        h.update(tree_hash(repo, p).encode())
    return h.hexdigest()


def main() -> int:
    # `just _groot-stamp` passes both; the defaults are the recipes' own variables
    host = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CAPRA_THOR_HOST", "thor")
    home = os.environ.get("CAPRA_HOME", "/home/unitree/capra")
    root = (sys.argv[2] if len(sys.argv) > 2
            else os.environ.get("CAPRA_ROOT", f"{home}/Capra"))
    ssh = ["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
           "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
           host]
    ch = content_hash()
    now = time.time()
    content_at = now
    # PER-TREE epochs: with one epoch for everything, a sync of scripts/eval
    # accuses the device server, which loads none of it. Each tree keeps
    # its own hash+epoch; deploy_check compares a running unit only against
    # the trees that unit actually loads.
    # FIRST-SEEN entries carry epoch 0, not `now`: a stamp that has never
    # observed this content change has no basis to accuse a running
    # process — initializing to `now` flags the ENTIRE fleet once per
    # format migration, and this tool's cardinal sin is crying wolf. An
    # OBSERVED change (hash differs from the previous stamp) bumps the
    # epoch to now below.
    trees = {p: {"hash": tree_hash(".", p), "at": 0.0} for p in SYNCED_PATHS}
    units = {u: {"hash": "".join(tree_hash(".", w) for w in ws), "at": 0.0}
             for u, ws in UNIT_WATCH.items()}
    try:
        prev = json.loads(subprocess.run(
            [*ssh, f"cat {root}/.sync-stamp.json"], capture_output=True,
            text=True, timeout=20).stdout)
        if prev.get("content_hash") == ch and prev.get("content_at"):
            content_at = float(prev["content_at"])   # unchanged bytes:
            #                                          the epoch stands
        for coll, prev_coll in ((trees, prev.get("trees") or {}),
                                (units, prev.get("units") or {})):
            for k, rec in prev_coll.items():
                cur = coll.get(k)
                if cur is None:
                    continue
                if rec.get("hash") == cur["hash"]:
                    cur["at"] = float(rec.get("at") or 0.0)   # unchanged
                else:
                    cur["at"] = now                # the OBSERVED change
    except Exception:  # noqa: BLE001 — first stamp, old format, bad link
        pass
    dirty = bool(_sh(["git", "status", "--porcelain", "--", *SYNCED_PATHS]))
    stamp = {"commit": _sh(["git", "rev-parse", "HEAD"]),
             # every recording binds to a deliberate version when one exists
             # — the Thor has no.git, so the tag travels in the stamp
             "tag": _sh(["git", "describe", "--tags", "--exact-match", "HEAD"]),
             "describe": _sh(["git", "describe", "--tags", "--always", "--dirty"]),
             "dirty": dirty,
             "synced_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                        time.gmtime(now)),
             "content_hash": ch,
             "content_at": content_at,
             "trees": trees,
             "units": units,
             "by": f"{_sh(['whoami'])}@{_sh(['hostname', '-s'])}"}
    r = subprocess.run([*ssh, f"mkdir -p {root} && cat > "
                        f"{root}/.sync-stamp.json"],
                       input=json.dumps(stamp) + "\n", text=True,
                       timeout=20)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
