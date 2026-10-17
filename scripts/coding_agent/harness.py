"""coding-agent harness — the pure parts: path boundaries, the Bash denylist, artifact
records, verdict matching, the per-task layout. Everything here is testable without the SDK,
the robot or a network; `run_agent.py` wires these into a Claude Agent SDK session.

Layout (`ASENA_AGENT_ROOT`, default ~/asena_agent):
    workspace/            the agent's persistent memory: notes.md, normal.md, skills/  (git-tracked
                          by workspace_git with the gitdir OUTSIDE the tree)
    scratch/<task_id>/    everything else the agent writes during ONE task; TMPDIR points here;
                          recorded into the bag via the artifact lane and cleared between tasks
    transcripts/          the harness's own tee of each session (text only)
Reads are allowed in the repository (refs/, the platform's source — read-only by ownership), the
workspace and the task's scratch. Writes only in workspace/ and scratch/<task_id>/. Bash is allowed
(the agent runs its own code natively — that is the point of the lane) except the command classes
that change git state, delete recursively, escalate privilege, reach the robot's control sockets by
other paths, or reach the network. On the Thor the OS jail (its own UNIX user, egress
firewall, and the seccomp exec wrapper every jailed process descends from) is the
real boundary; this gate is the belt.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import os
import re
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path

#: the only program sudo runs as the jailed user: it installs the seccomp filter (no raw
#: CAN, no packet sockets, no io_uring, no new namespaces) and execs bash with the same arguments
JAIL_EXEC = os.environ.get("ASENA_JAIL_EXEC") or "/usr/local/libexec/asena/agent-exec"
JAIL_SRC = Path(__file__).resolve().parents[2] / "scripts/g1/jail/asena_agent_exec.c"
_JAIL_FIX = "re-run scripts/g1/thor_agent_jail.sh as root"

WRITE_TOOLS = ("Write", "Edit", "MultiEdit", "NotebookEdit")
READ_TOOLS = ("Read", "Grep", "Glob", "LS")
SESSION_TOOLS = ("TodoWrite", "Task", "Agent", "TaskOutput", "TaskStop", "ToolSearch")

#: command position: line start, after; & | ( or a sudo/exec/xargs prefix
_CMD = r"(?:^|[;&|(]\s*|\bsudo\s+|\bexec\s+|\bxargs\s+(?:-\S+\s+)*)"
BASH_DENY = re.compile(
    _CMD + r"git(?:\s+\S+){0,4}?\s+(?:commit|push|pull|fetch|reset|checkout|switch|rebase|merge|"
    r"clean|stash|add|rm|mv|tag|branch\s+-[dDM]|remote|config\s+--global|filter-branch|gc|"
    r"reflog\s+expire)\b"
    r"|" + _CMD + r"rm\s+(?:-\S+\s+)*-\S*[rR]\S*\b|" + _CMD + r"rm\b.*--recursive"
    r"|" + _CMD + r"find\b.*\s-delete\b"
    r"|" + _CMD + r"(?:sudo|su|ssh|scp|sftp|rsync|nc|ncat|netcat|telnet|curl|wget|brew|"
    r"apt(?:-get)?|"
    r"dnf|yum|chown|chmod(?!\s+[+-][rwxX]+\s)|pkill|killall|kill|systemctl|service|nft|iptables|"
    r"reboot|shutdown|mount|umount|crontab|dd|mkfs|passwd|useradd|usermod|launchctl)\b"
    r"|\bpip3?\s+(?:install|download|uninstall)\b"
    r"|" + _CMD + r"uv\s+(?:add|remove|pip|tool|sync|lock)\b"
    r"|" + _CMD + r"npm\s+(?:i|install|add)\b"
    r"|" + _CMD + r"just\s+(?:thor|groot|g1-real|fly)\b"
    r"|-c\s+.*\b(?:socket|zmq|urllib|requests|httpx|aiohttp|http\.client|ftplib|smtplib|paramiko|"
    r"subprocess)\b",
    re.I | re.S,
)
#: substrings no Bash command may mention — the same places Read/Grep/Glob are denied
BASH_DENY_PATHS = (".asena/", ".ssh/", "gate_token", "/bags/", "id_rsa", "id_ed25519", "/.git/")
#: the gripper CAN buses: the wrapper's filter is the barrier; this is the refusal the
#: agent can read
BASH_DENY_CAN = re.compile(
    r"\b(?:AF_CAN|PF_CAN|CAN_RAW|CAN_BCM|CAN_ISOTP|CAN_J1939|SocketCanBus|dmcan|can_right|can_left|"
    r"cansend|candump|cangen|cansniffer|canbusload|slcand)\b",
    re.I,
)

#: artifacts larger than this ride the lane as a hash + size only (the bag still gets the
#: teardown tarball); images and text up to this size ride inline
ARTIFACT_INLINE_MAX = 512 * 1024
INLINE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".json", ".txt", ".md", ".csv", ".py", ".npz")


def open_harness_file(path: Path, mode: str = "w"):
    """A file the harness (the operator) writes in a root the jailed user can also write, opened
    never through a symlink: a link planted where a pid file or a transcript goes would
    have the operator overwrite the gate token, or append the agent's text to a shell profile.
    A planted link raises (ELOOP) instead. mode: "w", "a", "ab"."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_APPEND if "a" in mode else os.O_TRUNC)
    return os.fdopen(os.open(path, flags, 0o664), mode)


@dataclass
class Layout:
    root: Path
    task_id: str

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    @property
    def scratch(self) -> Path:
        return self.root / "scratch" / self.task_id

    @property
    def transcripts(self) -> Path:
        return self.root / "transcripts"

    def ensure(self) -> Layout:
        for d in (self.workspace / "skills", self.scratch, self.transcripts):
            d.mkdir(parents=True, exist_ok=True)
        for name in ("notes.md", "normal.md"):
            p = self.workspace / name
            if not p.exists():
                with open_harness_file(p) as f:
                    f.write(f"# {name[:-3]}\n")
        return self


@dataclass
class Boundary:
    """What the agent may touch. `readable` roots are prefixes for Read/Grep/Glob; `writable`
    for Write/Edit."""

    readable: list[Path]
    writable: list[Path]
    denied_read: list[Path] = field(default_factory=list)  # carve-outs inside readable roots
    # Roots the jail can replace (they live in its group-writable shared root) are pinned when the
    # task starts: real path, device and inode. A root that later is a symlink or another directory
    # is refused, so a swapped workspace/ cannot point the operator's Write/Edit elsewhere.
    pinned: dict = field(default_factory=dict)

    @staticmethod
    def for_task(layout: Layout, repo: Path, extra_read: list[Path] | None = None) -> Boundary:
        return Boundary(
            readable=[repo, layout.workspace, layout.scratch, *(extra_read or [])],
            writable=[layout.workspace, layout.scratch],
            # the deployment's own secrets and the human's records never read
            denied_read=[
                Path("~/.asena").expanduser(),
                Path("~/.ssh").expanduser(),
                repo / "bags",
                repo / ".git",
            ],
            pinned={str(r): _pin(r) for r in (layout.workspace, layout.scratch)},
        )


def _resolve(raw: str, cwd: Path) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw)).expanduser()
    p = p if p.is_absolute() else cwd / p
    try:
        return p.resolve()
    except OSError:
        return None


def _pin(root: Path) -> tuple[Path, int, int]:
    st = os.lstat(root)
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"{root} is not a real directory (symlink or file); refusing to start")
    return root.resolve(), st.st_dev, st.st_ino


def _pinned_root(r: Path, pinned: dict | None) -> Path | None:
    """The root to compare against: its pinned real path if pinned and still the same directory
    (not a symlink, same device and inode); None if it was replaced."""
    pin = (pinned or {}).get(str(r))
    if pin is None:
        try:
            return r.resolve()
        except OSError:
            return None
    real, dev, ino = pin
    try:
        st = os.lstat(r)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != (dev, ino):
        return None
    return real


def _under(p: Path, roots: list[Path], pinned: dict | None = None) -> bool:
    for r in roots:
        rr = _pinned_root(r, pinned)
        if rr is None:
            continue
        if p == rr or str(p).startswith(str(rr) + os.sep):
            return True
    return False


def jail_command(cmd: str, user: str, group: str, cwd: Path, tmpdir: Path,
                 python_bin: str | None = None, task_id: str = "", repo: Path | None = None) -> str:
    """Wrap an allowed Bash command so it runs as the jailed UNIX user: sudo -n (never a
    prompt) to exactly the seccomp wrapper, which execs bash with the filter attached; the
    working directory and TMPDIR kept, HOME the jailed user's own, umask 002 so what it writes stays
    readable by the harness, and the runtime interpreter first on PATH so `python` is the one with
    numpy/scipy/PIL/mujoco/asena."""
    import shlex

    pre = ["umask 002", f"cd {shlex.quote(str(cwd))}", f"export TMPDIR={shlex.quote(str(tmpdir))}",
           f"export HOME=/home/{user}", f"export ASENA_AGENT_TASK={shlex.quote(task_id)}"]
    if python_bin:
        pre.append(f"export PATH={shlex.quote(str(Path(python_bin).parent))}:$PATH")
    if repo is not None:
        pre.append(f"export PYTHONPATH={shlex.quote(str(repo))}")  # import asena, no install
    inner = "; ".join(pre) + "; " + cmd
    return f"sudo -n -u {user} -g {group} {shlex.quote(JAIL_EXEC)} -lc {shlex.quote(inner)}"


_JAIL_RE = re.compile(
    r"^sudo -n -u \S+ -g \S+ (?:" + re.escape(JAIL_EXEC) + r"|/bin/bash) -lc (?P<q>'.*')$", re.S
)

#: run through the wrapper as the jailed user: the filter is attached, and it refuses AF_CAN
_JAIL_SELF_CHECK = (
    "grep -E '^(Seccomp|NoNewPrivs):' /proc/self/status; "
    "python3 -c 'import socket\n"
    "try:\n"
    "    socket.socket(29, 3, 1).close()\n"
    "    print(\"AF_CAN: open\")\n"
    "except OSError as e:\n"
    "    print(\"AF_CAN: errno\", e.errno)'"
)


def _status_fields(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        out[k.strip()] = v.strip()
    return out


def unfiltered_pids(uid: int, proc_root: str | Path = "/proc") -> list[str]:
    """Processes of `uid` that do not carry the wrapper's marks (Seccomp 2, NoNewPrivs 1): they
    predate the wrapper or came in another way (ssh, cron, a hand-typed sudo)."""
    bad = []
    for d in Path(proc_root).iterdir():
        if not d.name.isdigit():
            continue
        try:
            f = _status_fields((d / "status").read_text())
        except OSError:
            continue  # gone, or hidden from this user
        if f.get("Uid", "").split()[:1] != [str(uid)]:
            continue
        if f.get("Seccomp") != "2" or f.get("NoNewPrivs") != "1":
            bad.append(f"{d.name} ({f.get('Name', '?')})")
    return bad


def jail_preflight(user: str, group: str, run=None, proc_root: str | Path = "/proc",
                   source: Path | None = None, exec_path: str | None = None,
                   uid: int | None = None, settle_s: float = 0.3) -> str | None:
    """None when a jailed task may start, else what is wrong, for the deck to relay:
    the wrapper is installed and built from this repo's source, sudo runs it as the jailed user
    with the filter attached and AF_CAN refused, and no process of that user lacks the filter."""
    import subprocess

    run = run or subprocess.run
    exec_path = exec_path or JAIL_EXEC
    source = Path(source or JAIL_SRC)
    try:
        want = hashlib.sha256(source.read_bytes()).hexdigest()
    except OSError:
        return f"the jail wrapper's source {source} is missing — sync scripts/g1/jail/"
    try:
        d = run([exec_path, "--describe"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"the jail wrapper {exec_path} is not installed ({type(exc).__name__}) — {_JAIL_FIX}"
    m = re.search(r"^source sha256: ([0-9a-f]{64})$", d.stdout or "", re.M)
    if d.returncode != 0 or not m:
        return f"{exec_path} --describe named no source (exit {d.returncode}) — {_JAIL_FIX}"
    if m.group(1) != want:
        return (f"the installed jail wrapper was built from another source (installed "
                f"{m.group(1)[:12]}, repo {want[:12]}) — {_JAIL_FIX}")
    try:
        r = run(["sudo", "-n", "-u", user, "-g", group, exec_path, "-c", _JAIL_SELF_CHECK],
                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"could not run the wrapper as {user}: {type(exc).__name__}: {exc}"[:300]
    if r.returncode != 0:
        why = (r.stderr or "").strip()[-200:] or f"exit {r.returncode}"
        return f"sudo would not run the wrapper as {user}: {why} — {_JAIL_FIX}"
    f = _status_fields(r.stdout or "")
    if f.get("Seccomp") != "2" or f.get("NoNewPrivs") != "1":
        return (f"a command through the wrapper runs without the filter (Seccomp "
                f"{f.get('Seccomp')}, NoNewPrivs {f.get('NoNewPrivs')}) — {_JAIL_FIX}")
    if f.get("AF_CAN") != f"errno {errno.EPERM}":
        return (f"the wrapper's filter does not refuse raw CAN (AF_CAN: {f.get('AF_CAN')}) — "
                f"{_JAIL_FIX}")
    if uid is None:
        import pwd

        try:
            uid = pwd.getpwnam(user).pw_uid
        except KeyError:
            return f"no user {user} — {_JAIL_FIX}"
    stale = unfiltered_pids(uid, proc_root)
    if stale:
        time.sleep(settle_s)  # a wrapper caught between sudo's setuid and its own prctl
        again = set(unfiltered_pids(uid, proc_root))
        stale = [s for s in stale if s in again]
    if stale:
        return (f"{user} processes without the filter are alive: {', '.join(stale[:8])} — they "
                f"predate the wrapper or came in another way; stop them (sudo pkill -u {user}) "
                "and find the road they used")
    return None


def unjail_command(cmd: str) -> str:
    """The agent's own command back out of a jail_command wrapper (for logs and artifact records —
    PostToolUse sees the rewritten input). Anything that is not a wrapper passes through."""
    import shlex

    m = _JAIL_RE.match(cmd.strip())
    if not m:
        return cmd
    try:
        inner = shlex.split(m.group("q"))[0]
    except ValueError:
        return cmd
    marker = "export PYTHONPATH="
    i = inner.rfind(marker)
    if i >= 0:
        j = inner.find("; ", i)
        return inner[j + 2:] if j >= 0 else inner
    parts = inner.split("; ")
    return "; ".join(p for p in parts if not p.startswith(("umask ", "cd ", "export ")))


def decide(tool_name: str, tool_input: dict, boundary: Boundary, cwd: Path) -> tuple[bool, str]:
    """(allow, reason). The single decision both the can_use_tool callback and the PreToolUse hook
    (which is what actually sees Read/Grep/Glob — those never reach can_use_tool) consult."""
    tin = tool_input or {}
    raw = tin.get("file_path") or tin.get("path") or tin.get("notebook_path") or ""
    if tool_name in WRITE_TOOLS:
        p = _resolve(raw, cwd)
        if p is None:
            return False, "REFUSED: a write needs a path"
        if ".git" in Path(str(raw)).parts or ".git" in p.parts:
            # the write runs as the operator: git state here is what the harness's git would run
            return False, (
                "REFUSED: git internals are not yours to write (the harness keeps history)"
            )
        replaced = [r for r in boundary.writable if _pinned_root(r, boundary.pinned) is None]
        if replaced:
            return False, (
                "REFUSED: your workspace or scratch directory was replaced since the task started "
                f"({', '.join(str(r) for r in replaced)}); writes are off for this task"
            )
        if not _under(p, boundary.writable, boundary.pinned):
            return False, (
                "REFUSED: writes are allowed only in your workspace and this task's "
                f"scratch directory (got {p})"
            )
        return True, "ok"
    if tool_name in READ_TOOLS:
        if tool_name == "Glob":
            pat = str(tin.get("pattern") or "")
            if pat.startswith(("/", "~")) or ".." in pat:
                return False, "REFUSED: use a relative pattern under a readable path"
        if not raw:
            # a bare Grep/Glob defaults to the CWD (the scratch dir) — that is inside the boundary
            return True, "ok"
        p = _resolve(raw, cwd)
        if (p is None or not _under(p, boundary.readable, boundary.pinned)
                or _under(p, boundary.denied_read)):
            return (
                False,
                "REFUSED: reads are limited to refs/, the platform source, your workspace and "
                "your scratch",
            )
        return True, "ok"
    if tool_name == "Bash":
        cmd = str(tin.get("command") or "")
        hit = next((frag for frag in BASH_DENY_PATHS if frag in cmd.replace("~", "/")), None)
        if hit:
            return False, (
                f"REFUSED: `{hit}` is outside your boundary (secrets, the bag store, the repo's "
                "git state)"
            )
        can = BASH_DENY_CAN.search(cmd)
        if can:
            return False, (
                f"REFUSED: `{can.group(0)}` — the grippers' CAN buses are reached only through "
                "the device tools; the jail refuses raw CAN sockets"
            )
        m = BASH_DENY.search(cmd)
        if m:
            return False, (
                f"REFUSED: `{m.group(0).strip()}` is outside this lane (git state, deletion, "
                "privilege, robot recipes, network, installs). Run your code with the `python` on "
                "your PATH (numpy, scipy, PIL, mujoco and asena are installed); motion goes "
                "through "
                "the device tools."
            )
        return True, "ok"
    if tool_name in SESSION_TOOLS or tool_name.startswith("mcp__device__"):
        return True, "ok"
    return False, f"REFUSED: {tool_name} is not part of this lane's tool surface"


def artifact_record(
    tool_name: str, tool_input: dict, layout: Layout, cwd: Path, task_id: str
) -> dict | None:
    """The PostToolUse artifact: what the agent wrote or looked at, hashed, inline when small.
    None when the tool touched nothing recordable."""
    tin = tool_input or {}
    raw = tin.get("file_path") or tin.get("path") or tin.get("notebook_path")
    if tool_name in WRITE_TOOLS or (tool_name == "Read" and raw):
        p = _resolve(str(raw), cwd)
        if p is None or not p.is_file():
            return None
        data = p.read_bytes()
        rec = {
            "task_id": task_id,
            "tool": tool_name,
            "path": str(p),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "t": time.time(),
            "kind_of": "read" if tool_name == "Read" else "write",
        }
        if len(data) <= ARTIFACT_INLINE_MAX and p.suffix.lower() in INLINE_SUFFIXES:
            rec["inline_b64"] = base64.b64encode(data).decode()
            rec["mime"] = _mime(p.suffix.lower())
        return rec
    if tool_name == "Bash":
        return {
            "task_id": task_id,
            "tool": "Bash",
            "command": unjail_command(str(tin.get("command") or ""))[:2000],
            "t": time.time(),
            "kind_of": "run",
        }
    return None


def _mime(suffix: str) -> str:
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".json": "application/json",
        ".npz": "application/octet-stream",
    }.get(suffix, "text/plain")


def verdict_for(event: dict, task_id: str) -> dict | None:
    """The human's per-task verdict off the operator-events lane: kind task_verdict for THIS task
    with verdict in {completed, not_completed, aborted}; anything else is ignored."""
    if not isinstance(event, dict) or event.get("kind") != "task_verdict":
        return None
    if str(event.get("task_id") or "") != task_id:
        return None
    v = str(event.get("verdict") or "").lower().replace(" ", "_")
    if v not in ("completed", "not_completed", "aborted"):
        return None
    return {
        "verdict": v,
        "feedback": str(event.get("feedback") or "").strip()[:2000],
        "by": str(event.get("by") or "human"),
        "t": event.get("t"),
    }


def note_prompt(notes: list[dict]) -> str:
    """The person's deck notes, handed to the agent as the next user message. The run
    was interrupted to deliver them: say so, so a half-finished step is re-done, not assumed."""
    lines = ["The person watching the deck sent you a message while you were working. Your last "
             "step may have been cut short — check before assuming it finished."]
    for n in notes:
        lines.append(f"- {str(n.get('text', '')).strip()}")
    lines.append("Take it into account, answer briefly if it was a question, then continue the "
                 "task.")
    return "\n".join(lines)


def resume_prompt(task_text: str) -> str:
    """The first message of a resumed session: same conversation, same scratch, same jail;
    the run was interrupted by the platform or the person, not by anything the agent did."""
    return (
        "Your session was interrupted and has been resumed with your context intact. Your scratch "
        "directory is as you left it; any tool call that was in flight did not complete — check "
        "before assuming it did. The task is unchanged:\n\n" + task_text.strip()
        + "\n\nContinue from where you were."
    )


def reflection_prompt(verdict: dict, task_text: str) -> str:
    fb = verdict["feedback"] or "(no further comment)"
    head = (
        f"The person's verdict on the task “{task_text.strip()[:300]}” is: "
        f"**{verdict['verdict']}**. Their feedback: {fb}\n\n"
    )
    body = (
        "Reflect before the next task. In workspace/notes.md write what you learned — the "
        "reasons your proposals were declined, what the feedback tells you, what you would do "
        "differently — as dated, stamped lessons, not a log. If a piece of code you wrote this "
        "task is worth keeping, save it under workspace/skills/ with a docstring saying what it "
        "is for and what it assumes. Motion is disabled during this reflection."
    )
    return head + body


def task_id_now(now: float | None = None) -> str:
    return time.strftime("task-%Y%m%d-%H%M%S", time.localtime(now or time.time()))
