"""coding-agent — one task, one Claude Agent SDK session, natively.

    uv run python scripts/coding_agent/run_agent.py --task "walk to the nearest chair"
    uv run python scripts/coding_agent/run_agent.py --task "..." --no-verdict   # dev: no verdict wait

What happens:
  1. preamble — the brief (refs/brief_coding_agent.md) is the system prompt; turn 1 carries the
     agent's notes tail, its skills index, normal.md and the task text (preamble.compose).
  2. the task — the agent looks, writes and runs code in scratch/<task_id>/, proposes motion
     through the device MCP tools (raw arm); every proposal waits on the human's card; a denial
     returns the human's reason verbatim. Bash is allowed; the OS jail on the Thor and the gate here
     keep it inside workspace/ + scratch/.
  3. done — when the agent's turn ends, the harness publishes task_declared_done with its last words
     and waits for the human's verdict (task_verdict on the operator-events lane, from the deck).
  4. reflect — one more turn in the same session: the verdict + feedback; motion disabled; notes and
     skills get written.
  5. commit — workspace/ is committed (external gitdir, scripts/coding_agent/workspace_git); the
     transcript tee and the artifact records already rode the events lane into the bag.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/coding_agent"))
import harness  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("CAPRA_AGENT_ROOT") or "~/capra_agent").expanduser()


class Tee:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, line: str) -> None:
        with harness.open_harness_file(self.path, "a") as f:
            f.write(line + "\n")


def post_note(device_url: str, kind: str, **fields) -> dict:
    """A harness annotation on the operator-events lane (tokenless from loopback).
    Best-effort: the lane is the tape, never a gate."""
    body = json.dumps({"params": {"kind": kind, **fields}}, default=str).encode()
    req = urllib.request.Request(
        f"{device_url}/operator/note",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3.0) as r:
            return json.loads(r.read())
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}"[:200]}


class VerdictListener(threading.Thread):
    """Subscribes to the device events PUB from TASK START, so a verdict the human clicks while the
    agent is still composing its last message is not lost (the PUB has no history). Also collects
    the person's notes to the agent (`human_note`): each is queued and, when a loop and
    client are attached, the current run is interrupted so the note is read at the next step."""

    def __init__(self, events_sub: str, task_id: str, tee) -> None:
        super().__init__(daemon=True, name="verdict-listener")
        self.events_sub, self.task_id, self.tee = events_sub, task_id, tee
        self.result: dict | None = None
        self.got = threading.Event()
        self._stop = threading.Event()
        self.notes: list[dict] = []
        self._notes_lock = threading.Lock()
        self.loop = None
        self.client = None

    def attach(self, loop, client) -> None:
        self.loop, self.client = loop, client

    def take_notes(self) -> list[dict]:
        with self._notes_lock:
            out, self.notes = self.notes, []
        return out

    def _on_note(self, ev: dict) -> None:
        with self._notes_lock:
            self.notes.append(ev)
        self.tee(f"- note from the person: {str(ev.get('text'))[:200]}")
        if self.loop is not None and self.client is not None:
            # best effort: end the current run so the note is read now, not after the task
            async def _interrupt():
                try:
                    await self.client.interrupt()
                except Exception as exc:  # noqa: BLE001
                    self.tee(f"- (interrupt not delivered: {type(exc).__name__}; the note waits)")

            try:
                self.loop.call_soon_threadsafe(
                    lambda: __import__("asyncio").ensure_future(_interrupt())
                )
            except RuntimeError:
                pass

    def run(self) -> None:
        import zmq

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.RCVTIMEO, 500)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.events_sub)
        try:
            while not self._stop.is_set() and not self.got.is_set():
                try:
                    parts = sock.recv_multipart()
                except zmq.Again:
                    continue
                for part in parts:
                    try:
                        ev = json.loads(part)
                    except ValueError:
                        continue
                    tid = str(ev.get("task_id") or "")
                    if ev.get("kind") == "human_note" and tid in ("", self.task_id):
                        self._on_note(ev)
                        continue
                    v = harness.verdict_for(ev, self.task_id)
                    if v:
                        self.result = v
                        self.tee(f"- verdict received: {json.dumps(v)}")
                        self.got.set()
                        break
        finally:
            sock.close(linger=0)

    def wait(self, timeout_s: float) -> dict | None:
        return self.result if self.got.wait(timeout_s) else self.result

    def stop(self) -> None:
        self._stop.set()


MOTION_TOOLS = (
    "mcp__device__goto",
    "mcp__device__walk",
    "mcp__device__nudge",
    "mcp__device__upper_body",
    "mcp__device__gripper",  # the jaws move too
)


def make_gate(
    boundary: harness.Boundary, cwd: Path, phase: dict | None = None, jail: dict | None = None
):
    """phase = {"name": "task" | "reflection"}: during reflection the motion tools are denied HERE,
    in the process the SDK asks — 'motion is disabled during this reflection' is enforced, not
    said. jail = {"user", "group", "python_bin", "task_id"}: every allowed Bash command is
    rewritten to run as the jailed UNIX user; the SDK executes the rewritten command."""
    phase = phase if phase is not None else {"name": "task"}

    async def gate(tool_name, tool_input, ctx):
        from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

        if phase.get("name") == "reflection" and tool_name in MOTION_TOOLS:
            return PermissionResultDeny(
                message="REFUSED: motion is disabled during reflection — write the lesson; "
                "propose nothing"
            )
        ok, why = harness.decide(tool_name, tool_input or {}, boundary, cwd)
        if ok and jail and tool_name == "Bash":
            tin = dict(tool_input or {})
            tin["command"] = harness.jail_command(
                str(tin.get("command") or ""),
                jail["user"],
                jail["group"],
                cwd,
                cwd,
                jail.get("python_bin"),
                jail.get("task_id", ""),
                REPO,
            )
            return PermissionResultAllow(updated_input=tin)
        return (
            PermissionResultAllow(updated_input=tool_input)
            if ok
            else PermissionResultDeny(message=why)
        )

    return gate


def make_read_hook(boundary: harness.Boundary, cwd: Path):
    """Read/Grep/Glob never reach can_use_tool (auto-permitted by the CLI); the PreToolUse hook is
    the layer that sees them."""

    async def hook(input_data, tool_use_id, context):
        tool = str(input_data.get("tool_name") or "")
        ok, why = harness.decide(tool, input_data.get("tool_input") or {}, boundary, cwd)
        if ok:
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": why,
            }
        }

    return hook


def make_toolcall_hook(layout: harness.Layout, device_url: str):
    """PreToolUse on every tool: the deck's action log. Inputs are clipped; a Read/Write path or
    a Bash command is what a person needs to follow along."""

    async def hook(input_data, tool_use_id, context):
        tool = str(input_data.get("tool_name") or "")
        tin = input_data.get("tool_input") or {}
        short = tin.get("command") or tin.get("file_path") or tin.get("pattern") or ""
        if not short:
            short = json.dumps(tin, default=str)
        post_note(
            device_url,
            "tool_call",
            task_id=layout.task_id,
            tool=tool,
            input=str(short)[:400],
            tool_use_id=tool_use_id,
            t=time.time(),
        )
        return {}

    return hook


def make_artifact_hook(layout: harness.Layout, cwd: Path, device_url: str, tee):
    async def hook(input_data, tool_use_id, context):
        tool = str(input_data.get("tool_name") or "")
        rec = harness.artifact_record(
            tool, input_data.get("tool_input") or {}, layout, cwd, layout.task_id
        )
        if rec:
            rec["tool_use_id"] = tool_use_id
            post_note(device_url, "artifact", **rec)
            tee(
                f"- artifact: {tool} {rec.get('path') or rec.get('command', '')[:80]} "
                f"({rec.get('bytes', '')}{' inline' if 'inline_b64' in rec else ''})"
            )
        return {}

    return hook


def build_preamble(layout: harness.Layout, task_text: str, device_url: str) -> str:
    import preamble

    tools = {}
    try:
        with urllib.request.urlopen(f"{device_url}/tools", timeout=3.0) as r:
            tools = json.loads(r.read())
    except Exception:  # noqa: BLE001
        pass
    refs = layout.workspace / "refs"
    mech = {
        "task_id": layout.task_id,
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "toolset": tools.get("toolset", "unknown"),
        "tools": ", ".join(tools.get("tools", [])) or "unknown",
        "scratch_dir": str(layout.scratch),
        "workspace_dir": str(layout.workspace),
        "refs_dir": str(refs),
        "repo_dir": str(REPO),
        "run_code": "run scripts with `python` (numpy, scipy, PIL, mujoco and the capra package "
        "are "
        "installed; there is no network and nothing to install)",
        "robot_model": str(refs / "robot"),
        "device_http": device_url,
        "read_first": " ".join(str(refs / n) for n in ("safety.md", "INDEX.md")),
    }
    return preamble.compose(layout.workspace, task_text, mech)["text"]


async def run(args) -> int:
    from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, HookMatcher

    resuming = bool(args.resume)
    layout = harness.Layout(
        Path(args.root).expanduser(), args.resume or args.task_id or harness.task_id_now()
    ).ensure()
    tee = Tee(layout.transcripts / f"{layout.task_id}.md")
    session_file = layout.transcripts / f"{layout.task_id}.session"
    task_file = layout.transcripts / f"{layout.task_id}.task"
    if resuming:
        if not session_file.exists():
            print(
                f"no saved session for {layout.task_id} ({session_file}) — cannot resume",
                file=sys.stderr,
            )
            return 2
        if not args.task and task_file.exists():
            args.task = task_file.read_text()
    elif args.task:
        with harness.open_harness_file(task_file) as f:
            f.write(args.task)
    if not args.task:
        print("--task is required (or --resume of a task whose text was saved)", file=sys.stderr)
        return 2
    _seen_sid = {"v": session_file.read_text().strip() if session_file.exists() else ""}

    def _on_session(sid: str) -> None:  # persisted so --resume can pick the conversation up
        if sid != _seen_sid["v"]:
            _seen_sid["v"] = sid
            with harness.open_harness_file(session_file) as f:
                f.write(sid)
            tee(f"- session `{sid}`")

    boundary = harness.Boundary.for_task(layout, REPO)
    cwd = layout.scratch
    link = layout.workspace / "refs"  # the frozen refs, reachable from the workspace
    if not link.exists():
        link.symlink_to(REPO / "refs")
    phase = {"name": "task"}
    jail = None
    if args.jail_user:
        os.umask(0o002)  # what the harness writes stays group-readable for the jailed user
        jail = {
            "user": args.jail_user,
            "group": args.jail_group,
            "python_bin": args.python_bin,
            "task_id": layout.task_id,
        }
    os.environ["TMPDIR"] = str(cwd)
    brief = (REPO / "refs/brief_coding_agent.md").read_text()
    opts = ClaudeAgentOptions(
        system_prompt=brief,
        mcp_servers={"device": {"type": "http", "url": f"{args.device}/mcp"}},
        allowed_tools=[],
        disallowed_tools=["WebFetch", "WebSearch"],
        permission_mode="default",
        can_use_tool=make_gate(boundary, cwd, phase, jail),
        hooks={
            "PreToolUse": [
                HookMatcher(matcher="Read|Grep|Glob|LS", hooks=[make_read_hook(boundary, cwd)]),
                HookMatcher(matcher=None, hooks=[make_toolcall_hook(layout, args.device)]),
            ],
            "PostToolUse": [
                HookMatcher(
                    matcher="Write|Edit|MultiEdit|NotebookEdit|Read|Bash",
                    hooks=[make_artifact_hook(layout, cwd, args.device, tee)],
                )
            ],
        },
        setting_sources=[],
        model=args.model,
        extra_args={"effort": args.effort},
        max_turns=args.max_turns,
        max_buffer_size=512 * 1024 * 1024,
        cwd=str(cwd),
        env={"TMPDIR": str(cwd), "CAPRA_AGENT_TASK": layout.task_id},
        **({"cli_path": args.cli_path} if args.cli_path else {}),
        **({"resume": _seen_sid["v"]} if resuming else {}),
    )
    tee(
        f"# {layout.task_id} — {time.strftime('%Y-%m-%d %H:%M:%S')} model={args.model} "
        f"effort={args.effort}\n\n"
        f"task: {args.task}\n"
    )
    if resuming:
        tee(f"\n**resumed** {time.strftime('%Y-%m-%d %H:%M:%S')} session {_seen_sid['v']}\n")
        post_note(
            args.device,
            "agent_text",
            task_id=layout.task_id,
            t=time.time(),
            text=f"[harness] session resumed by the operator (task {layout.task_id})",
        )
    else:
        post_note(
            args.device,
            "task_start",
            task_id=layout.task_id,
            task=args.task,
            t=time.time(),
            model=args.model,
            effort=args.effort,
        )
    final_text = ""
    t0 = time.time()
    listener = None
    if not args.no_verdict:
        listener = VerdictListener(args.events_sub, layout.task_id, tee)
        listener.start()
    async with ClaudeSDKClient(options=opts) as client:
        if listener is not None:
            listener.attach(asyncio.get_event_loop(), client)
        if resuming:
            await client.query(harness.resume_prompt(args.task))
        else:
            await client.query(build_preamble(layout, args.task, args.device))
        final_text = await _drain(client, tee, args.device, layout.task_id, _on_session)
        # the person's notes: each interrupts the run; hand them over and let the agent
        # continue, until a run ends with nothing pending
        while listener is not None and listener.notes:
            notes = listener.take_notes()
            await client.query(harness.note_prompt(notes))
            final_text = await _drain(client, tee, args.device, layout.task_id, _on_session)
        if listener is not None:
            listener.client = None  # from here a note no longer interrupts (the agent is idle)
        post_note(
            args.device,
            "task_declared_done",
            task_id=layout.task_id,
            text=final_text[:4000],
            t=time.time(),
            elapsed_s=round(time.time() - t0, 1),
        )
        tee(f"\n**declared done** after {time.time() - t0:.0f} s:\n{final_text[:2000]}\n")
        verdict = None
        if listener is not None:
            tee(f"- waiting up to {args.verdict_timeout_s:.0f} s for the human's verdict…")
            verdict = await asyncio.to_thread(listener.wait, args.verdict_timeout_s)
            listener.stop()
            if verdict is None:
                tee("- no verdict arrived; reflecting on the task alone")
        vtxt = verdict or {"verdict": "no verdict given", "feedback": ""}
        late = listener.take_notes() if listener is not None else []
        if late:
            vtxt = {
                **vtxt,
                "feedback": (
                    vtxt.get("feedback", "")
                    + "\n"
                    + "\n".join("The person also said: " + str(n.get("text")) for n in late)
                ).strip(),
            }
        phase["name"] = "reflection"  # motion tools denied by the gate from here on
        await client.query(harness.reflection_prompt(vtxt, args.task))
        try:
            refl = await asyncio.wait_for(
                _drain(client, tee, args.device, layout.task_id), timeout=args.reflection_timeout_s
            )
        except TimeoutError:
            # a reflection is a write-up, not a research project (a pose search inside one can
            # run for many minutes). Interrupt, keep what is on disk, say so.
            tee(f"- reflection cut off after {args.reflection_timeout_s:.0f} s")
            try:
                await client.interrupt()
            except Exception:  # noqa: BLE001
                pass
            refl = (
                f"[harness] reflection cut off after {args.reflection_timeout_s:.0f} s; "
                "the notes and skills written so far stand"
            )
        post_note(
            args.device,
            "reflection",
            task_id=layout.task_id,
            text=refl[:4000],
            t=time.time(),
            verdict=vtxt.get("verdict"),
        )
    _commit_workspace(layout, tee)
    return 0


async def _drain(
    client, tee, device_url: str | None = None, task_id: str = "", on_session=None
) -> str:
    last_text = ""
    async for msg in client.receive_response():
        kind = type(msg).__name__
        if on_session is not None:
            sid = getattr(msg, "session_id", None) or (
                (getattr(msg, "data", None) or {}).get("session_id")
                if kind == "SystemMessage"
                else None
            )
            if sid:
                on_session(str(sid))
        if kind == "AssistantMessage":
            for b in getattr(msg, "content", []) or []:
                bt = type(b).__name__
                if bt == "TextBlock":
                    last_text = b.text
                    tee(f"\n**[{time.strftime('%H:%M:%S')}] agent:** {b.text}")
                    if device_url:  # the deck's narration lane
                        post_note(
                            device_url,
                            "agent_text",
                            task_id=task_id,
                            text=str(b.text)[:2000],
                            t=time.time(),
                        )
                elif bt == "ToolUseBlock":
                    tee(f"- `{b.name}` {json.dumps(b.input, default=str)[:300]}")
        elif kind == "ResultMessage":
            turns, cost = getattr(msg, "num_turns", None), getattr(msg, "total_cost_usd", None)
            tee(f"\n_(turns={turns} cost_usd={cost})_")
            if getattr(msg, "result", None):
                last_text = str(msg.result)
    return last_text


def workspace_gitdir(root: Path) -> Path:
    """Where the workspace's history lives. Inside the root only while no other user can
    write the root: in the Thor's shared root (setgid, group-writable) the jailed user could plant
    hooks or config in a gitdir, or swap the whole gitdir, and the harness's git would run it as
    the operator. There it lives under ~/.capra_agent (0700) instead. CAPRA_AGENT_GITDIR
    overrides."""
    env = os.environ.get("CAPRA_AGENT_GITDIR")
    if env:
        return Path(env).expanduser()
    try:
        shared = bool(root.stat().st_mode & 0o022)
    except OSError:
        shared = False
    if not shared:
        return root / "workspace.git"
    slug = str(root.resolve()).strip("/").replace("/", "_") or "root"
    return Path("~/.capra_agent").expanduser() / slug / "workspace.git"


def _private_parent(gitdir: Path) -> None:
    """Create the gitdir's parents 0700 and refuse any that another user could write."""
    import workspace_git

    home = Path("~/.capra_agent").expanduser()
    chain = [gitdir.parent]
    if home in gitdir.parents:
        chain = [p for p in reversed(gitdir.parents) if p == home or home in p.parents]
    for p in chain:
        p.mkdir(mode=0o700, exist_ok=True)
        st = p.stat()
        if st.st_uid != os.getuid() or st.st_mode & 0o022:
            raise workspace_git.GitError(
                f"{p} is writable by another user (mode {oct(st.st_mode & 0o777)}) — the "
                "workspace history must live where only the harness can write")


def _commit_workspace(layout: harness.Layout, tee) -> None:
    try:
        import workspace_git

        gitdir = workspace_gitdir(layout.root)
        legacy = layout.root / "workspace.git"
        if gitdir != legacy:
            _private_parent(gitdir)
            if legacy.exists() and not gitdir.exists():
                aside = workspace_git.adopt(legacy, gitdir, layout.workspace)
                tee(f"- workspace history moved out of the shared root to {gitdir} "
                    f"(the old gitdir is left at {aside}; git never ran in it)")
        workspace_git.init(gitdir, layout.workspace)
        workspace_git.commit(gitdir, layout.workspace, layout.task_id, tag="coding-agent")
        tee(f"- workspace committed ({gitdir})")
    except Exception as exc:  # noqa: BLE001 — the memory must survive a commit hiccup
        tee(f"- workspace commit skipped: {type(exc).__name__}: {exc}")


def _detach(argv: list[str]) -> int:
    """Re-exec this runner as its own session so it outlives the caller's shell (a task runs for
    an hour; ssh and a command-running tool both cap foreground commands). Log and pid land in
    the root."""
    import subprocess

    root = Path(os.environ.get("CAPRA_AGENT_ROOT", "~/capra_agent")).expanduser()
    for i, a in enumerate(argv):
        if a == "--root" and i + 1 < len(argv):
            root = Path(argv[i + 1]).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    # opened before the spawn: a planted link must stop the launch, not leave a child untracked
    pid_file = harness.open_harness_file(root / "run_agent.pid")
    log = harness.open_harness_file(root / "run_agent.log", "ab")
    args = [a for a in argv if a != "--detach"]
    p = subprocess.Popen(
        [sys.executable, __file__, *args],
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        cwd=str(REPO),
    )
    with pid_file:
        pid_file.write(str(p.pid))
    print(f"detached run_agent pid {p.pid}; log {root / 'run_agent.log'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", default="", help="the task, in the human's words")
    ap.add_argument(
        "--resume",
        default="",
        help="task id of a stopped task: continue its SDK session (same scratch, same "
        "jail) from the saved session id; the task text is read back if omitted",
    )
    ap.add_argument("--task-id", default="", help="override the task id (default: task-<stamp>)")
    ap.add_argument(
        "--root",
        default=str(DEFAULT_ROOT),
        help="CAPRA_AGENT_ROOT: workspace/, scratch/, transcripts/",
    )
    ap.add_argument(
        "--device", default="http://127.0.0.1:5580", help="device server HTTP (MCP at /mcp)"
    )
    ap.add_argument(
        "--events-sub", default="tcp://127.0.0.1:5581", help="device operator-events PUB to wait on"
    )
    ap.add_argument("--model", default="claude-fable-5-1")
    ap.add_argument("--effort", default="max")
    ap.add_argument("--max-turns", type=int, default=2000)
    ap.add_argument("--verdict-timeout-s", type=float, default=900.0)
    ap.add_argument(
        "--reflection-timeout-s",
        type=float,
        default=600.0,
        help="the reflection is a write-up: interrupted after this many seconds",
    )
    ap.add_argument(
        "--no-verdict", action="store_true", help="dev: do not wait for the human's verdict"
    )
    ap.add_argument(
        "--jail-user",
        default=os.environ.get("CAPRA_JAIL_USER", ""),
        help="run every agent Bash command as this UNIX user via sudo -n ("
        "the Thor: capra-agent, set up by scripts/g1/thor_agent_jail.sh)",
    )
    ap.add_argument("--jail-group", default="capra")
    ap.add_argument(
        "--cli-path",
        default=os.environ.get("CAPRA_CLAUDE_CLI", ""),
        help="the claude CLI binary when it is not on PATH (the Thor: ~/.local/bin/claude)",
    )
    ap.add_argument(
        "--python-bin",
        default=sys.executable,
        help="the interpreter put first on the jailed PATH (has numpy/scipy/PIL/mujoco/capra)",
    )
    ap.add_argument(
        "--detach", action="store_true", help="run as its own session; log and pid in the root"
    )
    args = ap.parse_args()
    if args.jail_user:
        # before the detach, so the deck relays the refusal instead of a log line
        problem = harness.jail_preflight(args.jail_user, args.jail_group)
        if problem:
            print(f"cannot start a jailed task: {problem}", file=sys.stderr)
            return 2
    if args.detach:
        return _detach(sys.argv[1:])
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
