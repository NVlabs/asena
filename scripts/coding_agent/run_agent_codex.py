#!/usr/bin/env python3
"""coding-agent on the Codex runtime: the same lane, a different model.

Everything the lane promises stays where it is enforced — motion proposals are cards a
person approves on the deck, the device server refuses motion tools in the reflection phase, the
jailed user cannot reach anything but the device server — only the process that thinks changes:
`codex app-server` (the official Python SDK `openai-codex`) instead of the Claude Agent SDK.

    run_agent_codex.py --task "…" [--model gpt-6-astra] [--effort xhigh] [--detach]
        [--jail-user capra-agent --jail-group capra --codex-home /srv/capra_agent/codex_home
         --api-proxy http://127.0.0.1:3128]
    run_agent_codex.py --resume <task id>

What is different from run_agent.py, and why:
  * There is no per-tool-call gate in the SDK (approval modes are `auto_review` or `deny_all`),
    so the shell jail is the PROCESS: with --jail-user the whole `codex app-server` runs as the
    jailed user through the one sudoers rule, the seccomp wrapper, and its
    sandbox is `full-access` — the jail IS the sandbox; the preflight refuses to launch unless the
    wrapper is installed, current and filtering. Without --jail-user (a dry run on a laptop) the
    SDK's `workspace-write` sandbox confines the model's commands to the scratch directory with no
    network.
  * The reflection's motion denial is the device server's: this harness POSTs the phase to
    /phase with the gate token (readable by the operator user, never by the agent).
  * A person's note (deck SEND) is steered INTO the running turn (`TurnHandle.steer`) instead of
    interrupting it; the agent reads it at its next step, as on the Claude lane.
  * The thread id is the session: `transcripts/<task>.codex_thread`; --resume reopens it.

Reuses from run_agent.py: the transcript tee, the events lane (`post_note`), the verdict/notes
listener, the preamble, the workspace commit.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import harness  # noqa: E402
import run_agent  # noqa: E402  (Tee, post_note, VerdictListener, build_preamble, _commit_workspace)

RUNTIME = "codex"
#: Appended to the brief for this runtime only. Without it the model can call upper_body from
#: inside an exec/JS cell to coordinate a watcher: the motion becomes a background cell that hands
#: control back after 30 s, and the model spends minutes narrating "still awaiting approval" and
#: polling. The Claude lane blocks on the same call.
CODEX_TOOL_DISCIPLINE = """

## Tool discipline on this runtime (Codex)
- Call the device tools (state, observe, goto, walk, nudge, upper_body, gripper, head_look,
  point_to_3d, say, halt, escalate, listen, pano) DIRECTLY as tool calls, one at a time. Never
  call them from inside an exec / code cell or a script, and never run a background watcher
  around them.
- A motion tool (goto, walk, nudge, upper_body, gripper) returns only when the motion has ENDED:
  the card was answered, the walk arrived or stopped, the arms landed, the jaws stopped. Its
  return is your result — wait for it. Do not poll state() and do not report progress while it is
  pending; there is nothing to say until it returns. `NO ANSWER` means the person has not pressed
  GO or DENY yet: ask once (say), then wait again.
- The shell is for your own scripts (python) on files and images. Keep it short-running; a
  long-running cell is not how you wait for the robot.
"""
DEFAULT_MODEL = "gpt-6-astra"
DEFAULT_EFFORT = "xhigh"
#: the device tools the reflection must not reach; enforced by the device server's phase, listed
#: here only so the transcript can flag a call that slipped through
MOTION_TOOLS = tuple(n.replace("mcp__device__", "") for n in run_agent.MOTION_TOOLS)


def read_gate_token(path: str) -> str:
    try:
        return Path(path).expanduser().read_text().strip()
    except OSError:
        return ""


def device_phase(device_url: str, phase: str, token: str) -> dict:
    """Tell the device server which phase the lane is in (token-gated; the agent holds none)."""
    body = json.dumps({"params": {"phase": phase, "token": token}}).encode()
    req = urllib.request.Request(
        f"{device_url}/phase",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3.0) as r:
            return json.loads(r.read())
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}"[:200]}


def config_flags(model: str, effort: str, device_url: str, extra: dict | None = None) -> list[str]:
    """`--config key=value` pairs (TOML values) for the app-server: the model, its effort, the
    device MCP server, and no desktop notify hook (the operator's own config has one)."""
    kv = {
        "model": json.dumps(model),
        "model_reasoning_effort": json.dumps(effort),
        "mcp_servers.device.url": json.dumps(f"{device_url.rstrip('/')}/mcp/"),
        # a motion tool blocks until the person answers the card and the walk ends — many minutes;
        # the runtime's per-call timeout must not cut that (a cut call leaves the agent narrating
        # "still awaiting approval" and polling state() while its own upper_body call is pending)
        "mcp_servers.device.tool_timeout_sec": "1800",
        "mcp_servers.device.startup_timeout_sec": "30",
        # the device tools are DIRECT tool calls only — hidden from the exec/JS code cells, where
        # the model can wrap a motion in a background cell and poll it; a direct call blocks
        # until the motion ends, exactly as it does on the Claude lane
        "mcp_servers.device.omit_tools_from": '["code_mode"]',
        "notify": "[]",
        # parity with the Claude lane (disallowed WebFetch/WebSearch, no plugins): the hosted web
        # search runs on the API side where the jail cannot see it, so it is switched off here;
        # the plugin marketplace can pull a remote plugin (a "workspace-agents" one, say) into
        # the jail — nothing the lane asks for
        "web_search": json.dumps("disabled"),
        "features.web_search_request": "false",
        "features.plugins": "false",
        "features.plugin_sharing": "false",
        "features.recommended_plugins": "false",
    }
    kv.update(extra or {})
    out: list[str] = []
    for k, v in kv.items():
        out += ["--config", f"{k}={v}"]
    return out


def jail_argv(
    codex_bin: str,
    user: str,
    group: str,
    scratch: Path,
    codex_home: str,
    flags: list[str],
    api_proxy: str = "",
    task_id: str = "",
    python_bin: str = "",
) -> list[str]:
    """The app-server as the jailed user through the one sudoers rule (`unitree` may run
    exactly the seccomp wrapper as capra-agent, which execs bash with the filter attached,
    so the app-server and every tool it runs carry it). CODEX_HOME carries the jailed user's own
    auth and config; HTTPS_PROXY (an allow-listed CONNECT proxy on loopback) is the only road to
    the model API the nftables jail leaves open."""
    tmp = shlex.quote(str(scratch / "tmp"))
    env = f"umask 002; export HOME=/home/{user} CODEX_HOME={shlex.quote(codex_home)} TMPDIR={tmp}"
    if task_id:
        env += (
            f" CAPRA_AGENT_TASK={shlex.quote(task_id)}"  # the agent's skills read it (harness.py)
        )
    path_dirs = []
    if python_bin and "/" in python_bin:
        # the runtime venv first, so the agent's `python` is the one with numpy, PIL, mujoco and the
        # capra package — what the preamble promises and what the Claude lane's jailed Bash gets
        path_dirs.append(str(Path(python_bin).parent))
    if "/" in codex_bin:
        path_dirs.append(str(Path(codex_bin).parent))  # an npm wrapper finds its `node` beside it
    if path_dirs:
        env += " PATH=" + ":".join(shlex.quote(d) for d in path_dirs) + ':"$PATH"'
    if api_proxy:
        # loopback (the device MCP server) must never go through the API proxy
        env += (
            f" HTTPS_PROXY={shlex.quote(api_proxy)} HTTP_PROXY={shlex.quote(api_proxy)}"
            " NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost"
        )
    cmd = (
        f"{env}; mkdir -p {shlex.quote(str(scratch / 'tmp'))}; cd {shlex.quote(str(scratch))}; "
        f"exec {shlex.quote(codex_bin)} {' '.join(shlex.quote(f) for f in flags)} "
        "app-server --listen stdio://"
    )
    # a NON-login shell: a login shell's profile may write to stdout, and stdout IS the
    # app-server's JSON-RPC stream
    return ["/usr/bin/sudo", "-n", "-u", user, "-g", group, harness.JAIL_EXEC, "-c", cmd]


def _norm_type(item) -> str:
    return str(getattr(item, "type", "") or "").lower().replace("_", "").replace("-", "")


def _dump(obj, limit: int = 300) -> str:
    try:
        if hasattr(obj, "model_dump"):
            return json.dumps(obj.model_dump(mode="json"), default=str)[:limit]
        return json.dumps(obj, default=str)[:limit]
    except Exception:  # noqa: BLE001
        return str(obj)[:limit]


def resolve_codex_bin(name: str) -> str | None:
    """`codex` on PATH -> its absolute path (the SDK takes a path, not a name); '' -> the runtime
    in THIS venv: `<venv>/bin/codex` when the operator installed a newer release there (the SDK
    on PyPI can lag the CLI, and the model catalogue lives in the CLI), else the one BUNDLED with
    the SDK (`openai-codex-cli-bin`, in site-packages). Both live in the venv the jailed user may
    already traverse, while a symlink under ~/.local is behind a 0700 directory it may not
    ('Permission denied' at a jailed launch)."""
    import shutil

    if not name:
        # sys.prefix is the venv root (sys.executable resolved would lead to the base interpreter)
        venv_bin = Path(sys.prefix) / "bin" / "codex"
        if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
            return str(venv_bin)
        try:
            from codex_cli_bin import bundled_codex_path

            return str(bundled_codex_path())
        except Exception:  # noqa: BLE001 — no runtime package: the SDK will say so itself
            return None
    return name if "/" in name else (shutil.which(name) or name)


class CodexLane:
    """One task's Codex thread: start or resume, run turns with the lane's bookkeeping."""

    def __init__(self, args, layout: harness.Layout, tee, device_url: str) -> None:
        import openai_codex as oc

        self.oc = oc
        args.codex_bin = resolve_codex_bin(args.codex_bin) or args.codex_bin
        self.args, self.layout, self.tee, self.device_url = args, layout, tee, device_url
        extra = {}
        for kv in getattr(args, "codex_config", None) or []:
            k, _, v = str(kv).partition("=")
            if k and v:
                extra[k.strip()] = v.strip()
        flags = config_flags(args.model, args.effort, device_url, extra)
        scratch = layout.scratch
        if args.jail_user:
            argv = jail_argv(
                args.codex_bin,
                args.jail_user,
                args.jail_group,
                scratch,
                args.codex_home,
                flags,
                args.api_proxy,
                task_id=layout.task_id,
                python_bin=getattr(args, "python_bin", "") or sys.executable,
            )
            cfg = oc.CodexConfig(launch_args_override=tuple(argv), cwd=str(scratch))
            self.sandbox = oc.Sandbox.full_access  # the jail is the sandbox
            self.approval = oc.ApprovalMode.deny_all  # nothing may ask a person for shell approval
        else:
            (scratch / "tmp").mkdir(parents=True, exist_ok=True)
            cfg = oc.CodexConfig(
                codex_bin=resolve_codex_bin(args.codex_bin),
                config_overrides=tuple(f for f in flags if f != "--config"),
                cwd=str(scratch),
                env={
                    **os.environ,
                    "TMPDIR": str(scratch / "tmp"),
                    "CAPRA_AGENT_TASK": layout.task_id,
                },
            )
            self.sandbox = oc.Sandbox.workspace_write  # laptop dry run: scratch only, no network
            self.approval = oc.ApprovalMode.auto_review
        self.codex = oc.Codex(cfg)
        self.codex.__enter__()
        self.thread = None
        self.handle = None
        self.last_text = ""
        self.unknown: dict[str, int] = {}

    def start(self, thread_id: str | None) -> str:
        # The brief is the lane's standing instruction — "Your model of the world", the notes, the
        # skills, how to move. The Claude runner (run_agent.py) makes it the system prompt; here it
        # is the thread's developer instructions (without them the Codex agent reads the file once,
        # never names what it sees and never saves a lesson).
        brief = ""
        try:
            brief = (REPO / "refs/brief_coding_agent.md").read_text()
        except OSError:
            pass
        kw = dict(
            model=self.args.model,
            cwd=str(self.layout.scratch),
            sandbox=self.sandbox,
            approval_mode=self.approval,
        )
        if brief:
            kw["developer_instructions"] = brief + CODEX_TOOL_DISCIPLINE
        if thread_id:
            self.thread = self.codex.thread_resume(thread_id, **kw)
        else:
            self.thread = self.codex.thread_start(ephemeral=False, **kw)
        return str(self.thread.id)

    def close(self) -> None:
        try:
            self.codex.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass

    # ---- one turn ---------------------------------------------------------------------------
    def turn(self, text: str, listener=None, timeout_s: float | None = None) -> str:
        """Run one turn, stream its items to the transcript and the deck, steer the person's notes
        into it, return the agent's last words. `timeout_s` interrupts (the reflection cap)."""
        kw = {}
        if self.args.effort:
            kw["effort"] = self.args.effort
        try:
            self.handle = self.thread.turn(text, **kw)
        except TypeError as exc:
            if "effort" not in str(exc):  # an SDK without the knob, not a bug of ours
                raise
            self.handle = self.thread.turn(text)
        self.last_text = ""
        steer_ok = True  # after one failed steer the turn is over; keep the notes, stop trying
        deadline = time.monotonic() + timeout_s if timeout_s else None
        timer = None
        if deadline:

            def _cut():
                try:
                    self.tee(f"- turn cut off after {timeout_s:.0f} s")
                    self.handle.interrupt()
                except Exception:  # noqa: BLE001
                    pass

            timer = threading.Timer(timeout_s, _cut)
            timer.daemon = True
            timer.start()
        try:
            for n in self.handle.stream():
                self._dispatch(n)
                if steer_ok and listener is not None and listener.notes:
                    batch = listener.take_notes()
                    for i, note in enumerate(batch):
                        txt = harness.note_prompt([note])
                        try:
                            self.handle.steer(txt)
                            self.tee(
                                f"- steered a note into the turn: {str(note.get('text', ''))[:120]}"
                            )
                        except Exception as exc:  # noqa: BLE001 — the turn just ended
                            # give back THIS note and every note drained behind it (re-queueing
                            # only the failing one would lose the rest of the batch); the next
                            # turn delivers them in order
                            rest = batch[i:]
                            lock = getattr(listener, "_notes_lock", None)
                            if lock is not None:
                                with lock:
                                    listener.notes[0:0] = rest
                            else:
                                listener.notes[0:0] = rest
                            steer_ok = False
                            self.tee(
                                f"- {len(rest)} note(s) kept for the next turn "
                                f"({type(exc).__name__})"
                            )
                            break  # the stream keeps flowing
        finally:
            if timer is not None:
                timer.cancel()
        return self.last_text

    def _artifact(self, tool: str, tool_input: dict) -> None:
        """The artifact lane, as the Claude lane's PostToolUse hook fills it: what the
        agent wrote (hashed, inline when small) or ran. The deck counts and shows them."""
        try:
            rec = harness.artifact_record(
                tool, tool_input, self.layout, self.layout.scratch, self.layout.task_id
            )
        except Exception:  # noqa: BLE001 — a record that cannot be built is not an event
            rec = None
        if rec:
            run_agent.post_note(self.device_url, "artifact", **rec)
            self.tee(
                f"- artifact: {tool} {rec.get('path') or rec.get('command', '')[:80]} "
                f"({rec.get('bytes', '')}{' inline' if 'inline_b64' in rec else ''})"
            )

    def _dispatch(self, n) -> None:
        """One streamed notification. The SDK yields `Notification(method, payload)`; the payload
        is the typed object (ItemCompletedNotification with `.item`, ...) or a dict."""
        method = str(getattr(n, "method", "") or "")
        payload = getattr(n, "payload", n)
        item = getattr(payload, "item", None)
        if item is None and isinstance(payload, dict):
            item = payload.get("item")
        # ThreadItem is a union wrapper: the typed item sits under.root (agentMessage,
        # commandExecution, mcpToolCall, fileChange, reasoning, userMessage,...)
        while item is not None and hasattr(item, "root") and not hasattr(item, "type"):
            item = item.root
        if item is not None and hasattr(item, "root") and not isinstance(item, dict):
            inner = item.root
            if hasattr(inner, "type"):
                item = inner
        if not method:  # a typed object handed in directly (tests, older SDKs)
            method = {
                "ItemStartedNotification": "item/started",
                "ItemCompletedNotification": "item/completed",
                "ErrorNotification": "error",
            }.get(type(payload).__name__, type(payload).__name__)
        getf = (
            (lambda o, k, d=None: o.get(k, d))
            if isinstance(item, dict)
            else (lambda o, k, d=None: getattr(o, k, d))
        )
        if method == "item/started" and item is not None:
            t = (
                _norm_type(item)
                if not isinstance(item, dict)
                else str(item.get("type", "")).lower().replace("_", "")
            )
            if t == "commandexecution":
                cmd = getf(item, "command", "")
                self.tee(f"- `Bash` {str(cmd)[:300]}")
                run_agent.post_note(
                    self.device_url,
                    "tool_call",
                    task_id=self.layout.task_id,
                    tool="Bash",
                    input=str(cmd)[:800],
                    t=time.time(),
                    runtime=RUNTIME,
                )
            elif t == "mcptoolcall":
                tool = f"mcp__{getf(item, 'server', 'device')}__{getf(item, 'tool', '?')}"
                args = getf(item, "arguments", None)
                self.tee(f"- `{tool}` {_dump(args)}")
                if (
                    getf(item, "tool", "") in MOTION_TOOLS
                    and getattr(self.args, "_phase", "task") == "reflection"
                ):
                    self.tee(
                        "  ! a motion tool during reflection — the device server refuses it (phase)"
                    )
                run_agent.post_note(
                    self.device_url,
                    "tool_call",
                    task_id=self.layout.task_id,
                    tool=tool,
                    input=_dump(args, 800),
                    t=time.time(),
                    runtime=RUNTIME,
                )
            elif t == "filechange":
                run_agent.post_note(
                    self.device_url,
                    "tool_call",
                    task_id=self.layout.task_id,
                    tool="Write",
                    input=_dump(getf(item, "changes", None), 400),
                    t=time.time(),
                    runtime=RUNTIME,
                )
            return
        if method == "item/completed" and item is not None:
            t = (
                _norm_type(item)
                if not isinstance(item, dict)
                else str(item.get("type", "")).lower().replace("_", "")
            )
            if t == "agentmessage":
                text = str(getf(item, "text", "") or "")
                if text.strip():
                    self.last_text = text
                    self.tee(f"\n**[{time.strftime('%H:%M:%S')}] agent:** {text}")
                    run_agent.post_note(
                        self.device_url,
                        "agent_text",
                        task_id=self.layout.task_id,
                        text=text[:2000],
                        t=time.time(),
                    )
            elif t == "commandexecution":
                out = str(getf(item, "aggregated_output", "") or "")
                code = getf(item, "exit_code", None)
                self.tee(f"  ↳ exit {code}: {out[-400:]}" if out else f"  ↳ exit {code}")
                self._artifact("Bash", {"command": str(getf(item, "command", "") or "")})
            elif t == "filechange":
                for ch in getf(item, "changes", None) or []:
                    path = ch.get("path") if isinstance(ch, dict) else getattr(ch, "path", None)
                    if path:
                        self._artifact("Write", {"file_path": str(path)})
            elif t == "mcptoolcall":
                err = getf(item, "error", None)
                if err:
                    self.tee(f"  ↳ tool error: {_dump(err, 200)}")
            elif t == "error":
                self.tee(f"- error item: {_dump(item, 300)}")
            return
        if method == "error":
            self.tee(f"- error: {_dump(getattr(payload, 'error', payload), 300)}")
            return
        if (
            method in ("turn/started", "turn/completed")
            or "/delta" in method
            or method.startswith("thread/")
            or method.startswith("turn/diff/")  # 0.153: the turn's working-tree diff, not ours
        ):
            return
        self.unknown[method] = self.unknown.get(method, 0) + 1


def run(args) -> int:
    resuming = bool(args.resume)
    layout = harness.Layout(
        Path(args.root).expanduser(), args.resume or args.task_id or harness.task_id_now()
    ).ensure()
    tee = run_agent.Tee(layout.transcripts / f"{layout.task_id}.md")
    thread_file = layout.transcripts / f"{layout.task_id}.codex_thread"
    task_file = layout.transcripts / f"{layout.task_id}.task"
    if resuming:
        if not thread_file.exists():
            print(
                f"no saved Codex thread for {layout.task_id} ({thread_file}) — cannot resume",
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
    link = layout.workspace / "refs"
    if not link.exists():
        link.symlink_to(REPO / "refs")
    if args.jail_user:
        os.umask(0o002)
    token = read_gate_token(args.gate_token_file)
    if not token:
        tee(
            "- WARNING: no gate token readable — the device phase (reflection motion "
            "denial) cannot be set"
        )

    tee(f"# {layout.task_id} — runtime {RUNTIME}, model {args.model}, effort {args.effort}")
    tee(f"task: {args.task}\n")
    listener = (
        run_agent.VerdictListener(args.events_sub, layout.task_id, tee) if args.events_sub else None
    )
    if listener is not None:
        listener.start()
    proxy = None
    if args.jail_user and args.api_proxy == "auto":
        import api_proxy

        proxy = api_proxy.start_in_thread("127.0.0.1", 3128)
        args.api_proxy = "http://127.0.0.1:3128"
        tee(f"- model API proxy on {args.api_proxy} (allow: {', '.join(api_proxy.DEFAULT_ALLOW)})")
    lane = CodexLane(args, layout, tee, args.device)
    args._phase = "task"
    t0 = time.time()
    try:
        thread_id = lane.start(thread_file.read_text().strip() if resuming else None)
        with harness.open_harness_file(thread_file) as f:
            f.write(thread_id)
        tee(f"- codex thread `{thread_id}`" + (" (resumed)" if resuming else ""))
        run_agent.post_note(
            args.device,
            "task_start",
            task_id=layout.task_id,
            task=args.task[:400],
            model=args.model,
            effort=args.effort,
            runtime=RUNTIME,
            t=t0,
        )
        if resuming:
            final_text = lane.turn(harness.resume_prompt(args.task), listener)
        else:
            final_text = lane.turn(
                run_agent.build_preamble(layout, args.task, args.device), listener
            )
        while listener is not None and listener.notes:
            final_text = lane.turn(harness.note_prompt(listener.take_notes()), listener)
        run_agent.post_note(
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
            verdict = listener.wait(args.verdict_timeout_s)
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
                    + "\n".join("The person also said: " + str(n.get("text", "")) for n in late)
                ).strip(),
            }
        # ---- reflection: motion tools denied by the device server from here on
        args._phase = "reflection"
        r = device_phase(args.device, "reflection", token)
        tee(f"- device phase -> reflection: {r.get('status')} {r.get('message', '')}".rstrip())
        if r.get("status") == "ok":
            refl = lane.turn(
                harness.reflection_prompt(vtxt, args.task),
                None,
                timeout_s=args.reflection_timeout_s,
            )
        else:
            # NO reflection turn without the gate. This runtime has no client-side denial, so a
            # reflection with the motion tools live is not a risk the lane takes: a refused /phase
            # skips the turn, it is not only teed. The lesson is written by hand.
            refl = (
                "[harness] reflection skipped: the device's motion gate could not be set "
                f"({r.get('message') or r.get('status')}); the workspace stands as the task left it"
            )
            tee(f"- {refl}")
        run_agent.post_note(
            args.device,
            "reflection",
            task_id=layout.task_id,
            text=(refl or "(cut off)")[:4000],
            t=time.time(),
            verdict=vtxt.get("verdict"),
        )
        run_agent._commit_workspace(layout, tee)
        if lane.unknown:
            tee(f"- unhandled notifications: {lane.unknown}")
        return 0
    finally:
        device_phase(args.device, "idle", token)  # harmless when refused; clears a landed gate
        lane.close()
        if proxy is not None:
            proxy.close()
        if listener is not None:
            listener.stop() if hasattr(listener, "stop") else None


def _detach(argv: list[str]) -> int:
    import subprocess

    root = Path(os.environ.get("CAPRA_AGENT_ROOT", "~/capra_agent")).expanduser()
    for i, a in enumerate(argv):
        if a == "--root" and i + 1 < len(argv):
            root = Path(argv[i + 1]).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    # opened before the spawn: a planted link must stop the launch, not leave a child untracked
    pid_file = harness.open_harness_file(root / "run_agent_codex.pid")
    log = harness.open_harness_file(root / "run_agent_codex.log", "ab")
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
    # a child that dies in its first seconds (SDK import, proxy port taken) must fail the LAUNCH,
    # not just the log (otherwise the deck says "started" over a dead harness)
    try:
        rc = p.wait(timeout=2.5)
    except subprocess.TimeoutExpired:
        rc = None
    if rc is not None:
        log.flush()
        tail = (root / "run_agent_codex.log").read_bytes()[-600:].decode(errors="replace")
        print(f"run_agent_codex exited at once with code {rc}:\n{tail}", file=sys.stderr)
        return rc or 1
    print(f"detached run_agent_codex pid {p.pid}; log {root / 'run_agent_codex.log'}")
    return 0


def preflight(args) -> str | None:
    """What must be true before the harness is worth starting — the deck relays this message,
    while the detached child's own failure would only reach the log."""
    try:
        import openai_codex  # noqa: F401
    except ImportError as exc:
        return f"the openai-codex SDK is not importable by {sys.executable}: {exc}"
    b = resolve_codex_bin(args.codex_bin) or ""
    if "/" not in b or not Path(b).exists():
        what = repr(args.codex_bin) if args.codex_bin else "the SDK's bundled runtime"
        return (
            f"codex runtime not found: {what} — pip install openai-codex (brings the runtime) or "
            "pass --codex-bin"
        )
    if getattr(args, "jail_user", ""):
        return harness.jail_preflight(args.jail_user, getattr(args, "jail_group", "") or "capra")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", default="")
    ap.add_argument("--task-id", default="")
    ap.add_argument("--resume", default="", help="task id whose Codex thread to reopen")
    ap.add_argument("--root", default=os.environ.get("CAPRA_AGENT_ROOT", "~/capra_agent"))
    ap.add_argument("--device", default="http://127.0.0.1:5580")
    ap.add_argument("--events-sub", default="tcp://127.0.0.1:5581")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument(
        "--effort", default=DEFAULT_EFFORT, help="Codex reasoning effort (xhigh is the top)"
    )
    ap.add_argument(
        "--codex-bin",
        default="",
        help="the codex binary; default: the runtime bundled with the openai-codex SDK",
    )
    ap.add_argument("--jail-user", default="")
    ap.add_argument("--jail-group", default="capra")
    ap.add_argument(
        "--python-bin",
        default=sys.executable,
        help="the runtime venv's python; its bin/ leads the jailed PATH (numpy, PIL, mujoco, capra "
        "package)",
    )
    ap.add_argument(
        "--codex-home",
        default="/srv/capra_agent/codex_home",
        help="CODEX_HOME for the jailed user (its auth.json and config.toml)",
    )
    ap.add_argument(
        "--api-proxy",
        default="",
        help="HTTPS CONNECT proxy the jailed user may use for the model API",
    )
    ap.add_argument(
        "--codex-config",
        action="append",
        default=[],
        metavar="KEY=TOML",
        help="extra `--config` for the runtime (repeatable), e.g. features.code_mode_host=false",
    )
    ap.add_argument("--gate-token-file", default="~/.capra/gate_token")
    ap.add_argument("--verdict-timeout-s", type=float, default=900.0)
    ap.add_argument("--reflection-timeout-s", type=float, default=600.0)
    ap.add_argument("--detach", action="store_true")
    args = ap.parse_args()
    problem = preflight(args)
    if problem:
        print(f"cannot start the Codex lane: {problem}", file=sys.stderr)
        return 2
    if args.detach:
        return _detach(sys.argv[1:])
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
