"""The coding-agent lane on the Codex runtime — a fake `openai_codex` drives the harness:
events reach the deck lane, notes are steered into the turn, the verdict flips the device phase
for the reflection, the jailed launch goes through the one sudoers rule."""

from __future__ import annotations

import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/coding_agent"))


# ---- a fake SDK -------------------------------------------------------------------------------


class _Item:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _N:
    """The SDK's shape: Notification(method, payload) with the typed payload carrying `.item`."""

    METHODS = {
        "ItemStartedNotification": "item/started",
        "ItemCompletedNotification": "item/completed",
        "TurnCompletedNotification": "turn/completed",
        "ErrorNotification": "error",
    }

    def __init__(self, cls: str, **kw):
        self.method = self.METHODS[cls]
        self.payload = types.SimpleNamespace(**kw)


class FakeHandle:
    def __init__(self, script, log):
        self.script, self.log = script, log
        self.steered = []

    def stream(self):
        yield from self.script

    def steer(self, text):
        self.steered.append(text)
        self.log.append(("steer", text))

    def interrupt(self):
        self.log.append(("interrupt",))


class FakeThread:
    def __init__(self, tid, scripts, log):
        self.id, self.scripts, self.log = tid, scripts, log

    def turn(self, text, **kw):
        self.log.append(("turn", text[:60], kw))
        script = self.scripts.pop(0) if self.scripts else []
        return FakeHandle(script, self.log)


class FakeCodex:
    def __init__(self, cfg):
        self.cfg = cfg
        FakeCodex.last = self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def thread_start(self, **kw):
        self.started = kw
        return FakeThread("thread-abc", FakeCodex.scripts, FakeCodex.log)

    def thread_resume(self, tid, **kw):
        self.resumed = (tid, kw)
        return FakeThread(tid, FakeCodex.scripts, FakeCodex.log)


def _fake_sdk(monkeypatch, scripts):
    mod = types.ModuleType("openai_codex")
    mod.Codex = FakeCodex
    mod.CodexConfig = lambda **kw: types.SimpleNamespace(**kw)
    mod.Sandbox = types.SimpleNamespace(
        full_access="full-access", workspace_write="workspace-write"
    )
    mod.ApprovalMode = types.SimpleNamespace(deny_all="deny_all", auto_review="auto_review")
    FakeCodex.scripts, FakeCodex.log = list(scripts), []
    monkeypatch.setitem(sys.modules, "openai_codex", mod)
    return mod


def _turn(*items):
    out = []
    for it in items:
        if it.type in ("command_execution", "mcp_tool_call", "file_change"):
            out.append(_N("ItemStartedNotification", item=it))
        out.append(_N("ItemCompletedNotification", item=it))
    out.append(_N("TurnCompletedNotification", thread_id="thread-abc", turn=None))
    return out


def test_jail_argv_goes_through_the_one_sudoers_rule(tmp_path):
    import run_agent_codex as rc

    argv = rc.jail_argv(
        "/home/unitree/.local/bin/codex",
        "capra-agent",
        "capra",
        tmp_path / "scratch",
        "/srv/capra_agent/codex_home",
        rc.config_flags("gpt-6-astra", "xhigh", "http://127.0.0.1:5580"),
        api_proxy="http://127.0.0.1:3128",
        task_id="task-20260909-1",
        python_bin="/home/unitree/capra/.venv/bin/python",
    )
    # the one sudoers rule names the seccomp wrapper, never /bin/bash
    assert argv[:7] == [
        "/usr/bin/sudo", "-n", "-u", "capra-agent", "-g", "capra", rc.harness.JAIL_EXEC
    ]
    assert argv[7] == "-c" and "-lc" not in argv  # a login shell's profile would talk on stdout
    cmd = argv[-1]
    # the venv leads the PATH (the agent's `python`), then the runtime's own directory
    assert (
        "PATH=/home/unitree/capra/.venv/bin:"
        '/home/unitree/.local/bin:"$PATH"' in cmd
    )
    assert "CAPRA_AGENT_TASK=task-20260909-1" in cmd  # the agent's skills read it
    # parity with the Claude lane: no hosted web search, no plugin marketplace
    assert "'web_search=\"disabled\"'" in cmd
    assert "mcp_servers.device.tool_timeout_sec=1800" in cmd  # a card can wait for minutes
    assert 'mcp_servers.device.omit_tools_from=["code_mode"]' in cmd  # direct calls only
    assert "features.plugins=false" in cmd
    assert (
        "CODEX_HOME=/srv/capra_agent/codex_home" in cmd
        and "HTTPS_PROXY=http://127.0.0.1:3128" in cmd
    )
    assert "exec /home/unitree/.local/bin/codex --config 'model=\"gpt-6-astra\"'" in cmd
    assert "'mcp_servers.device.url=\"http://127.0.0.1:5580/mcp/\"'" in cmd and "notify=[]" in cmd
    assert cmd.endswith("app-server --listen stdio://")
    assert "NO_PROXY=127.0.0.1,localhost" in cmd  # the device MCP server stays off the proxy


ARTIFACT_FILE = Path("/nonexistent-until-the-test-sets-it/look.png")


def _task_env(monkeypatch, phase_result: dict):
    """The fake runtime scripted for one task + one reflection, the lane's side effects captured:
    (posted events, phase posts, workspace commits)."""
    _fake_sdk(
        monkeypatch,
        scripts=[
            _turn(
                _Item(type="agent_message", text="Reading the refs."),
                _Item(
                    type="mcp_tool_call", server="device", tool="state", arguments={}, error=None
                ),
                _Item(
                    type="command_execution",
                    command="python look.py",
                    aggregated_output="ok",
                    exit_code=0,
                ),
                _Item(type="file_change", changes=[{"path": str(ARTIFACT_FILE), "kind": "add"}]),
                _Item(type="agent_message", text="Task done. I looked once."),
            ),
            _turn(_Item(type="agent_message", text="Reflection written.")),
        ],
    )
    import run_agent
    import run_agent_codex as rc

    posted, phases, commits = [], [], []
    monkeypatch.setattr(
        run_agent, "post_note", lambda url, kind, **f: posted.append((kind, f)) or {"status": "ok"}
    )
    monkeypatch.setattr(
        run_agent, "build_preamble", lambda layout, task, device: f"PREAMBLE {task}"
    )
    monkeypatch.setattr(
        run_agent, "_commit_workspace", lambda layout, tee: commits.append(layout.task_id)
    )
    monkeypatch.setattr(
        rc,
        "device_phase",
        lambda url, phase, token: phases.append((phase, token)) or dict(phase_result),
    )
    monkeypatch.setattr(rc, "read_gate_token", lambda p: "tok-123")
    return posted, phases, commits


def test_a_task_runs_end_to_end_on_the_fake_runtime(monkeypatch, tmp_path):
    global ARTIFACT_FILE
    ARTIFACT_FILE = tmp_path / "scratch" / "task-test" / "look.png"
    ARTIFACT_FILE.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_FILE.write_bytes(b"\x89PNG fake")
    posted, phases, commits = _task_env(monkeypatch, {"status": "ok"})
    import run_agent
    import run_agent_codex as rc

    class FakeListener:
        notes: list = []

        def __init__(self, *a, **k):
            pass

        def start(self):
            pass

        def wait(self, timeout):
            return {"verdict": "completed", "feedback": "nice", "by": "deck_human"}

        def take_notes(self):
            out, self.notes = self.notes, []
            return out

    monkeypatch.setattr(run_agent, "VerdictListener", FakeListener)
    ns = types.SimpleNamespace(
        task="wave hello",
        task_id="task-test",
        resume="",
        root=str(tmp_path),
        device="http://127.0.0.1:5580",
        events_sub="tcp://127.0.0.1:5581",
        model="gpt-6-astra",
        effort="xhigh",
        codex_bin="codex",
        jail_user="",
        jail_group="capra",
        codex_home="",
        api_proxy="",
        gate_token_file="x",
        verdict_timeout_s=1.0,
        reflection_timeout_s=5.0,
        detach=False,
    )
    assert rc.run(ns) == 0
    kinds = [k for k, _ in posted]
    assert (
        kinds[:1] == ["task_start"] and "task_declared_done" in kinds and kinds[-1] == "reflection"
    )
    done = [f for k, f in posted if k == "task_declared_done"][0]
    assert isinstance(done["elapsed_s"], float)  # the deck's reducer reads it (run_agent parity)
    assert posted[-1][1]["verdict"] == "completed"  # ...and the bag keeps the verdict
    tools = [f["tool"] for k, f in posted if k == "tool_call"]
    assert tools == ["mcp__device__state", "Bash", "Write"]
    # the artifact lane, as the Claude hook fills it: the command run, the file written
    arts = [f for k, f in posted if k == "artifact"]
    assert [a["kind_of"] for a in arts] == ["run", "write"]
    assert arts[1]["path"] == str(ARTIFACT_FILE) and arts[1]["mime"] == "image/png"
    assert "inline_b64" in arts[1]
    texts = [f["text"] for k, f in posted if k == "agent_text"]
    assert texts[-1].startswith("Task done") or "Reflection" in texts[-1]
    assert phases == [("reflection", "tok-123"), ("idle", "tok-123")]
    assert commits == ["task-test"]
    log = FakeCodex.log
    assert log[0][0] == "turn" and log[0][1].startswith("PREAMBLE wave hello")
    assert FakeCodex.last.started["sandbox"] == "workspace-write"  # a laptop dry run is sandboxed
    # the brief rides as the thread's developer instructions — the lane's standing orders, not a
    # file the agent may or may not open
    assert "Your model of the world" in FakeCodex.last.started["developer_instructions"]
    # ...plus this runtime's own tool discipline (direct calls, wait for a motion's return)
    assert "Tool discipline on this runtime" in FakeCodex.last.started["developer_instructions"]
    assert (tmp_path / "transcripts" / "task-test.codex_thread").read_text() == "thread-abc"
    tr = (tmp_path / "transcripts" / "task-test.md").read_text()
    assert "runtime codex" in tr and "declared done" in tr


def test_a_human_note_is_steered_into_the_running_turn(monkeypatch, tmp_path):
    _fake_sdk(
        monkeypatch,
        scripts=[
            _turn(
                _Item(type="agent_message", text="step one"),
                _Item(type="agent_message", text="step two"),
            ),
        ],
    )
    import run_agent
    import run_agent_codex as rc

    monkeypatch.setattr(run_agent, "post_note", lambda url, kind, **f: {"status": "ok"})
    import harness

    layout = harness.Layout(tmp_path, "task-n").ensure()
    ns = types.SimpleNamespace(
        model="m",
        effort="xhigh",
        codex_bin="codex",
        jail_user="",
        jail_group="capra",
        codex_home="",
        api_proxy="",
        _phase="task",
    )
    lane = rc.CodexLane(ns, layout, lambda *a, **k: None, "http://127.0.0.1:5580")
    lane.start(None)

    class L:
        notes = [{"kind": "human_note", "text": "stop and look left"}]

        def take_notes(self):
            out, self.notes = self.notes, []
            return out

    lane.turn("go", L())
    steers = [e for e in FakeCodex.log if e[0] == "steer"]
    assert len(steers) == 1 and "stop and look left" in steers[0][1]


def test_resume_reopens_the_saved_thread(monkeypatch, tmp_path):
    _fake_sdk(monkeypatch, scripts=[_turn(_Item(type="agent_message", text="continuing"))])
    import harness
    import run_agent
    import run_agent_codex as rc

    monkeypatch.setattr(run_agent, "post_note", lambda url, kind, **f: {"status": "ok"})
    layout = harness.Layout(tmp_path, "task-r").ensure()
    ns = types.SimpleNamespace(
        model="m",
        effort="xhigh",
        codex_bin="codex",
        jail_user="capra-agent",
        jail_group="capra",
        codex_home="/srv/capra_agent/codex_home",
        api_proxy="",
        _phase="task",
    )
    lane = rc.CodexLane(ns, layout, lambda *a, **k: None, "http://127.0.0.1:5580")
    tid = lane.start("thread-old")
    assert tid == "thread-old" and FakeCodex.last.resumed[0] == "thread-old"
    assert FakeCodex.last.started if hasattr(FakeCodex.last, "started") else True
    assert FakeCodex.last.cfg.launch_args_override[0] == "/usr/bin/sudo"  # jailed launch
    assert (
        FakeCodex.last.resumed[1]["sandbox"] == "full-access"
        and FakeCodex.last.resumed[1]["approval_mode"] == "deny_all"
    )
    assert "Your model of the world" in FakeCodex.last.resumed[1]["developer_instructions"]


def _ns(tmp_path, **over):
    base = dict(
        task="wave hello",
        task_id="task-test",
        resume="",
        root=str(tmp_path),
        device="http://127.0.0.1:5580",
        events_sub="tcp://127.0.0.1:5581",
        model="gpt-6-astra",
        effort="xhigh",
        codex_bin="codex",
        jail_user="",
        jail_group="capra",
        codex_home="",
        api_proxy="",
        gate_token_file="x",
        verdict_timeout_s=1.0,
        reflection_timeout_s=5.0,
        detach=False,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def test_no_reflection_turn_when_the_motion_gate_did_not_land(monkeypatch, tmp_path):
    """This runtime has no client-side denial: if the device refused the reflection phase, the
    reflection turn does not run."""
    posted, phases, commits = _task_env(
        monkeypatch, {"status": "error", "message": "HTTPError: HTTP Error 403: Forbidden"}
    )
    import run_agent
    import run_agent_codex as rc

    class FakeListener:
        notes: list = []

        def __init__(self, *a, **k):
            pass

        def start(self):
            pass

        def wait(self, timeout):
            return {"verdict": "completed", "feedback": "", "by": "deck_human"}

        def take_notes(self):
            return []

    monkeypatch.setattr(run_agent, "VerdictListener", FakeListener)
    assert rc.run(_ns(tmp_path)) == 0
    turns = [e for e in FakeCodex.log if e[0] == "turn"]
    assert len(turns) == 1, "the task turn only — no reflection with motion live"
    refl = [f for k, f in posted if k == "reflection"][0]
    assert refl["text"].startswith("[harness] reflection skipped") and "403" in refl["text"]
    assert phases == [("reflection", "tok-123"), ("idle", "tok-123")]
    assert commits == ["task-test"]  # the workspace is still committed


def test_a_failed_steer_keeps_every_drained_note_in_order(monkeypatch, tmp_path):
    """The notes check drains the whole queue; a steer that fails (the turn just ended) must give
    back the failing note AND the rest of the batch."""
    import threading

    _fake_sdk(
        monkeypatch,
        scripts=[
            _turn(
                _Item(type="agent_message", text="step one"),
                _Item(type="agent_message", text="step two"),
            )
        ],
    )
    import harness
    import run_agent
    import run_agent_codex as rc

    monkeypatch.setattr(run_agent, "post_note", lambda url, kind, **f: {"status": "ok"})

    def broken_steer(self, text):
        raise RuntimeError("expectedTurnId is no longer active")

    monkeypatch.setattr(FakeHandle, "steer", broken_steer)
    lines = []
    layout = harness.Layout(tmp_path, "task-n").ensure()
    lane = rc.CodexLane(
        _ns(tmp_path, model="m", _phase="task"), layout, lines.append, "http://127.0.0.1:5580"
    )
    lane.start(None)

    class L:
        def __init__(self):
            self.notes = [{"kind": "human_note", "text": f"note {i}"} for i in (1, 2, 3)]
            self._notes_lock = threading.Lock()

        def take_notes(self):
            with self._notes_lock:
                out, self.notes = self.notes, []
            return out

    lst = L()
    lane.turn("go", lst)
    assert [n["text"] for n in lst.notes] == ["note 1", "note 2", "note 3"]
    assert sum("kept for the next turn" in ln for ln in lines) == 1, "tried once, then stopped"


def test_preflight_names_a_missing_sdk_or_runtime(monkeypatch, tmp_path):
    """The deck relays this message; the detached child's own failure would only reach the log."""
    import run_agent_codex as rc

    _fake_sdk(monkeypatch, scripts=[])
    assert "codex runtime not found" in rc.preflight(
        types.SimpleNamespace(codex_bin=str(tmp_path / "nope" / "codex"))
    )
    exe = tmp_path / "codex"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    assert rc.preflight(types.SimpleNamespace(codex_bin=str(exe))) is None
    # "" = the runtime bundled with the SDK (openai-codex-cli-bin); missing -> named
    monkeypatch.setitem(sys.modules, "codex_cli_bin", None)
    assert "bundled runtime" in rc.preflight(types.SimpleNamespace(codex_bin=""))
    bundled = types.ModuleType("codex_cli_bin")
    bundled.bundled_codex_path = lambda: exe
    monkeypatch.setitem(sys.modules, "codex_cli_bin", bundled)
    assert rc.preflight(types.SimpleNamespace(codex_bin="")) is None
    assert rc.resolve_codex_bin("") == str(exe)
    # a newer release installed beside the interpreter wins over the bundled one
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    newer = venv_bin / "codex"
    newer.write_text("#!/bin/sh\n")
    newer.chmod(0o755)
    monkeypatch.setattr(rc.sys, "prefix", str(tmp_path / "venv"))
    assert rc.resolve_codex_bin("") == str(newer)
    monkeypatch.setitem(sys.modules, "openai_codex", None)  # `import openai_codex` now raises
    assert "openai-codex SDK is not importable" in rc.preflight(types.SimpleNamespace(codex_bin=""))
