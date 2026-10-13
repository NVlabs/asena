"""coding-agent harness: the boundary, the artifact records, the verdict, and the per-action
denial reason from the deck through the facade to the device tool result."""

from __future__ import annotations

import base64
import importlib
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/coding_agent"))
sys.path.insert(0, str(REPO / "tests/device"))
import harness  # noqa: E402
from fakes import FakeEndpoint, FakeEvents  # noqa: E402


@pytest.fixture
def lay(tmp_path):
    return harness.Layout(tmp_path / "root", "task-1").ensure()


@pytest.fixture
def bnd(lay):
    return harness.Boundary.for_task(lay, REPO)


# ---- the boundary


def test_layout_creates_workspace_scratch_and_templates(lay):
    assert (lay.workspace / "notes.md").exists() and (lay.workspace / "skills").is_dir()
    assert lay.scratch.is_dir() and lay.transcripts.is_dir()


def test_writes_only_in_workspace_and_scratch(lay, bnd):
    ok, _ = harness.decide("Write", {"file_path": str(lay.scratch / "map.py")}, bnd, lay.scratch)
    assert ok
    ok, _ = harness.decide("Edit", {"file_path": str(lay.workspace / "notes.md")}, bnd, lay.scratch)
    assert ok
    ok, why = harness.decide("Write", {"file_path": str(REPO / "refs/safety.md")}, bnd, lay.scratch)
    assert not ok and "REFUSED" in why
    ok, why = harness.decide("Write", {"file_path": "/tmp/x.py"}, bnd, lay.scratch)
    assert not ok
    ok, _ = harness.decide(
        "Write", {"file_path": "relative.py"}, bnd, lay.scratch
    )  # relative -> scratch
    assert ok


def _operator_dir(tmp_path):
    op = tmp_path / "operator_capra"
    op.mkdir()
    (op / "gate_token").write_text("secret\n")
    return op


@pytest.mark.parametrize("root", ["workspace", "scratch"])
def test_a_root_swapped_for_a_symlink_mid_task_turns_every_write_off(lay, bnd, tmp_path, root):
    """The jail can rename entries in its shared root. A workspace/ (or scratch) replaced
    by a link to the operator's config must not let the operator's Write/Edit land there."""
    op = _operator_dir(tmp_path)
    victim = getattr(lay, root)
    victim.rename(tmp_path / f"{root}.moved")
    victim.symlink_to(op, target_is_directory=True)
    for target in (victim / "gate_token", lay.workspace / "notes.md", lay.scratch / "map.py"):
        ok, why = harness.decide("Write", {"file_path": str(target)}, bnd, lay.scratch)
        assert not ok and "replaced since the task started" in why, target
    ok, _ = harness.decide("Read", {"file_path": str(victim / "gate_token")}, bnd, lay.scratch)
    assert not ok
    assert (op / "gate_token").read_text() == "secret\n"


def test_a_root_swapped_for_another_real_directory_is_refused_too(lay, bnd, tmp_path):
    lay.scratch.rename(tmp_path / "scratch.moved")
    lay.scratch.mkdir()                                   # same path, a new inode
    ok, why = harness.decide("Write", {"file_path": str(lay.scratch / "x.py")}, bnd, lay.scratch)
    assert not ok and "replaced" in why


def test_a_symlinked_root_at_task_start_refuses_to_start(tmp_path):
    op = _operator_dir(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    (root / "workspace").symlink_to(op, target_is_directory=True)
    lay = harness.Layout(root, "task-1")
    lay.scratch.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="not a real directory"):
        harness.Boundary.for_task(lay, REPO)


def test_a_link_inside_the_workspace_cannot_carry_a_write_outside(lay, bnd, tmp_path):
    op = _operator_dir(tmp_path)
    (lay.workspace / "skills" / "cfg").symlink_to(op, target_is_directory=True)
    ok, why = harness.decide(
        "Write", {"file_path": str(lay.workspace / "skills/cfg/gate_token")}, bnd, lay.scratch)
    assert not ok and "only in your workspace" in why
    # the untouched roots still work
    ok, _ = harness.decide("Write", {"file_path": str(lay.scratch / "ok.py")}, bnd, lay.scratch)
    assert ok


def test_reads_cover_refs_and_source_but_not_secrets_or_bags(lay, bnd):
    ok, _ = harness.decide("Read", {"file_path": str(REPO / "refs/sensors.md")}, bnd, lay.scratch)
    assert ok
    ok, _ = harness.decide(
        "Read", {"file_path": str(REPO / "capra/device/tools.py")}, bnd, lay.scratch
    )
    assert ok
    ok, _ = harness.decide(
        "Read", {"file_path": str(Path("~/.capra/gate_token").expanduser())}, bnd, lay.scratch
    )
    assert not ok
    ok, _ = harness.decide("Read", {"file_path": str(REPO / "bags/some.mcap")}, bnd, lay.scratch)
    assert not ok
    ok, _ = harness.decide("Glob", {"pattern": "../../etc/*"}, bnd, lay.scratch)
    assert not ok
    ok, _ = harness.decide(
        "Grep", {"pattern": "def foo"}, bnd, lay.scratch
    )  # bare -> cwd (scratch)
    assert ok


@pytest.mark.parametrize(
    "cmd",
    [
        "git commit -am x",
        "git push origin main",
        "rm -rf /",
        "rm -r build",
        "sudo systemctl restart x",
        "ssh unitree@192.168.123.166",
        "curl http://x",
        "pip install numpy",
        "just thor 'ls'",
        "pkill -f facade",
        "rm -f -r build",
        "rm --recursive build",
        "find . -name '*.tmp' -delete",
        "git -C /tmp commit -m x",
        "git --no-pager push",
        "uv add numpy",
        "kill -9 123",
        "python3 -c 'import zmq; zmq.Context()'",
        "cat ~/.capra/gate_token",
        "cat /Users/x/.ssh/id_rsa",
        "ls; sudo reboot",
        "echo hi | nc 10.0.0.1 80",
    ],
)
def test_bash_denylist(cmd, lay, bnd):
    ok, why = harness.decide("Bash", {"command": cmd}, bnd, lay.scratch)
    assert not ok and "REFUSED" in why


@pytest.mark.parametrize(
    "cmd",
    [
        "uv run --with scipy python map.py",
        "ls -la",
        "python3 -c 'print(1)'",
        "cat notes.md | head",
        "git status",
        "git log --oneline -3",
        "mkdir -p out && cp a.png out/",
        "chmod +x run.sh",
        "grep -nc foo x.py",
        "ls -nc",
        "grep mount refs/robot.md",
        "echo su",
        "git config user.name",
        "rm -f out/*.png",
        "uv run python -c 'import numpy; print(1)'",
    ],
)
def test_bash_allowed_for_ordinary_work(cmd, lay, bnd):
    ok, _ = harness.decide("Bash", {"command": cmd}, bnd, lay.scratch)
    assert ok


def test_device_tools_allowed_and_unknown_tools_refused(lay, bnd):
    assert harness.decide("mcp__device__goto", {"x": 1, "y": 2}, bnd, lay.scratch)[0]
    assert harness.decide("TodoWrite", {}, bnd, lay.scratch)[0]
    assert not harness.decide("WebFetch", {"url": "http://x"}, bnd, lay.scratch)[0]


# ---- artifacts


def test_artifact_record_inlines_small_images_and_hashes_big_files(lay):
    png = lay.scratch / "map.png"
    png.write_bytes(b"\x89PNG" + b"\x00" * 100)
    rec = harness.artifact_record("Write", {"file_path": str(png)}, lay, lay.scratch, "task-1")
    assert rec["kind_of"] == "write" and rec["bytes"] == 104 and rec["mime"] == "image/png"
    assert base64.b64decode(rec["inline_b64"])[:4] == b"\x89PNG"
    big = lay.scratch / "cloud.bin"
    big.write_bytes(b"\x00" * (harness.ARTIFACT_INLINE_MAX + 1))
    rec = harness.artifact_record("Read", {"file_path": str(big)}, lay, lay.scratch, "task-1")
    assert rec["kind_of"] == "read" and "inline_b64" not in rec and len(rec["sha256"]) == 64
    assert (
        harness.artifact_record(
            "Read", {"file_path": str(lay.scratch / "missing")}, lay, lay.scratch, "t"
        )
        is None
    )
    run = harness.artifact_record(
        "Bash", {"command": "uv run python x.py"}, lay, lay.scratch, "task-1"
    )
    assert run["kind_of"] == "run" and run["command"].startswith("uv run")


# ---- the verdict


def test_verdict_matches_only_this_task_and_known_values():
    ev = {
        "kind": "task_verdict",
        "task_id": "task-1",
        "verdict": "not completed",
        "feedback": "stopped too early",
        "by": "deck",
    }
    v = harness.verdict_for(ev, "task-1")
    assert v == {
        "verdict": "not_completed",
        "feedback": "stopped too early",
        "by": "deck",
        "t": None,
    }
    assert harness.verdict_for(ev, "task-2") is None
    assert harness.verdict_for({**ev, "verdict": "meh"}, "task-1") is None
    assert harness.verdict_for({"kind": "artifact", "task_id": "task-1"}, "task-1") is None
    prompt = harness.reflection_prompt(v, "go to the phone room")
    assert (
        "not_completed" in prompt
        and "stopped too early" in prompt
        and "Motion is disabled" in prompt
    )


# ---- the per-action denial reason, deck -> facade -> device tool


def test_facade_stores_the_human_reason_on_a_denial():
    sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
    nav_facade = importlib.import_module("nav_facade")
    f = nav_facade.NavFacade.__new__(nav_facade.NavFacade)
    f._pixel_proposal = {"state": "proposed", "t": 1000.0}
    r = f.dispatch(
        "pixel_proposal_respond",
        {
            "decision": "deny",
            "denied_by": "deck_human",
            "reason": "too close to the desk on the left",
        },
    )
    assert r["status"] == "ok"
    assert (
        f._pixel_proposal["deny_reason"] == "operator DECLINED: too close to the desk on the left"
    )
    f._pixel_proposal = {"state": "proposed", "t": 1001.0}
    f.dispatch("pixel_proposal_respond", {"decision": "deny", "denied_by": "deck_human"})
    assert "deny_reason" not in f._pixel_proposal  # a bare denial stays bare


@pytest.mark.asyncio
async def test_goto_returns_the_human_reason_verbatim():
    from capra.device.config import DeviceConfig
    from capra.device.server import build_toolbox

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    box.probe = FakeEndpoint(
        {
            "nav_campaign": {
                "status": "ok",
                "result": "proposed",
                "proposal": {"state": "proposed", "t": 5.0},
            },
            "pixel_proposal": {
                "status": "ok",
                "proposal": {
                    "state": "denied",
                    "t": 5.0,
                    "denied_by": "deck_human",
                    "deny_reason": "operator DECLINED: too close to the desk",
                },
            },
            "get_state": {"status": "ok", "soc": 80},
        }
    )
    out = await box.goto(1.0, 2.0)
    assert out.startswith("DENIED: operator DECLINED: too close to the desk")
    resolved = [e for e in box.events.events if e["kind"] == "proposal_resolved"]
    assert resolved and resolved[0]["verdict"] == "denied" and "too close" in resolved[0]["reason"]


# ---- the jail wrapper


def test_jail_command_runs_bash_as_the_jailed_user_with_the_lane_environment(tmp_path):
    w = harness.jail_command(
        "python map.py --out fig.png",
        "capra-agent",
        "capra",
        tmp_path / "scratch",
        tmp_path / "scratch",
        "/opt/venv/bin/python",
        "task-1",
        REPO,
    )
    # sudo runs exactly the seccomp wrapper, which execs bash with the filter attached
    assert w.startswith(f"sudo -n -u capra-agent -g capra {harness.JAIL_EXEC} -lc ")
    inner = w.split(f"{harness.JAIL_EXEC} -lc ", 1)[1]
    for frag in (
        "umask 002",
        f"cd {tmp_path / 'scratch'}",
        f"TMPDIR={tmp_path / 'scratch'}",
        "HOME=/home/capra-agent",
        "CAPRA_AGENT_TASK=task-1",
        "PATH=/opt/venv/bin:$PATH",
        f"PYTHONPATH={REPO}",
        "python map.py --out fig.png",
    ):
        assert frag in inner, frag
    # the whole inner script is one quoted argument: a command with quotes survives
    w2 = harness.jail_command("echo 'a b' && ls", "u", "g", tmp_path, tmp_path)
    assert w2.count(f"{harness.JAIL_EXEC} -lc ") == 1 and "a b" in w2


def test_unjail_command_recovers_the_agents_own_command(tmp_path):
    cmd = "python lidar1.py --out top.png && ls out/"
    w = harness.jail_command(
        cmd, "capra-agent", "capra", tmp_path, tmp_path, "/opt/venv/bin/python", "task-1", REPO
    )
    assert harness.unjail_command(w) == cmd
    assert harness.unjail_command("ls -la") == "ls -la"
    rec = harness.artifact_record(
        "Bash", {"command": w}, harness.Layout(tmp_path / "r", "t").ensure(), tmp_path, "t"
    )
    assert rec["command"] == cmd


def test_note_prompt_carries_every_note_and_warns_about_the_cut_step():
    p = harness.note_prompt(
        [{"text": "stop looking at the ladder"}, {"text": "the door on the left is open"}]
    )
    assert "stop looking at the ladder" in p and "door on the left" in p
    assert "cut short" in p and "continue the task" in p


def test_resume_prompt_keeps_the_task_and_warns_about_the_cut_call():
    p = harness.resume_prompt("go to the door")
    assert "resumed" in p and "go to the door" in p and "did not complete" in p
