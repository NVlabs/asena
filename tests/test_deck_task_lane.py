"""The deck's mission reducer carries the coding-agent task lane — task_start / artifact /
task_declared_done / task_verdict — so a reload knows which task is open and what the human said."""

from __future__ import annotations

import importlib


def _viewer():
    return importlib.import_module("asena.web.g1_real_viewer")


def test_task_lane_reduces_in_order():
    v = _viewer()
    st: dict = {}
    v.reduce_mission(
        st,
        {
            "kind": "task_start",
            "task_id": "task-1",
            "task": "go to the phone room",
            "t": 10.0,
            "model": "claude-fable-5-1",
        },
    )
    assert st["task"]["task_id"] == "task-1" and st["task"]["declared"] is None
    v.reduce_mission(st, {"kind": "artifact", "task_id": "task-1", "path": "/x/map.png"})
    v.reduce_mission(
        st, {"kind": "artifact", "task_id": "task-9", "path": "/x/other.png"}
    )  # another task's
    assert st["task"]["artifacts"] == 1
    v.reduce_mission(
        st,
        {
            "kind": "task_declared_done",
            "task_id": "task-1",
            "text": "I am at the sofa",
            "t": 200.0,
            "elapsed_s": 190.0,
        },
    )
    assert st["task"]["declared"]["text"] == "I am at the sofa"
    v.reduce_mission(
        st,
        {
            "kind": "task_verdict",
            "task_id": "task-1",
            "verdict": "not_completed",
            "feedback": "wrong room",
            "by": "deck_human",
            "t": 230.0,
        },
    )
    assert st["task"]["verdict"] == {
        "verdict": "not_completed",
        "feedback": "wrong room",
        "by": "deck_human",
        "t": 230.0,
    }
    # a verdict for a different task never lands on this one
    v.reduce_mission(st, {"kind": "task_verdict", "task_id": "task-2", "verdict": "completed"})
    assert st["task"]["verdict"]["verdict"] == "not_completed"
    # a new task replaces the record
    v.reduce_mission(
        st, {"kind": "task_start", "task_id": "task-2", "task": "pass the door", "t": 300.0}
    )
    assert st["task"]["task_id"] == "task-2" and st["task"]["verdict"] is None


def test_human_notes_ride_the_task_record_and_the_launch_argv_is_the_jailed_harness():
    v = _viewer()
    st: dict = {}
    v.reduce_mission(st, {"kind": "task_start", "task_id": "task-1", "task": "look", "t": 1.0})
    v.reduce_mission(
        st,
        {
            "kind": "human_note",
            "task_id": "task-1",
            "text": "watch the ladder",
            "by": "deck_human",
            "t": 2.0,
        },
    )
    v.reduce_mission(
        st, {"kind": "human_note", "task_id": "task-9", "text": "other task", "t": 3.0}
    )
    assert [n["text"] for n in st["task"]["notes"]] == ["watch the ladder"]
    argv = v.agent_launch_argv(
        "go to the door",
        {
            "python": "/venv/bin/python",
            "root": "/srv/x",
            "jail_user": "asena-agent",
            "cli": "/usr/bin/claude",
        },
    )
    assert argv[0] == "/venv/bin/python" and argv[1].endswith("scripts/coding_agent/run_agent.py")
    assert "--detach" in argv and argv[argv.index("--task") + 1] == "go to the door"
    assert argv[argv.index("--jail-user") + 1] == "asena-agent" and "--cli-path" in argv
    assert v.agent_launch_argv("x", {"jail_user": "", "cli": ""}).count("--jail-user") == 0
    cx = v.agent_launch_argv(
        "wave",
        {
            "python": "/venv/bin/python",
            "root": "/srv/x",
            "jail_user": "asena-agent",
            "codex_bin": "/usr/bin/codex",
            "codex_model": "gpt-6-astra",
            "codex_effort": "xhigh",
        },
        runtime="codex",
    )
    assert cx[1].endswith("scripts/coding_agent/run_agent_codex.py") and "--detach" in cx
    assert cx[cx.index("--model") + 1] == "gpt-6-astra" and cx[cx.index("--effort") + 1] == "xhigh"
    assert cx[cx.index("--codex-bin") + 1] == "/usr/bin/codex"
    assert cx[cx.index("--python-bin") + 1] == "/venv/bin/python"  # the agent's `python` (parity)
    assert cx[cx.index("--jail-user") + 1] == "asena-agent"
    # the jailed user's only road to the model API is the harness's allow-listed proxy
    assert cx[cx.index("--api-proxy") + 1] == "auto"
    unjailed = v.agent_launch_argv("wave", {"jail_user": "", "codex_bin": ""}, runtime="codex")
    assert "--api-proxy" not in unjailed and "--codex-bin" not in unjailed


def test_the_effort_level_is_a_deck_choice_per_task_validated_per_runtime():
    """Both harnesses take --effort; the deck chooses it per task, the server refuses a level the
    runtime does not know, and the default is the runtime's top."""
    import asena.web.g1_real_viewer as v

    assert v.effort_for("claude", "") == "max" and v.effort_for("codex", "") == "xhigh"
    assert v.effort_for("claude", "high") == "high" and v.effort_for("codex", "Medium") == "medium"
    assert v.effort_for("claude", "xhigh") is None  # a Codex level, not Claude's
    assert v.effort_for("codex", "max") is None
    cl = v.agent_launch_argv("wave", {"jail_user": "", "cli": ""}, runtime="claude", effort="high")
    assert cl[cl.index("--effort") + 1] == "high"
    cl = v.agent_launch_argv("wave", {"jail_user": "", "cli": ""}, runtime="claude")
    assert cl[cl.index("--effort") + 1] == "max"
    cx = v.agent_launch_argv("wave", {"jail_user": "", "codex_bin": ""}, runtime="codex",
                             effort="medium")
    assert cx[cx.index("--effort") + 1] == "medium"


def test_reflection_marks_the_task_done_in_the_reducer_state():
    v = _viewer()
    st: dict = {}
    v.reduce_mission(st, {"kind": "task_start", "task_id": "task-1", "task": "look", "t": 1.0})
    v.reduce_mission(st, {"kind": "reflection", "task_id": "task-1", "text": "lesson", "t": 9.0})
    assert st["task"]["reflected"] is True and st["task"]["reflection"] == "lesson"
    v.reduce_mission(st, {"kind": "reflection", "task_id": "task-2", "text": "other", "t": 10.0})
    assert st["task"]["reflection"] == "lesson"
