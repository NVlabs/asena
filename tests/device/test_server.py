"""The HTTP surface: /tool/{name} is the same call three ways.

The CLI and the skill client both hit this; the operator hits /mcp over the
same Toolbox. These tests pin the routing, the 404/400/500 shapes, and that
build_app registers every public async tool exactly once.
"""
from __future__ import annotations

import pytest

from capra.device.config import DeviceConfig
from capra.device.server import build_app, build_toolbox, tool_names

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


def _client():
    cfg = DeviceConfig(events_pub="")     # no PUB socket in tests
    box = build_toolbox(cfg)
    # a state() that answers so /tool/state returns ok
    box.probe.replies = {} if hasattr(box.probe, "replies") else None
    return TestClient(build_app(box)), box


def test_tools_endpoint_lists_every_public_async_method():
    client, box = _client()
    d = client.get("/tools").json()
    listed = set(d["tools"])
    assert listed == set(tool_names(box))
    assert {"pano", "goto", "halt"} <= listed
    # the listing, the toolset label, the device clock and the phase — nothing else
    assert set(d) == {"tools", "toolset", "now", "phase"}
    assert d["toolset"] == "raw" and d["phase"] == "idle"


def test_the_device_serves_the_raw_toolset_only():
    """One toolset: a stale or mistyped label fails loudly at build, never serves a guess."""
    for label in ("full", "custom", "raw+1", ""):
        with pytest.raises(ValueError, match="raw"):
            build_toolbox(DeviceConfig(events_pub="", toolset=label))
    assert build_toolbox(DeviceConfig(events_pub="")).toolset_name == "raw"


def test_unknown_tool_is_404():
    client, _ = _client()
    r = client.post("/tool/teleport", json={"params": {}})
    assert r.status_code == 404 and "unknown tool" in r.json()["message"]


def test_bad_params_are_400_not_500():
    client, _ = _client()
    r = client.post("/tool/state", json={"params": {"wrong": "arg"}})
    assert r.status_code == 400


def test_the_http_surface_is_the_documented_one():
    """The routes the coding agent and the deck use, and FastAPI's own docs pages — no other."""
    _, box = _client()
    app = build_app(box)
    docs = ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc")
    ours = {
        (getattr(r, "path", None), tuple(sorted(getattr(r, "methods", None) or ())))
        for r in app.routes
        if getattr(r, "path", "") not in docs
    }
    want = {
        ("/tools", ("GET",)),
        ("/tool/{name}", ("POST",)),
        ("/raw/{what}", ("GET",)),
        ("/operator/note", ("POST",)),
        ("/phase", ("POST",)),
    }
    if any(getattr(r, "path", None) == "/mcp" for r in app.routes):
        want.add(("/mcp", ()))  # the MCP mount, where the mcp extra is installed
    assert ours == want, ours


def test_a_working_call_returns_ok_text():
    client, box = _client()
    # state() reads the facade — point it at a scripted reply
    class E:
        def call(self, a, p=None, rcv_ms=None):
            return {"status": "ok", "map_pose": None, "path_length": 0.0,
                    "armed": False, "job_active": False, "soc": 88,
                    "guard_enabled": False, "last_result": None}

        async def acall(self, a, p=None, rcv_ms=None):
            return self.call(a, p, rcv_ms)
    box.probe = E()
    r = client.post("/tool/state", json={"params": {}})
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert "soc=88%" in r.json()["text"]


def test_mcp_surface_actually_serves():
    """The mount logged success while every request 404'd
    (FastMCP serves at its own internal /mcp, so the endpoint sat at
    /mcp/mcp) or crashed ('Task group is not initialized' — the sub-app's
    lifespan never runs under app.mount). A JSON-RPC initialize must get a
    real answer THROUGH the mounted path."""
    pytest.importorskip("mcp")
    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    with TestClient(build_app(box)) as c:   # the context runs the lifespan
        r = c.post("/mcp", json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26",
                       "capabilities": {},
                       "clientInfo": {"name": "t", "version": "0"}}},
            headers={"Accept": "application/json, text/event-stream"},
            follow_redirects=True)
        assert r.status_code == 200, (r.status_code, r.text[:200])
        assert "protocolVersion" in r.text


def test_the_reflection_phase_gate_is_server_side():
    """§C: the reflection turn must not be able to move the robot, and
    that must hold as a REFUSAL, not as a sentence in the prompt. /phase
    is an endpoint, not a tool — the operator cannot lift its own gate."""
    import anyio

    import capra.device.server as srv

    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    client = TestClient(build_app(box))
    assert "set_phase" not in tool_names(box), "/phase must not be a tool"
    assert "phase" not in tool_names(box)
    # explicitly TOKENLESS: this test is about the gate's effect on
    # motion, not about auth. Leaving it implicit made it pass or fail
    # depending on whether the developer's machine happened to have a
    # gate token — auth has its own test below.
    orig, srv._phase_token = srv._phase_token, lambda: ""
    try:
        r = client.post("/phase", json={"params": {"phase": "reflection"}})
        assert r.json()["phase"] == "reflection"
    finally:
        srv._phase_token = orig

    out = anyio.run(box.nudge, 10.0, 0.0)
    assert out.startswith("REFUSED") and "reflection" in out
    out2 = anyio.run(box.goto, 1.0, 2.0)
    assert out2.startswith("REFUSED")
    orig, srv._phase_token = srv._phase_token, lambda: ""
    try:
        client.post("/phase", json={"params": {"phase": "idle"}})
        assert box.phase == "idle"
        # idle and reflection are the phases; no mission window opens here
        for bad in ("party", "mission"):
            assert client.post(
                "/phase", json={"params": {"phase": bad}}).status_code == 400, bad
        assert box.phase == "idle"
    finally:
        srv._phase_token = orig


def test_phase_control_requires_the_gate_token():
    """'Not a tool' was not enough. A jailed skill CAN reach
    :5580 — that port is the jail's only permitted egress — so it could
    POST phase=idle to lift the reflection motion gate, or
    phase=reflection to sabotage a running mission."""
    import capra.device.server as srv

    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    client = TestClient(build_app(box))
    orig = srv._phase_token
    srv._phase_token = lambda: "s3cret"
    try:
        r = client.post("/phase", json={"params": {"phase": "idle"}})
        assert r.status_code == 403 and r.json()["error"] == "auth"
        r2 = client.post("/phase", json={"params": {"phase": "reflection",
                                                    "token": "wrong"}})
        assert r2.status_code == 403
        assert box.phase != "reflection", "a refused call must not apply"
        r3 = client.post("/phase", json={"params": {"phase": "reflection",
                                                    "token": "s3cret"}})
        assert r3.status_code == 200 and box.phase == "reflection"
    finally:
        srv._phase_token = orig


def test_every_motion_door_is_closed_during_reflection():
    """Gating goto/nudge alone left other motion doors open:
    every proposal path refuses during reflection."""
    import anyio

    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    box.phase = "reflection"
    # re_anchor/checkpoint_begin left with the patrol lane
    # the sidestep, the jaws and a stage chain join the loop:
    # the gate runs before any argument, lane or model is looked at
    for call in (lambda: box.goto(1.0, 2.0),
                 lambda: box.walk([[0.0, 0.0], [1.0, 0.0]]),
                 lambda: box.nudge(10.0, 0.0),
                 lambda: box.nudge(sideways_m=0.2),
                 lambda: box.gripper(),
                 lambda: box.upper_body(stages=[
                     {"name": "reach", "motion": "wave_right"},
                     {"name": "close", "gripper": "right"}])):
        out = anyio.run(lambda c=call: c())
        assert out.startswith("REFUSED") and "reflection" in out, out


def test_the_note_lane_accepts_facts_that_carry_their_own_ids():
    """_emit injected the context's mission_id unconditionally, so a
    watchdog fact carrying its own raised TypeError and took the whole
    operator lane down — found by posting to the live server."""
    import capra.device.server as srv

    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    seen = []
    box.events = type("Cap", (), {
        "emit": lambda self, kind, **f: seen.append({"kind": kind, **f})})()
    client = TestClient(build_app(box))
    orig, srv._phase_token = srv._phase_token, lambda: ""
    try:
        r = client.post("/operator/note", json={"params": {
            "kind": "llm_usage", "mission_id": "m-from-the-watchdog"}})
        assert r.status_code == 200, r.text[:200]
        ev = seen[-1]
        assert ev["kind"] == "llm_usage"
        assert ev["mission_id"] == "m-from-the-watchdog", \
            "the caller's id must win over the device context's"
        assert ev["src"] == "watchdog"
    finally:
        srv._phase_token = orig
