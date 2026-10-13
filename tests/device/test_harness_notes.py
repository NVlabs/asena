"""The coding-agent harness annotates the operator-events lane tokenless from loopback; the
human's verdict never gets that pass, and a remote caller never does."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from capra.device import server as srv  # noqa: E402
from capra.device.config import DeviceConfig  # noqa: E402
from capra.device.server import build_app, build_toolbox  # noqa: E402


def _box():
    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.probe = FakeEndpoint({"get_state": {"status": "ok"}})
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    return box


def _client(box, host="127.0.0.1"):
    from fastapi.testclient import TestClient as FTC

    return FTC(build_app(box), client=(host, 4242))


def test_harness_kinds_ride_tokenless_from_loopback_only(monkeypatch):
    monkeypatch.setattr(srv, "_phase_token", lambda: "secret-token")
    box = _box()
    c = _client(box)
    for kind in ("artifact", "task_start", "task_declared_done", "reflection"):
        r = c.post("/operator/note", json={"params": {"kind": kind, "task_id": "task-1", "x": 1}})
        assert r.status_code == 200, (kind, r.text)
    assert {e["kind"] for e in box.events.events} >= {
        "artifact",
        "task_start",
        "task_declared_done",
        "reflection",
    }
    # the human's verdict is a human fact: token required even from loopback
    r = c.post(
        "/operator/note",
        json={"params": {"kind": "task_verdict", "task_id": "task-1", "verdict": "completed"}},
    )
    assert r.status_code == 403
    r = c.post(
        "/operator/note",
        json={
            "params": {
                "kind": "task_verdict",
                "task_id": "task-1",
                "verdict": "completed",
                "token": "secret-token",
            }
        },
    )
    assert r.status_code == 200
    # and no harness kind rides tokenless from off the robot
    far = _client(box, host="10.0.0.7")
    r = far.post("/operator/note", json={"params": {"kind": "artifact", "task_id": "task-1"}})
    assert r.status_code == 403


def test_task_start_resets_the_image_budget(monkeypatch):
    """The image budget counts per task: the harness's task_start note gives the next task a
    fresh one (no other kind does), so a long-running device server never goes blind."""
    monkeypatch.setattr(srv, "_phase_token", lambda: "secret-token")
    box = _box()
    c = _client(box)
    box._images_sent = box.IMAGE_BUDGET
    for kind in ("artifact", "tool_call", "task_declared_done"):
        assert c.post("/operator/note", json={"params": {"kind": kind}}).status_code == 200
        assert box._images_sent == box.IMAGE_BUDGET, kind
    r = c.post("/operator/note", json={"params": {"kind": "task_start", "task_id": "task-2"}})
    assert r.status_code == 200
    assert box._images_sent == 0
    # a refused note resets nothing
    box._images_sent = 7
    far = _client(box, host="10.0.0.7")
    assert far.post("/operator/note", json={"params": {"kind": "task_start"}}).status_code == 403
    assert box._images_sent == 7
