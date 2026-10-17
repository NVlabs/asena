"""REC follows the configured native head OAK source, without a robot or a child process."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize("oak_pub,oak_depth_pub", [
    ("", ""),
    ("camera-host:6501", "tcp://depth-host:6503"),
])
def test_rec_passes_the_configured_oak_endpoints(monkeypatch, tmp_path, oak_pub, oak_depth_pub):
    monkeypatch.setenv("ASENA_VIEWER_TAPS", "0")
    from asena.web import g1_real_viewer as viewer

    tap = SimpleNamespace(_host="robot-host")
    app = viewer.build_app(tap, oak_pub=oak_pub, oak_depth_pub=oak_depth_pub)
    monkeypatch.setattr(viewer, "__file__", str(tmp_path / "asena/web/g1_real_viewer.py"))
    calls = []

    def start(argv, **kwargs):
        calls.append(argv)
        kwargs["stderr"].close()
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(subprocess, "Popen", start)
    with TestClient(app) as client:
        response = client.post("/api/record", json={"cmd": "start"})
        assert response.status_code == 200, response.text
        assert response.json()["recording"] is True
        # A duplicate click keeps the same recorder and its source selection.
        assert client.post("/api/record", json={"cmd": "start"}).json()["recording"]
    assert len(calls) == 1
    argv = calls[0]
    assert argv[argv.index("--host") + 1] == "robot-host"
    for flag, value in (("--oak-pub", oak_pub), ("--oak-depth-pub", oak_depth_pub)):
        assert argv[argv.index(flag) + 1] == value
