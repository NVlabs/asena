"""drive_ctl: the deck's ARM / START from a terminal — the token rides only the verbs needing it."""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

import zmq

REPO = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("drive_ctl", REPO / "scripts/g1/drive_ctl.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rep(replies: dict, seen: list):
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.REP)
    port = s.bind_to_random_port("tcp://127.0.0.1")
    s.setsockopt(zmq.RCVTIMEO, 3000)

    def loop():
        try:
            for _ in range(len(replies)):
                req = s.recv_json()
                seen.append(req)
                s.send_json(
                    replies.get(req["action"], {"status": "error", "message": "unscripted"})
                )
        except zmq.Again:
            pass
        finally:
            s.close(linger=0)

    threading.Thread(target=loop, daemon=True).start()
    return f"tcp://127.0.0.1:{port}"


def test_arm_and_start_carry_the_token_and_stop_does_not(tmp_path, capsys):
    tok = tmp_path / "gate_token"
    tok.write_text("secret-1\n")
    seen: list = []
    ep = _rep(
        {
            "arm": {"status": "ok", "armed": True},
            "sonic_start": {"status": "ok", "started": True},
            "stop": {"status": "ok"},
        },
        seen,
    )
    m = _mod()
    assert m.main(["arm", "--drive", ep, "--token-file", str(tok)]) == 0
    assert m.main(["start", "--drive", ep, "--token-file", str(tok)]) == 0
    assert m.main(["stop", "--drive", ep, "--token-file", str(tok)]) == 0
    assert [r["action"] for r in seen] == ["arm", "sonic_start", "stop"]
    assert seen[0]["params"] == {"token": "secret-1"} and seen[1]["params"] == {"token": "secret-1"}
    assert "token" not in seen[2]["params"]  # stops never need the token


def test_without_a_token_the_armed_verbs_refuse_locally(tmp_path, capsys):
    m = _mod()
    seen: list = []
    ep = _rep({}, seen)
    assert m.main(["arm", "--drive", ep, "--token-file", str(tmp_path / "missing")]) == 2
    assert not seen  # nothing was even sent
    assert "person's act" in capsys.readouterr().err


def test_status_summarises_the_state(capsys):
    m = _mod()
    seen: list = []
    ep = _rep(
        {
            "get_state": {
                "status": "ok",
                "armed": False,
                "motion_allowed": True,
                "sonic_connected": True,
                "sonic_started": False,
                "sonic_loaded": True,
                "sonic_init_done": True,
                "sonic_external": True,
                "odom": {"fresh": True, "position": [0, 0, 0.79]},
                "job_active": False,
                "job": None,
            }
        },
        seen,
    )
    assert m.main(["status", "--drive", ep]) == 0
    out = capsys.readouterr().out
    assert "armed           False" in out and "started=False" in out and "fresh=True" in out
    json.dumps(seen)  # plain requests
