#!/usr/bin/env python3
"""Restart SLAM and mean it — clear what accumulated ON TOP of the old map.

`stack_ctl restart slamlane` brings arise_slam back with an empty grid, but
everything built on top of that grid survives in the OLD session's frame and
reads as ghosts: the facade's terrain map and drawn trajectory. A restart of
SLAM must clear the old scan points as well.

Consumers first, THEN the lane: clearing the map while the dying lane still
publishes would let it re-learn the very cells we are trying to drop.

Run ON the Thor (the recipe `just groot-slam-reset` does that for you):
    $CAPRA_PY scripts/g1/slam_reset.py      # the runtime venv's python
"""

from __future__ import annotations

import argparse
import sys

import zmq


def call(port: int, body: dict, timeout_ms: int = 8000) -> dict:
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, timeout_ms)
    s.setsockopt(zmq.SNDTIMEO, timeout_ms)
    s.setsockopt(zmq.LINGER, 0)
    try:
        s.connect(f"tcp://127.0.0.1:{port}")
        s.send_json(body)
        return s.recv_json()
    finally:
        s.close(linger=0)


def _token() -> str:
    from pathlib import Path
    try:
        return Path("~/.capra/gate_token").expanduser().read_text().strip()
    except OSError:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # the NAV socket (the full-authority:5569 is loopback-only; reset_map
    # is a token-gated nav-write, so it needs ~/.capra/gate_token)
    ap.add_argument("--facade-port", type=int, default=5568)
    a = ap.parse_args()

    ok = True
    for what, port, body in (
        ("facade terrain map + trajectory", a.facade_port,
         {"action": "reset_map", "params": {"token": _token()}}),
    ):
        try:
            r = call(port, body)
            status = r.get("status", "?")
            print(f"  {what}: {status} {r.get('cleared') or ''}".rstrip())
            ok = ok and status == "ok"
        except Exception as e:  # noqa: BLE001 — report and keep going
            print(f"  {what}: FAILED ({type(e).__name__}: {e})")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
