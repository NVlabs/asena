#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""twin_ctl.py — talk to the physics twin's sim loop. Runs ON the Thor.

The sim loop (backends/g1_real/sonic/sim_loop.py) answers a ZMQ REP on an ipc
socket, so this runs where that socket lives: `just groot-twin-ctl <args>`.
Sim-only actions — the elastic band and the scene's free bodies. Nothing here
touches the drive, SONIC or the robot.

    twin_ctl.py state                      # dropped? sim time, pelvis height
    twin_ctl.py bodies                     # every body name in the world
    twin_ctl.py body carton                # pose of a body (pos, quat, yaw)
    twin_ctl.py reset carton [--pos X Y Z] [--quat W X Y Z]   # re-place a free body
    twin_ctl.py drop                       # toggle the band (robot falls / hangs)
    twin_ctl.py scene                      # the agent-editable scene: every object, both frames
    twin_ctl.py set '[{"name":"box2","center":[0.6,0.2,0.9],"size":[0.2,0.2,0.2],"mass_kg":2}]'
    twin_ctl.py set @objects.json --add    # from a file; --add keeps what is placed
    twin_ctl.py move box2 --pos 0.5 0.2 0.9 [--yaw 10] [--frame world]
    twin_ctl.py remove box2 | clear | scene-reset   (reset = the world file's placement)
    twin_ctl.py render --view third --out /tmp/twin_view.png   # one frame (EGL offscreen)
"""

from __future__ import annotations

import argparse
import json
import sys

import zmq


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "action",
        choices=[
            "ping",
            "state",
            "bodies",
            "body",
            "reset",
            "drop",
            "scene",
            "set",
            "move",
            "remove",
            "clear",
            "scene-reset",
            "render",
        ],
    )
    ap.add_argument(
        "name",
        nargs="?",
        default="carton",
        help="body/object name (body, reset, move, remove) or the objects JSON / @file (set)",
    )
    ap.add_argument("--pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    ap.add_argument("--quat", type=float, nargs=4, default=None, metavar=("W", "X", "Y", "Z"))
    ap.add_argument("--yaw", type=float, default=None, help="yaw (deg) for move")
    ap.add_argument("--frame", default="body", choices=["body", "world"])
    ap.add_argument("--add", action="store_true", help="set: add to the scene, do not replace")
    ap.add_argument("--out", default="/tmp/twin_view.png", help="render: where the PNG goes")
    ap.add_argument("--view", default="third", help="render: third | front | side | top | head")
    ap.add_argument("--socket", default="ipc:///tmp/asena-simloop.sock")
    ap.add_argument("--timeout", type=float, default=5.0)
    a = ap.parse_args()

    if a.action == "set":
        spec = a.name
        if spec.startswith("@"):
            spec = open(spec[1:]).read()
        objects = json.loads(spec)
        if isinstance(objects, dict):
            objects = [objects]
        for o in objects:
            o.setdefault("frame", a.frame)
        req = {"action": "scene_set", "objects": objects, "replace": not a.add}
    else:
        req = {
            "ping": {"action": "ping"},
            "state": {"action": "get_state"},
            "bodies": {"action": "list_bodies"},
            "drop": {"action": "drop"},
            "body": {"action": "get_body", "name": a.name},
            "reset": {"action": "reset_body", "name": a.name, "pos": a.pos, "quat": a.quat},
            "scene": {"action": "scene_get"},
            "move": {
                "action": "scene_move",
                "name": a.name,
                "center": a.pos,
                "yaw_deg": a.yaw,
                "frame": a.frame,
            },
            "remove": {"action": "scene_remove", "name": a.name},
            "clear": {"action": "scene_clear"},
            "scene-reset": {"action": "scene_reset"},
            "render": {"action": "render", "view": a.view, "width": 800, "height": 600},
        }[a.action]
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, int(a.timeout * 1000))
    s.setsockopt(zmq.LINGER, 0)
    s.connect(a.socket)
    s.send_json(req)
    try:
        out = s.recv_json()
    except zmq.Again:
        print(
            json.dumps(
                {"status": "error", "message": f"no reply from {a.socket} — is sim_loop up?"}
            )
        )
        return 2
    if a.action == "render" and out.get("status") == "ok":
        import base64

        open(a.out, "wb").write(base64.b64decode(out.pop("png_b64")))
        out["png"] = a.out
    print(json.dumps(out))
    return 0 if out.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
