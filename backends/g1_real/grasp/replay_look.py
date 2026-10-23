#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rehearse the LIVE path with no robot: serve one recorded look from the real device server app.

It builds asena.device.server's own app on 127.0.0.1, feeds its head-camera wires by hand with a
recorded look (the JPEG byte for byte, its depth, its body sample, re-stamped "now" so nothing is
stale) and installs the look's calibration. grab_look.py and `locate.py --live` then talk to it
exactly as they will talk to the Thor's :5580:

    uv run --no-sync python backends/g1_real/grasp/replay_look.py \
        <look> --calib <look>_calib.json &
    ~/.asena/venvs/sam/bin/python backends/g1_real/grasp/locate.py \
        --live http://127.0.0.1:5599 --point 717 530 --height 0.02 --name bar --out /tmp/grasp

A development tool for the Mac (it needs fastapi and uvicorn: the repo's venv). It binds loopback
only, commands nothing, and proves the plumbing — not the camera, the stereo or the Thor's venv.
On two recorded looks, locate.py's answer over HTTP equalled its answer from files.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


class _Silent:
    """Stands in for the backends this rehearsal never calls (the nav facade, the event wire)."""

    def call(self, action, params=None, rcv_ms=None):
        return {"status": "error", "message": f"replay_look serves the head camera only ({action})"}

    async def acall(self, action, params=None, rcv_ms=None):
        return self.call(action, params, rcv_ms)

    async def ask(self, *args, **kwargs):
        return {"ok": False, "text": "", "model_id": "none", "latency_ms": 0, "usage": {}}

    def emit(self, kind, **fields):
        return {"kind": kind, **fields}


def frames(prefix: str, calib: dict):
    """A function that offers the look's three wire messages to a tap, stamped now."""
    prefix = str(prefix)
    jpeg = Path(prefix + "_rgb.jpg").read_bytes()
    with zipfile.ZipFile(prefix + "_depth.zip") as z:
        arr = {k[:-4]: np.load(io.BytesIO(z.read(k)), allow_pickle=False) for k in z.namelist()}
    body = json.loads(Path(prefix + "_body.json").read_text())
    depth = arr["depth_mm"].astype("<u2")
    h, w = depth.shape
    run = str(arr["run"]) if "run" in arr else "replay00"
    seq = int(arr["seq"]) if "seq" in arr else 1
    cam = calib.get("camera") or {}

    def offer(tap) -> None:
        now = time.time()
        t_cap = now - 0.2
        common = {
            "seq": seq,
            "run": run,
            "t": t_cap,
            "t_cap": t_cap,
            "t_pub": t_cap + 0.01,
            "w": w,
            "h": h,
            "geometry": str(arr.get("geometry", "raw")),
        }
        rgb = {
            **common,
            "format": "jpeg",
            "socket": "CAM_A",
            "device_id": cam.get("device_id"),
            "K": cam.get("K") or arr["K"].tolist(),
            "dist": cam.get("dist") or arr["dist"].tolist(),
            "model": cam.get("model") or "CameraModel.Perspective",
            "depth": True,
            "frame_geometry": None,
        }
        dep = {
            **common,
            "fmt": "u16",
            "units": "mm",
            "invalid": 0,
            "aligned_to": "CAM_A",
            "K": arr["K"].tolist(),
            "dist": arr["dist"].tolist(),
            "baseline_m": float(arr.get("baseline_m", 0.075)),
            "fx_mono": float(arr.get("fx_mono", 568.0)),
        }
        state = {k: body[k] for k in body if k not in ("status", "age_s", "note")}
        state["t"] = t_cap + 0.01
        tap.offer([b"oak_depth", json.dumps(dep).encode(), depth.tobytes()], now=now)
        tap.offer([b"oak_rgb", json.dumps(rgb).encode(), jpeg], now=now)
        tap.offer([b"state", json.dumps(state).encode(), b""], now=now)

    return offer, seq, run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="serve one recorded look from the real device app")
    ap.add_argument("look", help="prefix of <p>_rgb.jpg, <p>_depth.zip, <p>_body.json")
    ap.add_argument("--calib", required=True, help="the look's calibration JSON")
    ap.add_argument("--port", type=int, default=5599)
    a = ap.parse_args(argv)
    import uvicorn

    from asena.device import head_view as hv
    from asena.device.config import DeviceConfig
    from asena.device.server import build_app, build_toolbox
    from asena.device.tap import WireTap

    calib_path = Path(a.calib).expanduser().resolve()
    offer, seq, run = frames(a.look, json.loads(calib_path.read_text()))
    tap = WireTap(None, None, oak_wire="tcp://127.0.0.1:1", oak_depth_wire="tcp://127.0.0.1:2")
    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.probe = box.main = box.events = _Silent()
    box.tap, box.head_pins, box.head_calib_path = tap, hv.PinStore(), str(calib_path)
    offer(tap)

    def keep() -> None:
        while True:
            time.sleep(0.3)
            offer(tap)

    threading.Thread(target=keep, daemon=True).start()
    print(
        f"serving {a.look} as frame seq {seq} run {run} on http://127.0.0.1:{a.port} (Ctrl-C stops)"
    )
    uvicorn.run(build_app(box), host="127.0.0.1", port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
