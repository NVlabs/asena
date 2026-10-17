#!/usr/bin/env python3
"""Rerun deck — the 3D companion to the deck.

The deck is the 2D operator console (map, proposals, GO). This is the SPATIAL
one: what the robot sees and where it went, in one 3D scene with a scrubbable
timeline —

    /map/scan       accumulated SLAM-registered cloud (the true 3D map)
    /map/robot      current pose + walked trail (slam_pose, FLU-converted)
    /views/<name>   the 4 cardinal crops of the 360 camera

Pure consumer (SUB only), run on the laptop:

    uv run python scripts/g1/rerun_deck.py            # opens the Rerun viewer
    uv run python scripts/g1/rerun_deck.py --no-views # lidar/map only, no camera

The SLAM map frame is raw-sensor z-down; everything is converted to the same
FLU frame the rest of the stack reads ((x,-y,-z), yaw negated; asena/nav/slam_frame.py),
so this scene, the deck's map and the facade agree about left and up.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time

import numpy as np
import zmq

from asena.nav.slam_frame import flu_pose as _flu_pose
from asena.nav.slam_frame import flu_pts as _flu_pts

#: the four cardinal crops: pano longitude (deg, + = right), and the crop's lens
VIEWS = ((0.0, "front"), (90.0, "right"), (180.0, "back"), (270.0, "left"))
VIEW_HFOV_DEG = 100.0


def _turbo(t: np.ndarray) -> np.ndarray:
    """Compact turbo colormap approximation (t in [0,1]) -> uint8 RGB.
    Perceptually far easier to read heights from than a two-tone ramp."""
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(34.61 + t * (1172.33 + t * (-10793.56 + t * (33300.12
                + t * (-38394.49 + t * 14825.05)))), 0, 255)
    g = np.clip(23.31 + t * (557.33 + t * (1225.33 + t * (-3574.96
                + t * (2593.02 + t * -12.55)))), 0, 255)
    b = np.clip(27.2 + t * (3211.1 + t * (-15327.97 + t * (27814.0
                + t * (-22569.18 + t * 6838.66)))), 0, 255)
    return np.stack([r, g, b], axis=1).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_IP", "192.168.123.166"),
                    help="the Thor's address (default: ASENA_THOR_IP, else 192.168.123.166)")
    ap.add_argument("--no-views", action="store_true",
                    help="skip the camera crops")
    ap.add_argument("--max-scan-pts", type=int, default=400_000,
                    help="cap on accumulated map points (decimate beyond)")
    ap.add_argument("--memory-limit", default="1GB",
                    help="viewer RAM cap (default 1GB)")
    a = ap.parse_args()

    import rerun as rr
    import rerun.blueprint as rrb
    rr.init("asena-g1")
    # HARD memory cap on the viewer (the default lets it grow toward most of
    # the machine's RAM before GC).
    rr.spawn(memory_limit=a.memory_limit,
             server_memory_limit="256MB")
    rr.log("/", rr.ViewCoordinates.FLU, static=True)
    # Explicit layout: the 3D scene owns /map, each camera crop gets its own
    # 2D panel. Without this, the viewer tries to place the flat images in
    # the 3D view and warns "2D visualizers require a pinhole ancestor".
    rr.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="/map", name="SLAM world"),
            rrb.Grid(*[rrb.Spatial2DView(origin=f"/views/{n}", name=n)
                       for _, n in VIEWS],
                     grid_columns=2),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    ))

    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.RCVTIMEO, 1000)
    for t in (b"slam_scan", b"slam_pose", b"rgb360"):
        sub.subscribe(t)
    sub.connect(f"tcp://{a.host}:5561")
    if not a.no_views:
        sub.connect(f"tcp://{a.host}:5571")

    acc: list[np.ndarray] = []
    floor_z: float | None = None
    t_cloud = 0.0
    n_acc = 0
    trail: list[list[float]] = []
    t_eq = t_pose = 0.0
    print("[rerun-deck] streaming — Ctrl-C to stop")
    while True:
        try:
            topic, meta_b, payload = sub.recv_multipart()
        except zmq.Again:
            continue
        except KeyboardInterrupt:
            return 0
        now = time.time()

        if topic == b"slam_scan":
            pts = _flu_pts(np.frombuffer(payload, np.float32).reshape(-1, 3))
            acc.append(pts)
            n_acc += len(pts)
            if n_acc > a.max_scan_pts:      # halve by decimation, keep shape
                merged = np.vstack(acc)[::2]
                acc, n_acc = [merged], len(merged)
            merged = np.vstack(acc)
            z = merged[:, 2]
            if floor_z is None and len(z) > 2000:
                floor_z = float(np.percentile(z, 5))
                # one-time floor grid: 1 m lines over +-15 m — the spatial
                # ruler that makes distances readable at a glance
                lines = []
                for i in range(-15, 16):
                    lines.append([[i, -15, floor_z], [i, 15, floor_z]])
                    lines.append([[-15, i, floor_z], [15, i, floor_z]])
                rr.log("map/grid", rr.LineStrips3D(
                    lines, colors=[[55, 55, 60]] * len(lines), radii=0.004),
                    static=True)
            # LOG DISCIPLINE (or a 1 GiB gRPC blowup): the full accumulated
            # cloud is logged STATIC (latest-only — Rerun keeps per-entity
            # history for scrubbing, and re-logging 400k points at 10 Hz
            # fills the proxy in minutes) and THROTTLED to 2.5 s.
            # Small things (pose, trail) stay on the timeline.
            if now - t_cloud < 2.5:
                continue
            t_cloud = now
            # height-colored (turbo): floor band muted gray, structure vivid.
            # Ceiling clutter above 2.2 m is culled from the RENDER (still in
            # every map/planner) — it only occludes the readable part.
            fz = floor_z if floor_z is not None else float(np.percentile(z, 5))
            keep = z < fz + 2.2
            vis, zv = merged[keep], z[keep]
            zn = np.clip((zv - fz) / 2.2, 0, 1)
            col = _turbo(0.08 + 0.84 * zn)
            low = zv < fz + 0.12
            col[low] = [80, 80, 86]
            rr.log("map/scan", rr.Points3D(vis, colors=col, radii=0.018),
                   static=True)

        elif topic == b"slam_pose":
            m = json.loads(meta_b)
            x, y, z, yaw = _flu_pose(m["position"], m["quat_xyzw"])
            if now - t_pose < 0.5:
                continue
            t_pose = now
            rr.log("map/robot", rr.Points3D([[x, y, z]],
                                            colors=[[118, 185, 0]],
                                            radii=0.12), static=True)
            hx, hy = x + 0.4 * math.cos(yaw), y + 0.4 * math.sin(yaw)
            rr.log("map/robot/heading",
                   rr.LineStrips3D([[[x, y, z], [hx, hy, z]]],
                                   colors=[[118, 185, 0]]), static=True)
            if (not trail or (x - trail[-1][0]) ** 2
                    + (y - trail[-1][1]) ** 2 > 0.01):
                trail.append([x, y, z])
                rr.log("map/trail", rr.LineStrips3D(
                    [trail[-2000:]], colors=[[255, 0, 255]]), static=True)

        elif topic == b"rgb360" and not a.no_views and now - t_eq > 1.5:
            t_eq = now
            from PIL import Image

            from asena.nav.geometry.equirect import equirect_to_pinhole
            eq = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
            for lon, name in VIEWS:
                # +lon is image right; equirect_to_pinhole's +yaw looks left
                crop = equirect_to_pinhole(eq, yaw_rad=-math.radians(lon), out_w=384,
                                           out_h=288, hfov_deg=VIEW_HFOV_DEG)
                rr.log(f"views/{name}", rr.Image(crop).compress(jpeg_quality=70),
                       static=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
