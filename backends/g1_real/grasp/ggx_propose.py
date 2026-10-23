#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GraspGenX's side of the file protocol: a cloud and a gripper name in, grasps and scores out.

Runs in a GraspGenX venv (torch + graspgenx importable), started by grasp_candidates.
propose_graspgenx — or by hand:

    <graspgenx venv>/bin/python backends/g1_real/grasp/ggx_propose.py --request ggx_request.json
    <graspgenx venv>/bin/python backends/g1_real/grasp/ggx_propose.py \\
        --cloud bar_cloud.npz --out bar_grasps.npz [--gripper yam_finray] [--assets_dir DIR]

THE PROTOCOL (asena.grasp_proposals/1). The request is a JSON object:

    {"protocol": "asena.grasp_proposals/1",
     "cloud":      a .npz holding `points` (N, 3) float: the segmented object, metres, in a frame
                   whose +Z is roughly up (torso_link; locate.py's <name>_cloud.npz is one),
     "gripper":    the gripper's name under <assets_dir>/x_grippers/ ("yam_finray"),
     "assets_dir": GraspGenX's assets_dir (the directory that holds x_grippers/),
     "planner":    "graspmoe" | "diffusion"          (default graspmoe: the demos' settings),
     "num_grasps": diffusion samples per pass        (default 200),
     "seed":       torch and numpy seed              (default 0: the same machine repeats itself),
     "max_points": the cloud is thinned to this many (default 6000),
     "out":        the .npz to write}

and the answer is that .npz:

    grasps  (K, 4, 4) float32  the pose of the gripper's BASE frame G in the cloud's frame: +Z the
                               approach (base toward the finger ends), +X the closing direction,
                               the origin NOT the point between the pads (yam_graspgenx.py turns
                               it into grip / fingers / jaw)
    scores  (K,) float32       the discriminator's confidence, 0..1, best first
    tags    (K,)               "diff" (a diffusion sample) | "obb" (the box branch)
    reply                      a JSON string: {"protocol", "gripper", "planner", "seed", "device",
                               "n_points", "seconds", "load_seconds"}

EVERY proposal is returned: no threshold, no collision filter (grasp_candidates.screen does both,
with the real fingers and the desk as a solid). Exit 0 with the file written; 3 when GraspGenX or
torch cannot be imported (the message names what is missing); 2 for a bad request.

The gripper's description is written first where it is missing or stale (yam_graspgenx.ensure),
so a fresh assets directory works. Where torch has no CUDA the model runs on the CPU (never MPS:
it runs there and gives wrong numbers); on the Thor it runs on CUDA.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yam_graspgenx as yg  # noqa: E402

PROTOCOL = "asena.grasp_proposals/1"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="a cloud + a gripper name -> GraspGenX's proposals")
    ap.add_argument("--request", help="the request JSON (see the module's docstring)")
    ap.add_argument("--cloud", help="without --request: the .npz holding `points`")
    ap.add_argument("--out", help="without --request: the .npz to write")
    ap.add_argument("--gripper", default=yg.NAME)
    ap.add_argument("--assets_dir", default="~/.asena/weights/graspgenx/custom_grippers")
    ap.add_argument("--planner", default="graspmoe", choices=["graspmoe", "diffusion"])
    ap.add_argument("--num_grasps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_points", type=int, default=6000)
    a = ap.parse_args(argv)
    if a.request:
        try:
            req = json.loads(Path(a.request).read_text())
        except (OSError, ValueError) as exc:
            print(f"[ggx_propose] cannot read the request {a.request}: {exc}", file=sys.stderr)
            return 2
    elif a.cloud and a.out:
        req = {"protocol": PROTOCOL, "cloud": a.cloud, "out": a.out}
    else:
        ap.error("give --request, or --cloud and --out")
    if req.get("protocol", PROTOCOL) != PROTOCOL:
        print(
            f"[ggx_propose] protocol {req.get('protocol')!r}: this is {PROTOCOL}", file=sys.stderr
        )
        return 2
    gripper = str(req.get("gripper") or a.gripper)
    assets = Path(str(req.get("assets_dir") or a.assets_dir)).expanduser()
    planner = str(req.get("planner") or a.planner)
    num_grasps = int(req.get("num_grasps") or a.num_grasps)
    seed = int(req.get("seed") if req.get("seed") is not None else a.seed)
    max_points = int(req.get("max_points") or a.max_points)
    try:
        with np.load(Path(req["cloud"]).expanduser(), allow_pickle=False) as d:
            pts = np.asarray(d["points"], dtype=np.float32).reshape(-1, 3)
    except (OSError, KeyError, ValueError) as exc:
        print(f"[ggx_propose] cannot read `points` from {req.get('cloud')}: {exc}", file=sys.stderr)
        return 2
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 50:
        print(f"[ggx_propose] {len(pts)} points: not an object's cloud", file=sys.stderr)
        return 2
    if max_points > 0 and len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    if gripper == yg.NAME:
        yg.ensure(assets)
    t0 = time.time()
    try:
        logging.disable(logging.INFO)
        import yam_graspgenx_check as chk

        device = chk.install_device()
        sampler, _cfg = chk.load_sampler(assets, gripper)
    except ImportError as exc:
        print(
            f"[ggx_propose] GraspGenX cannot be imported by {sys.executable}: {exc} "
            "(~/.asena/src/GRASPGENX_NOTES.md has the install; on the Thor "
            "install_graspgenx_overlay.sh)",
            file=sys.stderr,
        )
        return 3
    t_load = time.time() - t0
    grasps, scores, tags, _dt = chk.propose(sampler, pts, planner, num_grasps, seed)
    reply = {
        "protocol": PROTOCOL,
        "gripper": gripper,
        "planner": planner,
        "seed": seed,
        "device": device,
        "n_points": int(len(pts)),
        "seconds": round(time.time() - t0, 2),
        "load_seconds": round(t_load, 2),
    }
    out = Path(req["out"]).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        np.savez(
            f,
            grasps=np.asarray(grasps, np.float32).reshape(-1, 4, 4),
            scores=np.asarray(scores, np.float32).reshape(-1),
            tags=np.asarray([str(t) for t in tags]),
            reply=json.dumps(reply),
        )
    best = f"{float(scores[0]):.3f}" if len(scores) else "-"
    print(
        f"[ggx_propose] device={device} gripper={gripper} points={len(pts)} planner={planner} "
        f"proposals={len(scores)} best={best} in {reply['seconds']:.1f} s -> {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
