#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt -> mask -> the object in torso_link -> a cloud for the grasp generator. One command.

    look (files or the live device)  +  a point | a box | a phrase
        -> segment.Segmenter          the object's mask and SAM's score
        -> points.desk_plane          the desk under it (gravity tilt, stereo height)
        -> points.mask_to_points      centre, axes, extents, height, footprint, `method`
        -> points.object_cloud        its cloud (depth points, or a synthetic prism if flat)
        -> points.scene_cloud         what surrounds it (for a collision check)

    # a recorded look
    python locate.py --look <look> \
        --calib <look>_calib.json --point 717 530 --height 0.02 --name bar
    # on the Thor, live (reads the device server only; commands nothing)
    python locate.py --live --point 717 530 --name bar --out /tmp/grasp

A look whose body sample is more than a second from its frame is refused (grab_look.py says why:
the desk's tilt is the body sample's); --stale-body-ok when the robot has not moved between them.

Writes into --out (default <look>_grasp/): <name>_mask.png, <name>_overlay.jpg, <name>.json (the
pose, the plane, SAM's candidates, every caveat), <name>_cloud.json (GraspGenX's per-object file:
top-level "pc" and "pc_color") and <name>_cloud.npz (`points` = the object, `scene` = what
surrounds it: the input of graspgenx_tools/ggx_infer_npz.py). All torso_link, metres. Prints the
short form of <name>.json.

From Python: locate(look, T, sam, point=(u, v)) returns the same things as arrays.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import points as pt  # noqa: E402
import segment as sg  # noqa: E402


def locate(
    look: dict,
    T_torso_cam,
    sam: sg.Segmenter,
    *,
    point=None,
    points=None,
    labels=None,
    box=None,
    text: str | None = None,
    height_m: float | None = None,
    plane: dict | None = None,
    n_points: int = 2048,
    scene_radius_m: float = 0.35,
) -> dict:
    """One object of one look (points.load_look's dict). `plane` None measures the desk near this
    object; passing another object's plane reuses it as it is, and the two are not the same
    number (on one look a bar's plane sat 8 mm higher at a cup than the cup's own: the height
    comes from the stereo within 25 cm of each). Returns {sam (Segmenter.predict's
    dict, with the mask), plane, object (mask_to_points), cloud (object_cloud), scene
    (scene_cloud), seconds {encode, prompt, plane, points}}. Raises what the parts raise:
    ValueError for a bad prompt or an unpositionable mask, points.PlaneError for no desk."""
    cam = (look["depth_m"], look["K"], look["dist"], T_torso_cam)
    lens = {"K_depth": look.get("K_depth"), "dist_depth": look.get("dist_depth")}
    r = sam.predict(
        look["image_bgr"], point=point, points=points, labels=labels, box=box, text=text
    )
    t0 = time.perf_counter()
    if plane is None:
        plane = pt.desk_plane(*cam, look["waist"], look["rpy"], near=r["mask"], **lens)
    t1 = time.perf_counter()
    obj = pt.mask_to_points(r["mask"], *cam, plane, height_m=height_m, **lens)
    t2 = time.perf_counter()
    cloud = pt.object_cloud(obj, n_points, look["image_bgr"])
    scene = pt.scene_cloud(
        *cam,
        exclude=r["mask"],
        centre=obj["centroid"],
        radius_m=scene_radius_m,
        plane=plane,
        snap_m=0.015,
        image_bgr=look["image_bgr"],
        under=obj,
        **lens,
    )
    return {
        "sam": r,
        "plane": plane,
        "object": obj,
        "cloud": cloud,
        "scene": scene,
        "seconds": {**r["seconds"], "plane": t1 - t0, "points": t2 - t1},
    }


def draw(
    look: dict, T, result: dict, obj: dict, title: str, marks=None, zoom: int = 2
) -> np.ndarray:
    """The frame with the mask and the prompt (segment.overlay), the object's footprint lifted to
    its top (cyan), its long axis (yellow; the filled dot is the near end, the ring the centre)
    and `marks` (torso points, magenta rings), cropped around the object and enlarged."""
    K, dist = look["K"], look["dist"]
    out = sg.overlay(look["image_bgr"], result, label=False)

    def px(p):
        uv = pt.project(np.asarray(p, dtype=float).reshape(1, 3), K, dist, T)[0]
        return tuple(int(round(v)) for v in uv)

    fit = obj["by_plane"]
    if fit is not None and fit["footprint"] is not None:
        h = fit["height_m"] if fit["lifted"] else 0.0
        poly = pt.project(fit["footprint"] + obj["plane"]["n"] * h, K, dist, T)
        cv2.polylines(out, [np.round(poly).astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.line(out, px(obj["near_end"]), px(obj["far_end"]), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(out, px(obj["near_end"]), 4, (0, 255, 255), -1)
    top = obj["top_centre"] if obj["top_centre"] is not None else obj["centroid"]
    cv2.circle(out, px(top), 3, (0, 255, 255), 1)
    for p in marks or []:
        cv2.circle(out, px(p), 6, (255, 0, 255), 1, cv2.LINE_AA)
    x0, y0, x1, y1 = result["bbox"]
    H, W = out.shape[:2]
    m = 70
    crop = out[max(0, y0 - m) : min(H, y1 + m), max(0, x0 - m) : min(W, x1 + m)]
    crop = cv2.resize(
        np.ascontiguousarray(crop), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC
    )
    cv2.rectangle(crop, (0, 0), (crop.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(
        crop, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
    )
    return crop


def report(found: dict) -> dict:
    """locate()'s result without its arrays, for json.dumps."""
    r, plane, cloud = found["sam"], found["plane"], found["cloud"]
    keep = (
        "n",
        "c",
        "d",
        "source",
        "n_near",
        "spread_mm",
        "local_mm",
        "warn",
        "tilt_vs_stereo_deg",
    )
    return pt.jsonable(
        {
            "sam": {k: v for k, v in r.items() if k != "mask"},
            "plane": {k: plane[k] for k in keep if k in plane},
            "object": pt.summary(found["object"]),
            "cloud": {k: v for k, v in cloud.items() if k not in ("pc", "pc_color")}
            | {"n": len(cloud["pc"])},
            "scene": {k: found["scene"][k] for k in ("n_seen", "n_under")},
            "seconds": found["seconds"],
        }
    )


def _rounded(v, digits: int = 4):
    if isinstance(v, float):
        return round(v, digits)
    if isinstance(v, dict):
        return {k: _rounded(x, digits) for k, x in v.items()}
    if isinstance(v, list):
        return [_rounded(x, digits) for x in v]
    return v


def brief(doc: dict) -> dict:
    """report()'s document as a person reads it: the chosen fit, without the footprint polygons,
    each source's own fit and SAM's candidate list (the file keeps them all)."""
    o = doc["object"]
    drop = ("footprint", "by_plane", "by_depth", "frame")
    return {
        "sam": {k: doc["sam"][k] for k in ("model", "device", "score", "area", "bbox", "rule")},
        "plane": doc["plane"],
        "object": {k: v for k, v in o.items() if k not in drop},
        "cloud": doc["cloud"],
        "scene": doc["scene"],
        "seconds": {k: round(v, 3) for k, v in doc["seconds"].items()},
        **{k: doc[k] for k in ("look", "files") if k in doc},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="prompt -> mask -> the object in torso_link -> cloud")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--look", help="prefix of <p>_rgb.jpg, <p>_depth.zip, <p>_body.json")
    src.add_argument(
        "--live",
        nargs="?",
        const="http://127.0.0.1:5580",
        metavar="URL",
        help="grab a look from the device server first (default: this machine's)",
    )
    ap.add_argument("--seq", type=int, default=None, help="--live: the frame a look pinned")
    ap.add_argument("--run", default=None)
    ap.add_argument(
        "--stale-body-ok",
        action="store_true",
        help="use a look whose body sample is more than a second from its frame: the robot has "
        "not moved between the two",
    )
    ap.add_argument("--calib", default=None, help="calibration JSON (default: <look>_calib.json)")
    ap.add_argument("--point", nargs=2, type=float, action="append", metavar=("U", "V"))
    ap.add_argument("--neg", nargs=2, type=float, action="append", metavar=("U", "V"))
    ap.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--text", default=None, help="a phrase (SAM 3 only)")
    ap.add_argument("--height", type=float, default=None, help="the object's known height, m")
    ap.add_argument("--model", default=sg.DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="object")
    ap.add_argument("--out", default=None, help="output directory (default: <look>_grasp/)")
    ap.add_argument("--points", type=int, default=2048, help="points in the object's cloud")
    a = ap.parse_args(argv)
    import grab_look

    try:
        prefix = a.look
        if a.live:
            sys.path.insert(0, str(pt.REPO))
            from asena.device.client import Robot

            out = Path(a.out or "grasp_looks")
            prefix = str(out / time.strftime("look_%H%M%S"))
            try:
                info = grab_look.grab(
                    Robot(a.live, timeout_s=20.0),
                    prefix,
                    a.seq,
                    a.run,
                    stale_body_ok=a.stale_body_ok,
                )
            except grab_look.LookError as exc:
                print(f"REFUSED: {exc}", file=sys.stderr)
                return 1
            for w in info["warnings"]:
                print(f"*** {w}", file=sys.stderr)
        look = pt.load_look(prefix)
        stale = grab_look.body_gap_fault(look["body_gap_s"])
        if stale and not a.stale_body_ok:
            print(
                f"REFUSED: the look {Path(prefix).name}: {stale}. Take a new look, or, when the "
                "robot has not moved between the frame and the body sample, repeat with "
                "--stale-body-ok",
                file=sys.stderr,
            )
            return 1
        T = pt.load_calib(a.calib or prefix + "_calib.json")
        out = Path(a.out or prefix + "_grasp")
        out.mkdir(parents=True, exist_ok=True)
        pts = (a.point or []) + (a.neg or [])
        labels = [1] * len(a.point or []) + [0] * len(a.neg or [])
        sam = sg.Segmenter(a.model, a.device)
        found = locate(
            look,
            T,
            sam,
            points=pts or None,
            labels=labels if pts else None,
            box=a.box,
            text=a.text,
            height_m=a.height,
            n_points=a.points,
        )
    except (ValueError, OSError, ImportError, zipfile.BadZipFile) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    r, obj = found["sam"], found["object"]
    cv2.imwrite(str(out / f"{a.name}_mask.png"), r["mask"].astype(np.uint8) * 255)
    title = f"{a.name}: {r['model']} score {r['score']:.2f}, positioned by {obj['method']}"
    cv2.imwrite(str(out / f"{a.name}_overlay.jpg"), draw(look, T, r, obj, title))
    pt.save_cloud(out / f"{a.name}_cloud.json", found["cloud"])
    pt.save_cloud(out / f"{a.name}_cloud.npz", found["cloud"], scene=found["scene"])
    doc = report(found)
    doc["look"] = prefix
    doc["files"] = {
        k: str(out / f"{a.name}{s}")
        for k, s in (
            ("mask", "_mask.png"),
            ("overlay", "_overlay.jpg"),
            ("cloud", "_cloud.json"),
            ("cloud_npz", "_cloud.npz"),
        )
    }
    (out / f"{a.name}.json").write_text(json.dumps(doc, indent=1))
    for key, value in brief(doc).items():
        print(f"{key}: {json.dumps(_rounded(value))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
