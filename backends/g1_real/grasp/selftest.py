#!/usr/bin/env python3
"""Is "prompt -> mask -> 3D points" working on THIS machine? One command, no robot, no data.

It paints a desk — a wood-like surface with a green bar lying on it and a white tub standing
beside it — ray-casts the same scene into a depth image through the head OAK's lens, and then
runs the real pipeline on it: SAM (a point on the bar, a box round the tub), the desk plane, the
bar's footprint and the tub's depth points, the clouds. Every answer is checked against what was
painted, and each stage is timed. Run it on the Thor before the robot is asked anything:

    $CAPRA_PY backends/g1_real/grasp/selftest.py      # the runtime venv, $CAPRA_HOME/.venv
    ... selftest.py --model sam2.1_l.pt --device cuda:0
    ... selftest.py --no-sam          # the geometry alone (numpy + OpenCV, no torch)

Exit 0 when every check passes. A picture is not a photograph: SAM's score here says the model
loaded and runs, not how it will do on the real desk.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import points as pt  # noqa: E402
import segment as sg  # noqa: E402

W, H = 1280, 800
ROI = (300, 1000, 250, 700)  # u0, u1, v0, v1: the part of the frame the scene is painted in
K = np.array([[563.4, 0.0, 643.6], [0.0, 563.2, 390.5], [0.0, 0.0, 1.0]])
#: the OAK-D-W's radial model (capra.sensors.oak.OAK_DIST), zero-padded to 14
DIST = np.array(
    [3.96843, 1.22517, 1e-05, -2e-05, 0.02095, 4.32601, 2.42418, 0.17177, 0, 0, 0, 0, 0, 0]
)
#: the head OAK about where it is installed: 0.42 m above the torso origin, its
#: optical axis 42.8 degrees below the torso's forward, the image's right toward the robot's right
_A = math.radians(42.8)
T_CAM = np.array(
    [
        [0.0, -math.sin(_A), math.cos(_A), 0.074],
        [-1.0, 0.0, 0.0, -0.001],
        [0.0, -math.cos(_A), -math.sin(_A), 0.42],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
WAIST, RPY = (0.011, 0.032, 0.137), (0.009, -0.045, 0.14)
BAR = {
    "centre": (0.36, -0.03),
    "yaw_deg": 168.0,
    "size": (0.113, 0.037, 0.020),
    "bgr": (60, 150, 40),
}
TUB = {"centre": (0.43, 0.14), "yaw_deg": 30.0, "size": (0.08, 0.07, 0.12), "bgr": (235, 235, 235)}


def _frame(spec, n, c):
    e1, e2 = pt._basis(n)
    x, y = spec["centre"]
    base = np.array([x, y, c[2] - (n[0] * (x - c[0]) + n[1] * (y - c[1])) / n[2]])
    yaw = math.radians(spec["yaw_deg"])
    a1 = math.cos(yaw) * e1 + math.sin(yaw) * e2
    return base, a1, np.cross(n, a1)


def desk():
    """(n, c): the painted desk's plane — the tilt desk_plane must find from WAIST and RPY."""
    n = pt.gravity_up(WAIST, RPY) + np.array(pt.TILT_OFFSET)
    return n / np.linalg.norm(n), np.array([0.40, 0.0, 0.005])


def cast(K_lens, dist_lens):
    """The scene ray-cast through one lens: (depth_m (H, W) in whole millimetres, like the sensor,
    0 outside ROI; label (H, W): 0 nothing, 1 desk, 2 bar, 3 tub; shade (H, W), by face)."""
    n, c = desk()
    u0, u1, v0, v1 = ROI
    vv, uu = np.mgrid[v0:v1, u0:u1]
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(float)
    rays, o = pt.rays_torso(uv, K_lens, dist_lens, T_CAM)
    z = ((c - o) @ n) / (rays @ n)
    label = np.where(np.isfinite(z) & (z > 0), 1, 0)
    z = np.where(label == 1, z, np.inf)
    shade = np.ones(len(uv))
    for k, spec in enumerate((BAR, TUB)):
        base, a1, a2 = _frame(spec, n, c)
        L, Wd, hgt = spec["size"]
        A = np.stack([a1, a2, n])
        o_b, r_b = A @ (o - base), rays @ A.T
        lo, hi = np.array([-L / 2, -Wd / 2, 0.0]), np.array([L / 2, Wd / 2, hgt])
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (lo - o_b) / r_b, (hi - o_b) / r_b
        near = np.minimum(t0, t1)
        enter, leave = near.max(axis=1), np.maximum(t0, t1).min(axis=1)
        hit = (enter <= leave) & (enter > 0) & (enter < z)
        z = np.where(hit, enter, z)
        label = np.where(hit, k + 2, label)
        shade = np.where(hit, np.array([0.75, 0.6, 1.0])[near.argmax(axis=1)], shade)
    full = [np.zeros((H, W)), np.zeros((H, W), dtype=np.uint8), np.ones((H, W), np.float32)]
    mm = np.where(np.isfinite(z), np.round(z * 1000.0) / 1000.0, 0.0)
    for img, values in zip(full, (mm, label, shade)):
        img[v0:v1, u0:u1] = values.reshape(v1 - v0, u1 - u0)
    return tuple(full)


def paint(K_depth=None, dist_depth=None):
    """(image_bgr, depth_m, masks {name: (H, W) bool}, n, c): the scene, as the camera sees it.
    The picture and the masks are the colour lens's (K, DIST); the depth image is the same lens's
    too unless K_depth and dist_depth name another (the device says a depth frame may have one)."""
    n, c = desk()
    depth, lab, shade = cast(K, DIST)
    if K_depth is not None:
        depth = cast(K_depth, dist_depth)[0]
    # the picture: carpet-dark outside the scene, streaky wood for the desk, the two objects
    rng = np.random.default_rng(0)
    image = np.full((H, W, 3), (48, 46, 44), np.uint8)
    grain = cv2.GaussianBlur(
        rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=1.5
    )
    wood = np.array([130, 165, 195], np.float32) + 600 * grain[..., None]
    image[lab == 1] = np.clip(wood[lab == 1], 0, 255)
    for k, spec in enumerate((BAR, TUB)):
        m = lab == k + 2
        image[m] = np.clip(np.array(spec["bgr"], np.float32) * shade[m][:, None], 0, 255)
    image = cv2.GaussianBlur(image, (0, 0), 0.8)
    return image, depth, {"bar": lab == 2, "tub": lab == 3}, n, c


class Checks:
    def __init__(self):
        self.failed = 0

    def __call__(self, ok: bool, what: str) -> bool:
        print(f"  {'PASS' if ok else '*** FAIL'}  {what}")
        self.failed += 0 if ok else 1
        return ok


def run_sam(model, device, image, truth, check) -> dict | None:
    """SAM on the painted frame: {name: Segmenter.predict's result}, or None when it won't load."""
    print(f"SAM: {model}")
    try:
        import torch
        import ultralytics

        cuda = torch.cuda.is_available()
        print(f"  torch {torch.__version__} (cuda {cuda}), ultralytics {ultralytics.__version__}")
        sam = sg.Segmenter(model, device).load()
    except (ImportError, FileNotFoundError) as exc:
        check(False, f"SAM does not load: {exc}")
        return None
    print(f"  loaded {sam.path} on {sam._device()} in {sam.seconds['load']:.1f} s")
    vs, us = np.nonzero(truth["bar"])
    prompts = {"bar": {"point": (float(np.median(us)), float(np.median(vs)))}}
    vs, us = np.nonzero(truth["tub"])
    prompts["tub"] = {"box": (us.min() - 8, vs.min() - 8, us.max() + 8, vs.max() + 8)}
    results = {}
    for run in ("first encode (warm-up)", "second encode"):
        sam.reset()  # forget the frame: encode it again
        sam.set_image(image)
        for name, prompt in prompts.items():
            results[name] = sam.predict(**prompt)
        ms = 1000 * results["tub"]["seconds"]["prompt"]
        print(f"  {run}: {sam.seconds['encode']:.2f} s, then {ms:.0f} ms per prompt")
    for name, r in results.items():
        iou = float((r["mask"] & truth[name]).sum()) / float((r["mask"] | truth[name]).sum())
        kind = "point" if r["prompt"]["points"] else "box"
        check(
            iou > 0.85,
            f"SAM {name} ({kind} prompt): IoU {iou:.3f} with the paint, score {r['score']:.2f}",
        )
    try:
        sam.predict(text="snack bar")
        refused = False
    except (ValueError, FileNotFoundError) as exc:
        refused = "SAM 3" in str(exc)
    check(refused != (sam.kind == "sam3"), "a text prompt is refused unless the model is SAM 3")
    return results


def run_geometry(image, depth, masks, n, c, check, exact: bool) -> None:
    """The geometry on `masks` (the painted ones when `exact`, else SAM's)."""
    print("geometry:")
    cam = (depth, K, DIST, T_CAM)
    t0 = time.perf_counter()
    plane = pt.desk_plane(*cam, WAIST, RPY, near=masks["bar"])
    ms = (time.perf_counter() - t0) * 1000
    tilt = math.degrees(math.acos(min(1.0, float(plane["n"] @ n))))
    base, a1, _ = _frame(BAR, n, c)
    off = float((base - plane["c"]) @ plane["n"]) * 1000
    check(
        tilt < 0.01 and abs(off) < 1.0,
        f"desk plane: {tilt:.3f} deg and {off:+.2f} mm from the painted desk ({ms:.0f} ms)",
    )
    t0 = time.perf_counter()
    bar = pt.mask_to_points(masks["bar"], *cam, plane, height_m=BAR["size"][2])
    ms = (time.perf_counter() - t0) * 1000
    err = np.linalg.norm(bar["centroid"] - (base + n * BAR["size"][2] / 2)) * 1000
    ang = math.degrees(math.acos(min(1.0, abs(float(bar["axes"][0] @ a1)))))
    size = np.abs(bar["extents"][:2] - BAR["size"][:2]).max() * 1000
    tol = (3.0, 2.0, 5.0) if exact else (6.0, 4.0, 10.0)  # SAM's outline is not the painted one
    check(
        bar["method"] == "plane" and err < tol[0] and ang < tol[1] and size < tol[2],
        f"flat bar: by {bar['method']}, centre {err:.1f} mm, axis {ang:.2f} deg, "
        f"size {size:.1f} mm off ({ms:.0f} ms)",
    )
    tub = pt.mask_to_points(masks["tub"], *cam, plane)
    base_t = _frame(TUB, n, c)[0]
    err = np.linalg.norm(tub["centroid"] - (base_t + n * TUB["size"][2] / 2)) * 1000
    dh = abs(tub["height_m"] - TUB["size"][2]) * 1000
    check(
        tub["method"] == "depth" and err < 8.0 and dh < 4.0,
        f"standing tub: by {tub['method']}, centre {err:.1f} mm, height {dh:.1f} mm off, "
        f"{tub['n_depth']} depth points",
    )
    cloud_bar, cloud_tub = pt.object_cloud(bar, 2048, image), pt.object_cloud(tub, 2048, image)
    check(
        cloud_bar["synthetic"] and not cloud_tub["synthetic"] and len(cloud_bar["pc"]) == 2048,
        f"clouds: bar {len(cloud_bar['pc'])} points (synthetic prism), "
        f"tub {len(cloud_tub['pc'])} (depth)",
    )
    scene = pt.scene_cloud(
        *cam, exclude=masks["bar"], centre=bar["centroid"], radius_m=0.3, plane=plane, snap_m=0.015
    )
    check(len(scene["pc"]) > 5000, f"scene cloud around the bar: {len(scene['pc'])} points")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="prompt -> mask -> 3D points: does it work here?")
    ap.add_argument("--model", default=sg.DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-sam", action="store_true", help="skip SAM: the geometry on painted masks")
    ap.add_argument("--save", default=None, help="write the painted frame and the overlays here")
    a = ap.parse_args(argv)
    check = Checks()
    print(
        f"python {platform.python_version()} on {platform.machine()}, numpy {np.__version__}, "
        f"opencv {cv2.__version__}"
    )
    t0 = time.perf_counter()
    image, depth, truth, n, c = paint()
    print(f"painted the scene in {time.perf_counter() - t0:.2f} s")
    masks, results = dict(truth), {}
    if not a.no_sam:
        results = run_sam(a.model, a.device, image, truth, check)
        if results is None:
            return 1
        masks = {name: r["mask"] for name, r in results.items()}
    run_geometry(image, depth, masks, n, c, check, exact=a.no_sam)
    if a.save:
        out = Path(a.save)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "selftest_frame.jpg"), image)
        for name, r in results.items():
            cv2.imwrite(str(out / f"selftest_{name}.jpg"), sg.overlay(image, r, crop_px=60))
        print(f"wrote {out}/selftest_*.jpg")
    print("ALL PASS" if check.failed == 0 else f"*** {check.failed} CHECK(S) FAILED")
    return 0 if check.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
