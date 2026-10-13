#!/usr/bin/env python3
"""Calibration board spec, detection, and identification of an unknown ChArUco board.

board.json, ChArUco:
    {"type": "charuco", "dictionary": "DICT_5X5_100", "squares_x": 8, "squares_y": 8,
     "square_m": 0.05, "marker_m": 0.037, "legacy": false}
or a plain chessboard (inner corners; pick odd x even so the orientation is unambiguous):
    {"type": "chessboard", "inner_x": 9, "inner_y": 6, "square_m": 0.04}

Identify a board you do not know, from one or more images of it:
    python board.py identify board1.png [board2.png] --square-mm 50 --out board.json
It tries every ArUco dictionary, then grid sizes and the legacy layout flag, keeps
the layout whose corners fit a plane best, and estimates the marker/square ratio.
Only the physical square size has to come from a ruler.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

DICTS = [n for n in dir(cv2.aruco) if n.startswith("DICT_") and not n.startswith("DICT_APRILTAG")] + \
        ["DICT_APRILTAG_36h11", "DICT_APRILTAG_25h9", "DICT_APRILTAG_16h5"]


def charuco_board(spec: dict):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    b = cv2.aruco.CharucoBoard((spec["squares_x"], spec["squares_y"]), spec["square_m"], spec["marker_m"], d)
    b.setLegacyPattern(bool(spec.get("legacy", False)))
    return b


def load_board(path: Path):
    spec = json.loads(Path(path).read_text())
    if spec.get("type", "charuco") == "charuco":
        return charuco_board(spec), spec
    return None, spec


def detect(board, spec: dict, gray: np.ndarray):
    """Object points (N,3) and image points (N,1,2), float32, or (None, None)."""
    if spec.get("type", "charuco") == "chessboard":
        size = (spec["inner_x"], spec["inner_y"])
        ok, corners = cv2.findChessboardCornersSB(gray, size, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if not ok:
            return None, None
        grid = np.mgrid[0:size[0], 0:size[1]].T.reshape(-1, 2) * spec["square_m"]
        obj = np.hstack([grid, np.zeros((len(grid), 1))]).astype(np.float32)
        return obj, corners.astype(np.float32)
    params = cv2.aruco.CharucoParameters()
    det = cv2.aruco.CharucoDetector(board, params)
    corners, ids, _, _ = det.detectBoard(gray)
    if ids is None or len(ids) == 0:
        return None, None
    obj = board.getChessboardCorners()[ids.ravel()].astype(np.float32)
    return obj, corners.reshape(-1, 1, 2).astype(np.float32)


def _dict_size(name: str) -> int:
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 10_000


def _markers(gray, dict_name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    return corners, ids


def identify(images, square_mm: float):
    grays = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in images]
    if any(g is None for g in grays):
        raise SystemExit("could not read an image")
    counts = []
    for name in DICTS:
        n, ids_all = 0, set()
        for g in grays:
            _, ids = _markers(g, name)
            if ids is not None:
                n += len(ids)
                ids_all |= set(int(i) for i in ids.ravel())
        counts.append((n, name, ids_all))
    counts.sort(reverse=True)
    n, dict_name, ids_all = counts[0]
    if n < 4:
        return {"type": "unknown", "note": "no ArUco markers found: a plain chessboard? use type=chessboard "
                                           "with the inner-corner counts, or check lighting/focus"}
    # Dictionaries of one family nest (5X5_50 is the start of 5X5_1000) and tie on
    # count; prefer the smallest one that still covers every id seen.
    need = max(ids_all) + 1
    ties = sorted((_dict_size(c[1]), c[1]) for c in counts if c[0] == n)
    dict_name = next((name for size, name in ties if size >= need), dict_name)

    best = None
    for sx, sy in itertools.product(range(3, 21), range(3, 21)):
        if (sx * sy) // 2 < need or (sx * sy) // 2 > need * 3 + 20:
            continue
        for legacy in (False, True):
            spec = {"type": "charuco", "dictionary": dict_name, "squares_x": sx, "squares_y": sy,
                    "square_m": 1.0, "marker_m": 0.75, "legacy": legacy}
            board = charuco_board(spec)
            total, errs = 0, []
            for g in grays:
                obj, img = detect(board, spec, g)
                if obj is None or len(obj) < 6:
                    continue
                H, _ = cv2.findHomography(obj[:, :2], img.reshape(-1, 2), 0)
                if H is None:
                    continue
                proj = cv2.perspectiveTransform(obj[:, :2].reshape(-1, 1, 2), H).reshape(-1, 2)
                errs.append(float(np.sqrt(np.mean(np.sum((proj - img.reshape(-1, 2)) ** 2, axis=1)))))
                total += len(obj)
            if total and errs:
                score = (total, -max(errs))
                if best is None or score > best[0]:
                    best = (score, spec, max(errs))
    if best is None:
        return {"type": "unknown", "dictionary": dict_name, "marker_ids": sorted(ids_all),
                "note": "markers found but no ChArUco layout fits; maybe a plain ArUco grid (GridBoard)"}
    spec = dict(best[1])
    # marker/square ratio: marker sides measured in board units through each view's homography
    board = charuco_board(spec)
    sides = []
    for g in grays:
        obj, img = detect(board, spec, g)
        if obj is None or len(obj) < 6:
            continue
        H, _ = cv2.findHomography(img.reshape(-1, 2), obj[:, :2], 0)
        if H is None:
            continue
        corners, _ = _markers(g, dict_name)
        for c in corners:
            pts = cv2.perspectiveTransform(c.reshape(-1, 1, 2), H).reshape(-1, 2)
            sides += [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
    if not sides:
        return {"type": "unknown", "dictionary": dict_name, "note": "layout found but no view gave a usable homography"}
    ratio = float(np.median(sides))
    spec["square_m"] = round(square_mm / 1000.0, 5)
    spec["marker_m"] = round(spec["square_m"] * ratio, 5)
    spec["fit_rms_px"] = round(best[2], 3)
    spec["corners_seen"] = best[0][0]
    return spec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    idp = sub.add_parser("identify")
    idp.add_argument("images", nargs="+", type=Path)
    idp.add_argument("--square-mm", type=float, required=True, help="measured side of one chessboard square")
    idp.add_argument("--out", type=Path)
    a = ap.parse_args()
    spec = identify(a.images, a.square_mm)
    print(json.dumps(spec, indent=2))
    if a.out and spec.get("type") == "charuco":
        clean = {k: spec[k] for k in ("type", "dictionary", "squares_x", "squares_y", "square_m", "marker_m", "legacy")}
        a.out.write_text(json.dumps(clean, indent=2) + "\n")
        print(f"wrote {a.out}")
    return 0 if spec.get("type") == "charuco" else 1


if __name__ == "__main__":
    sys.exit(main())
