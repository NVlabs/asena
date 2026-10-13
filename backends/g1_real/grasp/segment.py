#!/usr/bin/env python3
"""SAM, prompted: a point, a box or (SAM 3 only) a phrase -> ONE object's mask and a score.

The segmentation half of "prompt -> mask -> 3D points" (points.py is the geometry half). The agent
looks at the head camera's frame, names the thing it wants by a pixel on it (or a box around it),
and gets the thing's exact pixels back; no colour thresholds, no knowledge of the object.

    from segment import Segmenter, segment
    mask, score = segment(image_bgr, point=(717, 530))            # one-off, the model is cached
    sam = Segmenter("sam2.1_b.pt")                                # or keep one yourself
    sam.set_image(image_bgr)                                      # encode once (the slow part)
    bar = sam.predict(point=(717, 530))                           # ~25 ms each after that
    cup = sam.predict(box=(430, 350, 550, 500))
    bar["mask"], bar["score"], bar["candidates"]

    python segment.py --image look_rgb.jpg --point 717 530 --out mask.png --overlay out.jpg

torch and ultralytics are imported inside the functions that need them, never at import time:
`import segment` costs numpy and OpenCV only, and everything else in this directory imports
without them.

MODELS. Weights live in ~/.capra/weights/ (or $CAPRA_WEIGHTS); --model takes a file there, or any
path. Ultralytics' wrappers load them (the Thor's venv carries ultralytics 8.4.120):
  sam2.1_b.pt, sam2.1_l.pt   SAM 2.1 base+ / large: points and boxes. Ungated (ultralytics' GitHub
                             assets); fetched on first use when the machine has a network.
  sam3.pt                    SAM 3: points, boxes AND text. Meta's checkpoint is gated on Hugging
                             Face (facebook/sam3) and ultralytics never downloads it: the file has
                             to be put in the weights directory by hand (README.md has the steps).

WHICH MASK. A single point is ambiguous (the print on a wrapper, the wrapper, the wrapper and the
desk it lies on), so SAM is asked for its three candidates, each with its own predicted quality
(an IoU estimate, 0-1). The rule, _choose():
  1. keep the candidates that contain every positive point (within COVER_PX) and no negative one;
  2. of those, keep the ones scoring within SCORE_BAND (0.10) of the best and at least
     SCORE_FLOOR (0.80);
  3. take the SMALLEST of what is left: among masks SAM rates about equally, the tighter one is
     the object, the larger one is the object plus what it touches;
  4. if nothing passes 1 and 2, the best-scoring candidate that contains the points, else the
     best-scoring one, and the result says so (`covers`, `rule`).
A box, or several points, is not ambiguous: SAM returns one mask and that is the answer. A phrase
(SAM 3) returns every instance it finds; the answer is the best-scoring one, or, with a point or
a box given too, the best-scoring one that contains the point / overlaps the box most.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

__all__ = ["DEFAULT_MODEL", "Segmenter", "clean_mask", "overlay", "resolve_model", "segment"]

WEIGHTS_DIR = Path(os.environ.get("CAPRA_WEIGHTS", "~/.capra/weights")).expanduser()
DEFAULT_MODEL = "sam2.1_b.pt"

COVER_PX = 2  # a positive point counts as inside a mask that comes this close to it
SCORE_FLOOR = 0.80
SCORE_BAND = 0.10
ISLAND_FRAC = 0.05  # clean_mask drops pieces smaller than this share of the main piece...
HOLE_FRAC = 0.05  # ...and fills holes smaller than this share of it

SAM3_HELP = (
    "SAM 3's checkpoint is gated and never downloaded automatically. Request access on "
    "https://huggingface.co/facebook/sam3 (signed in; Meta approves by hand), then download "
    "the file sam3.pt from that page's 'Files' tab and put it at {path} "
    "(Mac and Thor alike: ~/.capra/weights/sam3.pt). It also needs `timm` and ultralytics' "
    "CLIP fork in the venv: pip install timm git+https://github.com/ultralytics/CLIP.git"
)


def resolve_model(model: str | os.PathLike = DEFAULT_MODEL) -> Path:
    """A weights file: `model` itself when it is a file, else that name in the weights directory
    (~/.capra/weights, or $CAPRA_WEIGHTS). The path is returned even when the file is missing —
    the loader decides what a missing file means (SAM 2.1: fetch it; SAM 3: explain the gate)."""
    p = Path(model).expanduser()
    return p if p.is_file() else WEIGHTS_DIR / p.name


def _kind(path: Path) -> str:
    stem = path.stem.lower()
    return "sam3" if "sam3" in stem else "sam2" if "sam2" in stem else "sam"


def clean_mask(mask: np.ndarray, point=None) -> tuple[np.ndarray, dict]:
    """One object's mask without SAM's crumbs: the piece under `point` (u, v) — or the largest
    piece — stays, with every other piece at least ISLAND_FRAC of its size; smaller islands go,
    and holes under HOLE_FRAC of the main piece are filled. Returns (mask, {pieces, dropped_px,
    filled_px})."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m.astype(bool), {"pieces": 0, "dropped_px": 0, "filled_px": 0}
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    main = 1 + int(np.argmax(areas[1:]))
    if point is not None:
        u, v = (int(round(float(c))) for c in point)
        if 0 <= v < m.shape[0] and 0 <= u < m.shape[1] and lab[v, u] > 0:
            main = int(lab[v, u])
    keep = [i for i in range(1, n) if i == main or areas[i] >= ISLAND_FRAC * areas[main]]
    out = np.isin(lab, keep)
    dropped = int(m.sum()) - int(out.sum())
    # holes: background pieces that do not touch the image border
    nh, hlab, hstats, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=4)
    filled = 0
    H, W = m.shape
    for i in range(1, nh):
        x, y, w, h, area = hstats[i]
        inside = x > 0 and y > 0 and x + w < W and y + h < H
        if inside and area < HOLE_FRAC * areas[main]:
            out[hlab == i] = True
            filled += int(area)
    return out, {"pieces": len(keep), "dropped_px": dropped, "filled_px": filled}


def _choose(cands: list[dict]) -> tuple[int, str]:
    """The module docstring's rule over candidates {area, score, covers}: (index, how)."""
    covering = [i for i, c in enumerate(cands) if c["covers"]]
    if not covering:
        i = max(range(len(cands)), key=lambda j: cands[j]["score"])
        return i, "no candidate contains the prompt: the best-scoring one"
    best = max(cands[i]["score"] for i in covering)
    good = [i for i in covering if cands[i]["score"] >= max(SCORE_FLOOR, best - SCORE_BAND)]
    if not good:
        i = max(covering, key=lambda j: cands[j]["score"])
        return (
            i,
            f"no candidate scores {SCORE_FLOOR:.2f}: the best-scoring one that contains the prompt",
        )
    i = min(good, key=lambda j: cands[j]["area"])
    if len(good) == 1:
        return i, "the only candidate that contains the prompt and scores high"
    return i, f"the smallest of {len(good)} candidates within {SCORE_BAND:.2f} of the best score"


class Segmenter:
    """One SAM model, loaded once (on the first image) and kept. Not thread-safe."""

    def __init__(self, model: str | os.PathLike = DEFAULT_MODEL, device: str | None = None):
        self.path = resolve_model(model)
        self.kind = _kind(self.path)
        self.device = device  # None: cuda, else mps, else cpu
        self.imgsz = 1008 if self.kind == "sam3" else 1024  # SAM 3's patches are 14 px
        self._predictor = None  # points and boxes
        self._semantic = None  # SAM 3's text predictor, loaded on the first phrase
        self._image = None
        self._key = None
        self._encoded = {"predictor": None, "semantic": None}
        self.seconds: dict[str, float] = {}

    # ---- loading (the only place torch and ultralytics are imported)
    def _device(self) -> str:
        if self.device:
            return self.device
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _sync(self) -> None:
        """Wait for the GPU so a stopwatch reads the work, not the queueing."""
        import torch

        dev = str(self._device())
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()

    def _build(self, semantic: bool = False):
        if self.kind == "sam3" and not self.path.is_file():
            raise FileNotFoundError(f"{self.path} is missing. " + SAM3_HELP.format(path=self.path))
        try:
            from ultralytics.models import sam as usam
        except ImportError as exc:
            raise ImportError(
                "segment.py needs torch and ultralytics (the Thor: the runtime venv, "
                "$CAPRA_HOME/.venv; a workstation: ~/.capra/venvs/sam): " + str(exc)
            ) from exc
        if self.kind != "sam3" and not self.path.is_file():
            # ultralytics fetches SAM / SAM 2 weights from its GitHub assets to exactly this path
            self.path.parent.mkdir(parents=True, exist_ok=True)
        cls = (
            usam.SAM3SemanticPredictor
            if semantic
            else {"sam3": usam.SAM3Predictor, "sam2": usam.SAM2Predictor}.get(
                self.kind, usam.Predictor
            )
        )
        t0 = time.perf_counter()
        overrides = {
            "task": "segment",
            "mode": "predict",
            "model": str(self.path),
            "imgsz": self.imgsz,
            "conf": 0.25,
            "save": False,
            "verbose": False,
            "device": self._device(),
        }
        try:
            predictor = cls(overrides=overrides)
            predictor.setup_model(verbose=False)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"{self.path} is missing and could not be fetched ({exc}). SAM 2.1 weights come "
                "from https://github.com/ultralytics/assets/releases/download/v8.4.0/<name>; "
                "on a machine with no network copy them from the Mac's ~/.capra/weights/"
            ) from exc
        self.seconds["load" + ("_semantic" if semantic else "")] = time.perf_counter() - t0
        return predictor

    def load(self) -> Segmenter:
        """Build the model now (otherwise the first image does)."""
        if self._predictor is None:
            self._predictor = self._build()
        return self

    # ---- one image, many prompts
    def set_image(self, image_bgr: np.ndarray) -> None:
        """Take a frame (H, W, 3 uint8, BGR as OpenCV reads it). Its features are computed once,
        on the first prompt that needs them, and reused until the next set_image."""
        image_bgr = np.ascontiguousarray(image_bgr)
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"an image is (H, W, 3) BGR, not shape {image_bgr.shape}")
        key = (
            image_bgr.shape,
            hashlib.blake2b(image_bgr[::8, ::8].tobytes(), digest_size=12).digest(),
        )
        if key != self._key:
            self._image, self._key = image_bgr, key
            self._encoded = {"predictor": None, "semantic": None}

    def reset(self) -> None:
        """Forget the current frame and its features (the next set_image encodes again)."""
        self._image = self._key = None
        self._encoded = {"predictor": None, "semantic": None}

    def _features(self, which: str):
        """The predictor of `which` ("predictor" | "semantic") with the current image encoded."""
        if self._image is None:
            raise ValueError("no image: call set_image(image_bgr) or pass image_bgr")
        if which == "semantic":
            if self._semantic is None:
                self._semantic = self._build(semantic=True)
            p = self._semantic
        else:
            self.load()
            p = self._predictor
        if self._encoded[which] != self._key:
            t0 = time.perf_counter()
            p.reset_image()
            p.set_image(self._image)
            self._sync()
            self.seconds["encode"] = time.perf_counter() - t0
            self._encoded[which] = self._key
        return p

    def predict(
        self,
        image_bgr: np.ndarray | None = None,
        *,
        point=None,
        points=None,
        labels=None,
        box=None,
        text: str | None = None,
        clean: bool = True,
    ) -> dict:
        """One object's mask from a prompt on the current image (or `image_bgr`).

        point=(u, v)             a pixel ON the object (raw image pixels, u right, v down)
        points=[(u, v), ...]     several pixels of the SAME object; labels=[1, 0, ...] marks each
                                 as on it (1, the default) or NOT on it (0)
        box=(x0, y0, x1, y1)     a box around it; may come with points
        text="snack bar"         a phrase, SAM 3 only; may come with a point or a box to pick
                                 among the instances it finds

        Returns {mask (H, W bool), score (SAM's own estimate of the mask's IoU, 0-1; for text the
        detection score), area (px), bbox (x0, y0, x1, y1), covers (the mask contains the positive
        points), rule (why this candidate), candidates [{area, score, covers}], chosen (index),
        cleaned {pieces, dropped_px, filled_px}, prompt, model, device, seconds {encode, prompt}}.
        Raises ValueError for no prompt, a prompt outside the image, text on a model that is not
        SAM 3, or when SAM returns nothing."""
        if image_bgr is not None:
            self.set_image(image_bgr)
        if self._image is None:
            raise ValueError("no image: call set_image(image_bgr) or pass image_bgr")
        H, W = self._image.shape[:2]
        pts, lab = _points(point, points, labels, W, H)
        bx = _box(box, W, H)
        if text is not None:
            text = str(text).strip()
            if not text:
                raise ValueError("text is empty")
            if self.kind != "sam3":
                raise ValueError(
                    f"a text prompt needs SAM 3; this model is {self.path.name}. Prompt it with a "
                    "point or a box instead, or use --model sam3.pt. "
                    + SAM3_HELP.format(path=WEIGHTS_DIR / "sam3.pt")
                )
        elif pts is None and bx is None:
            raise ValueError("give a prompt: point=, points=, box= or text=")

        if text is not None:
            masks, scores, t_prompt = self._by_text(text)
        else:
            masks, scores, t_prompt = self._by_geometry(pts, lab, bx)
        if len(masks) == 0:
            raise ValueError("SAM returned no mask for this prompt")

        pos = pts[lab == 1] if pts is not None else np.zeros((0, 2))
        neg = pts[lab == 0] if pts is not None else np.zeros((0, 2))
        cands = []
        for m, s in zip(masks, scores):
            near = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=COVER_PX)
            covers = all(near[int(round(v)), int(round(u))] for u, v in pos) and not any(
                m[int(round(v)), int(round(u))] for u, v in neg
            )
            cands.append({"area": int(m.sum()), "score": float(s), "covers": bool(covers)})
        if text is not None and bx is not None and len(pos) == 0:
            # a phrase and a box: the instance that overlaps the box most
            box_mask = np.zeros((H, W), dtype=bool)
            box_mask[int(bx[1]) : int(bx[3]) + 1, int(bx[0]) : int(bx[2]) + 1] = True
            iou = [float((m & box_mask).sum()) / float((m | box_mask).sum()) for m in masks]
            chosen, rule = int(np.argmax(iou)), "the instance that overlaps the box most"
        elif len(masks) == 1:
            chosen, rule = 0, "SAM's single answer to an unambiguous prompt"
        elif text is not None and len(pos) == 0:
            # a phrase alone: every instance it found is a candidate; the surest one
            chosen = int(np.argmax([c["score"] for c in cands]))
            rule = f"the best-scoring of {len(masks)} instances the phrase found"
        else:
            chosen, rule = _choose(cands)
        mask = masks[chosen]
        cleaned = {"pieces": 1, "dropped_px": 0, "filled_px": 0}
        if clean:
            mask, cleaned = clean_mask(mask, pos[0] if len(pos) else None)
        vs, us = np.nonzero(mask)
        if len(us) == 0:
            raise ValueError("SAM's mask for this prompt is empty")
        return {
            "mask": mask,
            "score": cands[chosen]["score"],
            "area": int(len(us)),
            "bbox": (int(us.min()), int(vs.min()), int(us.max()), int(vs.max())),
            "covers": cands[chosen]["covers"],
            "rule": rule,
            "candidates": cands,
            "chosen": chosen,
            "cleaned": cleaned,
            "prompt": {
                "points": None if pts is None else pts.tolist(),
                "labels": None if pts is None else lab.tolist(),
                "box": None if bx is None else bx.tolist(),
                "text": text,
            },
            "model": self.path.name,
            "device": str(self._device()),
            "seconds": {"encode": self.seconds.get("encode", 0.0), "prompt": t_prompt},
        }

    def segment(self, image_bgr=None, **prompt) -> tuple[np.ndarray, float]:
        """predict(), reduced to (mask (H, W bool), score)."""
        r = self.predict(image_bgr, **prompt)
        return r["mask"], r["score"]

    # ---- the two ways SAM is asked
    def _by_geometry(self, pts, lab, bx):
        p = self._features("predictor")
        t0 = time.perf_counter()
        # one object: its points go in as (1, N, 2) with labels (1, N) — a flat (N, 2) would be N
        # objects to ultralytics. Three candidates only for the one ambiguous prompt, a lone point.
        multi = bx is None and pts is not None and len(pts) == 1
        masks, boxes = p.inference_features(
            p.features,
            src_shape=self._image.shape[:2],
            bboxes=None if bx is None else bx[None].tolist(),
            points=None if pts is None else pts[None].tolist(),
            labels=None if pts is None else lab[None].tolist(),
            multimask_output=multi,
        )
        if masks is None:
            return [], [], time.perf_counter() - t0
        masks, scores = masks.cpu().numpy().astype(bool), boxes[:, 4].float().cpu().numpy()
        return list(masks), list(scores), time.perf_counter() - t0

    def _by_text(self, text: str):
        # never run (no sam3.pt): written against ultralytics 8.4.120's
        # SAM3SemanticPredictor.inference_features, which returns every instance over `conf`
        p = self._features("semantic")
        t0 = time.perf_counter()
        masks, boxes = p.inference_features(p.features, self._image.shape[:2], text=[text])
        if masks is None:
            return [], [], time.perf_counter() - t0
        masks, scores = masks.cpu().numpy().astype(bool), boxes[:, 4].float().cpu().numpy()
        return list(masks), list(scores), time.perf_counter() - t0


def _points(point, points, labels, W: int, H: int):
    """(points (N, 2) float, labels (N,) int) from point= / points= / labels=, or (None, None)."""
    if point is not None and points is not None:
        raise ValueError("give point= or points=, not both")
    if point is not None:
        points = [point]
    if points is None:
        if labels is not None:
            raise ValueError("labels= goes with points=")
        return None, None
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    lab = (
        np.ones(len(pts), dtype=np.int32)
        if labels is None
        else np.asarray(labels, np.int32).ravel()
    )
    if len(lab) != len(pts):
        raise ValueError(f"{len(pts)} points but {len(lab)} labels")
    if not np.isin(lab, (0, 1)).all():
        raise ValueError("a label is 1 (on the object) or 0 (not on it)")
    if not (lab == 1).any():
        raise ValueError("at least one point must be ON the object (label 1)")
    inside = (pts[:, 0] >= 0) & (pts[:, 0] <= W - 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= H - 1)
    if not (np.isfinite(pts).all() and inside.all()):
        raise ValueError(f"a prompt point lies outside the {W}x{H} image: {pts.tolist()}")
    return pts, lab


def _box(box, W: int, H: int):
    if box is None:
        return None
    b = np.asarray(box, dtype=np.float64).ravel()
    if b.size != 4 or not np.isfinite(b).all():
        raise ValueError("box is (x0, y0, x1, y1) in pixels")
    b = np.array([min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])])
    b = np.clip(b, 0, [W - 1, H - 1, W - 1, H - 1])
    if b[2] - b[0] < 2 or b[3] - b[1] < 2:
        raise ValueError(f"the box is empty inside the {W}x{H} image")
    return b


_CACHE: dict[tuple[str, str | None], Segmenter] = {}


def segment(
    image_bgr: np.ndarray,
    point=None,
    points=None,
    labels=None,
    box=None,
    text: str | None = None,
    model: str | os.PathLike = DEFAULT_MODEL,
    device: str | None = None,
) -> tuple[np.ndarray, float]:
    """(mask (H, W bool), score) for one prompt on one image; the model is loaded once per
    (model, device) and kept for the process. Segmenter.predict returns the full story."""
    key = (str(resolve_model(model)), device)
    if key not in _CACHE:
        _CACHE[key] = Segmenter(model, device)
    return _CACHE[key].segment(
        image_bgr, point=point, points=points, labels=labels, box=box, text=text
    )


def overlay(
    image_bgr: np.ndarray, result: dict, colour=(0, 0, 255), crop_px: int = 0, label: bool = True
) -> np.ndarray:
    """The frame with the mask tinted and outlined and the prompt drawn (points: a green cross on
    the object, a red one off it; the box: yellow). crop_px > 0 returns that margin around the
    mask instead of the whole frame; `label` writes the model, score and area along the top."""
    out = image_bgr.copy()
    m = result["mask"]
    out[m] = (0.55 * out[m] + 0.45 * np.array(colour)).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, colour, 1)
    pr = result.get("prompt", {})
    if pr.get("box"):
        x0, y0, x1, y1 = (int(round(v)) for v in pr["box"])
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 1)
    for (u, v), lab in zip(pr.get("points") or [], pr.get("labels") or []):
        c = (0, 255, 0) if lab == 1 else (0, 0, 255)
        cv2.drawMarker(out, (int(round(u)), int(round(v))), (0, 0, 0), cv2.MARKER_CROSS, 16, 3)
        cv2.drawMarker(out, (int(round(u)), int(round(v))), c, cv2.MARKER_CROSS, 14, 1)
    if crop_px > 0:
        x0, y0, x1, y1 = result["bbox"]
        H, W = m.shape
        out = out[
            max(0, y0 - crop_px) : min(H, y1 + crop_px), max(0, x0 - crop_px) : min(W, x1 + crop_px)
        ]
        out = np.ascontiguousarray(out)
    if label:
        text = f"{result.get('model', '')} score {result['score']:.2f} area {result['area']} px"
        cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(
            out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
    return out


def _write(path: str, picture: np.ndarray) -> bool:
    """cv2.imwrite with the folder made first. False, with a line on stderr, when nothing was
    written: cv2 itself returns False without a word (a missing folder, an unknown extension), and
    the command used to exit 0 with no file."""
    p = Path(path).expanduser()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        done = cv2.imwrite(str(p), picture)
    except (OSError, cv2.error) as exc:
        print(f"cannot write {p}: {exc}", file=sys.stderr)
        return False
    if not done:
        print(f"cannot write {p}", file=sys.stderr)
    return bool(done)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SAM: a point, a box or a phrase -> one object's mask")
    ap.add_argument("--image", required=True)
    ap.add_argument(
        "--point",
        nargs=2,
        type=float,
        action="append",
        metavar=("U", "V"),
        help="a pixel ON the object; repeat for several",
    )
    ap.add_argument(
        "--neg",
        nargs=2,
        type=float,
        action="append",
        metavar=("U", "V"),
        help="a pixel NOT on the object; repeat for several",
    )
    ap.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--text", default=None, help="a phrase (SAM 3 only)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"a file in {WEIGHTS_DIR}, or a path")
    ap.add_argument(
        "--device", default=None, help="cuda:0 | mps | cpu (default: the best there is)"
    )
    ap.add_argument("--out", default=None, help="write the mask here (PNG, 255 = object)")
    ap.add_argument("--overlay", default=None, help="write the frame with the mask drawn in")
    a = ap.parse_args(argv)
    image = cv2.imread(a.image)
    if image is None:
        print(f"cannot read {a.image}", file=sys.stderr)
        return 2
    pts = (a.point or []) + (a.neg or [])
    labels = [1] * len(a.point or []) + [0] * len(a.neg or [])
    sam = Segmenter(a.model, a.device)
    try:
        r = sam.predict(
            image, points=pts or None, labels=labels if pts else None, box=a.box, text=a.text
        )
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    if a.out and not _write(a.out, r["mask"].astype(np.uint8) * 255):
        return 2
    if a.overlay and not _write(a.overlay, overlay(image, r)):
        return 2
    shown = {k: v for k, v in r.items() if k != "mask"}
    shown["seconds"] = {k: round(v, 3) for k, v in {**sam.seconds, **r["seconds"]}.items()}
    print(json.dumps(shown))
    return 0


if __name__ == "__main__":
    sys.exit(main())
