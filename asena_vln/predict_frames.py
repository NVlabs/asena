# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run ASENA-VLN once on a folder of frames, with no simulator.

    python -m asena_vln.predict_frames --model path/to/asenavln-4b --frames path/to/frames \\
        --instruction "Walk past the ..."

The folder holds the episode's RGB frames so far, in name order; the first is the start view
and the last is the current view. Prints the pixel-goal head, the predicted waypoints and the
actions the walker would run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from asena_vln import ASENAVLN, waypoints_to_actions
from asena_vln.tokens import ACTION_NAMES

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the checkpoint directory")
    ap.add_argument("--frames", required=True, help="folder of frames, sorted by name")
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    paths = sorted(p for p in Path(args.frames).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit(f"no .png or .jpg frames in {args.frames}")
    frames = [Image.open(p).convert("RGB") for p in paths]

    model = ASENAVLN.from_pretrained(args.model, device=args.device)
    pred = model.predict(frames, args.instruction)

    print(f"frames seen: {pred.frame_ids}")
    print(f"pixel-goal head: {pred.head}")
    with np.printoptions(precision=3, suppress=True):
        print(f"waypoints (x forward m, y left m, theta left rad):\n{pred.waypoints}")
    print(f"stop: {pred.stop}")
    actions = waypoints_to_actions(pred.waypoints, pred.stop)
    print("actions:", " ".join(ACTION_NAMES[a] for a in actions) or "STOP")


if __name__ == "__main__":
    main()
