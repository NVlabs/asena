#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate recorded flight bags.

    bag_eval.py BAG.mcap [...]      # evaluate specific bags
    bag_eval.py --all               # every *.mcap in the bags dir
    bag_eval.py --trend             # table over existing *.eval.json
    bag_eval.py BAG.mcap --frames   # also extract a JPEG per incident

Writes <bag>.eval.json + <bag>.eval.md beside each bag.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BAGS_DIR = Path(__file__).resolve().parents[2] / "bags"


def evaluate(path: Path, frames: bool = False) -> dict:
    from asena.eval.bag.core import run
    from asena.eval.bag.extractors import DEFAULT
    from asena.eval.bag.report import markdown
    out = run(str(path), [cls() for cls in DEFAULT])
    (path.parent / (path.stem + ".eval.json")).write_text(
        json.dumps(out, indent=2))
    md = markdown(path.name, out)
    (path.parent / (path.stem + ".eval.md")).write_text(md)
    if frames and out["incidents"]:
        _frames(path, out["incidents"])
    return out


def _frames(path: Path, incidents: list) -> None:
    """Second, targeted pass: one camera JPEG per incident timestamp."""
    import base64

    from asena.eval.bag.reader import stream_messages
    want = sorted(i["t"] for i in incidents)
    outdir = path.parent / (path.stem + ".incidents")
    outdir.mkdir(exist_ok=True)
    for topic, t, msg in stream_messages(str(path), {"/camera/rgb360"}):
        if want and t >= want[0]:
            (outdir / f"{want[0]:.0f}s.jpg").write_bytes(
                base64.b64decode(msg["data"]))
            want.pop(0)
        if not want:
            break


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bags", nargs="*", type=Path)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--trend", action="store_true")
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--dir", type=Path, default=BAGS_DIR)
    a = ap.parse_args()
    if a.trend:
        from asena.eval.bag.report import trend_row
        rows = []
        for j in sorted(a.dir.glob("*.eval.json")):
            rows.append(trend_row(j.stem.replace(".eval", ""),
                                  json.loads(j.read_text())))
        if not rows:
            print("no *.eval.json yet — run evaluations first")
            return 1
        cols = list(rows[0].keys())
        print(" | ".join(cols))
        for r in rows:
            print(" | ".join(str(r.get(c, "")) for c in cols))
        return 0
    targets = list(a.bags)
    if a.all:
        targets += [p for p in sorted(a.dir.glob("deck-*.mcap"))]
    if not targets:
        ap.error("give bag paths, or --all / --trend")
    for p in targets:
        out = evaluate(p, frames=a.frames)
        inc = out["incidents"]
        print(f"{p.name}: {len(inc)} incident(s) — report beside the bag")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
