# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Can anything above be trusted: pose continuity and lane liveness."""
from __future__ import annotations

import math

from asena.eval.bag.core import Extractor


class SlamHealthExtractor(Extractor):
    name = "slam"
    topics = {"/slam/pose"}

    def __init__(self) -> None:
        self.last = None
        self.jumps = 0
        self.dropouts = 0
        self.n = 0

    def on(self, topic: str, t: float, msg: dict) -> None:
        pos = msg.get("pos") or msg.get("position")
        if pos is None:
            return
        self.n += 1
        if self.last is not None:
            dt = t - self.last[0]
            d = math.hypot(pos[0] - self.last[1], pos[1] - self.last[2])
            if d > 0.5 and dt < 0.5:
                self.jumps += 1
            if dt > 1.5:
                self.dropouts += 1
        self.last = (t, float(pos[0]), float(pos[1]))

    def finish(self) -> dict:
        return {"metrics": {"pose_msgs": self.n, "pose_jumps": self.jumps,
                            "lane_dropouts": self.dropouts}}
