# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explored area: how much floor the SLAM grid has seen, and how fast it grew."""
from __future__ import annotations

import base64
import zlib

import numpy as np

from asena.eval.bag.core import Extractor


class PerceptionExtractor(Extractor):
    name = "perception"
    topics = {"/slam/map"}

    def __init__(self) -> None:
        self.area_first = None
        self.area_last = None
        self.t_area_first = self.t_area_last = 0.0
        self._map_next = 0.0

    def on(self, topic: str, t: float, msg: dict) -> None:
        if t < self._map_next:
            return
        self._map_next = t + 20.0
        gm = msg.get("meta") or {}
        n = int(gm.get("n") or 0)
        if not n:
            return
        raw = (zlib.decompress(base64.b64decode(msg["data"]))
               if msg.get("encoding") == "zlib"
               else base64.b64decode(msg["data"]))
        if len(raw) < 2 * n * n:
            return
        seen = np.frombuffer(raw[n * n:2 * n * n],
                             np.uint8).reshape(n, n)
        area = float((seen > 0).sum()) * float(gm["res"]) ** 2
        if self.area_first is None:
            self.area_first, self.t_area_first = area, t
        self.area_last, self.t_area_last = area, t

    def finish(self) -> dict:
        dt_min = max((self.t_area_last - self.t_area_first) / 60.0, 1e-6)
        cov = (None if self.area_first is None
               else round((self.area_last - self.area_first) / dt_min, 1))
        return {"metrics": {
            "explored_m2": (None if self.area_last is None
                            else round(self.area_last, 0)),
            "coverage_m2_per_min": cov,
        }}
