# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provenance header: which code, which sensors, which units."""
from __future__ import annotations

from asena.eval.bag.core import Extractor


class SessionExtractor(Extractor):
    name = "session"
    topics = {"/session/meta", "/recorder/info"}

    def __init__(self) -> None:
        self.meta: dict = {}
        self.t_last = 0.0

    def on(self, topic: str, t: float, msg: dict) -> None:
        self.t_last = max(self.t_last, t)
        if topic == "/session/meta":
            self.meta = {
                "commit": (msg.get("git") or {}).get("commit", "")[:9],
                "dirty": (msg.get("git") or {}).get("dirty"),
                "camera": (msg.get("camera") or {}).get("name")
                          or msg.get("camera"),
                "units_up": sorted(k for k, v in
                                   (msg.get("units") or {}).items() if v),
                "derived": msg.get("derived"),
            }

    def finish(self) -> dict:
        return {"metrics": {**self.meta, "span_s": round(self.t_last, 1)}}
