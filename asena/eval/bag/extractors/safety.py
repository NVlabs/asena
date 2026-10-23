# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The observe-only guard as a free shadow evaluator: its alarm profile."""
from __future__ import annotations

from asena.eval.bag.core import Extractor


class SafetyExtractor(Extractor):
    name = "safety"
    topics = {"/nav/plan"}

    def __init__(self) -> None:
        self.frames = 0
        self.actions: dict = {}
        self.guard_on = None
        self.reroute_frames = 0

    def on(self, topic: str, t: float, msg: dict) -> None:
        m = msg.get("meta") or msg
        if m.get("guard_on") is not None:
            self.guard_on = bool(m["guard_on"])
        g = m.get("guard")
        if g:
            self.frames += 1
            a = g.get("action") or "?"
            self.actions[a] = self.actions.get(a, 0) + 1
        if m.get("reroute"):
            self.reroute_frames += 1

    def finish(self) -> dict:
        acting = sum(v for k, v in self.actions.items() if k != "continue")
        return {"metrics": {
            "guard_on": self.guard_on,
            "verdict_frames": self.frames,
            "actions": self.actions,
            "alarm_pct": round(100 * acting / max(self.frames, 1), 1),
            "reroute_frames": self.reroute_frames,
        }}
