# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collision mining — the thresholds are MEASURED, not guessed.

Validated against the camera frames of three recorded contacts: a tipped
trash can (stall cluster + 35 pts <0.40 m), a cubicle-corner contact
(velocity collapse + 1,125 pts range 0.22 m), and a wall-skim
(collapse + 357 pts). Signals correlate within ±2 s:

- DECEL COLLAPSE: |v| >0.35 m/s -> <0.08 m/s within 0.8 s while a job is
  commanding motion. A commanded hard stop is either the guard (recorded),
  the operator (recorded), or the WORLD.
- CLOSE POINTS: >=20 in-band lidar returns inside 0.40 m planar range
  (band relative to the sensor: body 0.30-1.70 m; self returns <0.22 m
  excluded).
- STALLS: the drive's own no-progress abort — pressing against something
  is its usual cause.
"""
from __future__ import annotations

import base64
import math

import numpy as np

from asena.eval.bag.core import Extractor

DECEL_V_HI = 0.35
DECEL_V_LO = 0.08
DECEL_DT_S = 0.8
CLOSE_R_M = 0.40
CLOSE_N_MIN = 20
SELF_R_M = 0.22
CORR_S = 2.0
LIDAR_SAMPLE_S = 0.5


class IncidentsExtractor(Extractor):
    name = "incidents"
    topics = {"/drive/state", "/lidar/points"}

    def __init__(self) -> None:
        self.vel_last = None
        self.collapses: list = []
        self.stalls: list = []
        self.close: list = []
        self._lidar_next = 0.0

    def on(self, topic: str, t: float, msg: dict) -> None:
        if topic == "/drive/state":
            od = msg.get("odom") or {}
            v = od.get("velocity") or [0, 0, 0]
            sp = math.hypot(float(v[0]), float(v[1]))
            act = bool(msg.get("job_active"))
            if self.vel_last is not None:
                t1, v1, a1 = self.vel_last
                if (a1 and act and v1 > DECEL_V_HI and sp < DECEL_V_LO
                        and (t - t1) < DECEL_DT_S):
                    self.collapses.append((t, v1))
            self.vel_last = (t, sp, act)
            jr = msg.get("last_result") or {}
            if jr.get("status") == "stall" and \
                    (not self.stalls or t - self.stalls[-1] > 2.0):
                self.stalls.append(t)
        else:
            if t < self._lidar_next:
                return
            self._lidar_next = t + LIDAR_SAMPLE_S
            raw = msg.get("data")
            if raw is None:
                return
            pts = np.frombuffer(base64.b64decode(raw),
                                np.float32).reshape(-1, 4)
            r = np.hypot(pts[:, 0], pts[:, 1])
            band = (pts[:, 2] > -0.96) & (pts[:, 2] < 0.44) & (r > SELF_R_M)
            rr = r[band]
            n = int((rr < CLOSE_R_M).sum())
            if n >= 5:
                near = rr[rr < 0.6]
                p5 = float(np.percentile(near, 5)) if len(near) else 9.0
                self.close.append((t, n, p5))

    def finish(self) -> dict:
        def near_close(t):
            best = None
            for ct, n, p5 in self.close:
                if abs(ct - t) < CORR_S and n >= CLOSE_N_MIN:
                    if best is None or n > best[1]:
                        best = (ct, n, p5)
            return best

        incidents = []
        for t, v in self.collapses:
            c = near_close(t)
            if c:
                incidents.append({"t": round(t, 1), "kind": "impact_decel",
                                  "v_before_mps": round(v, 2),
                                  "n_close": c[1],
                                  "p5_range_m": round(c[2], 2)})
        merged_stall = None
        for t in self.stalls:
            c = near_close(t)
            if not c:
                continue
            if merged_stall and t - merged_stall["t_end"] < 6.0:
                merged_stall["t_end"] = t
                merged_stall["stall_count"] += 1
                merged_stall["n_close"] = max(merged_stall["n_close"], c[1])
                continue
            merged_stall = {"t": round(t, 1), "t_end": t,
                            "kind": "stall_contact", "stall_count": 1,
                            "n_close": c[1], "p5_range_m": round(c[2], 2)}
            incidents.append(merged_stall)
        for i in incidents:
            i.pop("t_end", None)
        return {"metrics": {"collisions": len(incidents),
                            "decel_collapses": len(self.collapses),
                            "stalls_total": len(self.stalls)},
                "incidents": incidents}
