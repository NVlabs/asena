"""Walking quality + operator gating: where a session's time actually went."""
from __future__ import annotations

import json
import math

import numpy as np

from asena.eval.bag.core import Extractor


class LocomotionExtractor(Extractor):
    name = "locomotion"
    topics = {"/drive/state", "/nav/proposal"}

    def __init__(self) -> None:
        self._last_job_key = None      # consecutive dedup: the drive
        self.job_order: list = []      # LATCHES last_result between jobs
        self.trk_last = None           # (t, x, y)
        self.dist = 0.0
        self.samples = 0
        self.moving = 0
        self.prop: dict = {}           # proposal t -> {state: first_t}
        self.stop_gaps: list = []
        self._last_active_end = None

    def on(self, topic: str, t: float, msg: dict) -> None:
        if topic == "/drive/state":
            od = msg.get("odom") or {}
            pos = od.get("position") or [0, 0]
            if self.trk_last is not None:
                step = math.hypot(pos[0] - self.trk_last[1],
                                  pos[1] - self.trk_last[2])
                if step < 1.0:          # a jump is a glitch, not a walk
                    self.dist += step
            self.trk_last = (t, float(pos[0]), float(pos[1]))
            active = bool(msg.get("job_active"))
            self.samples += 1
            self.moving += int(active)
            if active:
                if self._last_active_end is not None:
                    self.stop_gaps.append(t - self._last_active_end)
                    self._last_active_end = None
            else:
                if self._last_active_end is None:
                    self._last_active_end = t
            jr = msg.get("last_result")
            if jr:
                key = json.dumps(jr, sort_keys=True)
                if key != self._last_job_key:
                    self._last_job_key = key
                    self.job_order.append(jr)
        else:
            p = msg.get("proposal") or {}
            if not p:
                return
            life = self.prop.setdefault(p.get("t"), {})
            st = p.get("state")
            if st and st not in life:
                life[st] = t

    def finish(self) -> dict:
        stat: dict = {}
        cts, travs = [], []
        for jr in self.job_order:
            s = str(jr.get("status"))
            stat[s] = stat.get(s, 0) + 1
            if jr.get("cross_track_max_m") is not None:
                cts.append(float(jr["cross_track_max_m"]))
            if jr.get("traveled_m") is not None:
                travs.append(float(jr["traveled_m"]))
        waits = [v["approved"] - v["proposed"] for v in self.prop.values()
                 if "approved" in v and "proposed" in v]
        m = {
            "distance_m": round(self.dist, 1),
            "moving_duty_pct": round(100 * self.moving /
                                     max(self.samples, 1), 1),
            "jobs": stat,
            "stalls": stat.get("stall", 0),
            "superseded": stat.get("superseded", 0),
            "halts": stat.get("halt", 0) + stat.get("kill", 0),
            "cross_track_cm": {
                "median": round(100 * float(np.median(cts)), 1)
                          if cts else None,
                "p95": round(100 * float(np.percentile(cts, 95)), 1)
                       if cts else None},
            "proposals": len(self.prop),
            "gate_wait_s_median": round(float(np.median(waits)), 1)
                                  if waits else None,
            "denied": sum(1 for v in self.prop.values() if "denied" in v),
            "stops": len(self.stop_gaps),
            "stop_s_median": round(float(np.median(self.stop_gaps)), 1)
                             if self.stop_gaps else None,
        }
        return {"metrics": m}
