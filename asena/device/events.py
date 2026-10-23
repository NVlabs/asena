# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""/operator/events PUB lane — single-part JSON, fire-and-forget.

Bind, a 0.2 s grace so a late-joining recorder doesn't miss the first event,
NOBLOCK sends that drop at the HWM rather than ever blocking a tool call. The
flight recorder's _route_json_single taps this into the bag — the record the
callers cannot rewrite.
"""
from __future__ import annotations

import time


class EventPublisher:
    def __init__(self, addr: str | None) -> None:
        self._seq = 0
        self._sock = None
        if not addr:
            return
        import zmq
        self._sock = zmq.Context.instance().socket(zmq.PUB)
        self._sock.setsockopt(zmq.SNDHWM, 512)
        self._sock.bind(addr)
        time.sleep(0.2)

    def emit(self, kind: str, **fields) -> dict:
        """Stamp v/seq/t/kind and publish. Returns the event (tests read it)."""
        self._seq += 1
        ev = {"v": 1, "src": "device", "seq": self._seq,
              "t": time.time(), "kind": kind, **fields}
        if self._sock is not None:
            import zmq
            try:
                self._sock.send_json(ev, flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
            except Exception:  # noqa: BLE001 — a dropped event must never break a tool
                pass
        return ev
