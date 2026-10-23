# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ZMQ REQ plumbing to the facade — the viewer's proven pattern.

Ported from asena/web/g1_real_viewer.py (_tl_call/_tl_call_locked): one
cached REQ socket per worker thread per endpoint (module-lifetime cache —
a timed-out REQ is poisoned, so any error closes and drops the socket and
the next call reconnects), per-call deadlines so a wedged backend surfaces
as a structured error string, never a hung tool call.
"""
from __future__ import annotations

import threading


class Endpoint:
    """One backend endpoint with its own per-thread socket cache.

    `call` is synchronous; `acall` is what async tool handlers must use.
    A sync zmq recv inside an async handler parks the server's ONLY event
    loop for the whole timeout — during which it serves nothing, halt
    included. The per-thread socket cache exists precisely so that running
    these on a thread pool is safe: each worker gets its own socket, and a
    timed-out REQ is closed and dropped rather than reused.
    """

    async def acall(self, action: str, params: dict | None = None,
                    rcv_ms: int | None = None) -> dict:
        import asyncio
        return await asyncio.to_thread(self.call, action, params, rcv_ms)

    def __init__(self, addr: str, default_rcv_ms: int = 15000) -> None:
        self.addr = addr
        self.default_rcv_ms = default_rcv_ms
        self._tl = threading.local()

    def call(self, action: str, params: dict | None = None,
             rcv_ms: int | None = None) -> dict:
        import zmq
        ms = self.default_rcv_ms if rcv_ms is None else int(rcv_ms)
        sock = getattr(self._tl, "sock", None)
        if sock is None:
            ctx = zmq.Context.instance()
            sock = ctx.socket(zmq.REQ)
            sock.setsockopt(zmq.SNDTIMEO, 500)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(self.addr)
            self._tl.sock = sock
        try:
            sock.setsockopt(zmq.RCVTIMEO, ms)
            sock.send_json({"action": action, "params": params or {}})
            r = sock.recv_json()
            return r if isinstance(r, dict) else {"status": "error",
                                                  "message": f"non-dict reply: {r!r}"}
        except Exception as exc:  # noqa: BLE001 — poisoned REQ: rebuild next call
            try:
                sock.close(linger=0)
            except Exception:  # noqa: BLE001
                pass
            self._tl.sock = None
            return {"status": "error",
                    "message": f"{action} -> {self.addr}: {exc}"}
