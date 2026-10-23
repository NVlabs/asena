# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fakes for the device-layer contract tests."""
from __future__ import annotations


class FakeEndpoint:
    """Scripted backend: replies[action] (list -> consumed in order)."""

    def __init__(self, replies=None):
        self.replies = dict(replies or {})
        self.calls = []

    def call(self, action, params=None, rcv_ms=None):
        self.calls.append((action, dict(params or {})))
        r = self.replies.get(action, {"status": "error",
                                      "message": f"unscripted '{action}'"})
        if isinstance(r, list):
            return r.pop(0) if r else {"status": "error", "message": "exhausted"}
        return r

    async def acall(self, action, params=None, rcv_ms=None):
        """Mirrors asena.device.wire.Endpoint.acall — the async form tool
        handlers must use (a sync zmq recv parks the server's only event
        loop). The fake carries BOTH so a tool that regresses to the
        blocking form still fails here rather than only in production."""
        return self.call(action, params, rcv_ms)


class FakeEvents:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append({"kind": kind, **fields})
        return self.events[-1]
