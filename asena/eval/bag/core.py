# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The single pass: run(path, extractors) dispatches by topic.

An Extractor declares the topics it consumes, aggregates in ``on`` (never
hoards messages), and returns its verdict from ``finish``:
{"metrics": {...}, "incidents": [...]} — incidents carry a timestamp so a
second, targeted pass can pull the camera frame for each one.
"""
from __future__ import annotations


class Extractor:
    name = "extractor"
    topics: set[str] = set()

    def on(self, topic: str, t: float, msg: dict) -> None:  # pragma: no cover
        raise NotImplementedError

    def finish(self) -> dict:  # pragma: no cover
        raise NotImplementedError


def run(path: str, extractors: list[Extractor]) -> dict:
    from asena.eval.bag.reader import stream_messages
    want: set[str] = set()
    by_topic: dict[str, list[Extractor]] = {}
    for e in extractors:
        want |= e.topics
        for tp in e.topics:
            by_topic.setdefault(tp, []).append(e)
    for topic, t, msg in stream_messages(path, want):
        for e in by_topic.get(topic, ()):
            try:
                e.on(topic, t, msg)
            except Exception:  # noqa: BLE001
                pass
    out: dict = {"metrics": {}, "incidents": []}
    for e in extractors:
        try:
            r = e.finish() or {}
        except Exception as exc:  # noqa: BLE001
            r = {"metrics": {"error": str(exc)}}
        out["metrics"][e.name] = r.get("metrics", {})
        out["incidents"].extend(r.get("incidents", []))
    out["incidents"].sort(key=lambda i: i.get("t", 0))
    return out
