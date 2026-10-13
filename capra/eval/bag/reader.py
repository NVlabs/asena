"""Torn-tolerant streaming reader.

The recorder can die mid-run (a deck restart kills it), so the DEFAULT path
is the low-level StreamReader, which reads finalized and unfooted bags
alike. JSON is parsed only for topics somebody subscribed to — the camera
lane alone is most of a bag's bytes, and an evaluator that decodes it to
count tool calls would take minutes for nothing.
"""
from __future__ import annotations

import json
from collections.abc import Iterator


def stream_messages(path: str, topics: set[str] | None = None
                    ) -> Iterator[tuple[str, float, dict]]:
    """Yield (topic, t_seconds_from_start, decoded_json) in log order."""
    from mcap.records import Channel, Message
    from mcap.stream_reader import StreamReader
    chans: dict[int, str] = {}
    t0: int | None = None
    try:
        for rec in StreamReader(open(path, "rb"), emit_chunks=False).records:
            if isinstance(rec, Channel):
                chans[rec.id] = rec.topic
            elif isinstance(rec, Message):
                # t0 anchors to the FIRST message of ANY topic, before the
                # subscription filter — otherwise two passes over the same
                # bag with different topic sets run on different clocks, and
                # the incident-frame pass extracts the wrong seconds.
                if t0 is None:
                    t0 = rec.log_time
                topic = chans.get(rec.channel_id, "?")
                if topics is not None and topic not in topics:
                    continue
                try:
                    msg = json.loads(rec.data)
                except Exception:  # noqa: BLE001 — one bad record, not a halt
                    continue
                yield topic, (rec.log_time - t0) / 1e9, msg
    except Exception:  # noqa: BLE001 — torn tail = end of data, by design
        return
