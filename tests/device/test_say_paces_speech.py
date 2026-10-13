"""The say tool returns only after the utterance has had time to be spoken, and two says never
overlap (the second line stepped on the first)."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from capra.device.config import DeviceConfig  # noqa: E402
from capra.device.server import build_toolbox  # noqa: E402


@pytest.mark.asyncio
async def test_say_blocks_for_the_estimated_speaking_time_and_serialises():
    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.main = FakeEndpoint({"say": {"status": "ok"}})
    box.probe = FakeEndpoint({})
    box.events = FakeEvents()
    box.SAY_CHARS_PER_S = 200.0   # fast fake voice: 28 chars -> 0.14 s + tail
    box.SAY_TAIL_S = 0.2
    t0 = time.monotonic()
    out = await box.say("twenty-eight characters here")
    dt = time.monotonic() - t0
    assert out.startswith("said (") and dt >= 0.3
    t1 = time.monotonic()
    await asyncio.gather(box.say("first line of speech here."), box.say("second line of speech."))
    assert time.monotonic() - t1 >= 0.6   # two utterances took two speaking times, not one
