"""Byte-exact tests for the SONIC wire codec against the deployed-C++ spec.

The worked example from the deep-dive: a planner WALK-forward message is
7 (topic) + 1280 (header) + 36 (payload) = 1323 bytes, header null-padded to
exactly 1280 (NOT the reference scripts' 1024), fields LE in header order.
"""

import json
import struct

import pytest

from backends.g1_real.sonic import sonic_wire as w


def test_planner_frame_worked_example():
    msg = w.planner_frame(w.MODE_WALK, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert len(msg) == 7 + 1280 + 36
    assert msg[:7] == b"planner"

    hdr_raw = msg[7:7 + 1280]
    hdr = json.loads(hdr_raw[:hdr_raw.index(b"\x00")])
    assert hdr["v"] == 1 and hdr["endian"] == "le"
    assert [f["name"] for f in hdr["fields"]] == [
        "mode", "movement", "facing", "speed", "height"]

    payload = msg[7 + 1280:]
    assert struct.unpack_from("<i", payload, 0)[0] == w.MODE_WALK
    assert struct.unpack_from("<3f", payload, 4) == (1.0, 0.0, 0.0)   # movement
    assert struct.unpack_from("<3f", payload, 16) == (1.0, 0.0, 0.0)  # facing
    assert struct.unpack_from("<f", payload, 28)[0] == -1.0           # speed
    assert struct.unpack_from("<f", payload, 32)[0] == -1.0           # height


def test_command_has_all_three_required_fields():
    msg = w.command(start=True, stop=False)
    assert msg[:7] == b"command"
    hdr_raw = msg[7:7 + 1280]
    hdr = json.loads(hdr_raw[:hdr_raw.index(b"\x00")])
    assert [f["name"] for f in hdr["fields"]] == ["start", "stop", "planner"]
    assert msg[7 + 1280:] == b"\x01\x00\x01"


def test_header_padding_is_exactly_1280():
    msg = w.command(True, True, True)
    # byte 7+len(json).. 7+1280 must be nulls; payload starts exactly at 7+1280
    hdr_raw = msg[7:7 + 1280]
    j_end = hdr_raw.index(b"\x00")
    assert set(hdr_raw[j_end:]) == {0}
    assert len(msg) == 7 + 1280 + 3


def test_decode_packed_roundtrips_planner_and_command():
    topic, f = w.decode_packed(
        w.planner_frame(w.MODE_SLOW_WALK, (0.6, 0.8, 0.0), (1.0, 0.0, 0.0), speed=0.35))
    assert topic == "planner"
    assert f["mode"] == [w.MODE_SLOW_WALK]
    assert f["movement"][0] == pytest.approx(0.6) and f["movement"][1] == pytest.approx(0.8)
    assert f["speed"] == [pytest.approx(0.35)]
    assert "upper_body_position" not in f  # the addendum invariant

    topic, f = w.decode_packed(w.command(start=True, stop=False))
    assert topic == "command"
    assert (f["start"], f["stop"], f["planner"]) == ([1], [0], [1])


def test_decode_packed_rejects_garbage():
    assert w.decode_packed(b"nonsense") is None
    assert w.decode_packed(b"planner" + b"\x00" * 100) is None  # truncated header
