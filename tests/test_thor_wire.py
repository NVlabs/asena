"""thor_msgpack codec — the wire format the GR00T G1's SONIC actually accepts.

Pinned against `src/input/src/zmq_command_message.hpp` (MSGPACK_DEFINE_MAP) and
the reference sender `sim_test/sim_harness/command_sender.py`, both read off the
robot after the legacy codec produced
"top-level is not MAP, got POS_INT" on every send.
"""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "backends" / "g1_real" / "sonic"))
msgpack = pytest.importorskip("msgpack")
import thor_wire as tw  # noqa: E402


class TestFraming:
    """One frame: topic bytes immediately followed by the msgpack map."""

    def test_frame_starts_with_the_command_topic(self):
        assert tw.encode({"start": True}).startswith(b"command")

    def test_topic_is_command_not_planner(self):
        """Legacy had separate command/planner topics; this build has one."""
        assert tw.TOPIC == b"command"

    def test_body_is_a_msgpack_MAP(self):
        """The exact thing the C++ complained about: 'top-level is not MAP'."""
        body = tw.encode({"start": True, "stop": False})[len(tw.TOPIC):]
        assert isinstance(msgpack.unpackb(body, raw=False), dict)

    def test_no_1280_byte_header(self):
        """The legacy header would make this hundreds of bytes."""
        assert len(tw.encode(tw.command(True, False))) < 100

    def test_round_trip(self):
        msg = tw.command(True, False)
        assert tw.decode(tw.encode(msg)) == msg

    def test_decode_rejects_a_foreign_topic(self):
        assert tw.decode(b"g1_debug" + msgpack.packb({"a": 1})) is None

    def test_decode_rejects_a_legacy_frame(self):
        """A legacy 1280-byte frame must not be mistaken for ours."""
        assert tw.decode(b"command" + b"{" + b"\x00" * 1279) is None


class TestFloatWidth:
    """std::array<double,3> — f64. Packing f32 would silently mis-scale."""

    def test_floats_encode_as_64_bit(self):
        raw = tw.encode(tw.planner_frame(1, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                                         speed=0.3))
        # msgpack float64 marker is 0xcb; float32 is 0xca
        assert b"\xcb" in raw, "expected float64 markers"
        assert b"\xca" not in raw, "float32 found — msgpack must emit doubles"

    def test_speed_survives_exactly(self):
        """0.3 is not representable in f32; a narrowing bug shows up here."""
        got = tw.decode(tw.encode(tw.planner_frame(
            1, (1, 0, 0), (1, 0, 0), speed=0.3)))["speed"]
        assert got == 0.3
        assert got != struct.unpack("<f", struct.pack("<f", 0.3))[0]


class TestCommandMap:
    def test_three_flags_always_present(self):
        """start/stop/planner are non-optional in the C++ struct."""
        assert set(tw.command(True, False)) == {"start", "stop", "planner"}

    def test_flags_are_real_bools(self):
        m = tw.command(1, 0)
        assert m["start"] is True and m["stop"] is False

    def test_planner_frame_carries_the_discriminator(self):
        assert tw.planner_frame(1, (1, 0, 0), (1, 0, 0))["planner"] is True

    def test_planner_fields_match_the_cpp_names(self):
        m = tw.planner_frame(tw.MODE_SLOW_WALK, (1, 0, 0), (1, 0, 0),
                             speed=0.3, height=0.78)
        assert {"mode", "movement", "facing", "speed", "height"} <= set(m)
        assert m["mode"] == 1
        assert m["movement"] == [1.0, 0.0, 0.0]

    def test_vectors_are_three_long(self):
        """Position = std::array<double, kXyz> with kXyz == 3."""
        m = tw.planner_frame(0, (1, 0, 0), (0, 1, 0))
        assert len(m["movement"]) == 3 and len(m["facing"]) == 3

    def test_upper_body_omitted_unless_given(self):
        """Optional fields must be ABSENT, not null — they are std::optional."""
        assert "upper_body_position" not in tw.planner_frame(0, (0, 0, 0), (1, 0, 0))

    def test_upper_body_requires_17_joints(self):
        with pytest.raises(ValueError, match="17"):
            tw.planner_frame(0, (0, 0, 0), (1, 0, 0), upper_body=[0.0] * 16)

    def test_negative_one_means_planner_default(self):
        m = tw.planner_frame(0, (0, 0, 0), (1, 0, 0))
        assert m["speed"] == -1.0 and m["height"] == -1.0


class TestCommandStream:
    """The cadence difference: this build acts on the NEWEST message each tick,
    so sticky state must be republished. Sending once is likely to be missed."""

    def test_sticky_state_merges(self):
        s = tw.CommandStream()
        s.set_command(True, False)
        s.set_planner(tw.MODE_SLOW_WALK, (1, 0, 0), (1, 0, 0), speed=0.3)
        assert s._state["start"] is True          # survived the planner update
        assert s._state["mode"] == tw.MODE_SLOW_WALK

    def test_clear_goes_silent_rather_than_streaming_idle(self):
        """Silence -> staleness watchdog -> balance-stand. Streaming
        IDLE frames was measured WORSE (stance dance, ±60°)."""
        s = tw.CommandStream()
        s.set_command(True, False)
        s.clear()
        assert s._state == {}

    def test_pulse_is_queued_separately_from_sticky(self):
        s = tw.CommandStream()
        s.set_command(True, False)
        s.pulse({"replay": True, "play": True})
        assert s._pending and "play" in s._pending[0]
        assert "play" not in s._state

    def test_default_rate_matches_the_policy_tick(self):
        assert tw.DEFAULT_STREAM_HZ == 50.0
        assert tw.CommandStream()._period == pytest.approx(0.02)

    def test_binds_5556_by_default(self):
        assert tw.CommandStream()._endpoint.endswith(":5556")


class TestStopIsExitNotHalt:
    """Confirmed on hardware: {"stop": true} makes SONIC log
    "received stop=true; requesting input exit" and terminate every child —
    cutting control and dropping the robot. It is NOT a motion stop."""

    def test_stop_flag_is_representable_but_must_be_deliberate(self):
        assert tw.command(False, True)["stop"] is True

    def test_the_safe_idle_is_silence_not_stop(self):
        """clear() must leave NOTHING queued — in particular no stop=true."""
        s = tw.CommandStream()
        s.set_command(True, False)
        s.set_planner(tw.MODE_SLOW_WALK, (1, 0, 0), (1, 0, 0), speed=0.3)
        s.clear()
        assert s._state == {} and s._pending == []

    def test_navigation_maps_never_carry_stop(self):
        """planner_frame is the motion path; it must not be able to kill SONIC."""
        assert "stop" not in tw.planner_frame(tw.MODE_SLOW_WALK, (1, 0, 0), (1, 0, 0))

    def test_planner_true_avoids_the_streaming_mode_requirement(self):
        """planner=false routes to streaming mode, which demands encoder_mode
        ("streaming msg invalid: encoder_mode")."""
        assert tw.planner_frame(0, (0, 0, 0), (1, 0, 0))["planner"] is True


class TestAgainstLegacy:
    """Guard the two codecs against being confused for one another."""

    def test_legacy_frame_is_not_valid_here(self):
        legacy = pytest.importorskip("sonic_wire")
        raw = legacy.command(start=True, stop=False, planner=True)
        assert tw.decode(raw) is None, (
            "a legacy frame must not decode as thor_msgpack — that is exactly "
            "the confusion that cost a session on the robot")

    def test_mode_constants_agree_with_legacy(self):
        legacy = pytest.importorskip("sonic_wire")
        assert (tw.MODE_IDLE, tw.MODE_SLOW_WALK, tw.MODE_WALK) == (
            legacy.MODE_IDLE, legacy.MODE_SLOW_WALK, legacy.MODE_WALK)
