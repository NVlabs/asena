"""SONIC ZMQ codec for the msgpack deploy build (thor_msgpack).

SONIC's `main` branch builds a DIFFERENT binary from `deploy_backup`, and its
`:5556` input is not the format `sonic_wire.py` speaks. Confirmed on hardware:
legacy frames produce, once per send,

    [input] [ZmqInterface] msgpack error: std::bad_cast
    [input] [ZmqInterface] diagnostic: top-level is not MAP, got POS_INT

i.e. it msgpack-parses the 1280-byte JSON header and finds an integer where a
map should be.

    legacy   gear_sonic_deploy, branch deploy_backup  -> g1_deploy_onnx_ref
             [topic][1280 B JSON header][packed LE fields], f32, send-once
    thor     gear_sonic_deploy, branch main           -> g1_deploy
             [topic][msgpack MAP], f64, STREAMED at 50 Hz

Spec is `src/input/src/zmq_command_message.hpp` (`MSGPACK_DEFINE_MAP`) plus the
reference sender `sim_test/sim_harness/command_sender.py`.

THREE differences from the legacy codec, not one:

1. Framing: one ZMQ frame of ``topic + msgpack.packb(map, use_bin_type=True)``.
2. Types: `std::array<double, 3>` — **f64**. msgpack-python emits doubles by
   default; never pass ``use_single_float``.
3. Cadence: the policy drains the socket every tick and acts on the NEWEST message,
   so sticky state (start/stop, planner mode) must be **republished
   continuously**. A single send is likely to be missed entirely. Use
   `CommandStream` rather than calling `encode()` once.

STOP MEANS EXIT, NOT HALT (confirmed on hardware)
``{"stop": true}`` makes SONIC log "received stop=true; requesting input exit"
and terminate every child process. On the legacy binary ``command{stop}`` is a
MOTION stop; here it shuts the controller down, which CUTS CONTROL and drops
the robot. Do not use it as a routine "finish" — go SILENT instead and let the
1 s planner-staleness watchdog settle into balance-stand.

PLANNER MODE OR ELSE: ``planner: false`` routes to streaming mode, which
requires ``encoder_mode`` (the one non-optional string in the struct) and logs
"streaming msg invalid: encoder_mode" without it. For navigation always send
``planner: true``.

One topic, not two: the legacy protocol has separate `command` and `planner`
topics; here everything is topic ``command`` and the ``planner`` bool inside the
map discriminates. Absent keys are fine — every field but the three flags is
`std::optional`, and the reference sender builds its map incrementally.
"""
from __future__ import annotations

import threading
import time

TOPIC = b"command"
#: SONIC's feedback topic. Same name as the legacy build — a sniff before start
#: sees only `robot_config` because control is not engaged yet, not because the
#: name differs.:5557 carries a ~0.6 Hz config heartbeat until start, then
#: per-tick g1_debug state.
STATE_TOPIC = b"g1_debug"

# LocomotionMode, mirrored from sonic_wire so callers can share constants.
MODE_IDLE = 0
MODE_SLOW_WALK = 1
MODE_WALK = 2

#: The reference sender's rate. The policy ticks at 50 Hz and keeps only the
#: newest message, so publishing slower means dropped commands, not slow ones.
DEFAULT_STREAM_HZ = 50.0


def encode(message: dict, topic: bytes = TOPIC) -> bytes:
    """``topic + msgpack(map)`` in a single frame — the build's exact framing."""
    import msgpack

    return topic + msgpack.packb(message, use_bin_type=True)


def command(start: bool, stop: bool, planner: bool = True) -> dict:
    """The three always-present flags. Returns a MAP, not bytes.

    Sticky: these must keep being republished, so the caller holds the dict and
    the stream re-sends it. That is why this returns a map where the legacy
    `sonic_wire.command()` returns a finished frame.
    """
    return {"start": bool(start), "stop": bool(stop), "planner": bool(planner)}


def planner_frame(mode: int, movement: tuple[float, float, float],
                  facing: tuple[float, float, float],
                  speed: float = -1.0, height: float = -1.0,
                  upper_body: list[float] | None = None) -> dict:
    """Planner-mode command map.

    movement/facing are unit vectors in the SONIC anchor frame (z unused, keep
    0); speed/height of -1.0 mean "planner default for this mode". Same
    semantics as the legacy codec — only the encoding differs.

    SONIC applies NO speed clamp on the ZMQ path, so the caller owns staying
    inside the mode band.
    """
    msg: dict = {
        "planner": True,
        "mode": int(mode),
        "movement": [float(v) for v in movement],
        "facing": [float(v) for v in facing],
        "speed": float(speed),
        "height": float(height),
    }
    if upper_body is not None:
        if len(upper_body) != 17:
            raise ValueError("upper_body_position must have 17 joint positions")
        msg["upper_body_position"] = [float(v) for v in upper_body]
    return msg


def decode(raw: bytes, topic: bytes = TOPIC) -> dict | None:
    """Inverse of `encode` — for tests and for sniffing what is on the wire."""
    import msgpack

    if not raw.startswith(topic):
        return None
    try:
        out = msgpack.unpackb(raw[len(topic):], raw=False)
    except Exception:  # noqa: BLE001 — malformed frame is simply "not ours"
        return None
    return out if isinstance(out, dict) else None


def split_topic(raw: bytes) -> tuple[bytes, bytes]:
    """Split ``[ascii topic][msgpack]`` without knowing the topic name.

    Necessary because the topics differ: the legacy binary publishes
    ``g1_debug``; this one publishes ``robot_config`` (observed on hardware)
    and possibly others. Guessing the name means silently dropping every
    message: `sonic_wire.decode_state` returns None for all of them, and a
    wire probe then reports "0 samples" as if nothing had arrived.

    The topic is printable ASCII; msgpack map markers are 0x80-0x8f / 0xde /
    0xdf, all outside that range. So the first non-printable byte is the split.
    """
    for i, b in enumerate(raw):
        if not (0x20 <= b <= 0x7E):
            return raw[:i], raw[i:]
    return raw, b""


def decode_state(raw: bytes) -> tuple[bytes, dict] | None:
    """(topic, fields) for any :5557 message, or None if it is not a map."""
    import msgpack

    topic, body = split_topic(raw)
    if not body:
        return None
    try:
        out = msgpack.unpackb(body, raw=False)
    except Exception:  # noqa: BLE001 — not a msgpack frame
        return None
    return (topic, out) if isinstance(out, dict) else None


class CommandStream:
    """Republish sticky state at 50 Hz; emit one-shot pulses exactly once.

    Ported from `sim_test/sim_harness/command_sender.py`. The streaming thread
    is the part that matters: the legacy codec sends once, which on this build
    means the message is very likely never seen.

    Binds :5556 as PUB — the policy CONNECTS as SUB. Cannot coexist with
    drive_server; only one publisher may hold the socket.
    """

    def __init__(self, port: int = 5556, host: str = "0.0.0.0",  # noqa: S104
                 topic: bytes = TOPIC, stream_hz: float = DEFAULT_STREAM_HZ):
        self._endpoint = f"tcp://{host}:{port}"
        self._topic = topic
        self._period = 1.0 / stream_hz
        self._state: dict = {}
        self._pending: list[dict] = []
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock = None
        self._ctx = None
        self.sent = 0

    # ---- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        import zmq

        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUB)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(self._endpoint)
        self._running.set()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop streaming. Does NOT send a stop — the caller decides that."""
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None

    # ---- sticky state ------------------------------------------------------
    def set(self, **fields) -> None:
        """Merge fields into the sticky map that is republished every tick."""
        with self._lock:
            self._state.update(fields)

    def set_command(self, start: bool, stop: bool, planner: bool = True) -> None:
        self.set(**command(start, stop, planner))

    def set_planner(self, mode: int, movement: tuple[float, float, float],
                    facing: tuple[float, float, float], speed: float = -1.0,
                    height: float = -1.0) -> None:
        self.set(**planner_frame(mode, movement, facing, speed, height))

    def clear(self) -> None:
        """Stop streaming any content — the socket goes silent.

        Silence is the safe state: SONIC's own 1 s planner-staleness watchdog
        resets to its native balance-stand. Measured on the legacy binary:
        streaming IDLE frames is WORSE than silence (stance-correction dance,
        ±60° swings); whether that holds for this build is untested.
        """
        with self._lock:
            self._state.clear()
            self._pending.clear()

    def pulse(self, message: dict) -> None:
        """Queue a map to be sent on exactly one tick, then resume sticky."""
        with self._lock:
            self._pending.append(dict(message))

    # ---- internals ---------------------------------------------------------
    def _loop(self) -> None:
        while self._running.is_set():
            with self._lock:
                msg = self._pending.pop(0) if self._pending else dict(self._state)
            if msg and self._sock is not None:
                try:
                    self._sock.send(encode(msg, self._topic))
                    self.sent += 1
                except Exception:  # noqa: BLE001 — keep streaming through blips
                    pass
            time.sleep(self._period)


if __name__ == "__main__":
    # Wire check: stream an IDLE PLANNER map at 50 Hz and see whether SONIC's
    # input task logs "msgpack error: std::bad_cast".
    #
    # Deliberately NOT stop=true — that terminates SONIC (see module docstring),
    # which cuts control and drops the robot. And planner=true, because
    # planner=false routes to streaming mode and demands encoder_mode.
    #
    # start=false means control never engages, so this cannot move the robot.
    #
    #   python thor_wire.py [seconds]
    import sys as _sys

    secs = float(_sys.argv[1]) if len(_sys.argv) > 1 else 3.0
    msg = {**command(start=False, stop=False, planner=True),
           **planner_frame(MODE_IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))}
    frame = encode(msg)
    print(f"  frame: {len(frame)} B, topic={TOPIC!r}")
    print(f"  body : {decode(frame)}")
    s = CommandStream()
    s.set(**msg)
    s.start()
    print(f"  streaming IDLE planner at {DEFAULT_STREAM_HZ:.0f} Hz for {secs:.0f}s…")
    time.sleep(secs)
    s.clear()          # go SILENT — never stop=true
    time.sleep(0.2)
    s.close()
    print(f"  sent {s.sent} frames, then went silent (no stop sent)")
    print("\n  CHECK THE SONIC PANE:")
    print("    'msgpack error: std::bad_cast'   -> codec wrong")
    print("    'streaming msg invalid'          -> wrong mode (needs planner=true)")
    print("    nothing new, SONIC still running -> parsed cleanly")
