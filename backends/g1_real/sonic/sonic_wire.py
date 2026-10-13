"""GEAR-SONIC ZMQ wire protocol codec (stdlib only, unit-tested).

Port of the interface served by the deployed `g1_deploy_onnx_ref` binary
(`--input-type zmq_manager`). Byte-exact spec derived from the deployed C++:

    message = [topic ascii][JSON header null-padded to exactly 1280 B][LE fields]

The header lists fields as {"name","dtype","shape"}; payload bytes are the fields
concatenated in header order, little-endian, tightly packed. NOTE: the reference
Python publishers bundled with gear_sonic_deploy pad the header to 1024 bytes —
that is WRONG for the deployed binary (zmq_packed_message_subscriber.hpp pins
HEADER_SIZE = 1280; a 1024 pad shifts every field by 256 bytes).

Frame convention reminder (not enforced here): `movement`/`facing` are unit vectors
in a world frame anchored to the robot heading at the moment `command{start}` is
sent — NOT body-relative. The caller tracks the anchor.
"""

import json
import struct

HEADER_SIZE = 1280  # deployed C++ constant; do not change

TOPIC_COMMAND = b"command"
TOPIC_PLANNER = b"planner"
STATE_TOPIC = b"g1_debug"  # default --zmq-out-topic of the deploy binary

# LocomotionMode (localmotion_kplanner.hpp) — only the modes we use
MODE_IDLE = 0
MODE_SLOW_WALK = 1  # intended band 0.1–0.8 m/s (NOT clamped by SONIC on the ZMQ path)
MODE_WALK = 2       # intended band 0.8–2.5 m/s

_DTYPE_FMT = {"f32": "f", "i32": "i", "u8": "B"}


def encode(topic: bytes, fields: list[tuple[str, str, list[float]]]) -> bytes:
    """fields: [(name, dtype, values)] — payload packed in list order."""
    header = {
        "v": 1,
        "endian": "le",
        "count": 1,
        "fields": [{"name": n, "dtype": d, "shape": [len(v)]} for n, d, v in fields],
    }
    hdr = json.dumps(header, separators=(",", ":")).encode()
    if len(hdr) >= HEADER_SIZE:
        raise ValueError(f"header too large: {len(hdr)} >= {HEADER_SIZE}")
    payload = b"".join(
        struct.pack(f"<{len(v)}{_DTYPE_FMT[d]}", *v) for _, d, v in fields
    )
    return topic + hdr + b"\x00" * (HEADER_SIZE - len(hdr)) + payload


def command(start: bool, stop: bool, planner: bool = True) -> bytes:
    """All three fields are required by the decoder."""
    return encode(TOPIC_COMMAND, [
        ("start", "u8", [int(start)]),
        ("stop", "u8", [int(stop)]),
        ("planner", "u8", [int(planner)]),
    ])


def planner_frame(mode: int, movement: tuple[float, float, float],
                  facing: tuple[float, float, float],
                  speed: float = -1.0, height: float = -1.0,
                  upper_body: list[float] | None = None,
                  upper_body_velocity: list[float] | None = None) -> bytes:
    """movement/facing: unit vectors in the SONIC anchor frame (z unused, keep 0).

    speed/height = -1.0 means "planner default for this mode". SONIC applies NO
    speed clamps on the ZMQ path — callers must keep speed inside the mode band.
    upper_body: optional 17 joint positions (rad, IsaacLab order); passing a pose
    pins the arms — otherwise they follow whatever motion is current in the deploy
    (which, after its token-state fallback, can be a reference dance clip).
    """
    fields = [
        ("mode", "i32", [int(mode)]),
        ("movement", "f32", list(movement)),
        ("facing", "f32", list(facing)),
        ("speed", "f32", [float(speed)]),
        ("height", "f32", [float(height)]),
    ]
    if upper_body is not None:
        if len(upper_body) != 17:
            raise ValueError("upper_body must have 17 joint positions")
        fields.append(("upper_body_position", "f32", [float(v) for v in upper_body]))
        # nav_eval's _normalize_upper_body (zmq_vel_streamer.py:264) substitutes
        # zeros when only a position is given, and its sender always emits BOTH
        # fields. The C++ reads them independently (zmq_manager.hpp:902/:933) so
        # position alone parses — but matching the reference means sending both.
        if upper_body_velocity is None:
            upper_body_velocity = [0.0] * 17
        if len(upper_body_velocity) != 17:
            raise ValueError("upper_body_velocity must have 17 values")
        fields.append(("upper_body_velocity", "f32",
                       [float(v) for v in upper_body_velocity]))
    elif upper_body_velocity is not None:
        raise ValueError("upper_body_velocity requires upper_body")
    return encode(TOPIC_PLANNER, fields)


def decode_packed(raw: bytes) -> tuple[str, dict[str, list[float]]] | None:
    """Inverse of encode(): parse a [topic][1280B JSON header][LE fields] message.

    Returns (topic, {field_name: values}) or None if the message doesn't parse.
    Used by the SONIC emulator (sim twin) and by wire-level test assertions —
    the real deploy binary decodes with the same header/offset rules, so a
    message this function rejects would also be misread by the robot.
    """
    for topic in (TOPIC_COMMAND, TOPIC_PLANNER):
        if raw.startswith(topic):
            body = raw[len(topic):]
            break
    else:
        return None
    if len(body) < HEADER_SIZE:
        return None
    try:
        header = json.loads(body[:HEADER_SIZE].rstrip(b"\x00").decode())
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    payload = body[HEADER_SIZE:]
    fields: dict[str, list[float]] = {}
    off = 0
    for f in header.get("fields", []):
        n = f["shape"][0]
        fmt = f"<{n}{_DTYPE_FMT[f['dtype']]}"
        size = struct.calcsize(fmt)
        if off + size > len(payload):
            return None
        fields[f["name"]] = list(struct.unpack_from(fmt, payload, off))
        off += size
    return topic.decode(), fields


def decode_state(raw: bytes) -> dict | None:
    """Decode a :5557 feedback message ([topic][msgpack map<str, list[float]>]).

    Note: base_trans_measured in this stream is a hardcoded constant in the C++ —
    real position comes from DDS odometry, not from here. Useful keys:
    base_quat_measured (IMU, wxyz), body_q_measured, base_*_target.
    """
    if not raw.startswith(STATE_TOPIC):
        return None
    try:
        import msgpack
        return msgpack.unpackb(raw[len(STATE_TOPIC):], raw=False)
    except Exception:
        return None
