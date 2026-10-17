"""Read a flight-recorder MCAP back into python.

The counterpart of scripts/g1/flight_recorder.py: every lane is a
jsonschema-encoded channel, so reading is one loop — no rosbag2 typestore,
no ROS. Needs the `bags` extra (pure-python mcap reader).

    from asena.nav.offline import flightbag
    for t_ns, msg in flightbag.iter_channel("bags/flight-...mcap", "/operator/events"):
        ...
    for t_ns, cloud in flightbag.iter_clouds("bags/flight-...mcap"):
        ...  # cloud: float32 (N, 4) x/y/z/intensity, robot 'flu' frame
    for t_ns, jpeg, meta in flightbag.iter_jpegs(path, flightbag.OAK_TOPIC):
        ...  # the head OAK's raw CAM_A JPEG, the wire's bytes
    for t_ns, meta, depth in flightbag.iter_depth(path):
        ...  # depth: uint16 (h, w) mm, 0 = invalid; meta['seq'] names its frame
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

CLOUD_TOPIC = "/lidar/points"
CAMERA_TOPIC = "/camera/rgb360"
OAK_TOPIC = "/camera/oak"
OAK_DEPTH_TOPIC = "/camera/oak_depth"


def iter_channel(
    path: str | Path, topic: str, start_ns: int | None = None, end_ns: int | None = None
) -> Iterator[tuple[int, dict]]:
    """(log_time_ns, message_dict) for one topic, in time order.

    ``start_ns``/``end_ns`` bound the scan. Not a convenience: the camera lane
    is ~47 MB of a 60 MB bag, so a replayer that answered "the frame near t"
    by reading from the beginning would read the whole file for every scrub.
    The writer emits a chunk index, so a bounded query seeks.
    """
    from mcap.reader import make_reader

    with open(path, "rb") as f:
        reader = make_reader(f)
        for _schema, _channel, message in reader.iter_messages(
            topics=[topic], start_time=start_ns, end_time=end_ns
        ):
            yield message.log_time, json.loads(message.data)


def span(path: str | Path) -> tuple[int, int]:
    """(first_ns, last_ns) from the SUMMARY — no scan, whatever the size."""
    from mcap.reader import make_reader

    with open(path, "rb") as f:
        st = getattr(make_reader(f).get_summary(), "statistics", None)
        if st is None:
            return (0, 0)
        return (int(st.message_start_time), int(st.message_end_time))


def nearest(
    path: str | Path, topic: str, t_ns: int, window_ns: int = 3_000_000_000
) -> tuple[int, dict] | None:
    """The message on ``topic`` closest to ``t_ns``, or None if the lane is
    silent within ``window_ns`` either side. Widening the window is the
    caller's business: a camera at 2 Hz and a map at 0.1 Hz want very
    different answers to "what was on screen then"."""
    best = None
    for t, m in iter_channel(path, topic, t_ns - window_ns, t_ns + window_ns):
        if best is None or abs(t - t_ns) < abs(best[0] - t_ns):
            best = (t, m)
    return best


def topics(path: str | Path) -> dict[str, int]:
    """topic -> message count, from the summary (no full scan)."""
    from mcap.reader import make_reader

    with open(path, "rb") as f:
        s = make_reader(f).get_summary()
        return {
            ch.topic: s.statistics.channel_message_counts.get(cid, 0)
            for cid, ch in s.channels.items()
        }


def iter_clouds(path: str | Path, topic: str = CLOUD_TOPIC) -> Iterator[tuple[int, np.ndarray]]:
    """Decode the point-cloud lane: (t_ns, float32 (N, 4) x/y/z/intensity)."""
    for t_ns, msg in iter_channel(path, topic):
        raw = base64.b64decode(msg["data"])
        yield t_ns, np.frombuffer(raw, np.float32).reshape(-1, 4)


def iter_jpegs(path: str | Path, topic: str = CAMERA_TOPIC) -> Iterator[tuple[int, bytes, dict]]:
    """Decode the camera lane: (t_ns, jpeg_bytes, meta)."""
    for t_ns, msg in iter_channel(path, topic):
        yield t_ns, base64.b64decode(msg["data"]), msg.get("meta", {})


def iter_depth(
    path: str | Path, topic: str = OAK_DEPTH_TOPIC
) -> Iterator[tuple[int, dict, np.ndarray]]:
    """Decode the head OAK's depth lane: (t_ns, meta, uint16 (h, w)).

    Depth in mm, 0 = invalid, aligned to the raw CAM_A frame whose seq is
    meta['seq']; the depth pixel of a colour pixel comes from meta's own K and
    dist (oak_geometry.to_depth_pixel), never from pixel identity. The recorder
    keeps zlib of the wire's little-endian bytes, so this is the array the
    device published, bit for bit. A message this cannot decode raises
    ValueError naming it: a depth lane that silently skips frames would pass
    for a quieter one."""
    import zlib

    for t_ns, msg in iter_channel(path, topic):
        if msg.get("encoding") != "zlib" or msg.get("dtype") != "u16":
            raise ValueError(
                f"{topic} at {t_ns}: encoding {msg.get('encoding')!r} "
                f"dtype {msg.get('dtype')!r} (zlib u16 expected)"
            )
        w, h = msg.get("w"), msg.get("h")
        if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
            raise ValueError(f"{topic} at {t_ns}: w {w!r} h {h!r} is not a frame size")
        data = msg.get("data")
        if not isinstance(data, str):
            raise ValueError(f"{topic} at {t_ns}: no data")
        try:
            # a corrupt payload raises zlib.error / binascii.Error bare, without the message it
            # came from: one ValueError names every failure
            raw = zlib.decompress(base64.b64decode(data, validate=True))
        except (zlib.error, ValueError, TypeError) as exc:
            raise ValueError(f"{topic} at {t_ns}: undecodable depth ({exc})") from exc
        if len(raw) != 2 * w * h:
            raise ValueError(f"{topic} at {t_ns}: {len(raw)} bytes is not a {h}x{w} uint16 frame")
        depth = np.frombuffer(raw, np.dtype("<u2")).reshape(h, w)
        yield t_ns, msg.get("meta", {}), depth.astype(np.uint16, copy=False)
