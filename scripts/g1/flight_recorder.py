#!/usr/bin/env python3
"""Flight recorder — every wire of a real-G1 session into ONE MCAP file.

The stack's telemetry already flows over ZMQ PUB sockets; this process only
SUBSCRIBES (and polls two read-only REPs). It claims no sensor, holds no
REP socket the stack needs, and can join or leave a live session at any time. Contrast `ros2 bag record`: that path needs a ROS Livox node, which
claims the Mid-360 away from stream_server — recording there means turning
the stack off.

Lanes (each optional; an absent publisher = a quiet lane, never a crash):

    /lidar/points    :5561  [b"lidar", meta, f32 Nx4]   foxglove.PointCloud
    /camera/rgb360   :5571  [b"rgb360", meta, jpeg]     foxglove.CompressedImage
    /robot/lowstate  :5573  [b"state", meta, b""]       json (29 joint q/dq, IMU
                                                       quat — the body, ~20 Hz)
    /robot/sonic     :5573  [b"sonic", meta, b""]       json (SONIC policy state)
    /robot/lidar_imu :5561  [b"imu", meta, payload]     json
    /slam/pose       :5561  [b"slam_pose", meta, b""]   json (scan-matched pose)
    /slam/scan       :5561  [b"slam_scan", meta, f32x3] foxglove.PointCloud
    /slam/map        :5561  [b"slam_map", meta, planes] json (zlib, every one)
    /stack/status    both   [b"status", meta, b""]      json
    /nav/plan        :5565  [b"plan", meta, planes]     json (planes b64 opt.)
    /nav/proposal    :5566  probe poll @0.5 Hz, on change  json (the facade's
                                                       proposal record: goto
                                                       and chain cards)
    /operator/events :5581  json event per message      json (the device
                                                       server's lane)
    /drive/state     :5562  REQ get_state poll @ 2 Hz   json (odom pose)
    /camera/oak      :5583  [b"oak_rgb", meta, jpeg]    foxglove.CompressedImage
                                                       (head OAK, raw CAM_A;
                                                       every 5th seq, 2 Hz)
    /camera/oak_depth :5585 [b"oak_depth", meta, u16]   json (zlib of the wire
                                                       bytes; 1 Hz)
    /stream/<topic>  any SUB lane above  anything unrecognised — recorded
                                         verbatim (oak_status lands here)
    /session/meta    once at start                json (git, config, units,
                                                  camera mount, lidar cal,
                                                  head calibration)

NEEDS `mcap` IN THE INTERPRETER THAT RUNS IT. The deck launches this with its
own sys.executable, so on the robot that is the runtime venv (ASENA_PY), and a
missing mcap means the REC button writes nothing. `pip install mcap` (pulls
lz4 + zstandard; pure wheels on aarch64, nothing that touches the Jetson torch
build).

MCAP with jsonschema-encoded channels: Foxglove Studio renders the camera and
point-cloud lanes natively, and `asena.nav.offline.flightbag` reads any lane
back as (t_ns, dict) with the cloud decoded to numpy. One session, one file,
every system time-aligned — the artifact that lets the agent's decisions be
replayed against exactly the geometry and imagery they were made from.

Run on the laptop during a normal session (needs: uv sync --extra bags):

    uv run python scripts/g1/flight_recorder.py --seconds 300
    uv run python scripts/g1/flight_recorder.py --no-camera --out bags/loop
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import zmq

# ---------------------------------------------------------------------------
# Minimal-but-valid Foxglove jsonschemas. Only fields Studio needs to render;
# extra keys in messages are allowed and preserved.
# ---------------------------------------------------------------------------
_TIME = {"type": "object", "properties": {
    "sec": {"type": "integer"}, "nsec": {"type": "integer"}}}
SCHEMAS = {
    "foxglove.CompressedImage": {
        "type": "object", "properties": {
            "timestamp": _TIME, "frame_id": {"type": "string"},
            "data": {"type": "string", "contentEncoding": "base64"},
            "format": {"type": "string"}}},
    "foxglove.PointCloud": {
        "type": "object", "properties": {
            "timestamp": _TIME, "frame_id": {"type": "string"},
            "pose": {"type": "object"},
            "point_stride": {"type": "integer"},
            "fields": {"type": "array"},
            "data": {"type": "string", "contentEncoding": "base64"}}},
    "json": {"type": "object", "additionalProperties": True},
}
_IDENTITY_POSE = {"position": {"x": 0, "y": 0, "z": 0},
                  "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}
_XYZI_FIELDS = [{"name": n, "offset": i * 4, "type": 7}  # 7 = FLOAT32
                for i, n in enumerate(("x", "y", "z", "intensity"))]


def _ts(t_ns: int) -> dict:
    return {"sec": t_ns // 1_000_000_000, "nsec": t_ns % 1_000_000_000}


class Mcap:
    """Thread-safe MCAP writer: register-on-first-use channels."""

    def __init__(self, path: Path) -> None:
        from mcap.writer import Writer
        self._f = open(path, "wb")
        self._w = Writer(self._f)
        self._w.start()
        self._lock = threading.Lock()
        self._chans: dict[str, int] = {}
        self._schemas: dict[str, int] = {}
        self.counts: dict[str, int] = {}

    def write(self, topic: str, schema: str, msg: dict, t_ns: int) -> None:
        with self._lock:
            if topic not in self._chans:
                if schema not in self._schemas:
                    self._schemas[schema] = self._w.register_schema(
                        name=schema, encoding="jsonschema",
                        data=json.dumps(SCHEMAS[schema]).encode())
                self._chans[topic] = self._w.register_channel(
                    topic=topic, message_encoding="json",
                    schema_id=self._schemas[schema])
            self._w.add_message(
                channel_id=self._chans[topic], log_time=t_ns,
                publish_time=t_ns,
                data=json.dumps(msg, default=float).encode())
            self.counts[topic] = self.counts.get(topic, 0) + 1

    def close(self) -> None:
        with self._lock:
            self._w.finish()
            self._f.close()


# ---------------------------------------------------------------------------
# Lanes. Each is a daemon thread: subscribe, route, write, tolerate silence.
# ---------------------------------------------------------------------------

def _sub_lane(mc: Mcap, stop: threading.Event, endpoint: str,
              route, name: str, hwm: int = 20) -> None:
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")     # all topics; route() dispatches
    sock.setsockopt(zmq.RCVTIMEO, 1000)
    sock.setsockopt(zmq.RCVHWM, hwm)
    sock.connect(endpoint)
    try:
        while not stop.is_set():
            try:
                parts = sock.recv_multipart()
            except zmq.Again:
                continue
            try:
                route(parts, time.time_ns())
            except Exception as exc:  # noqa: BLE001 — a bad frame must not end the log
                mc.write("/recorder/errors", "json",
                         {"lane": name, "error": str(exc)}, time.time_ns())
    finally:
        sock.close(linger=0)


def _nth(meta: dict, state: dict, key: str, every: int, stride: int = 1) -> bool:
    """Keep one frame in ``every``. By the wire's seq when the frame has one:
    seq % (every * stride) == 0, with ``stride`` how many seqs apart the unit
    publishes the lane. No seq: by count."""
    every = max(int(every), 1)
    seq = meta.get("seq")
    if isinstance(seq, int) and not isinstance(seq, bool):
        return seq % (every * max(int(stride), 1)) == 0
    state[key] = state.get(key, 0) + 1
    return (state[key] - 1) % every == 0


#: depth frames waiting for their colour frame (the two lanes are two SUB sockets
#: on two threads: either may arrive first), and colour frames already recorded
OAK_PENDING_MAX = 8
OAK_RECORDED_MAX = 64


class _OakPairing:
    """The head OAK's colour and depth lanes keep the SAME exposures, decided
    by the colour lane: a depth frame is written only when the colour frame of
    its (run, seq) was recorded, whatever --oak-every, the unit's depth stride
    or the order the two sockets deliver in. Thinning depth by seq alone paired
    the lanes only when --oak-every happened to divide the depth stride times
    --oak-depth-every, and never across a dropped colour frame. Every --oak-depth-every-th recorded colour frame that carries
    depth wants its depth frame; the depth waits in a bounded buffer until
    that colour frame lands, or is dropped once the colour lane has passed it."""

    def __init__(self, every: int, depth_every: int) -> None:
        self.every = max(int(every), 1)
        self.depth_every = max(int(depth_every), 1)
        self.lock = threading.Lock()
        # (run, seq) -> wants depth; and (run, seq) -> a depth frame waiting for its colour
        self.recorded: collections.OrderedDict = collections.OrderedDict()
        self.pending: collections.OrderedDict = collections.OrderedDict()
        self.last_seq: dict = {}    # run -> newest colour seq seen
        self.n_depth = 0            # recorded colour frames that carried depth

    @staticmethod
    def key(meta: dict):
        seq, run = meta.get("seq"), meta.get("run")
        if isinstance(seq, int) and not isinstance(seq, bool):
            return (str(run or ""), seq)
        return None

    def colour(self, meta: dict, state: dict):
        """(keep this colour frame, the depth frame to write now or None)."""
        k = self.key(meta)
        if k is None:
            return _nth(meta, state, "n_oak", self.every), None
        with self.lock:
            self.last_seq[k[0]] = max(self.last_seq.get(k[0], -1), k[1])
            keep = k[1] % self.every == 0
            if not keep:
                self.pending.pop(k, None)
                return False, None
            want = False
            if meta.get("depth") is True:
                want = self.n_depth % self.depth_every == 0
                self.n_depth += 1
            self.recorded[k] = want
            while len(self.recorded) > OAK_RECORDED_MAX:
                self.recorded.popitem(last=False)
            waiting = self.pending.pop(k, None)
            return True, (waiting if want else None)

    def depth(self, meta: dict, payload: bytes, t_ns: int, state: dict):
        """The depth frame to write now (this one, when its colour frame was
        recorded and wants it), else None: buffered when its colour frame has
        not arrived yet, dropped when the colour lane already passed it."""
        k = self.key(meta)
        if k is None:
            return (meta, payload, t_ns) if _nth(meta, state, "n_oak_depth",
                                                  self.depth_every) else None
        with self.lock:
            if k in self.recorded:
                return (meta, payload, t_ns) if self.recorded.pop(k) else None
            if k[1] <= self.last_seq.get(k[0], -1) or k[1] % self.every != 0:
                return None     # the colour lane passed it, or never keeps it
            self.pending[k] = (meta, payload, t_ns)
            while len(self.pending) > OAK_PENDING_MAX:
                self.pending.popitem(last=False)
            return None


def _route_stream(mc: Mcap, camera_every: int,
                  map_period_s: float = 0.0, oak_every: int = 5,
                  oak_depth_every: int = 1):
    """Router for the sensor wires (:5561, :5571, :5583, :5585) — see
    docs/WIRE.md for every topic contract recorded here."""
    n_cam = 0
    state: dict = {}
    pairing = _OakPairing(oak_every, oak_depth_every)

    def write_depth(dmeta: dict, dpayload: bytes, dt_ns: int) -> None:
        # uint16 mm, h x w little-endian (2 MB at 1280x800). Recorded as
        # zlib of the RAW WIRE BYTES, the slam_map precedent, not as PNG16:
        # nothing is re-encoded, and it was the smaller of the two on the
        # investigators' synthetic scene (586 vs 794 KB a frame). Level 1:
        # on the fake scene with 0.2 px stereo noise and 5 % holes it was
        # 653 KB in 12 ms against level 3's 617 KB in 27 ms (on a Mac),
        # and the Thor's CPU is shared with the stack.
        # Foxglove does not draw it; asena.nav.offline.flightbag.iter_depth
        # reads it back as the array the device published.
        import zlib
        mc.write("/camera/oak_depth", "json", {
            "meta": dmeta, "encoding": "zlib", "dtype": "u16",
            "w": dmeta.get("w"), "h": dmeta.get("h"),
            "data": base64.b64encode(zlib.compress(dpayload, 1)).decode()},
            dt_ns)

    def route(parts: list[bytes], t_ns: int) -> None:
        nonlocal n_cam
        topic = parts[0].decode()
        meta = json.loads(parts[1]) if len(parts) > 1 and parts[1] else {}
        payload = parts[2] if len(parts) > 2 else b""
        if topic == "lidar":
            mc.write("/lidar/points", "foxglove.PointCloud", {
                "timestamp": _ts(t_ns), "frame_id": meta.get("frame", "flu"),
                "pose": _IDENTITY_POSE, "point_stride": 16,
                "fields": _XYZI_FIELDS,
                "data": base64.b64encode(payload).decode(),
                "meta": meta}, t_ns)
        elif topic == "rgb360":
            n_cam += 1
            if (n_cam - 1) % max(camera_every, 1):
                return
            mc.write("/camera/rgb360", "foxglove.CompressedImage", {
                "timestamp": _ts(t_ns), "frame_id": "theta",
                "data": base64.b64encode(payload).decode(),
                "format": "jpeg", "meta": meta}, t_ns)
        elif topic == "state":
            mc.write("/robot/lowstate", "json", meta, t_ns)
        elif topic == "sonic":
            mc.write("/robot/sonic", "json", meta, t_ns)
        elif topic == "imu":
            mc.write("/robot/lidar_imu", "json", {
                "meta": meta,
                "data": base64.b64encode(payload).decode()}, t_ns)
        elif topic == "slam_pose":
            mc.write("/slam/pose", "json", meta, t_ns)
        elif topic == "slam_pose_fast":
            pass    # diagnostics stream, 50 Hz of known-oscillating data
        elif topic == "slam_scan":
            mc.write("/slam/scan", "foxglove.PointCloud", {
                "timestamp": _ts(t_ns), "frame_id": "slam_raw",
                "pose": _IDENTITY_POSE, "point_stride": 12,
                "fields": _XYZI_FIELDS[:3],
                "data": base64.b64encode(payload).decode(),
                "meta": meta}, t_ns)
        elif topic == "slam_map":
            # 4 uint8 planes (hits/seen/height/base), mostly zeros:
            # zlib shrinks ~2.5 MB to tens of KB. Recorded as RAW BYTES with
            # the meta beside them, so a plane count change needs no edit here.
            #
            # KEEP EVERY ONE THE BRIDGE PUBLISHES. This was throttled to one
            # per 10 s on the theory that the map only changes on motion, and
            # the cost of that theory was a replay whose raster jumped a
            # tenth as often as the heading turned — it did not look like the
            # live map, because it wasn't. Measured on a real bag: 48.5 KB per
            # message against the camera's 622 KB per FRAME, so recording the
            # map at the bridge's full 2 s cadence costs about 2 % of what the
            # camera already costs. The throttle was saving nothing.
            nonlocal_t = state.setdefault("t_map", 0.0)
            if t_ns / 1e9 - nonlocal_t < map_period_s:
                return
            state["t_map"] = t_ns / 1e9
            import zlib
            mc.write("/slam/map", "json", {
                "meta": meta, "encoding": "zlib",
                "data": base64.b64encode(zlib.compress(payload, 3)).decode()},
                t_ns)
        elif topic == "status":
            mc.write("/stack/status", "json", meta, t_ns)
        elif topic == "oak_rgb":
            # the head OAK, byte-exact like rgb360. The payload is the
            # device's JPEG of the RAW (distorted) CAM_A frame, the image the
            # calibration was solved in, and meta carries seq, run, t_cap, K,
            # all 14 dist and device_id: a replay projects through the lens
            # the agent's tools used. Without this branch every 10 Hz frame
            # fell through to /stream/oak_rgb below as base64.
            keep, waiting = pairing.colour(meta, state)
            if not keep:
                return
            mc.write("/camera/oak", "foxglove.CompressedImage", {
                "timestamp": _ts(t_ns), "frame_id": "oak_cam_a_optical",
                "data": base64.b64encode(payload).decode(),
                "format": "jpeg", "meta": meta}, t_ns)
            if waiting is not None:    # its depth frame arrived first
                write_depth(*waiting)
        elif topic == "oak_depth":
            got = pairing.depth(meta, payload, t_ns, state)
            if got is not None:
                write_depth(*got)
        else:
            mc.write(f"/stream/{topic}", "json", {"meta": meta,
                     "payload_b64": base64.b64encode(payload).decode()}, t_ns)
    return route


def _route_plan(mc: Mcap, keep_planes: bool):
    def route(parts: list[bytes], t_ns: int) -> None:
        meta = json.loads(parts[1]) if len(parts) > 1 and parts[1] else {}
        msg = {"meta": meta}
        if keep_planes and len(parts) > 2 and parts[2]:
            msg["planes_b64"] = base64.b64encode(parts[2]).decode()
        mc.write("/nav/plan", "json", msg, t_ns)
    return route


def _route_json_single(mc: Mcap, topic: str):
    """PUB lanes that send one JSON blob per message (the device server's
    /operator/events)."""
    def route(parts: list[bytes], t_ns: int) -> None:
        raw = parts[-1]
        try:
            msg = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            msg = {"payload_b64": base64.b64encode(raw).decode()}
        if not isinstance(msg, dict):
            msg = {"value": msg}
        mc.write(topic, "json", msg, t_ns)
    return route


_SECRETISH = ("key", "token", "secret", "password", "passwd", "api_key")


def _redact(v):
    """Config, minus anything that looks like a credential.

    A bag is an artifact people download and pass around, and ~/.asena/config
    holds provider API keys. Recording the model name is provenance;
    recording the key beside it is a leak with a long tail — the file outlives
    the session, the rotation, and the person who made it.
    """
    if isinstance(v, dict):
        return {k: ("<redacted>" if any(s in k.lower() for s in _SECRETISH)
                    else _redact(x)) for k, x in v.items()}
    if isinstance(v, list):
        return [_redact(x) for x in v]
    return v


#: the device server's default (asena/device/config.py head_calib_path)
HEAD_CALIB = "~/.asena/head_oak_calib.json"


def _on_robot(host: str) -> bool:
    """--host is loopback: the recorder runs on the robot it records (the
    deck on the Thor passes 127.0.0.1), so a file in this home is the
    robot's."""
    return host in ("localhost", "::1") or host.startswith("127.")


def _head_calib_meta(path: str | None, host: str) -> dict:
    """The head camera calibration in force, for /session/meta:
    {head_calib: {calib_id, sha256, path, read_on, doc}} while the file is
    readable, else {head_calib: None, head_calib_why}.

    Like lidar_cal, it is a property of the session, not of the code: it is
    reinstalled and revoked at runtime, and a replay that projected with
    today's file would draw overlays the operator never had. calib_id is
    the loader's (asena/sensors/head_oak_calib.py): the first 12 hex digits
    of the file's sha256. Whether the loader ACCEPTS the file is not decided
    here; the doc carries quality.trustworthy, and head_look's own events say
    `calibrated` per call. path None means the default, read only when
    --host is loopback: from the Mac, this home is not the robot's, and a
    stray local copy must not be recorded as the robot's calibration. Every
    answer names the machine that looked (read_on), because through an SSH
    tunnel --host is loopback on the Mac too."""
    import hashlib
    import socket
    here = socket.gethostname()
    if path is None:
        if not _on_robot(host):
            return {"head_calib": None,
                    "head_calib_why": f"recorded off the robot (--host {host}): "
                                      f"the robot's {HEAD_CALIB} is not on this "
                                      "machine; --head-calib names a copy"}
        path = HEAD_CALIB
    if not path:
        return {"head_calib": None,
                "head_calib_why": "not recorded: --head-calib was ''"}
    p = Path(path).expanduser()
    try:
        with open(p, "rb") as f:
            data = f.read(1 << 20 | 1)
    except FileNotFoundError:
        return {"head_calib": None, "head_calib_why":
                f"no head camera calibration installed ({p} on {here})"}
    except OSError as e:
        return {"head_calib": None, "head_calib_why":
                f"{p} on {here} cannot be read "
                f"({e.strerror or type(e).__name__})"}
    if len(data) > 1 << 20:
        return {"head_calib": None,
                "head_calib_why": f"{p} is over 1 MiB: not a calibration"}
    sha = hashlib.sha256(data).hexdigest()
    rec = {"calib_id": sha[:12], "sha256": sha, "path": str(p),
           "read_on": here, "doc": None}
    try:
        rec["doc"] = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {"head_calib": rec, "head_calib_why": "the file is not valid JSON"}
    return {"head_calib": rec}


def _session_meta(host: str, lidar_cal: str = "",
                  head_calib: str | None = None) -> dict:
    """WHICH SYSTEM produced these decisions — written once, at the start.

    Everything else in a bag says what happened. None of it says which model
    was reasoning, which nav mode was in force, which camera was on the mast
    and how it was mounted, or which commit was running — and every one of
    those is unrecoverable after the fact, while the session is the only
    moment they are all knowable at once. A replay that cannot name the
    system is a video; one that can is evidence.
    """
    import subprocess
    out: dict = {"host": host, "recorder_argv": sys.argv[1:]}
    repo = Path(__file__).resolve().parents[2]
    try:
        g = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        d = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                           capture_output=True, text=True, timeout=10)
        out["git"] = {"commit": g.stdout.strip()[:40],
                      "dirty": bool(d.stdout.strip())}
    except Exception as e:  # noqa: BLE001 — provenance must never stop a record
        out["git"] = {"error": str(e)}
    if not (out.get("git") or {}).get("commit"):
        # THE ROBOT'S TREE IS RSYNCED, NOT CLONED, so there is no.git here to
        # ask and `git rev-parse` returns nothing. The sync writes what the
        # Mac was at when it pushed, and that is the only place the answer
        # exists — without it the provenance says "unknown commit" for every
        # session ever recorded on the robot.
        try:
            out["git"] = json.loads((repo / ".sync-stamp.json").read_text())
            out["git"]["source"] = "sync-stamp"
        except Exception as e:  # noqa: BLE001
            out["git"] = {"error": f"no git and no sync stamp: {e}"}
    if (out.get("git") or {}).get("commit") and "tag" not in out["git"]:
        # a real.git (the Mac): name the version like the stamp does
        try:
            tag = subprocess.run(["git", "-C", str(repo), "describe", "--tags",
                                  "--exact-match", "HEAD"],
                                 capture_output=True, text=True, timeout=5)
            desc = subprocess.run(["git", "-C", str(repo), "describe", "--tags",
                                   "--always", "--dirty"],
                                  capture_output=True, text=True, timeout=5)
            out["git"]["tag"] = tag.stdout.strip()
            out["git"]["describe"] = desc.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    try:
        cfg = json.loads((Path.home() / ".asena" / "config.json").read_text())
        out["config"] = _redact(cfg)
    except Exception as e:  # noqa: BLE001
        out["config"] = {"error": str(e)}
    # THE MODE, derived not assumed: which operator held the robot
    # when the tape started, and what arm was served
    try:
        out["mode"] = _read_mode(host)
    except Exception as e:  # noqa: BLE001
        out["mode"] = {"error": str(e)}
    try:
        ctx = zmq.Context.instance()
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.RCVTIMEO, 2500)
        s.setsockopt(zmq.SNDTIMEO, 1000)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{host}:5564")
        s.send_json({"action": "status"})
        st = s.recv_json()
        s.close(linger=0)
        out["units"] = {k: bool(v.get("running"))
                        for k, v in (st.get("units") or {}).items()
                        if isinstance(v, dict)}
    except Exception as e:  # noqa: BLE001
        out["units"] = {"error": str(e)}
    if lidar_cal:
        # The deck's live lidar<->camera extrinsic. It is EDITABLE at runtime
        # (/api/lidarcal), so it is a property of the session and not of the
        # code — a replay that redrew the overlay with today's numbers would
        # be drawing a calibration the operator never had.
        try:
            out["lidar_cal"] = json.loads(lidar_cal)
        except Exception:  # noqa: BLE001
            out["lidar_cal"] = {"raw": lidar_cal[:400]}
    try:
        out.update(_head_calib_meta(head_calib, host))
    except Exception as e:  # noqa: BLE001 — provenance must never stop a record
        out["head_calib"] = None
        out["head_calib_why"] = f"{type(e).__name__}: {e}"
    return out


def _read_mode(host: str) -> dict:
    """mode_check's derivation over the three Thor-local facts; a sibling
    module in scripts/g1 (the recorder runs from there on both hosts)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import mode_check  # noqa: PLC0415
    sup = mode_check.read_supervisor(host)
    dev = mode_check.read_device(host)
    prop = mode_check.read_proposal(host)
    d = mode_check.derive(sup, dev, prop)
    return {k: d[k] for k in ("mode", "arm", "units", "device_toolset",
                              "pending_proposal", "why")}


def _mode_lane(mc: Mcap, stop: threading.Event, host: str,
               period_s: float = 10.0) -> None:
    """/session/mode — the operator mode over the LIFE of the tape, on
    change; the session meta alone only knows the mode at REC start."""
    last = None
    pending = None
    while not stop.is_set():
        try:
            d = _read_mode(host)
        except Exception as e:  # noqa: BLE001
            d = {"mode": "down", "why": f"{type(e).__name__}: {e}"}
        key = json.dumps({k: d.get(k) for k in ("mode", "arm", "units",
                                                 "device_toolset")},
                         sort_keys=True, default=str)
        # debounce: a change is written when seen on two consecutive polls
        # (a single 'down' from a 3 s timeout is not an operator swap)
        if key != last:
            if key == pending:
                last = key
                pending = None
                mc.write("/session/mode", "json", d, time.time_ns())
            else:
                pending = key
        else:
            pending = None
        stop.wait(period_s)


def _proposal_lane(mc: Mcap, stop: threading.Event, host: str,
                   period_s: float = 2.0, port: int = 5566) -> None:
    """/nav/proposal — the facade's proposal record (probe :5566,
    `pixel_proposal`): the goto and chain cards the wire does not broadcast.
    Written on change, not on poll; a facade that does not answer is a quiet
    lane."""
    ctx = zmq.Context.instance()

    def req() -> dict:
        s = ctx.socket(zmq.DEALER)
        s.setsockopt(zmq.RCVTIMEO, 1500)
        s.setsockopt(zmq.SNDTIMEO, 500)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{host}:{port}")
        try:
            msg = json.dumps({"action": "pixel_proposal", "params": {}}).encode()
            s.send_multipart([b"", msg])
            r = json.loads(s.recv_multipart()[-1])
            return r if isinstance(r, dict) else {}
        except Exception:  # noqa: BLE001
            return {}
        finally:
            s.close(linger=0)

    last = None
    while not stop.is_set():
        t_ns = time.time_ns()
        r = req()
        if r and r.get("status") != "error":
            r.pop("status", None)
            blob = json.dumps(r, sort_keys=True)
            if blob != last:      # log on change, not on poll
                last = blob
                mc.write("/nav/proposal", "json", r, t_ns)
        stop.wait(period_s)


def _drive_lane(mc: Mcap, stop: threading.Event, endpoint: str,
                hz: float) -> None:
    """Poll the drive server's get_state — the only non-PUB source. A REQ
    that times out is unusable afterwards; rebuild it (the ZMQ REQ lesson)."""
    ctx = zmq.Context.instance()

    def fresh():
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.RCVTIMEO, 500)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(endpoint)
        return s

    sock = fresh()
    period = 1.0 / max(hz, 0.1)
    try:
        while not stop.is_set():
            t0 = time.time()
            try:
                sock.send_json({"action": "get_state"})
                st = sock.recv_json()
                if isinstance(st, dict):
                    mc.write("/drive/state", "json", st, time.time_ns())
            except zmq.Again:
                sock.close(linger=0)
                sock = fresh()
            stop.wait(max(0.0, period - (time.time() - t0)))
    finally:
        sock.close(linger=0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_IP", "192.168.123.166"),
                    help="robot (Thor) address for all ZMQ lanes (default: "
                         "ASENA_THOR_IP, else 192.168.123.166)")
    ap.add_argument("--lidar-port", type=int, default=5561)
    ap.add_argument("--camera-port", type=int, default=5571)
    ap.add_argument("--plan-port", type=int, default=5565)
    ap.add_argument("--probe-port", type=int, default=5566,
                    help="the facade's read-only probe: the /nav/proposal lane")
    ap.add_argument("--operator-port", type=int, default=5581,
                    help="the device server's /operator/events PUB "
                         "— every tool call and note of the "
                         "agent's lane")
    ap.add_argument("--drive-port", type=int, default=5562)
    ap.add_argument("--drive-hz", type=float, default=2.0)
    ap.add_argument("--body-port", type=int, default=5573,
                    help="the drive server's body PUB: joint "
                         "positions + IMU at ~20 Hz and the SONIC policy "
                         "state")
    ap.add_argument("--map-period", type=float, default=0.0,
                    help="min seconds between recorded slam_map frames; "
                         "0 keeps every one the bridge publishes (~2 s)")
    ap.add_argument("--camera-every", type=int, default=3,
                    help="keep every Nth camera frame (10 fps wire -> ~3.3 fps)")
    ap.add_argument("--oak-port", type=int, default=5583,
                    help="the head OAK's PUB: oak_rgb, oak_status")
    ap.add_argument("--oak-depth-port", type=int, default=5585,
                    help="the head OAK's depth PUB (the oak_stereo unit only)")
    ap.add_argument("--oak-pub", default="",
                    help="head OAK RGB endpoint, host:port or tcp://host:port; "
                         "overrides --host/--oak-port for this lane only")
    ap.add_argument("--oak-depth-pub", default="",
                    help="head OAK depth endpoint, host:port or tcp://host:port; "
                         "overrides --host/--oak-depth-port for this lane only")
    ap.add_argument("--oak-every", type=int, default=5,
                    help="keep the head OAK colour frames whose seq is a "
                         "multiple of N (10 Hz wire -> 2 Hz)")
    ap.add_argument("--oak-depth-every", type=int, default=1,
                    help="keep the depth of every N-th RECORDED colour frame "
                         "that carries depth (the unit sends depth with every "
                         "second frame: the defaults give 2 Hz colour, 1 Hz "
                         "depth), so every depth frame in a bag has its colour "
                         "frame, whatever the cadences or the arrival order")
    ap.add_argument("--no-oak-depth", action="store_true",
                    help="skip only the depth lane: it pulls every depth frame "
                         "(~82 Mbps at 1280x800 5 Hz) to keep one in N, which "
                         "is local traffic on the Thor and Wi-Fi from the Mac")
    ap.add_argument("--head-calib", default=None,
                    help="the head camera calibration to record in "
                         f"/session/meta (default {HEAD_CALIB}, read only when "
                         "--host is loopback, i.e. on the robot; '' records "
                         "none)")
    ap.add_argument("--no-mode", action="store_true",
                    help="skip the /session/mode lane (operator family over time)")
    ap.add_argument("--planes", action="store_true",
                    help="also store the plan lane's binary planes (bulky)")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="stop after N seconds (0 = until Ctrl-C)")
    ap.add_argument("--lidar-cal", default="",
                    help="JSON of the deck's live lidar<->camera extrinsic; "
                         "it is editable at runtime, so it belongs to the "
                         "session rather than to the code")
    ap.add_argument("--out", default="bags/flight")
    for lane in ("lidar", "camera", "plan", "drive", "operator", "body", "oak"):
        ap.add_argument(f"--no-{lane}", action="store_true")
    a = ap.parse_args(argv)

    path = Path(f"{a.out}-{time.strftime('%Y%m%d-%H%M%S')}.mcap")
    path.parent.mkdir(parents=True, exist_ok=True)
    mc = Mcap(path)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    ep = f"tcp://{a.host}:{{}}".format
    oak_pub = a.oak_pub or ep(a.oak_port)
    oak_depth_pub = a.oak_depth_pub or ep(a.oak_depth_port)
    oak_pub = oak_pub if "://" in oak_pub else f"tcp://{oak_pub}"
    oak_depth_pub = oak_depth_pub if "://" in oak_depth_pub else f"tcp://{oak_depth_pub}"
    lanes: list[threading.Thread] = []

    def spawn(target, *args) -> None:
        t = threading.Thread(target=target, args=args, daemon=True)
        t.start()
        lanes.append(t)

    stream_route = _route_stream(mc, a.camera_every, a.map_period,
                                 a.oak_every, a.oak_depth_every)
    if not a.no_lidar:
        spawn(_sub_lane, mc, stop, ep(a.lidar_port), stream_route, "lidar")
    if not a.no_camera:
        spawn(_sub_lane, mc, stop, ep(a.camera_port), stream_route, "camera")
    if not a.no_plan:
        spawn(_sub_lane, mc, stop, ep(a.plan_port), _route_plan(mc, a.planes),
              "plan")
    if not a.no_operator:
        spawn(_sub_lane, mc, stop, ep(a.operator_port),
              _route_json_single(mc, "/operator/events"), "operator")
    if not a.no_drive:
        spawn(_drive_lane, mc, stop, ep(a.drive_port), a.drive_hz)
    if not a.no_body:
        spawn(_sub_lane, mc, stop, ep(a.body_port), stream_route, "body")
    if not a.no_oak:
        # the head OAK is on demand (just groot-oak-up), so these
        # are usually quiet lanes. Depth has its own port and its own SUB with
        # a queue of 2: each frame is ~2 MB, and a backlog is memory, not data.
        spawn(_sub_lane, mc, stop, oak_pub, stream_route, "oak")
        if not a.no_oak_depth:
            spawn(_sub_lane, mc, stop, oak_depth_pub, stream_route,
                  "oak_depth", 2)
    # the agent's goto and chain cards: kept in every recording (no flag)
    spawn(_proposal_lane, mc, stop, a.host, 2.0, a.probe_port)
    if not getattr(a, "no_mode", False):
        spawn(_mode_lane, mc, stop, a.host, 10.0)

    mc.write("/recorder/info", "json",
             {"started": True, "host": a.host,
              "oak_pub": None if a.no_oak else oak_pub,
              "oak_depth_pub": None if a.no_oak or a.no_oak_depth else oak_depth_pub,
              "lanes": [t.name for t in lanes]}, time.time_ns())
    mc.write("/session/meta", "json",
             _session_meta(a.host, a.lidar_cal, a.head_calib), time.time_ns())
    print(f"[flight] -> {path}   ctrl-C to stop")
    t0 = time.time()
    try:
        while not stop.is_set():
            stop.wait(5.0)
            el = time.time() - t0
            live = "  ".join(f"{k.split('/')[-1]}:{v}"
                             for k, v in sorted(mc.counts.items()))
            print(f"[flight] {el:5.0f}s  {live}")
            if a.seconds and el >= a.seconds:
                stop.set()
    finally:
        stop.set()
        for t in lanes:
            t.join(timeout=3.0)
        mc.close()
    print(f"[flight] wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    for k, v in sorted(mc.counts.items()):
        print(f"  {k:20s} {v}")
    # Empty flight = every lane silent = probably wrong --host. Say so loudly.
    return 0 if mc.counts else 1


if __name__ == "__main__":
    raise SystemExit(main())
