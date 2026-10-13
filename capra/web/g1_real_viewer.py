"""G1 deck — the live view of the real robot for the coding-agent lane.

Fed by the robot's ZMQ PUB streams: the robot pushes
JPEG RGB + lidar + lowstate JSON continuously (``backends/g1_real/stream/
stream_server.py``), so no raw frames ever cross the wifi link. A background SUB thread
keeps the latest message per topic plus a rolling rate/bandwidth/latency window; the
page (``static/g1_agent_deck.html``, served at ``/`` and ``/agent``) polls ``/api/frame``
and streams ``/mjpeg/rgb360``. The bag replayer is mounted under ``/bags/``.

Latency is clock-offset corrected: the robot has no NTP (no internet) and its clock is
weeks off, so a REQ ping thread periodically re-estimates RTT + offset against the
stream server's REP socket.

Run (with the stack up on the robot, `just groot-up`):
    uv run python -m capra.web.g1_real_viewer --robot-host 192.168.123.166 --port 8092
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import logging
import math
import os
import signal
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import zmq
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel

from capra.nav.map import lidar_obstacles as lo

_STATIC = Path(__file__).parent / "static"

# The minimap renderer lives in capra/web/minimap.py so the bag replayer draws
# the identical picture. Its palette and geometry constants (VIEW_M, the fixed
# range) are NOT re-imported here: nothing in this module reads them, and an
# unused import is just a second place to look when one of them changes.
from capra.web.minimap import render as _minimap_render  # noqa: E402

#: The supervisor's verbs (/api/stack). Which units exist is the supervisor's
#: own allowlist: there is no SONIC unit by construction — see
#: backends/g1_real/stack_supervisor.py for why.
_STACK_ACTIONS = {"ping", "status", "start", "stop", "restart", "tail"}
#: Actions the browser may send to the drive server. STOP-class actions are
#: always safe; motion actions are additionally gated server-side (arm + clamps).
_DRIVE_ACTIONS = {"ping", "get_state", "stop", "halt", "kill", "estop", "arm",
                  "disarm", "sonic_load", "sonic_unload", "sonic_status",
                  "sonic_start", "sonic_stop",
                  # The deck's RELEASE R rides the drive's TOKENLESS
                  # gripper_release (the operator's own one tap). NEVER
                  # 'gripper': that is a jaw MOTION verb (DRIVE_TOKEN_REQUIRED),
                  # and the deck attaches the browser's gate token to every drive
                  # call — listed here, any page could command the jaws around
                  # the card. The facade's nav_gripper card is the only road.
                  "gripper_release"}
#: What the deck may send to the facade's probe endpoint. Deliberately NOT
#: derived from the facade's PROBE_OK: two independent lists means a mistake in
#: either one cannot widen what is reachable, and the facade's is the one that
#: actually holds — it refuses by name even if this process is bypassed.
_PROBE_ACTIONS = {"pixel_proposal", "pixel_proposal_respond",
                  # the facade's read-only get_state — the map pose the deck's
                  # BEV overlay needs; left off this list, the request is
                  # answered 400 here and the overlay draws nothing
                  "get_state"}
def _gate_token() -> str | None:
    """The capability token, if this host holds one. Read per call: the file
    is created by groot-up, which may run after the viewer."""
    from pathlib import Path
    try:
        return Path("~/.capra/gate_token").expanduser().read_text().strip() or None
    except OSError:
        return None


def _record_auth(payload: dict) -> dict | None:
    """None = allowed; dict = the structured refusal."""
    import hmac
    tok = _gate_token()
    if not tok:
        return None                      # no token on this host: gating off
    supplied = str(payload.get("token") or "")
    if supplied and hmac.compare_digest(supplied, tok):
        return None
    return {"status": "error", "error": "auth",
            "message": "stopping the recorder needs the gate token — the "
                       "scorer's tape is not the agent's to end"}


#: What the deck may send to the facade's nav-write endpoint: a card's GO
#: (nav_leg, or nav_campaign_go for a walk leg) and the composite stop
#: (nav_halt). The viewer stays a pure relay — the token rides in params from
#: the browser's sessionStorage; nothing stored here.
_NAV_ACTIONS = frozenset({"nav_leg", "nav_campaign_go", "nav_halt"})
_JPEG_Q = 80
_WINDOW_S = 5.0
#: Identifies THIS process. MJPEG in an <img> does not reconnect when the
#: server restarts — the element simply freezes on its last frame, which
#: reads as "my changes stopped having an effect" rather than as an error.
#: Pages compare this against the value they booted with and re-attach.
_BOOT_ID = time.time()

# --- lidar calibration --------------------------------------------------------
#
# Seeded FROM the shared dataclasses rather than re-typed. A default table of
# its own drifts from them, and then the BEV selects obstacles in a sensor-
# referenced frame while the facade's vln_traj_check uses a floor-referenced
# one -- the operator and the veto disagreeing about which points are
# obstacles, which is the exact drift capra.nav.map.lidar_obstacles exists to stop.
#
# Values are floats because this dict is POSTed as JSON and mirrored back into
# frozen dataclasses by _extr()/_params(); booleans ride as 0.0/1.0.
log = logging.getLogger(__name__)

LIDAR_CAL: dict[str, float] = {
    **{k: float(v) for k, v in asdict(lo.LidarExtrinsic()).items()},
    **{k: float(v) for k, v in asdict(lo.ObstacleParams()).items()},
    #: 1 = de-rotate by the body's own rpy (rt/odommodestate) before lifting to
    #: the floor. Display-side only; the facade always levels.
    "level": 1.0,
    #: Drawn as the BEV lane. Display only: the checker sizes its lane from
    #: capra.nav.map.footprint.AGENT_RADIUS_M, not from this key.
    "agent_radius": 0.35,
}
#: Rebuild a subscriber that has delivered nothing for this long. See the note
#: in StreamTap._sub_loop: a robot reboot can leave the deck's subscribers
#: silent for good, with every panel serving its last frame at a climbing age.
SUB_REBUILD_AFTER_S = 3.0

_BAND_COLOR = (248, 81, 73)      # obstacle band  — red
_CTX_COLOR = (88, 96, 105)       # out of band    — grey


def _extr(frame: str = "flu") -> lo.LidarExtrinsic:
    """Live knobs -> the shared extrinsic.

    ``flip_y`` is DERIVED from the publisher's declared frame, exactly as
    nav_facade.vln_traj_check does it. Read off a manual knob instead, it would
    let the deck and the checker disagree about handedness whenever the feed
    runs with --no-flip-y -- a silent left/right mirror between the picture an
    operator approves and the geometry that judges it.
    """
    return lo.LidarExtrinsic(
        roll_deg=LIDAR_CAL["roll_deg"], pitch_deg=LIDAR_CAL["pitch_deg"],
        yaw_deg=LIDAR_CAL["yaw_deg"], tx=LIDAR_CAL["tx"], ty=LIDAR_CAL["ty"],
        tz=LIDAR_CAL["tz"], flip_y=(frame != "flu"))


def _params() -> lo.ObstacleParams:
    return lo.ObstacleParams(
        band_lo=LIDAR_CAL["band_lo"], band_hi=LIDAR_CAL["band_hi"],
        # .get: the deck's live-editable dict may have been saved to disk by an
        # older build that predates the slope; a missing key means "default",
        # not "flat" — the whole point of the slope is that it is the default.
        band_lo_slope=LIDAR_CAL.get("band_lo_slope",
                                    lo.ObstacleParams().band_lo_slope),
        max_range=LIDAR_CAL["max_range"], self_radius=LIDAR_CAL["self_radius"],
        voxel_m=LIDAR_CAL["voxel_m"], min_pts=int(LIDAR_CAL["min_pts"]))


def _lidar_to_body(pts: np.ndarray, rpy: list | None) -> np.ndarray:
    """Thin shim over capra.nav.map.lidar_obstacles so the panel and the checker
    cannot drift apart. All the frame reasoning lives there."""
    return lo.lidar_to_body(pts, _extr(), rpy,
                            level=LIDAR_CAL.get("level", 0.0) >= 0.5)


def _lidar_points(lidar: list[tuple[dict, bytes]]):
    """Batches -> (body xyz with self-hits removed, rpy, checker-true cloud).

    Self-hits are dropped for the DISPLAY too: they are not obstacles, and a
    panel that paints the robot's own shins red teaches an operator to ignore
    red. The returned ObstacleCloud is what check_trajectory would actually be
    handed — its counts ride in the meta so an empty lane can be told apart
    from a dead sensor.
    """
    params = _params()
    bodies, n_raw, n_self, rpy = [], 0, 0, None
    for meta, payload in lidar:
        pts = np.frombuffer(payload, dtype=np.float32).reshape(-1, 4)
        rpy = meta.get("rpy") or meta.get("lidar_imu", {}).get("rpy")
        keep = ~lo.self_mask(pts, params)
        n_raw += len(pts)
        n_self += int((~keep).sum())
        # Each sweep has its own attitude and frame declaration. Applying the
        # newest attitude to the whole ring smears a swaying robot's floor.
        bodies.append(lo.lidar_to_body(
            pts[keep], _extr(meta.get("frame", "flu")), rpy,
            level=LIDAR_CAL.get("level", 0.0) >= 0.5))
    body = np.concatenate(bodies) if bodies else np.empty((0, 3))
    # The same transformed points feed the picture and the obstacle counts.
    cloud = lo.obstacle_cloud_from_body(body, params, n_raw=n_raw, n_self=n_self)
    return body, (rpy or []), cloud


def _jpeg_bytes(arr: np.ndarray, quality: int = _JPEG_Q) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _jpeg_uri(arr: np.ndarray) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(_jpeg_bytes(arr)).decode()


#: Beyond this the head camera's picture is not the scene now. The same
#: number as capra.device.head_view.OAK_STALE_S, the age past which head_look
#: refuses a live frame — a test holds the two together.
OAK_FRAME_STALE_S = 2.0
#: A live oak_rgb frame is judged by its CAPTURE age on the ROBOT's clock: a ping loop measures
#: this host's offset to that clock, so age = now + offset - t_cap counts every delay — the
#: unit's own, the transport's and the SUB queue's. Receipt age would read a frame captured 9 s
#: ago but delivered just now as live, and (t_pub - t_cap) + receipt age misses a delayed
#: delivery. The clock pinged is the head OAK unit's own REP:5584 (_OakClock, --oak-rep): it is
#: up whenever the head camera is, where the stream server's:5560 (StreamTap's ping) is absent
#: in the SLAM topology groot-up runs. Without a recent ping (rtt None, or over
#: OAK_CLOCK_RTT_MAX_S) the clock is unverified and no frame is live.
OAK_CLOCK_RTT_MAX_S = 0.5
OAK_CLOCK_PERIOD_S = 5.0
OAK_POSE_TOL_S = 0.15   # body samples this close to the capture describe the frame's pose
OAK_POSE_WAIST_RAD = 0.01   # the deck's gates: the pose must be STILL across the window
OAK_POSE_TURN_DEG = 1.0
BODY_RING = 60          # 3 s of the body wire at 20 Hz
HEAD_CALIB_PATH = "~/.capra/head_oak_calib.json"   # the device server's default (DeviceConfig)


class _OakClock:
    """This host's offset to the head OAK unit's clock (its REP :5584 answers `ping` with
    t_server): rtt_ms and offset_s as StreamTap's ping loop gives them for the stream server, or
    rtt_ms None while the unit does not answer. Pinged every OAK_CLOCK_PERIOD_S."""

    def __init__(self, addr: str) -> None:
        self.addr = addr if "://" in addr else f"tcp://{addr}"
        self.rtt_ms: float | None = None
        self.offset_s: float = 0.0
        self.t_ok: float | None = None
        threading.Thread(target=self._loop, daemon=True).start()

    def ping(self, n: int = 5) -> None:
        ctx = zmq.Context.instance()
        req = ctx.socket(zmq.REQ)
        req.setsockopt(zmq.RCVTIMEO, 1000)
        req.setsockopt(zmq.LINGER, 0)
        req.connect(self.addr)
        rtts, offsets = [], []
        try:
            for _ in range(n):
                t0 = time.time()
                req.send_json({"action": "ping", "t_client": t0})
                rep = req.recv_json()
                t1 = time.time()
                rtts.append(t1 - t0)
                offsets.append(float(rep["t_server"]) - (t0 + t1) / 2)
            self.rtt_ms = statistics.median(rtts) * 1e3
            self.offset_s = statistics.median(offsets)
            self.t_ok = time.time()
        except Exception:  # noqa: BLE001 — the unit is down: no clock until it answers
            self.rtt_ms = None
        finally:
            req.close(linger=0)

    def _loop(self) -> None:
        while True:
            self.ping()
            time.sleep(OAK_CLOCK_PERIOD_S)


class _BodyRing:
    """The body wire's last BODY_RING samples (:5573, topic 'state'), on a SUB of its own: the
    stream server publishes a 'state' topic of another schema (joints, quat, accel), and merging
    :5573 into the deck's tap would overwrite it."""

    def __init__(self, addr: str) -> None:
        self.addr = addr if "://" in addr else f"tcp://{addr}"
        self._ring: deque[dict] = deque(maxlen=BODY_RING)
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def samples(self) -> list[dict]:
        with self._lock:
            return list(self._ring)

    def offer(self, meta: dict) -> None:
        with self._lock:
            self._ring.append(meta)

    def _loop(self) -> None:
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.RCVTIMEO, 1000)
        sub.setsockopt(zmq.LINGER, 0)
        sub.subscribe(b"state")
        sub.connect(self.addr)
        while True:
            try:
                parts = sub.recv_multipart()
            except zmq.Again:
                continue
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
                continue
            try:
                meta = json.loads(parts[1]) if len(parts) > 1 else None
            except ValueError:
                continue
            if isinstance(meta, dict):
                self.offer(meta)


def _oak_capture_age(meta: dict, tap) -> tuple[float | None, str]:
    """(seconds since the frame was captured, "") on the robot's clock, or (None, why): no finite
    t_cap, or no verified clock offset to the robot (`tap` is the clock: an _OakClock, or a tap
    with rtt_ms / offset_s)."""
    rtt = getattr(tap, "rtt_ms", None)
    if rtt is None or rtt > OAK_CLOCK_RTT_MAX_S * 1e3:
        return None, "clock unverified"
    try:
        t_cap = float(meta.get("t_cap"))
    except (TypeError, ValueError, AttributeError):
        return None, "no capture time"
    if not math.isfinite(t_cap):
        return None, "no capture time"
    return time.time() + float(getattr(tap, "offset_s", 0.0) or 0.0) - t_cap, ""


def _quat_angle_deg(a, b) -> float:
    la, lb = math.sqrt(sum(x * x for x in a)) or 1.0, math.sqrt(sum(x * x for x in b)) or 1.0
    d = abs(sum(x * y for x, y in zip(a, b))) / (la * lb)
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def _oak_pose_headers(ring, t_cap) -> dict[str, str]:
    """X-Oak-Waist / X-Oak-Quat: the body's pose AT the capture, from the body samples within
    OAK_POSE_TOL_S of it (the viewer keeps BODY_RING of them). The nearest sample gives the pose,
    and only while every sample in that window agrees with it within the deck's own gates: a body
    that moved through the capture (a waist turn, then back) has no one pose, and the newest
    sample alone would certify the wrong one. Nothing means the deck draws no jaws ("pose
    unverified")."""
    if t_cap is None:
        return {}
    near = []
    for state in ring or ():
        if not isinstance(state, dict):
            continue
        try:
            t = float(state.get("t"))
            q = [float(x) for x in state.get("q") or []]
            quat = [float(x) for x in state.get("quat_wxyz") or []]
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t) or abs(t - float(t_cap)) > OAK_POSE_TOL_S or len(q) != 29:
            continue
        if len(quat) != 4 or not all(math.isfinite(x) for x in quat):
            quat = None
        near.append((abs(t - float(t_cap)), q[12:15], quat))
    if not near:
        return {}
    near.sort(key=lambda s: s[0])
    _, waist, quat = near[0]
    for _, w2, q2 in near[1:]:
        if max(abs(a - b) for a, b in zip(waist, w2)) > OAK_POSE_WAIST_RAD:
            return {}
        if quat is not None and q2 is not None and _quat_angle_deg(quat, q2) > OAK_POSE_TURN_DEG:
            return {}
    out = {"X-Oak-Waist": ",".join(f"{x:.4f}" for x in waist)}   # yaw, roll, pitch
    if quat is not None:
        out["X-Oak-Quat"] = ",".join(f"{x:.5f}" for x in quat)
    return out


def _head_calib_for(meta: dict, path: str = HEAD_CALIB_PATH) -> tuple[str, str]:
    """(the installed calibration's id, "") when it was solved in THIS frame's image (the device
    server's own check, head_oak_calib.calib_matches: device, size, K, dist, geometry, the frame's
    own transformation), else ("", why). The id alone says nothing about the frame: the same file
    over another camera's frame would pass. "" on the Mac deck, which cannot read the robot's
    file: it never draws the jaws."""
    try:
        from capra.sensors.head_oak_calib import calib_matches, load_head_calib
    except Exception as exc:  # noqa: BLE001 — a viewer without the sensors package
        return "", f"no calibration loader ({type(exc).__name__})"
    calib, why = load_head_calib(str(Path(path).expanduser()))
    if calib is None:
        return "", why
    why = calib_matches(calib, meta)
    return ("", why) if why else (str(calib.calib_id), "")
#: The deck's HEAD CAM pane is 320x200 and polls once a second, over the network
#: when the deck runs on the Mac: half the 1280x800 frame is plenty.
OAK_SNAPSHOT_WH = (640, 400)


def _oak_snapshot(jpeg: bytes, quality: int = _JPEG_Q) -> bytes | None:
    """A 640x400 copy of a head-camera JPEG, or None for a frame PIL cannot read.

    ``draft`` scales in the JPEG decoder's DCT (a 1280x800 frame decodes straight
    to 640x400, a quarter of the pixels), so the 1 Hz poll costs a small decode,
    not a full one. Anything that still exceeds the box — a larger sensor mode —
    is shrunk keeping its aspect; a smaller one passes through at its size.
    """
    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            im.draft("RGB", OAK_SNAPSHOT_WH)
            rgb = im.convert("RGB")
        rgb.thumbnail(OAK_SNAPSHOT_WH)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
    except Exception:  # noqa: BLE001 — a torn frame shows as waiting, not a 500
        return None


def merge_plan_view(live, dec):
    """The panel's two layers as one meta: LIVE map fields + LATEST verdict.

    Both the renderer and /api/frame need exactly this; built twice, the two
    drift — the image draws a guard marker while the caption reports
    `guard: None`, because the guard rides live frames and the trajectories
    come from the decision. One helper, one truth.

    Returns (meta, planes).
    """
    base = (live[0] if live else {})
    planes = (live[1] if live else b"")
    out = dict(base)
    if dec is not None:
        dm = dec[0]
        for k in ("original", "repaired", "enforced", "decision", "repair",
                  "clearance_m", "safe_prefix_len", "grid_source"):
            v = dm.get(k)
            if v is not None:
                out[k] = v
        out["decision_age_s"] = round(max(0.0, time.time() - (dm.get("t") or 0)), 1)
        if not live:
            planes = dec[1]
            out.setdefault("grid_n", dm.get("grid_n"))
    return out, planes


class DecisionLog:
    """The last N safety-plan DECISIONS, kept so they can be looked at.

    WHY THIS EXISTS. The plan panel carries two things with opposite
    requirements: live geometry, where the latest frame wins and the rest are
    dropped, and decisions, which are discrete events an operator needs to
    READ. Streamed down one channel, every verdict is overwritten by the next
    10 Hz live frame — a probe result flashes and is gone.

    A decision is a record, not a frame: it is latched here, and the panel
    draws the newest one over the live map.
    """

    def __init__(self, keep: int = 20) -> None:
        self._items: collections.deque = collections.deque(maxlen=keep)
        self._lock = threading.Lock()

    def offer(self, meta: dict, payload: bytes) -> None:
        """Called for every plan message; keeps only decisions."""
        if meta.get("kind") == "live":
            return
        with self._lock:
            self._items.append((meta, payload))

    def newest(self):
        """(meta, payload) of the most recent decision, or None.

        There is no selection. The panel always shows the LATEST verdict over
        a LIVE map, which is what an operator wants in probe mode and under
        execution alike; with the decision latched apart from the live frames
        there is nothing to pin or to step through.
        """
        with self._lock:
            return self._items[-1] if self._items else None


class StreamTap:
    """SUB to the robot's sensor stream; hold latest per topic + rolling stats."""

    def __init__(self, host: str, pub_port: int, rep_port: int,
                 extra_pubs: tuple[str, ...] = ()) -> None:
        self._latest: dict[str, tuple[dict, bytes]] = {}
        #: Latched decisions. Set by the app after construction.
        self.decisions: DecisionLog | None = None
        #: topic -> wall time of its newest frame. A panel cannot tell "no data
        #: yet" from "data that stopped" without this, and those need opposite
        #: reactions from an operator.
        self._arrival: dict[str, float] = {}
        self._events: deque[tuple[float, str, int, float | None]] = deque(maxlen=4096)
        self.lidar_batches: deque[tuple[dict, bytes]] = deque(maxlen=6)
        self._lock = threading.Lock()
        self.rtt_ms: float | None = None
        self.offset_s: float = 0.0
        self._host, self._pub_port, self._rep_port = host, pub_port, rep_port
        # Extra PUB endpoints merge into the same SUB — the lidar arrives
        # from its own process (the lidar unit: backends/g1_real/stream/stream_server.py --lidar),
        # because cyclonedds only exists in the gr00t venv on the Thor and the
        # cloud consumer must stay off any thread that also serves motion.
        self._extra_pubs = tuple(extra_pubs)
        threading.Thread(target=self._sub_loop, daemon=True).start()
        threading.Thread(target=self._ping_loop, daemon=True).start()

    def _new_sub(self, ctx):
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.RCVTIMEO, 1000)
        sub.setsockopt(zmq.LINGER, 0)
        sub.subscribe(b"")
        sub.connect(f"tcp://{self._host}:{self._pub_port}")
        for ep in self._extra_pubs:
            sub.connect(ep if "://" in ep else f"tcp://{ep}")
        return sub

    def _sub_loop(self) -> None:
        ctx = zmq.Context.instance()
        sub = self._new_sub(ctx)
        bad = 0
        last_rx = time.time()
        rebuilds = 0
        while True:
            # REBUILD A SUBSCRIBER THAT HAS GONE SILENT. ZMQ reconnects a
            # dropped TCP peer on its own, but "the host vanished entirely and
            # came back" is not reliably that event: after a robot reboot this
            # socket can deliver no frame ever again — while /api/frame goes on
            # serving the last one with a steadily climbing age, so the deck
            # looks alive and is not. Without this rebuild only restarting the
            # viewer by hand cures it.
            #
            # Rebuilding is cheap and turns an unrecoverable state into an
            # outage of a few seconds. On a genuinely idle stack this rebuilds
            # every SUB_REBUILD_AFTER_S, which costs nothing: a SUB socket is
            # not a scarce resource, and silence is exactly when there is no
            # work to do anyway.
            if time.time() - last_rx > SUB_REBUILD_AFTER_S:
                rebuilds += 1
                if rebuilds in (1, 10, 100) or rebuilds % 100 == 0:
                    log.warning("sub loop: silent for %.0f s, rebuilding "
                                "(rebuild #%d)", SUB_REBUILD_AFTER_S, rebuilds)
                try:
                    sub.close(linger=0)
                except Exception:                 # noqa: BLE001
                    pass
                sub = self._new_sub(ctx)
                last_rx = time.time()
            try:
                topic_b, meta_b, payload = sub.recv_multipart()
            except zmq.Again:
                continue
            except Exception:                     # noqa: BLE001
                # THIS LOOP MUST NOT DIE. The 3-tuple unpack and the json.loads
                # both raise on a malformed frame, and the thread is the only
                # writer of self._latest. If it dies, every panel keeps serving
                # its LAST frame forever: a BEV hours old, at full confidence,
                # with no staleness anywhere in the payload. An operator
                # approving chunks off that picture is approving against
                # obstacles that have moved.
                bad += 1
                if bad in (1, 10, 100) or bad % 1000 == 0:
                    log.warning("sub loop: %d bad frame(s)", bad, exc_info=True)
                continue
            last_rx = time.time()
            try:
                t_recv = last_rx
                topic, meta = topic_b.decode(), json.loads(meta_b)
                t_sent = meta.get("t") or meta.get("t_pub")
                lat = (t_recv - (t_sent - self.offset_s)) if t_sent else None
                with self._lock:
                    self._latest[topic] = (meta, payload)
                    self._arrival[topic] = t_recv
                    if topic == "plan" and self.decisions is not None:
                        self.decisions.offer(meta, payload)
                    if topic == "lidar":
                        self.lidar_batches.append((meta, payload))
                    self._events.append(
                        (t_recv, topic, len(payload) + len(meta_b), lat))
            except Exception:                     # noqa: BLE001
                bad += 1
                if bad in (1, 10, 100) or bad % 1000 == 0:
                    log.warning("sub loop: %d bad frame(s)", bad, exc_info=True)

    def ages(self) -> dict[str, float]:
        """Seconds since each topic last delivered."""
        now = time.time()
        with self._lock:
            return {t: round(now - a, 2) for t, a in self._arrival.items()}

    def _ping_loop(self) -> None:
        ctx = zmq.Context.instance()
        while True:
            req = ctx.socket(zmq.REQ)
            req.setsockopt(zmq.RCVTIMEO, 2000)
            req.setsockopt(zmq.LINGER, 0)
            req.connect(f"tcp://{self._host}:{self._rep_port}")
            rtts, offsets = [], []
            try:
                for _ in range(5):
                    t0 = time.time()
                    req.send_json({"action": "ping", "t_client": t0})
                    rep = req.recv_json()
                    t1 = time.time()
                    rtts.append(t1 - t0)
                    offsets.append(rep["t_server"] - (t0 + t1) / 2)
                self.rtt_ms = statistics.median(rtts) * 1e3
                self.offset_s = statistics.median(offsets)
            except Exception:  # noqa: BLE001 — robot side down; retry next round
                self.rtt_ms = None
            finally:
                req.close(linger=0)
            time.sleep(15)

    def get_latest(self, topic: str) -> tuple[dict, bytes] | None:
        with self._lock:
            return self._latest.get(topic)

    def snapshot(self) -> tuple[dict[str, tuple[dict, bytes]], list, dict]:
        now = time.time()
        with self._lock:
            latest = dict(self._latest)
            lidar = list(self.lidar_batches)
            events = [e for e in self._events if now - e[0] <= _WINDOW_S]
        stats: dict[str, dict] = {}
        for topic in {e[1] for e in events}:
            ev = [e for e in events if e[1] == topic]
            lats = [e[3] for e in ev if e[3] is not None]
            stats[topic] = {
                "hz": round(len(ev) / _WINDOW_S, 2),
                "mbps": round(sum(e[2] for e in ev) * 8 / _WINDOW_S / 1e6, 2),
                "lat_ms": round(statistics.median(lats) * 1e3, 1) if lats else None,
            }
        stats["rtt_ms"] = round(self.rtt_ms, 1) if self.rtt_ms is not None else None
        return latest, lidar, stats


_BEV_PX, _BEV_RANGE_M = 480, 8.0
_BEV_Z_MIN, _BEV_Z_MAX = -0.5, 2.0


#: Beyond this the BEV is not a picture of now. The lidar publishes ~10 Hz, so
#: a second of silence is already dozens of missed sweeps.
BEV_STALE_S = 1.5


def _render_bev(pts: np.ndarray, age_s: float | None = None) -> tuple[str, int]:
    """Top-down render of body-frame points (x fwd = up, y left = left).

    Coloured by the CHECKER's question, not by height-as-rainbow: red = inside
    the obstacle band and inside max_range, i.e. a point that would veto a
    segment; grey = seen but out of band (ceiling, or below the band). The lane
    drawn ahead is 2*agent_radius wide, so "would a straight chunk clear?" is
    answerable by eye.
    """
    from PIL import ImageDraw

    img = np.zeros((_BEV_PX, _BEV_PX, 3), dtype=np.uint8)
    img[:, :] = (13, 17, 23)  # match page background
    s = _BEV_PX / (2 * _BEV_RANGE_M)
    c = _BEV_PX // 2
    ra, mr = LIDAR_CAL["agent_radius"], LIDAR_CAL["max_range"]

    rows = (c - pts[:, 0] * s).astype(int)      # +x fwd -> up
    cols = (c - pts[:, 1] * s).astype(int)      # +y left -> left
    keep = (rows >= 0) & (rows < _BEV_PX) & (cols >= 0) & (cols < _BEV_PX)
    rows, cols, kept = rows[keep], cols[keep], pts[keep]
    band = lo.band_mask(kept, _params())
    # Draw out-of-band first so a red return is never hidden by grey context.
    for sel, col in ((~band, _CTX_COLOR), (band, _BAND_COLOR)):
        if sel.any():
            img[rows[sel], cols[sel]] = np.array(col, np.uint8)

    pil = Image.fromarray(img, "RGB")
    d = ImageDraw.Draw(pil)
    dim, mid, grn = (38, 46, 56), (90, 104, 122), (63, 185, 80)

    for ring_m in (2, 4, 6, 8):
        r = ring_m * s
        d.ellipse([c - r, c - r, c + r, c + r], outline=dim)
        d.text((c + r * 0.70 - 8, c - r * 0.70 - 6), f"{ring_m}m", fill=mid)

    # The lane a straight chunk would sweep: 2*agent_radius out to max_range.
    lane, top = ra * s, c - mr * s
    for dx in (-lane, lane):
        d.line([c + dx, top, c + dx, c], fill=(56, 139, 253))
    d.line([c - lane, top, c + lane, top], fill=(56, 139, 253))
    d.text((c + lane + 4, top + 2), f"lane {2*ra:.2f}m / {mr:.1f}m", fill=(56, 139, 253))

    # Robot: a triangle, because a cross has no handedness and this panel's
    # whole job is telling left from right.
    d.polygon([(c, c - 13), (c - 8, c + 8), (c + 8, c + 8)], fill=grn)

    # Orientation labels. FWD/BACK/L/R in the ROBOT's frame — the BEV rotates
    # with the robot, so "up" is never north, and an observer facing the robot
    # has their left on the robot's right.
    d.text((c - 12, 6), "FWD", fill=grn)
    d.text((c - 14, _BEV_PX - 16), "BACK", fill=mid)
    d.text((6, c - 6), "L", fill=mid)
    d.text((_BEV_PX - 14, c - 6), "R", fill=mid)
    d.text((22, c + 6), "(robot's own left)", fill=dim)

    blo, bhi = LIDAR_CAL["band_lo"], LIDAR_CAL["band_hi"]
    slope = LIDAR_CAL.get("band_lo_slope", 0.0)
    # The legend states the band the checker ACTUALLY applies. With a sloped
    # floor, "0.30-1.70 m" would be the truth at zero range only — and the
    # legend is what an operator reads to decide whether a red point is real.
    lo_txt = (f"{blo:.2f}+{slope:.2f}/m" if slope else f"{blo:.2f}")
    d.rectangle([8, 8, 16, 16], fill=_BAND_COLOR)
    d.text((22, 8), f"obstacle  {lo_txt}-{bhi:.2f} m up, <{mr:.1f} m", fill=mid)
    d.rectangle([8, 22, 16, 30], fill=_CTX_COLOR)
    d.text((22, 22), "seen, out of band", fill=mid)

    # STALE BANNER. This panel is the operator's evidence when approving a
    # chunk, so "old" has to be louder than "empty" — a confident drawing of
    # where obstacles USED TO BE is worse than no drawing at all. Drawn over
    # everything, last, and deliberately ugly.
    if age_s is not None and age_s > BEV_STALE_S:
        d.rectangle([0, c - 26, _BEV_PX, c + 26], fill=(60, 12, 12))
        d.text((c - 96, c - 16), f"STALE — {age_s:.0f}s OLD", fill=(248, 81, 73))
        d.text((c - 96, c + 2), "not a picture of now; do not approve on this",
               fill=(248, 140, 130))
    return _jpeg_uri(np.asarray(pil)), int(band.sum())


# --- plan panel: the grid, and the three trajectories over it ----------------
#
# WHY THE GRID ARRIVES OVER THE WIRE instead of being rebuilt here. This panel's
# only job is showing what the checker decided and why. A grid rebuilt viewer-
# side from a slightly later cloud would agree with the verdict almost always --
# and disagree precisely when something moved, which is the one moment an
# operator is looking at it. So the facade ships the exact bytes it judged.
# NOT raised to 960 for retina, though the panel is displayed at 2x and is
# blurry because of it. Every label here is drawn with PIL's DEFAULT BITMAP
# font, which cannot scale — doubling the canvas leaves the text at the same
# pixel size, i.e. visually half as large. Fixing that means shipping a
# truetype font and scaling ~20 hardcoded layout constants. A browser-side
# Canvas2D renderer gets DPI, anti-aliasing and text for free, and the wire
# format already carries everything it needs.
_PLAN_PX = 480
# The three TRAJECTORY colours below are SEMANTIC — amber/cyan/green each mean
# something. So the terrain must not use them, or the map competes with the
# lines it is supposed to sit behind. Everything here is therefore neutral, and
# the height ramp (in _render_plan) is a cool monochrome for the same reason.

_HEIGHT_STOPS = ((52, 64, 102), (124, 150, 190), (232, 240, 250))


def _height_rgb(t: float) -> tuple[int, int, int]:
    """Height ramp at t in [0,1]. The map and the legend MUST share this —
    a legend with its own copy of the gradient silently starts lying the
    first time the scheme changes."""
    seg = min(max(t, 0.0), 1.0) * 2.0
    i = 0 if seg < 1.0 else 1
    f = seg - i
    a, b = _HEIGHT_STOPS[i], _HEIGHT_STOPS[i + 1]
    return tuple(int(round(a[k] * (1 - f) + b[k] * f)) for k in range(3))

_GRID_COLOR = {0: (16, 23, 32),      # FREE     — near-panel, recedes
               1: (248, 81, 73),     # OCCUPIED — red; only when NO height plane
               2: (33, 30, 38)}      # UNSEEN   — dark neutral: a hue (a brown)
                                     # over a third of the frame reads as
                                     # terrain rather than as absence of data.
#: original = what was requested; repaired = what the optimiser found;
#: enforced = what was actually sent to the drive server. When all three
#: coincide the chunk was clear and only one line is visible.
_TRAJ_COLOR = {"original": (245, 159, 0),    # amber   — the request
               "repaired": (56, 189, 248),   # cyan    — the optimiser's answer
               "enforced": (63, 185, 80),    # green   — what actually moved
               # magenta — where the in-flight guard WOULD go instead. A
               # verdict of "I would go around" is only half an answer without
               # it, so the detour is computed live and drawn.
               "reroute": (219, 112, 219)}


def _render_plan(meta: dict, grid_b: bytes) -> str:
    """Occupancy grid + requested / repaired / enforced trajectories."""
    from PIL import ImageDraw

    n = int(meta.get("grid_n") or 0)
    half = float(meta.get("grid_half") or 3.5)
    img = np.zeros((_PLAN_PX, _PLAN_PX, 3), np.uint8)
    img[:, :] = (13, 17, 23)

    if n and len(grid_b) >= n * n:
        state = np.frombuffer(grid_b[:n * n], np.uint8).reshape(n, n)
        # occupancy._ij maps x -> i and y -> j, so `state` already has rows = x
        # and cols = y. Two flips put +x at the top and +y on the left, matching
        # the BEV so the panels read the same way.
        #
        # NO TRANSPOSE. A transpose here swaps x and y for the GRID ONLY —
        # the trajectories are drawn from the same numbers by px() and stay
        # correct, so the picture shows a clear path ploughing through
        # obstacles while the verdict says CLEAR. Nothing about that looks
        # like an indexing bug; it looks like the checker is wrong.
        rgb = np.zeros((n, n, 3), np.uint8)
        for k, col in _GRID_COLOR.items():
            rgb[state == k] = col
        pic = rgb                      # replaced by the height path when present

        # HEIGHT MAP. The facade appends a second n*n plane of per-cell max
        # obstacle height in centimetres when it has one. Occupancy alone is
        # binary — a 0.4 m box and a 1.7 m wall are the same red smear — and the
        # difference is exactly what an operator wants when deciding whether a
        # chunk is survivable.
        #
        # It is a DISPLAY channel, not a verdict: the checker treats everything
        # inside the band identically, so the ramp must not read as "safer here".
        # Hence one hue family getting brighter and warmer with height, rather
        # than a green-to-red scale that would imply grading.
        if len(grid_b) >= 2 * n * n:
            hcm = np.frombuffer(grid_b[n * n:2 * n * n], np.uint8).reshape(n, n)

            # POOL to coarser cells first. 0.05 m cells at this zoom render as
            # speckle rather than terrain — single returns become lone pixels
            # and a wall becomes a dotted line. MAX-pooling 2x2 (-> 0.10 m)
            # merges them into surfaces and keeps the TALLEST return per cell,
            # which is the conservative direction for a height display.
            #
            # It dilates obstacles by up to one pooled cell. That is fine HERE
            # and only here: this layer is display, the checker used `state`,
            # and erring toward "looks bigger" cannot make a hazard look safe.
            P = 2
            m0 = (n // P) * P
            pooled = hcm[:m0, :m0].reshape(m0 // P, P, m0 // P, P).max(axis=(1, 3))

            # MEMORY AGE, third plane, deciseconds. Most near-field low
            # obstacles on this robot are REMEMBERED rather than currently
            # seen — the Mid-360's -52..+13 deg cone loses them on approach
            # (docs/G1_PLANNER.md §3) — so a panel that cannot distinguish the
            # two lets a ghost from odometry drift look exactly like a wall.
            # MIN-pooled, not max: within a pooled cell the freshest evidence
            # is the honest claim about whether anything is still there.
            aged = None
            if len(grid_b) >= 3 * n * n:
                ads = np.frombuffer(grid_b[2 * n * n:3 * n * n],
                                    np.uint8).reshape(n, n)
                seen = np.where(ads > 0, ads, 255)
                aged = seen[:m0, :m0].reshape(m0 // P, P, m0 // P, P).min(axis=(1, 3))

            hf = pooled.astype(np.float32)
            occ = hf > 0
            if occ.any():
                # Smooth only WITHIN the obstacle set: a plain blur would drag
                # height out into free space and paint terrain where the lidar
                # saw nothing. Normalising by the blurred mask keeps the values
                # honest at the edges.
                k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16.0

                def _conv(a):
                    pad = np.pad(a, 1, mode="edge")
                    out = np.zeros_like(a)
                    for dy in range(3):
                        for dx in range(3):
                            out += k[dy, dx] * pad[dy:dy + a.shape[0],
                                                   dx:dx + a.shape[1]]
                    return out

                w = _conv(occ.astype(np.float32))
                hs = np.where(w > 1e-3, _conv(hf) / np.maximum(w, 1e-3), hf)

                lo, hi = 30.0, 170.0            # band_lo..band_hi in cm
                t = np.clip((hs - lo) / (hi - lo), 0, 1)
                # COOL MONOCHROME, three stops: indigo -> steel -> ice.
                # Monotonic in luminance so height reads at a glance, and it
                # deliberately avoids amber/cyan/green, which are the
                # trajectory colours — a teal->amber ramp puts the terrain
                # in the same hues as the lines drawn on top of it.
                stops = np.array(_HEIGHT_STOPS, np.float32)
                seg = np.clip(t * 2.0, 0, 2)
                i0 = np.clip(np.floor(seg).astype(int), 0, 1)
                fr = (seg - i0)[..., None]
                ramp = stops[i0] * (1 - fr) + stops[i0 + 1] * fr
                gy, gx = np.gradient(t)
                shade = np.clip(1.0 + 1.6 * (gx - gy), 0.55, 1.5)[..., None]
                col = ramp * shade

                # DIM with age, rather than desaturate toward grey. Two
                # reasons: indoor scenes sit at the TOP of the height ramp
                # (walls at ~1.7 m), whose colour is already near-achromatic
                # — so desaturation has nothing to remove and the channel is
                # invisible exactly where it matters. And this panel already
                # spends grey on UNKNOWN ("grey = UNSEEN" in the legend), so a
                # second grey would collide with an existing meaning.
                # Luminance is monotonic everywhere on the ramp and unused.
                if aged is not None:
                    a = np.clip((aged.astype(np.float32) / 10.0 - 0.5) / 2.5, 0, 1)
                    col = col * (1.0 - 0.62 * a[..., None])
                col = np.clip(col, 0, 255).astype(np.uint8)

                # Upsample COLOUR bilinearly (smooth gradients) but the MASK
                # with NEAREST, so the footprint keeps its cell edges instead of
                # feathering into a halo that suggests obstacles where there are
                # none.
                sz = (_PLAN_PX, _PLAN_PX)
                cimg = np.asarray(Image.fromarray(col, "RGB").resize(sz, Image.BILINEAR))
                mimg = np.asarray(Image.fromarray((occ * 255).astype(np.uint8), "L")
                                  .resize(sz, Image.NEAREST)) > 127
                base = np.asarray(Image.fromarray(
                    np.flip(np.flip(rgb, 0), 1), "RGB").resize(sz, Image.NEAREST)).copy()
                cimg = np.flip(np.flip(cimg, 0), 1)
                mimg = np.flip(np.flip(mimg, 0), 1)
                base[mimg] = cimg[mimg]
                img = base
                pic = None

        if pic is not None:
            pic = np.flip(np.flip(rgb, axis=0), axis=1)
            img = np.asarray(Image.fromarray(pic, "RGB").resize(
                (_PLAN_PX, _PLAN_PX), Image.NEAREST)).copy()

    # ZOOM TO THE CONTENT. The grid is 3.5 m half, so unzoomed a 1.5 m chunk
    # draws inside a fifth of the frame and every trajectory difference is
    # small: arc-left and arc-right, which are 1.26 m apart at the endpoint,
    # move the drawn line's centroid by 24 px on a 400 px panel. Correct, and
    # unreadable.
    #
    # The rings are labelled in metres, so the scale stays self-describing.
    # Floor at 2.0 m so a short chunk cannot zoom in so far that the obstacles
    # around it leave the frame, and never zoom OUT past the grid.
    reach = 0.0
    for key in ("original", "repaired", "reroute", "enforced"):
        for w in (meta.get(key) or []):
            reach = max(reach, math.hypot(float(w[0]), float(w[1])))
    # 1.6x the furthest waypoint, floored at 2.0 m, capped at the grid.
    #
    # NOT TIGHTER. 1.25x with a 1.5 m floor gives a bigger arc (41 px of
    # separation against 32) and crops obstacles out of the frame: a blob
    # 2.0-2.4 m out (tests/test_plan_panel.py places them there) renders no
    # obstacle cells at all. A panel that hides a hazard to draw a nicer line
    # has the trade exactly backwards. The margin is context, not waste.
    view = min(half, max(2.0, reach * 1.6)) if reach > 0 else half

    # CROP THE GRID BY THE SAME FACTOR. Scaling the trajectories alone would
    # put the lines and the terrain on different mappings — the transpose
    # failure above in a new costume, where a path ploughs through obstacles
    # under a verdict of CLEAR. `img` covers +/-half at this point; keep its
    # centre.
    if view < half:
        keep = int(round(_PLAN_PX * view / half)) // 2 * 2
        o = (_PLAN_PX - keep) // 2
        img = np.asarray(Image.fromarray(img[o:o + keep, o:o + keep], "RGB")
                         .resize((_PLAN_PX, _PLAN_PX), Image.NEAREST)).copy()

    pil = Image.fromarray(img, "RGB")
    d = ImageDraw.Draw(pil)
    sc = _PLAN_PX / (2 * view)
    c = _PLAN_PX // 2
    dim, mid, grn = (38, 46, 56), (140, 152, 168), (63, 185, 80)

    def px(w):
        return (c - float(w[1]) * sc, c - float(w[0]) * sc)   # +y left, +x up

    for ring in (1, 2, 3):
        r = ring * sc
        d.ellipse([c - r, c - r, c + r, c + r], outline=dim)
        d.text((c + r * 0.70 - 8, c - r * 0.70 - 6), f"{ring}m", fill=dim)

    # Height legend. A colour ramp nobody can decode is decoration; this makes
    # it a reading. Drawn only when a height plane actually arrived, so an old
    # publisher does not get a legend for a channel it never sent.
    if len(grid_b) >= 2 * n * n:
        # TOP-left: the bottom-left already carries the trajectory legend, and
        # a height legend drawn over it costs both of them.
        lx, ly, lw, lh = 8, 10, 84, 7
        for i in range(lw):
            t = i / (lw - 1)
            d.line([(lx + i, ly), (lx + i, ly + lh)], fill=_height_rgb(t))
        d.rectangle([lx, ly, lx + lw, ly + lh], outline=dim)
        d.text((lx, ly + lh + 3), "0.3 m", fill=mid)
        d.text((lx + lw - 26, ly + lh + 3), "1.7 m", fill=mid)
        d.text((lx, ly + lh + 14), "obstacle height", fill=mid)

    # Draw enforced LAST so it is never hidden: it is the only line that
    # describes something that actually happened.
    #
    # `reroute` MUST be in this tuple. It has a colour, a legend entry and a
    # waypoint count; left undrawn, the panel says "guard would go (11 wp)"
    # beside a line that does not exist, and a detour computed correctly looks
    # missing. Anything with a legend row has to be rendered; see
    # tests/test_plan_panel.py::test_every_legend_entry_is_actually_drawn.
    for key in ("original", "repaired", "reroute", "enforced"):
        wps = meta.get(key) or []
        if not wps:
            continue
        col = _TRAJ_COLOR[key]
        pts = [(c, c)] + [px(w) for w in wps]     # chunks start at the robot
        d.line(pts, fill=col, width=3 if key == "enforced" else 2)
        for q in pts[1:]:
            d.ellipse([q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3], fill=col)

    # BLOCKED TAIL. When the decision is truncated or blocked, the original
    # path has waypoints beyond the safe prefix that are infeasible. Drawing
    # them in red (dashed by alternating filled and dim dots) shows WHERE the
    # path becomes unsafe, not just THAT it does. Without it, "truncated" is
    # indistinguishable from "clear but short" — you only see a shorter green
    # line and have to check the caption to know why.
    dec = str(meta.get("decision", "-"))
    if dec in ("truncated", "blocked"):
        orig = meta.get("original") or []
        n_safe = int(meta.get("safe_prefix_len") or 0)
        blocked = orig if dec == "blocked" else orig[n_safe:]
        if blocked:
            # Start the red tail from the last safe waypoint (or the robot).
            anchor = px(orig[n_safe - 1]) if n_safe and orig else (c, c)
            bpts = [anchor] + [px(w) for w in blocked]
            d.line(bpts, fill=_BAND_COLOR, width=2)
            # Hollow circles on blocked waypoints to distinguish from obstacle
            # fills and from solid-dot safe waypoints.
            for q in bpts[1:]:
                d.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4],
                          outline=_BAND_COLOR, width=2)

    d.polygon([(c, c - 11), (c - 7, c + 7), (c + 7, c + 7)], fill=grn)
    d.text((c - 12, 6), "FWD", fill=grn)
    rep = meta.get("repair") or {}
    head = {"clear": "CLEAR — chunk sent unchanged",
            "repaired": "REPAIRED — nudged clear, then re-verified",
            "truncated": "TRUNCATED — repair refused, safe prefix only",
            "blocked": "BLOCKED — nothing sent",
            "unusable": "NO VERDICT — gate fired, nothing sent",
            "no_lidar": "NO LIDAR — chunk passed through unchecked"}.get(dec, dec)
    d.text((8, 8), head, fill={"clear": grn, "repaired": _TRAJ_COLOR["repaired"],
                               "no_lidar": (245, 159, 0)}.get(dec, _BAND_COLOR))
    y = 24
    if rep:
        d.text((8, y), f"repair: shift {rep.get('max_shift_m')} m, "
                       f"clear {rep.get('min_clearance_m')} m"
                       + (f" — {rep['reason']}" if rep.get("reason") else ""),
               fill=mid)
        y += 14
    if meta.get("clearance_m"):
        d.text((8, y), f"clearance {meta['clearance_m']} m", fill=mid)
        y += 14
    if meta.get("reason") and not rep:
        d.text((8, y), str(meta["reason"]), fill=mid)
        y += 14

    n_blocked = max(0, len(meta.get("original") or []) - int(meta.get("safe_prefix_len") or 0))
    ly = _PLAN_PX - 72
    for key, label, col, n_w in (
            ("reroute",  "guard would go",   _TRAJ_COLOR["reroute"],  len(meta.get("reroute") or [])),
            ("original", "requested",        _TRAJ_COLOR["original"], len(meta.get("original") or [])),
            ("repaired", "repaired",          _TRAJ_COLOR["repaired"], len(meta.get("repaired") or [])),
            ("enforced", "executed",          _TRAJ_COLOR["enforced"], len(meta.get("enforced") or [])),
            ("blocked",  "blocked tail",      _BAND_COLOR,             n_blocked)):
        if key == "blocked":
            # Hollow square for blocked tail to distinguish from obstacle fills.
            d.rectangle([8, ly, 16, ly + 8], outline=col, width=2)
        else:
            d.rectangle([8, ly, 16, ly + 8], fill=col)
        d.text((22, ly - 1), f"{label}  ({n_w} wp)" if n_w else f"{label}  —",
               fill=mid)
        ly += 14
    # Where the guard says the path first becomes unsafe. A ring rather than a
    # blob: it marks a POINT ON THE PATH, and a filled marker reads as another
    # obstacle in a panel already full of them.
    g = meta.get("guard") or {}
    bxy = g.get("block_xy")
    if bxy:
        bx, by = px((float(bxy[0]), float(bxy[1])))
        col = (248, 81, 73) if g.get("action") == "stop" else (245, 159, 0)
        for r_ in (7, 8):
            d.ellipse([bx - r_, by - r_, bx + r_, by + r_], outline=col)
    d.text((_PLAN_PX - 150, _PLAN_PX - 16), "grey = UNSEEN (blocks)", fill=mid)
    return _jpeg_uri(np.asarray(pil))


class DriveClient:
    """Persistent REQ to the robot's drive server.

    Never lets a dead drive server drag the sensor view down: short reply timeout,
    and after a failure all calls short-circuit for _BACKOFF_S before re-probing
    (otherwise concurrent /api/frame polls serialize on the lock, each eating a
    full timeout — the page crawls whenever the drive server is not running).

    get_state IS CACHED. /api/frame calls it on every poll, and if the drive
    server is busy (observed at 33% CPU) the call can take hundreds of ms —
    keeping inFlight=true and blanking every panel until it returns. A background
    thread refreshes the cache at 2 Hz; /api/frame reads from the cache without
    any ZMQ round-trip, and the panel stays live.
    """

    # A 700 ms timeout flaps the whole DRIVE panel to NO-LINK on routine
    # robot-wifi latency spikes (measured) — a spike is not a dead server. Stay
    # under the drive server's 3 s deadman so a healthy poll cadence still
    # heartbeats.
    _TIMEOUT_MS = 1500
    _BACKOFF_S = 5.0

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._lock = threading.Lock()
        self._sock = None
        self._down_until = 0.0
        self._state_cache: dict | None = None
        self._state_cache_lock = threading.Lock()
        threading.Thread(target=self._state_poll_loop, daemon=True).start()

    def _state_poll_loop(self) -> None:
        """Refresh get_state at 2 Hz in the background.

        Uses a fresh socket each poll rather than the persistent one. The
        persistent socket + lock can wedge the viewer: when the drive server
        restarts, the socket enters a bad state and holds the lock for the full
        TIMEOUT_MS (1500 ms), so /api/frame appears to hang even though
        render() reads cached_state(). A fresh socket simply times out and
        returns an error dict without poisoning shared state.
        """
        import zmq as _zmq
        while True:
            ctx = _zmq.Context.instance()
            s = ctx.socket(_zmq.REQ)
            s.setsockopt(_zmq.RCVTIMEO, self._TIMEOUT_MS)
            s.setsockopt(_zmq.SNDTIMEO, 500)
            s.setsockopt(_zmq.LINGER, 0)
            try:
                s.connect(self.endpoint)
                s.send_json({"action": "get_state", "params": {}})
                result = s.recv_json()
            except Exception:       # noqa: BLE001
                result = {"status": "error", "message": "drive unreachable"}
            finally:
                s.close(linger=0)
            with self._state_cache_lock:
                self._state_cache = result
            time.sleep(0.5)

    def cached_state(self) -> dict:
        """Non-blocking read of the most recent drive state."""
        with self._state_cache_lock:
            return self._state_cache or {"status": "error",
                                         "message": "drive state not yet cached"}

    def call(self, action: str, params: dict | None = None) -> dict:
        if time.monotonic() < self._down_until and action in ("get_state", "ping"):
            return {"status": "error", "message": "drive server unreachable (backoff)"}
        with self._lock:
            try:
                if self._sock is None:
                    s = zmq.Context.instance().socket(zmq.REQ)
                    s.setsockopt(zmq.RCVTIMEO, self._TIMEOUT_MS)
                    s.setsockopt(zmq.SNDTIMEO, 500)
                    s.setsockopt(zmq.LINGER, 0)
                    s.connect(self.endpoint)
                    self._sock = s
                self._sock.send_json({"action": action, "params": params or {}})
                out = self._sock.recv_json()
                self._down_until = 0.0
                return out
            except Exception as exc:  # noqa: BLE001 — reset socket on any error
                if self._sock is not None:
                    self._sock.close(linger=0)
                    self._sock = None
                self._down_until = time.monotonic() + self._BACKOFF_S
                return {"status": "error", "message": f"drive server: {exc}"}


class DriveCmd(BaseModel):
    action: str
    params: dict[str, Any] = {}


_REPO_ROOT = Path(__file__).resolve().parents[2]
#: how the deck launches the coding agent's harness on this host. Overridable by env for a Mac
#: dev run; the defaults are the Thor's. The interpreter is CAPRA_PY (the runtime venv), else the
#: deck's own.
AGENT_LAUNCH = {
    "python": os.environ.get("CAPRA_PY") or sys.executable,
    "root": os.environ.get("CAPRA_AGENT_ROOT", "/srv/capra_agent"),
    "jail_user": os.environ.get("CAPRA_JAIL_USER", "capra-agent"),
    "jail_group": os.environ.get("CAPRA_JAIL_GROUP", "capra"),
    "cli": os.environ.get("CAPRA_CLAUDE_CLI", "/home/unitree/.local/bin/claude"),
    # the Codex runtime: same lane, a different model. codex_bin "" = the runtime bundled with
    # the SDK in the harness venv (reachable by the jailed user; a ~/.local symlink is not)
    "codex_bin": os.environ.get("CAPRA_CODEX_BIN", ""),
    "codex_model": os.environ.get("CAPRA_CODEX_MODEL", "gpt-6-astra"),
    "codex_effort": os.environ.get("CAPRA_CODEX_EFFORT", "xhigh"),
    "claude_effort": os.environ.get("CAPRA_CLAUDE_EFFORT", "max"),
}
AGENT_RUNTIMES = ("claude", "codex")
#: the reasoning-effort levels each runtime accepts (the deck offers them; the server refuses
#: anything else). Each task carries its own level — a deck choice, not a config file.
AGENT_EFFORTS = {
    "claude": ("low", "medium", "high", "max"),
    "codex": ("low", "medium", "high", "xhigh"),
}


def effort_for(runtime: str, effort: str = "") -> str | None:
    """The effort level to launch with: the deck's choice when it is one the runtime knows, the
    runtime's default when none was given, None when it is not a level at all."""
    levels = AGENT_EFFORTS.get(runtime, ())
    if not effort:
        key = "codex_effort" if runtime == "codex" else "claude_effort"
        return str(AGENT_LAUNCH.get(key) or levels[-1])
    e = str(effort).strip().lower()
    return e if e in levels else None


def agent_launch_argv(task: str, cfg: dict | None = None, runtime: str = "claude",
                      effort: str = "") -> list[str]:
    """The exact command the deck's START TASK runs: the harness detached, jailed, on this host.
    runtime "claude" -> run_agent.py (the reference); "codex" -> run_agent_codex.py.
    effort: the reasoning level for this task (validated by effort_for; "" = the runtime's default)."""
    c = {**AGENT_LAUNCH, **(cfg or {})}
    if runtime == "codex":
        argv = [c["python"], str(_REPO_ROOT / "scripts/coding_agent/run_agent_codex.py"), "--detach",
                "--root", c["root"], "--python-bin", c["python"], "--task", task,
                "--model", c.get("codex_model", "gpt-6-astra"),
                "--effort", effort or c.get("codex_effort", "xhigh")]
        if c.get("codex_bin"):
            argv += ["--codex-bin", c["codex_bin"]]
        if c.get("jail_user"):
            # the jailed user has no network: the harness's allow-listed proxy is its only road
            # to the model API (launched without it, the jail drops every packet while the deck
            # still says "started")
            argv += ["--jail-user", c["jail_user"], "--jail-group", c.get("jail_group", "capra"),
                     "--api-proxy", "auto"]
        return argv
    argv = [c["python"], str(_REPO_ROOT / "scripts/coding_agent/run_agent.py"), "--detach",
            "--root", c["root"], "--python-bin", c["python"], "--task", task,
            "--effort", effort or c.get("claude_effort", "max")]
    if c.get("jail_user"):
        argv += ["--jail-user", c["jail_user"], "--jail-group", c.get("jail_group", "capra")]
    if c.get("cli"):
        argv += ["--cli-path", c["cli"]]
    return argv


def _agent_alive() -> bool:
    """Is a harness process alive (either runtime's pid file in the root)?"""
    for name in ("run_agent.pid", "run_agent_codex.pid"):
        try:
            pid = int((Path(AGENT_LAUNCH["root"]) / name).read_text().strip())
            os.kill(pid, 0)
            return True
        except (OSError, ValueError):
            continue
    return False


def reduce_mission(st: dict, ev: dict) -> dict:
    """THE TASK-LANE REDUCER: the current task's state from the device's event
    stream (task, declared done, verdict, notes, reflection; the device's phase
    and last escalation), so a reload after the ring rolled past task_start
    still knows the task. Pure: state in, state out."""
    if ev.get("kind") == "reflection":
        t = st.setdefault("task", {})
        if not t.get("task_id") or t.get("task_id") == ev.get("task_id"):
            t["reflected"] = True
            t["reflection"] = str(ev.get("text") or "")[:4000]
        return st
    if ev.get("kind") == "human_note":
        t = st.setdefault("task", {})
        if not t.get("task_id") or t.get("task_id") == ev.get("task_id"):
            t.setdefault("notes", []).append({"t": ev.get("t"), "text": ev.get("text"), "by": ev.get("by")})
            t["notes"] = t["notes"][-20:]
        return st
    k = ev.get("kind")
    # coding-agent task lane: a task is the unit the human judges. task_start/declared_done are the
    # harness's own annotations; task_verdict is the human's fact, posted from the deck with the token.
    if k == "task_start":
        st["task"] = {"task_id": ev.get("task_id"), "task": ev.get("task"), "t_start": ev.get("t"),
                      "model": ev.get("model"), "declared": None, "verdict": None, "artifacts": 0}
    elif k == "artifact":
        if st.get("task") and st["task"].get("task_id") == ev.get("task_id"):
            st["task"]["artifacts"] = int(st["task"].get("artifacts") or 0) + 1
    elif k == "task_declared_done":
        if st.get("task") and st["task"].get("task_id") == ev.get("task_id"):
            st["task"]["declared"] = {"text": ev.get("text"), "t": ev.get("t"),
                                      "elapsed_s": ev.get("elapsed_s")}
    elif k == "task_verdict":
        if st.get("task") and st["task"].get("task_id") == ev.get("task_id"):
            st["task"]["verdict"] = {"verdict": ev.get("verdict"), "feedback": ev.get("feedback"),
                                     "by": ev.get("by"), "t": ev.get("t")}
    elif k == "phase":
        st["phase"] = ev.get("phase")
    elif k == "escalation":
        st["escalation"] = ev.get("why") or ev.get("reason")
    return st


class StackCmd(BaseModel):
    """Process control for the supervisor's units (the deck's STACK tab).

    `unit` is checked against the supervisor's allowlist on the robot, not here
    — this endpoint forwards, it does not decide. SONIC is not in that allowlist
    and never will be: it writes rt/lowcmd and stays human-launched so its
    keyboard e-stop stays under a hand. The drive server IS in it, as two
    units, `drive` (motion refused) and `drive_motion` (arming permitted, still
    disarmed at start), so choosing motion is visible rather than an argv
    detail.

    `force` stops a process the supervisor did not start. Off by default.
    """
    force: bool = False

    action: str
    unit: str = ""
    lines: int = 40


class LidarCal(BaseModel):
    """Live extrinsic + band edit. Display-only — nothing here reaches motion.

    There is no UI for this (the deck's ALIGN FLOOR goes through /api/floorfit).
    The workflow it serves is a bring-up session driving it by hand, e.g.

        curl -XPOST localhost:8092/api/lidarcal -H 'Content-Type: application/json' \
             -d '{"values": {"tz": 1.30}}'

    Deliberately not persisted: a number that survives a restart invites
    shipping a guess. Settled values belong in capra.nav.map.lidar_obstacles,
    not in a running process.
    """

    values: dict[str, float] = {}
    #: Browser-held capability token for /api/floorfit; never saved by the viewer.
    token: str | None = None


class StackClient:
    """REQ to the robot-side supervisor.

    Shaped like DriveClient for the same reason DriveClient is shaped that
    way: a 20 s RCVTIMEO, a serialising lock and the deck's 5 s poll combine
    into an unbounded queue whenever the supervisor is simply NOT RUNNING.
    Each queued call pins an asyncio.to_thread worker for its whole wait; the
    pool is 40 wide; after a few minutes of an open page EVERY threaded
    endpoint — /api/nav, /api/frame, the probes — waits behind dead stack
    polls, and the deck reports "signal timed out" on whatever the operator
    happens to click (the _Telemetry log shows /api/stack at 120-215 s,
    growing one poll per poll).

    Three rules, all load-bearing:
      * POLLS get a short timeout and a backoff — a dead supervisor costs one
        1.5 s probe per backoff window, not a queue;
      * OPERATOR COMMANDS (start/stop) keep the long timeout — engine loads
        genuinely take seconds — and ignore the backoff, so a deliberate
        click always gets a real attempt;
      * NO LOCK — every call has its own socket, so there is nothing to
        serialise, and serialising is what turns one dead call into a queue.
    """

    #: Must comfortably exceed the supervisor's longest ROUTINE block of its
    #: single-threaded REP loop — a start holds it for the 1.5 s survival
    #: watch, so a 1500 ms poll times out at exactly that edge, trips the
    #: backoff, and the deck's whole stack panel goes "supervisor down" for
    #: 5+ s every time any button is mid-action. A green, healthy lidar row
    #: vanishing whenever something else starts is this constant being wrong.
    #: Long stops (5-12 s grace) still exceed it; the deck keeps last-known
    #: rows for that case instead of blanking.
    _POLL_TIMEOUT_MS = 3000
    _OP_TIMEOUT_MS = 20000        # engine loads take seconds
    _BACKOFF_S = 5.0
    #: The names the DECK actually sends (pollStack -> "status" every 5 s,
    #: the log viewer -> "tail"); a name the deck never sends here leaves the
    #: real poll on the 20 s path. Cross-check _STACK_ACTIONS.
    _POLL_ACTIONS = ("status", "ping", "tail")

    def __init__(self, endpoint: str) -> None:
        self._ep = endpoint
        self._down_until = 0.0

    def call(self, req: dict) -> dict:
        poll = req.get("action") in self._POLL_ACTIONS
        if poll and time.monotonic() < self._down_until:
            return {"status": "error",
                    "message": "supervisor unreachable (backoff)"}
        sock = zmq.Context.instance().socket(zmq.REQ)
        sock.setsockopt(zmq.RCVTIMEO,
                        self._POLL_TIMEOUT_MS if poll else self._OP_TIMEOUT_MS)
        sock.setsockopt(zmq.SNDTIMEO, 500)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self._ep)
        try:
            sock.send_json(req)
            out = sock.recv_json()
            self._down_until = 0.0
            return out
        except Exception as e:                 # noqa: BLE001
            self._down_until = time.monotonic() + self._BACKOFF_S
            return {"status": "error", "message": f"supervisor: {e}"}
        finally:
            sock.close(linger=0)


#: Facade-bound requests in flight, and the cap. THE POOL-STARVATION GUARD:
#: the facade's REP loop is single-threaded, and some of its actions
#: legitimately take seconds (the settle-wait before a proposal). Every deck
#: call that arrives while it is busy parks one asyncio.to_thread worker for
#: that call's FULL timeout — the pool is ~40 wide, the browser retries, and
#: once the pool is gone EVERY threaded endpoint times out, including ones
#: that never touch the facade. That is
#: "BACKEND — signal timed out" mid-run: not a dead backend, a stampede of
#: parked workers. Beyond the cap, fail FAST with a named reason — a bounded,
#: legible "facade is busy" instead of a silent, spreading starvation.
_FACADE_INFLIGHT = threading.Semaphore(8)


def _tl_call(endpoint: str, cache: threading.local, action: str,
             params: dict | None, rcv_ms: int) -> dict:
    """One REQ round-trip on this worker thread's own cached socket.

    One threading.local per ENDPOINT, module-lifetime, gives each anyio worker
    thread one socket it actually reuses; errors close and drop it so the next
    call rebuilds. A `threading.local()` built INSIDE the request handler would
    be recreated per click and cache nothing: every probe/nav click would make
    a fresh ZMQ socket whose only closer is the garbage collector — and pyzmq's
    GC close can run on whatever thread triggers collection, a cross-thread
    socket operation.
    """
    if not _FACADE_INFLIGHT.acquire(blocking=False):
        return {"status": "error",
                "message": "facade busy — too many requests in flight; "
                           "retry in a moment (this protects the deck's "
                           "worker pool, see _FACADE_INFLIGHT)"}
    try:
        return _tl_call_locked(endpoint, cache, action, params, rcv_ms)
    finally:
        _FACADE_INFLIGHT.release()


def _tl_call_locked(endpoint: str, cache: threading.local, action: str,
                    params: dict | None, rcv_ms: int) -> dict:
    import zmq as _zmq
    sock = getattr(cache, "sock", None)
    if sock is None:
        ctx = _zmq.Context.instance()
        sock = ctx.socket(_zmq.REQ)
        sock.setsockopt(_zmq.RCVTIMEO, rcv_ms)
        sock.setsockopt(_zmq.SNDTIMEO, 500)
        sock.setsockopt(_zmq.LINGER, 0)
        sock.connect(endpoint)
        cache.sock = sock
    try:
        sock.send_json({"action": action, "params": params or {}})
        return sock.recv_json()
    except Exception as exc:  # noqa: BLE001
        try:
            sock.close(linger=0)
        except Exception:  # noqa: BLE001
            pass
        cache.sock = None
        return {"status": "error", "message": str(exc)}


class _Telemetry:
    """Hand-rolled ASGI wrapper: request timing + stream lifecycle.

    NOT BaseHTTPMiddleware on purpose — that wraps every response body in a
    buffering task, which is exactly wrong for the infinite MJPEG streams.
    This touches only the scope, so streams and websockets pass through
    untouched.

    Exists because "BACKEND — signal timed out" has two very different causes
    that look identical in the browser: the EVENT LOOP stalled (server's
    fault), or the browser's 6-connection pool starved (client's fault, e.g.
    a second deck tab). The log this produces distinguishes them: SLOW lines
    mean the server really was slow; a timeout with no SLOW line means the
    request never arrived — starvation.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        path = scope.get("path", "?")
        streamy = scope["type"] == "websocket" or path.startswith("/mjpeg/")
        t0 = time.monotonic()
        if streamy:
            print(f"[deck] open  {path}", flush=True)
        try:
            return await self.app(scope, receive, send)
        finally:
            dt = time.monotonic() - t0
            if streamy:
                print(f"[deck] close {path} after {dt:.1f}s", flush=True)
            elif dt > 1.0:
                print(f"[deck] SLOW  {path} took {dt:.2f}s", flush=True)


async def _loop_lag_watch() -> None:
    """Log when the asyncio event loop itself stops turning.

    A 0.5 s sleep that wakes late by more than 0.25 s means something ran
    synchronously on the loop for that long — the one failure mode that makes
    EVERY endpoint slow at once, including serving the HTML. If the deck
    times out and this printed nothing, the server was healthy and the stall
    was in the browser.
    """
    import asyncio
    while True:
        t0 = time.monotonic()
        await asyncio.sleep(0.5)
        lag = time.monotonic() - t0 - 0.5
        if lag > 0.25:
            print(f"[deck] EVENT LOOP STALLED {lag:.2f}s", flush=True)


#: Worker-thread socket caches for the probe/nav forwarders. Module lifetime —
#: the whole point is that they OUTLIVE the request (see _tl_call).
_probe_tl = threading.local()
_nav_tl = threading.local()


def build_app(tap: StreamTap, *,
              drive: DriveClient | None = None,
              stack: StackClient | None = None,
              probe: DriveClient | None = None,
              nav: DriveClient | None = None,
              body_ring: _BodyRing | None = None,
              oak_clock: _OakClock | None = None,
              oak_pub: str = "", oak_depth_pub: str = "") -> FastAPI:
    """Every optional client is a KEYWORD: each is Optional, so a positional
    call that drifted by one slot would hand the probe endpoint to `stack`
    without an error."""
    app = FastAPI(title="Capra G1 deck")
    if getattr(tap, "decisions", None) is None:
        tap.decisions = DecisionLog()

    @app.on_event("startup")
    async def _start_lag_watch() -> None:
        import asyncio
        asyncio.get_running_loop().create_task(_loop_lag_watch())

    # `no-cache` — NOT the default. FileResponse sends Last-Modified/ETag but
    # no Cache-Control, and with no policy Chrome falls back to heuristic
    # caching (10% of the file's age since modification). A deck edited last
    # week could be served from cache for hours after a redeploy, and "the fix
    # is live but the browser shows the old page" is indistinguishable from
    # the fix not working. `no-cache` forces revalidation on every load; the
    # ETag makes the common case a 304, so it stays instant.
    _HTML_HDRS = {"Cache-Control": "no-cache"}
    #: Live telemetry is never cacheable — a cached /api/frame is a robot that
    #: appears healthy while being unplugged. Chrome's back/forward cache in
    #: particular will happily replay GET JSON it saw seconds ago.
    _API_HDRS = {"Cache-Control": "no-store"}

    # BAG REPLAY, mounted under /bags/ on the deck's own port rather than run
    # as its own service. Read-only: it opens files in bags/ and returns bytes
    # out of them, and commands nothing.
    try:
        from capra.web.bag_replay import router as _bag_router
        # `_rec_path` is defined further down in this same scope; the lambda
        # resolves it when the delete route runs, not now. It is how the
        # replayer knows which bag the recorder is currently writing to, and
        # therefore which one it must refuse to unlink.
        app.include_router(_bag_router(
            Path(__file__).resolve().parents[2] / "bags", _STATIC,
            active_bag=lambda: _rec_path()))
    except Exception as exc:  # noqa: BLE001 — the deck must not need mcap
        log.warning("bag replay off: %s", exc)

    @app.get("/")
    async def index() -> FileResponse:
        """The deck: one page for the coding-agent lane — HALT and arming, the
        proposal card with GO and DENY-with-reason, the task verdict, the agent's words and
        actions, its artifacts and its twin, the stack, and a link to the bags."""
        return FileResponse(_STATIC / "g1_agent_deck.html", headers=_HTML_HDRS)

    @app.get("/agent")
    async def agent_page() -> FileResponse:
        """The same page as '/': the deck's older address, kept for bookmarks and docs."""
        return FileResponse(_STATIC / "g1_agent_deck.html", headers=_HTML_HDRS)

    @app.get("/g1_floor_alignment.js")
    async def floor_alignment_script() -> FileResponse:
        return FileResponse(_STATIC / "g1_floor_alignment.js", headers=_HTML_HDRS)

    # The facade owns floor calibration. Keep the display synchronized even
    # when no calibration page is open, and reset to its defaults after a
    # facade restart instead of retaining a previous session's correction.
    _floor_reply: dict = {"status": "error", "applied": False,
                          "message": "floor alignment status pending"}
    _floor_task = None
    _floor_values_active = False

    def _floor_accept(result: dict) -> dict:
        nonlocal _floor_reply, _floor_values_active
        result = {**result, "applied": False}
        alignment = result.get("alignment")
        if result.get("status") == "ok" and isinstance(alignment, dict):
            defaults = asdict(lo.LidarExtrinsic())
            values = alignment.get("values")
            try:
                authoritative = defaults if values is None else {
                    key: float(values[key]) for key in defaults}
                if not all(math.isfinite(float(v)) for v in authoritative.values()):
                    raise ValueError("non-finite extrinsic")
            except (KeyError, TypeError, ValueError):
                result = {"status": "error", "applied": False,
                          "message": "facade returned an invalid floor calibration"}
            else:
                LIDAR_CAL.update({k: float(v) for k, v in authoritative.items()})
                _floor_values_active = values is not None
                if _floor_values_active:
                    LIDAR_CAL["level"] = 1.0
                result["applied"] = alignment.get("state") == "aligned" and values is not None
        _floor_reply = result
        return result

    async def _floor_call(apply: bool = False, token: str | None = None) -> dict:
        import asyncio
        client = nav if apply else probe
        if client is None:
            return _floor_accept({"status": "error", "message":
                "viewer started without --nav" if apply else "viewer started without --probe"})
        params = {"_link": 1, **({"token": token} if token else {})} if apply else {}
        try:
            result = await asyncio.wait_for(asyncio.to_thread(
                _tl_call, client.endpoint, _nav_tl if apply else _probe_tl,
                "lidar_floor_align" if apply else "lidar_floor_status",
                params, 1500), timeout=2.0)
        except (TimeoutError, OSError) as exc:
            result = {"status": "error", "message":
                      "floor alignment request timed out" if isinstance(exc, TimeoutError)
                      else f"floor alignment unavailable: {exc}"}
        return _floor_accept(result)

    @app.on_event("startup")
    async def _start_floor_sync() -> None:
        nonlocal _floor_task
        import asyncio

        async def poll() -> None:
            while True:
                await _floor_call()
                await asyncio.sleep(1.0)

        if probe is not None:
            _floor_task = asyncio.create_task(poll())

    @app.on_event("shutdown")
    async def _stop_floor_sync() -> None:
        if _floor_task is not None:
            _floor_task.cancel()
            import asyncio
            try:
                await _floor_task
            except asyncio.CancelledError:
                pass

    @app.get("/api/floorfit")
    async def floor_status() -> JSONResponse:
        return JSONResponse(await _floor_call(), headers=_API_HDRS)

    @app.post("/api/floorfit")
    async def floor_fit(c: LidarCal) -> JSONResponse:
        """Start an authoritative stationary fit; a read never changes calibration."""
        return JSONResponse(await _floor_call(c.values.get("apply", 0.0) >= 0.5,
                                              c.token), headers=_API_HDRS)

    @app.get("/frame/{topic}")
    async def frame_snapshot(topic: str) -> Response:
        """ONE image of a render stream, for a poller — the deck's card preview.
        Two MJPEG connections beside the panorama stream, the event stream and the polls hit the
        browser's six-per-host limit, and every later fetch — GO included — sits in the queue until
        its timer aborts it ("signal timed out", "sending GO…" forever). A snapshot is
        one short request. When there is nothing to render yet the answer is a small "waiting"
        image, not an error: a broken-image icon on the card reads as a dead deck."""
        import asyncio

        def _waiting(text: str) -> bytes:
            import io

            from PIL import Image, ImageDraw

            im = Image.new("RGB", (240, 240), (13, 17, 23))
            ImageDraw.Draw(im).text((14, 110), text, fill=(120, 130, 145))
            b = io.BytesIO()
            im.save(b, "PNG")
            return b.getvalue()

        uri = None
        if topic == "bev":
            _lat, lid, _st = tap.snapshot()
            if lid:
                pts, _rpy, _cl = _lidar_points(lid)
                uri, _n = await asyncio.to_thread(_render_bev, pts, tap.ages().get("lidar"))
            else:
                body, mime = _waiting("waiting for lidar…"), "image/png"
        elif topic == "plan":
            live = tap.get_latest("plan")
            dec = tap.decisions.newest() if tap.decisions else None
            if live is not None or dec is not None:
                meta, planes = merge_plan_view(live, dec)
                uri = await asyncio.to_thread(_render_plan, meta, planes)
            else:
                body, mime = _waiting("no plan yet"), "image/png"
        elif topic == "oak":
            # THE HEAD CAMERA, for the deck's HEAD CAM pane on a grasp card: the head
            # OAK's oak_rgb topic. A picture older than OAK_FRAME_STALE_S is not served: the
            # person compares the card's jaws with the scene NOW, and an old frame under them
            # reads as live. Its age is the CAPTURE age on the robot's clock (see
            # _oak_capture_age).
            item = tap.get_latest("oak_rgb")
            why_age = ""
            age = None
            if item is not None:
                # the head OAK unit's clock when the deck has it (--oak-rep); else the tap's ping
                age, why_age = _oak_capture_age(item[0], oak_clock if oak_clock is not None
                                                else tap)
            oak_headers: dict[str, str] = {}
            if item is None:
                body, mime = _waiting("waiting for the head camera"), "image/png"
            elif age is None:
                body, mime = _waiting(f"head camera: {why_age}" if why_age
                                      else "head camera stale"), "image/png"
            elif age > OAK_FRAME_STALE_S:
                body, mime = _waiting(f"head camera stale {age:.1f} s"), "image/png"
            else:
                small = await asyncio.to_thread(_oak_snapshot, item[1])
                if small is None:
                    body, mime = _waiting("head camera frame unreadable"), "image/png"
                else:
                    body, mime = small, "image/jpeg"
                    meta = item[0]
                    oak_headers = {
                        "X-Oak-Live": "1",
                        "X-Oak-Seq": str(meta.get("seq", "")),
                        "X-Oak-Run": str(meta.get("run") or ""),
                        "X-Oak-Age-S": f"{age:.3f}",
                        "X-Oak-Device": str(meta.get("device_id") or ""),
                        "X-Oak-Geometry": str(meta.get("geometry") or ""),
                        "X-Oak-Size": f"{meta.get('w', '')}x{meta.get('h', '')}",
                        **_oak_pose_headers(
                            body_ring.samples() if body_ring is not None
                            else list(getattr(tap, "body_ring", ()) or ()),
                            meta.get("t_cap")),
                    }
                    cid, why_cal = _head_calib_for(meta, HEAD_CALIB_PATH)
                    if cid:
                        oak_headers["X-Oak-Calib-Id"] = cid
                    else:
                        oak_headers["X-Oak-Calib-Why"] = why_cal[:160].encode(
                            "ascii", "replace").decode()
            if oak_headers:
                return Response(content=body, media_type=mime,
                                headers={"Cache-Control": "no-store, max-age=0",
                                         **oak_headers})
        else:
            return JSONResponse({"error": "unknown stream"}, status_code=404)
        if uri is not None:
            head, b64 = uri.split(",", 1)
            mime = (head[5:].split(";")[0] or "image/jpeg")
            body = base64.b64decode(b64)
        return Response(content=body, media_type=mime,
                        headers={"Cache-Control": "no-store, max-age=0"})

    @app.get("/mjpeg/{topic}")
    async def mjpeg(topic: str):
        """Native MJPEG stream per camera topic — smooth motion without JSON
        polling, and TCP backpressure means slow clients simply skip to the
        latest frame instead of building up lag."""
        if topic not in ("rgb360", "bev"):
            return JSONResponse({"error": "unknown stream"}, status_code=404)
        import asyncio

        async def gen():
            last_seq = None
            while True:
                # Per-branch dedupe key. Most topics are identified by frame
                # seq; `bev` supplies its own composite key instead.
                stamp = None
                if topic == "bev":
                    # Push stream rather than a data URI in /api/frame. Keyed on
                    # the newest batch timestamp because lidar meta carries no seq.
                    _lat, lid, _st = tap.snapshot()
                    item = None
                    if lid:
                        stamp = ("bev", lid[-1][0].get("t"))
                        if stamp != last_seq:
                            pts, _rpy, _cl = _lidar_points(lid)
                            uri, _n = await asyncio.to_thread(
                                _render_bev, pts,
                                tap.ages().get("lidar"))
                            item = ({"seq": stamp},
                                    base64.b64decode(uri.split(",", 1)[1]))
                        else:
                            stamp = None
                else:
                    item = tap.get_latest(topic)
                key = stamp if stamp is not None else (
                    item[0].get("seq") if item is not None else None)
                if item is not None and key != last_seq:
                    meta, payload = item
                    last_seq = key
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n"
                           + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                           + payload + b"\r\n")
                await asyncio.sleep(0.02)

        return StreamingResponse(
            gen(), media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"})

    @app.post("/api/stack")
    async def stack_cmd(c: StackCmd) -> JSONResponse:
        if stack is None:
            return JSONResponse({"status": "error",
                                 "message": "viewer started without --stack"},
                                status_code=400)
        import asyncio
        if c.action not in _STACK_ACTIONS:
            return JSONResponse({"status": "error",
                                 "message": f"action '{c.action}' not allowed"},
                                status_code=400)
        return JSONResponse(await asyncio.to_thread(
            stack.call, {"action": c.action, "unit": c.unit, "lines": c.lines,
                         "force": False}))   # the browser never forces

    @app.post("/api/lidarcal")
    async def lidar_cal(c: LidarCal) -> JSONResponse:
        for k, v in c.values.items():
            # A calibrated mount and its per-sweep attitude are one transform.
            # A legacy display toggle must not silently undo half of it.
            if k == "level" and _floor_values_active:
                continue
            if k in LIDAR_CAL:                 # ignore unknown keys, never add
                LIDAR_CAL[k] = float(v)
        return JSONResponse({"status": "ok", "values": dict(LIDAR_CAL)})

    @app.post("/api/drive")
    async def drive_cmd(c: DriveCmd) -> JSONResponse:
        if drive is None:
            return JSONResponse({"status": "error",
                                 "message": "viewer started without --drive"},
                                status_code=400)
        if c.action not in _DRIVE_ACTIONS:
            return JSONResponse({"status": "error",
                                 "message": f"action '{c.action}' not allowed"},
                                status_code=400)
        import asyncio
        return JSONResponse(await asyncio.to_thread(drive.call, c.action, c.params))

    # ---- the agent's event lane ("mission lane": _mission_*, /ws/mission) ----
    # The deck shows the OPERATOR as well as the ROBOT: the agent's words,
    # tool calls, results and the task lane all flow through /operator/events.
    # One SUB tap on the same PUB the recorder subscribes to; a ring buffer so
    # a reloading browser gets recent history; a WS that pushes each event as
    # it lands.
    _mission_ring: deque = deque(maxlen=400)
    _mission_seq = {"n": 0}

    _mission_state: dict = {}
    # Every event is appended to a JSONL file and the last 400 are replayed at start: a ring held
    # only in memory is wiped by a deck restart, and the deck then shows "no task open" under a
    # verdict it has just recorded. Big inline images are dropped from the persisted copy so the
    # file stays small; the live push still carries them.
    _MISSION_LOG = os.path.expanduser(os.environ.get("CAPRA_MISSION_LOG",
                                                     "~/.capra/logs/mission_ring.jsonl"))

    def _mission_persist(ev: dict) -> None:
        rec = ev
        if len(str(ev.get("inline_b64", ""))) > 96 * 1024:
            rec = {k: v for k, v in ev.items() if k != "inline_b64"}
            rec["inline_dropped"] = True
        try:
            os.makedirs(os.path.dirname(_MISSION_LOG), exist_ok=True)
            with open(_MISSION_LOG, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass

    def _mission_reload() -> None:
        try:
            with open(_MISSION_LOG) as f:
                lines = f.read().splitlines()[-400:]
        except OSError:
            return
        for line in lines:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            _mission_seq["n"] += 1
            ev["_seq"] = _mission_seq["n"]
            _mission_ring.append(ev)
            reduce_mission(_mission_state, ev)
        try:  # keep the file bounded
            with open(_MISSION_LOG, "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        except OSError:
            pass
        if lines:
            log.info("mission lane: replayed %d persisted events", len(lines))

    _mission_reload()

    def _mission_sub() -> None:
        import zmq
        sk = zmq.Context.instance().socket(zmq.SUB)
        sk.setsockopt(zmq.SUBSCRIBE, b"")
        sk.setsockopt(zmq.RCVTIMEO, 2000)
        # NOT hardcoded loopback: the deck can run on the Mac while the
        # device server is on the robot, and a loopback SUB then leaves the
        # panel permanently empty with no error anywhere — it just shows
        # nothing, which reads as "the agent did nothing".
        _dev = os.environ.get("CAPRA_OPERATOR_PUB") or f"tcp://{_dev_host}:5581"
        log.info("mission lane: SUB %s", _dev)
        sk.connect(_dev)
        while True:
            try:
                ev = sk.recv_json()
            except Exception:  # noqa: BLE001 — timeouts are idle, not errors
                continue
            _mission_seq["n"] += 1
            ev["_seq"] = _mission_seq["n"]
            _mission_ring.append(ev)
            reduce_mission(_mission_state, ev)
            _mission_persist(ev)

    # ONE host for everything the viewer asks the device: the SUB and the HTTP
    # note lane both use it, so a Mac-hosted viewer cannot hear one device and
    # write to another.
    _dev_host = os.environ.get("CAPRA_DEVICE_HOST") or getattr(tap, "_host", "127.0.0.1")
    _dev_http = f"http://{_dev_host}:5580"

    #: the viewer PROCESS epoch: the ring sequence restarts at 0 with it, and
    #: a deck holding a `since` from the previous process would otherwise go
    #: silent until the new count passes the old one
    _epoch = f"{time.time():.3f}"

    def _same_epoch(hello: dict) -> bool:
        ep = hello.get("epoch")
        return ep is None or ep == _epoch

    # tests build the app without the background tap
    _taps_on = os.environ.get("CAPRA_VIEWER_TAPS", "1") != "0"
    if _taps_on:
        threading.Thread(target=_mission_sub, daemon=True,
                         name="mission-sub").start()

    class TaskVerdict(BaseModel):
        verdict: str
        feedback: str = ""
        task_id: str = ""

    @app.post("/api/task/verdict")
    async def task_verdict(request: Request) -> JSONResponse:
        # the model is local to this function, which FastAPI reads as a QUERY parameter, not a
        # body (the deck's click would be answered 422 'query c missing' and the verdict would
        # never reach the agent) — parse the body by hand
        try:
            c = TaskVerdict(**(await request.json()))
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"status": "error", "message": f"bad verdict body: {exc}"[:200]},
                                status_code=400)
        """The human's per-task verdict: completed / not_completed / aborted plus free
        feedback. Stamped into the bag through the device's note lane WITH the gate token — it is a
        human fact, the one the agent's harness waits for before it reflects."""
        v = c.verdict.strip().lower().replace(" ", "_")
        if v not in ("completed", "not_completed", "aborted"):
            return JSONResponse({"status": "error", "message": "verdict must be completed, "
                                 "not_completed or aborted"}, status_code=400)
        task = (_mission_state.get("task") or {})
        tid = c.task_id.strip() or str(task.get("task_id") or "")
        if not tid:
            return JSONResponse({"status": "error", "message": "no task is open — nothing to judge"},
                                status_code=409)
        import asyncio as _aio
        r = await _aio.to_thread(_device_note, "task_verdict", task_id=tid, verdict=v,
                                 feedback=c.feedback.strip()[:2000], by="deck_human", t=time.time())
        return JSONResponse(r, status_code=200 if r.get("status") == "ok" else 502)

    # ---- coding-agent: start a task and speak to the agent from the deck ---------------
    # The harness runs ON the robot (this viewer's host, as unitree); the deck asks this process
    # to spawn it. Starting an agent is an escalation: the browser must present the gate token.
    # A note to the agent rides the device's note lane like a verdict (this host's token), is
    # recorded in the bag, and the harness injects it into the session.
    @app.post("/api/agent/task")
    async def agent_task(request: Request) -> JSONResponse:
        import asyncio
        import subprocess
        try:
            p = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse({"status": "error", "message": "bad body"}, status_code=400)
        want = _gate_token()
        if not want or str(p.get("token", "")) != want:
            return JSONResponse({"status": "error", "error": "auth"}, status_code=403)
        task = str(p.get("task", "")).strip()
        if len(task) < 8:
            return JSONResponse({"status": "error", "message": "write the task as you would "
                                                                "brief a person"}, status_code=400)
        open_task = (_mission_state.get("task") or {})
        if open_task.get("task_id") and not open_task.get("verdict") and _agent_alive():
            return JSONResponse({"status": "error", "error": "task_open",
                                 "message": f"task {open_task['task_id']} is still running — "
                                            "give it a verdict (or HALT and abort it) first"},
                                status_code=409)
        runtime = str(p.get("runtime") or "claude").strip().lower()
        if runtime not in AGENT_RUNTIMES:
            return JSONResponse({"status": "error", "message": f"unknown runtime {runtime!r}"},
                                status_code=400)
        effort = effort_for(runtime, str(p.get("effort") or ""))
        if effort is None:
            return JSONResponse({"status": "error",
                                 "message": f"effort {p.get('effort')!r} is not a level {runtime} "
                                            f"knows: {', '.join(AGENT_EFFORTS[runtime])}"},
                                status_code=400)
        argv = agent_launch_argv(task, runtime=runtime, effort=effort)
        try:
            out = await asyncio.to_thread(
                lambda: subprocess.run(argv, cwd=str(_REPO_ROOT), capture_output=True, text=True,
                                       timeout=60, env={**os.environ, "PYTHONPATH": str(_REPO_ROOT)}))
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"status": "error", "message": f"launch failed: {e}"[:200]},
                                status_code=502)
        ok = out.returncode == 0
        return JSONResponse({"status": "ok" if ok else "error", "detached": out.stdout.strip()[-200:],
                             "message": (out.stderr.strip()[-300:] if not ok else "")},
                            status_code=200 if ok else 502)

    @app.post("/api/agent/note")
    async def agent_note(request: Request) -> JSONResponse:
        import asyncio
        try:
            p = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse({"status": "error", "message": "bad body"}, status_code=400)
        text = str(p.get("text", "")).strip()[:2000]
        if not text:
            return JSONResponse({"status": "error", "message": "empty note"}, status_code=400)
        task = (_mission_state.get("task") or {})
        tid = str(p.get("task_id", "")).strip() or str(task.get("task_id") or "")
        if not tid:
            return JSONResponse({"status": "error", "message": "no task is open"}, status_code=409)
        r = await asyncio.to_thread(_device_note, "human_note", task_id=tid, text=text,
                                    by="deck_human", t=time.time())
        return JSONResponse(r, status_code=200 if r.get("status") == "ok" else 502)

    @app.get("/api/mission/recent")
    async def mission_recent() -> JSONResponse:
        # `since` lets a RECONNECTING browser ask for only what it missed,
        # instead of replaying history into a log it has already filled
        # (every line rendered twice)
        return JSONResponse({"events": list(_mission_ring)[-150:],
                             "seq": _mission_seq["n"],
                             "state": dict(_mission_state),
                             "epoch": _epoch},
                            headers=_API_HDRS)

    @app.websocket("/ws/mission")
    async def ws_mission(ws: WebSocket) -> None:
        import asyncio
        await ws.accept()
        # start from the CURRENT tip: the client has just loaded history
        # from /api/mission/recent, and replaying it here would render the
        # panel twice on every reconnect
        last = _mission_seq["n"]
        try:
            first = await asyncio.wait_for(ws.receive_json(), timeout=2.0)
            if isinstance(first, dict) and "since" in first:
                last = int(first["since"]) if _same_epoch(first) else 0
        except Exception:  # noqa: BLE001 — no handshake is fine
            pass
        try:
            while True:
                fresh = [e for e in list(_mission_ring)
                         if e.get("_seq", 0) > last]
                if fresh:
                    last = fresh[-1]["_seq"]
                    await ws.send_json({"events": fresh, "epoch": _epoch})
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, RuntimeError):
            return

    # ---- flight recorder control: the REC button ----------------
    # One recorder process, owned by the deck server, recording EVERYTHING
    # (docs/WIRE.md lanes + the agent's events) to one MCAP under bags/.
    _rec: dict = {"proc": None, "t0": 0.0, "prefix": None}

    def _rec_path():
        import glob
        if not _rec["prefix"]:
            return None
        hits = sorted(glob.glob(f"{_rec['prefix']}-*.mcap"))
        return hits[-1] if hits else None

    @app.post("/api/record")
    async def record(payload: dict) -> JSONResponse:
        import asyncio
        import subprocess
        import sys as _sys
        cmd = str(payload.get("cmd", ""))
        # STOPPING THE TAPE IS AN ESCALATION VERB. Unauthenticated, it would
        # be the one HTTP call that can blind the session's record, and that
        # record is worth something only while the agent cannot end or write
        # what judges it. Same rule as everywhere else: stopping the
        # RECORDING needs the human-held token; STARTING one never does
        # (more tape is always allowed).
        if cmd == "stop":
            ref = _record_auth(payload)
            if ref is not None:
                return JSONResponse(ref, status_code=403)
        proc = _rec["proc"]
        alive = proc is not None and proc.poll() is None
        if cmd == "start":
            if alive:
                return JSONResponse({"status": "ok", "recording": True,
                                     "note": "already recording"},
                                    headers=_API_HDRS)
            repo = str(Path(__file__).resolve().parents[2])
            _rec["prefix"] = str(Path(repo) / "bags" / "deck")
            # A DEAD RECORDER MUST NOT LOOK LIKE A RUNNING ONE.
            #
            # With both streams on DEVNULL and no check that the child is
            # alive, a recorder that dies on import (`mcap` missing from the
            # deck's venv) lights REC until the next status poll turns it
            # off, and writes not one byte. The log is the artifact a
            # session is FOR; it failing quietly is the worst way for it to
            # fail. Keep stderr, wait long enough for an import to blow up,
            # and hand the reason back to the operator.
            Path(repo, "bags").mkdir(parents=True, exist_ok=True)
            errf = Path(repo, "bags", "recorder.err").open("wb")
            proc = subprocess.Popen(
                [_sys.executable, str(Path(repo) / "scripts/g1/flight_recorder.py"),
                 "--host", tap._host, "--out", _rec["prefix"],  # noqa: SLF001
                 # Follow the head camera shown by this deck, including a
                 # custom host/port. Empty values keep the recorder defaults.
                 "--oak-pub", oak_pub, "--oak-depth-pub", oak_depth_pub,
                 # LIDAR_CAL is edited at runtime through /api/lidarcal, so it
                 # is a property of THIS session. Without it a replay would
                 # redraw the lidar overlay with today's numbers.
                 "--lidar-cal", json.dumps(LIDAR_CAL)],
                cwd=repo, stdout=subprocess.DEVNULL, stderr=errf)
            await asyncio.sleep(1.2)          # long enough for an ImportError
            if proc.poll() is not None:
                errf.close()
                tail = ""
                try:
                    tail = Path(repo, "bags", "recorder.err").read_text()[-400:]
                except OSError:
                    pass
                _rec["proc"] = None
                return JSONResponse(
                    {"status": "error", "recording": False,
                     "message": f"recorder exited immediately (rc={proc.returncode})"
                                + (f": {tail.strip().splitlines()[-1]}" if tail.strip() else ""),
                     "stderr": tail},
                    status_code=500, headers=_API_HDRS)
            _rec["proc"] = proc
            _rec["t0"] = time.time()
            return JSONResponse({"status": "ok", "recording": True},
                                headers=_API_HDRS)
        if cmd == "stop":
            if alive:
                proc.send_signal(signal.SIGINT)   # recorder finalizes the MCAP
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            _rec["proc"] = None
            p = _rec_path()
            size = Path(p).stat().st_size if p and Path(p).exists() else 0
            return JSONResponse({"status": "ok", "recording": False,
                                 "path": p, "size_mb": round(size / 1e6, 1)},
                                headers=_API_HDRS)
        return JSONResponse({"status": "error", "message": "cmd start|stop"},
                            status_code=422, headers=_API_HDRS)

    @app.get("/api/record")
    async def record_status() -> JSONResponse:
        proc = _rec["proc"]
        alive = proc is not None and proc.poll() is None
        p = _rec_path() if alive else None
        size = Path(p).stat().st_size if p and Path(p).exists() else 0
        return JSONResponse({"recording": alive,
                             "elapsed_s": round(time.time() - _rec["t0"], 0)
                             if alive else 0,
                             "size_mb": round(size / 1e6, 1),
                             # the bag being written, by name
                             "path": (Path(p).name if p else None)},
                            headers=_API_HDRS)

    @app.get("/api/slammap")
    async def slam_map(debug: int = 0, range_m: float = 0.0) -> Response:
        """The SLAM lane's accumulated global map as the egocentric
        floor plan the operator reads.

        The drawing lives in capra/web/minimap.py so the BAG REPLAYER can
        produce the identical picture — a recording that renders in
        its own palette makes you translate between two pictures of one grid.
        This end supplies the live inputs; everything it passes is also on the
        wire, which is why the replay needs no extra recording."""
        got = tap.get_latest("slam_map")
        if got is None:
            return Response(status_code=404, headers=_API_HDRS)
        meta, payload = got
        yaw = None
        sp = tap.get_latest("slam_pose")
        if sp and sp[0].get("quat_xyzw"):
            from capra.nav.slam_frame import yaw_from_quat
            yaw = yaw_from_quat(*sp[0]["quat_xyzw"])
        import asyncio
        # The planner-memory stipple is OFF here: on the SLAM map it reads
        # as unexplained purple noise rather than as an explanation. The
        # renderer keeps `blocked=` (tested in tests/test_memory_overlay.py)
        # for a caller that wants it. The live answer to "why did it refuse"
        # is the SAFETY PLAN panel, which dims remembered cells right next to
        # the verdict text.
        png = await asyncio.to_thread(
            _minimap_render, meta, payload, yaw=yaw,
            range_m=range_m, debug=debug)
        if png is None:
            return Response(status_code=404, headers=_API_HDRS)
        return Response(png, media_type="image/png", headers=_API_HDRS)

    def _device_note(kind: str, **p) -> dict:
        """Stamp a HUMAN act (a task verdict, a note to the agent) into the
        tape via the device's note lane. Token-gated there; best-effort here:
        a device that is down comes back as an error answer, never a 500."""
        import urllib.request
        body = json.dumps({"params": {"kind": kind, "token": _gate_token() or "",
                                      **p}}).encode()
        req = urllib.request.Request(
            f"{_dev_http}/operator/note", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=2.0) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            reason = getattr(e, "reason", None) or e
            return {"status": "error", "message": f"{type(e).__name__}: {reason}"[:160]}

    @app.get("/api/mode")
    async def api_mode() -> JSONResponse:
        """The derived deployment mode for the deck's MODE pill — the same
        derivation (scripts/g1/mode_check.py) that groot-mode, groot-drift and
        the recorder use."""
        import asyncio
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/g1"))
        import mode_check  # noqa: PLC0415
        d = await asyncio.to_thread(mode_check.check, tap._host)  # noqa: SLF001
        return JSONResponse(d, headers=_API_HDRS)

    @app.post("/api/probe")
    async def probe_cmd(c: DriveCmd) -> JSONResponse:
        """Forward to the facade's READ-ONLY probe endpoint.

        Two independent whitelists, deliberately. The facade refuses anything
        outside PROBE_OK by name — that is the one that matters, because it
        holds even if this process is bypassed. This second list exists so a
        mistake HERE cannot widen what the deck offers, and so the failure
        is a 400 with a name rather than a silent forward.
        """
        if probe is None:
            return JSONResponse({"status": "error",
                                 "message": "viewer started without --probe"},
                                status_code=400)
        if c.action not in _PROBE_ACTIONS:
            return JSONResponse({"status": "error",
                                 "message": f"action '{c.action}' is not a probe"},
                                status_code=400)
        import asyncio

        # One cached REQ socket per worker thread (see _tl_call: a
        # per-request threading.local would never cache, so every click
        # would build a socket and leave it to the GC). Probes are read-only
        # and human-rate; true concurrency comes from distinct worker threads
        # having distinct sockets. Every probe is a sub-second read.
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(_tl_call, probe.endpoint, _probe_tl,
                                  c.action, {**c.params, "_link": 1}, 2000),
                timeout=1.5)
        except TimeoutError:
            result = {"status": "error", "message": "probe timed out"}
        return JSONResponse(result)

    @app.post("/api/nav")
    async def nav_cmd(c: DriveCmd) -> JSONResponse:
        if nav is None:
            return JSONResponse({"status": "error",
                                 "message": "viewer started without --nav"},
                                status_code=400)
        if c.action not in _NAV_ACTIONS:
            return JSONResponse({"status": "error",
                                 "message": f"'{c.action}' is not a nav-write action"},
                                status_code=400)
        import asyncio

        try:
            # "_link": browser-driven, so it feeds the Thor-side deadman.
            # The viewer's own poll loops must NOT set it.
            result = await asyncio.wait_for(
                asyncio.to_thread(_tl_call, nav.endpoint, _nav_tl,
                                  c.action, {**c.params, "_link": 1}, 2500),
                timeout=3.0)
        except TimeoutError:
            result = {"status": "error", "message": "nav timed out"}
        return JSONResponse(result)

    @app.get("/api/frame")
    async def frame() -> JSONResponse:
        import asyncio

        def render() -> dict:
            latest, lidar, stats = tap.snapshot()
            ages = tap.ages()
            # Per-topic age, always present. Without it a dead SUB thread and a
            # healthy one are indistinguishable in this payload, and the deck
            # can serve an hours-old BEV as live.
            out: dict = {"stats": stats, "boot": _BOOT_ID, "ages": ages,
                         "floor_alignment": dict(_floor_reply)}
            # Caption only — the pixels ride /frame/plan. Age matters more than
            # it does for a camera: a plan is an EVENT, so an old one is not a
            # dropped frame, it is "nothing has been checked since".
            # DESCRIBE WHAT IS ON SCREEN: the caption comes from the same
            # merge_plan_view as the image, so it cannot contradict the picture
            # (a "LIVE belief" caption under a frozen verdict).
            dec = tap.decisions.newest() if tap.decisions else None
            live_pl = latest.get("plan")
            if live_pl is not None or dec is not None:
                m, _planes = merge_plan_view(live_pl, dec)
                out["plan_meta"] = {
                    # `kind` decides whether the panel may imply a verdict:
                    # "live" is geometry with nothing checked, "decision" is a
                    # chunk that actually went through the ladder. The whitelist
                    # is deliberate (the raw meta carries the grid), so a new
                    # field must be added here to reach the panel.
                    "kind": m.get("kind", "decision"),
                    # With memory, a "live" grid is not "what the sensor
                    # sees now" — it is what the robot BELIEVES now, including
                    # obstacles currently out of view. The label has to say so
                    # or it quietly starts lying.
                    # The guard's verdict is a continuous property of (chunk,
                    # current map), so it rides every live frame rather than
                    # sitting behind a button that asks for it.
                    "guard": m.get("guard"),
                    "n_reroute": len(m.get("reroute") or []),
                    # Whether the B-spline pass applied, or why it refused.
                    # Without it an angular path is ambiguous: smoothing might
                    # be off, or it might have declined because the curve would
                    # have cut clearance under the agent radius. Those look the
                    # same on screen and mean opposite things.
                    "smoothed": m.get("smoothed"),
                    "memory": m.get("memory"),
                    "n_remembered": m.get("n_remembered"),
                    "mem_decay_s": m.get("mem_decay_s"),
                    "n_obstacles": m.get("n_obstacles"),
                    "cloud_age_s": m.get("cloud_age_s"),
                    "grid_n": m.get("grid_n"),
                    "decision": m.get("decision"), "reason": m.get("reason"),
                    "age_s": round(max(0.0, time.time() - (m.get("t") or 0)), 1),
                    "decision_age_s": m.get("decision_age_s"),
                    "n_original": len(m.get("original") or []),
                    "n_enforced": len(m.get("enforced") or []),
                    "repair": m.get("repair"),
                    "min_clear_m": (min(m["clearance_m"])
                                    if m.get("clearance_m") else None)}
            if lidar:
                pts, rpy, cloud = _lidar_points(lidar)
                bev, n_band = _render_bev(pts, ages.get("lidar"))
                out["bev"] = bev
                out["bev_meta"] = {"pts": int(len(pts)), "in_band": n_band,
                                   "batches": len(lidar), "range_m": _BEV_RANGE_M,
                                   "rpy": [round(float(v), 3) for v in rpy],
                                   "src": lidar[-1][0].get("src", "livox"),
                                   # Surface the publisher's handedness: the
                                   # feed corrects a left-handed source, and a
                                   # viewer-side flip on top of that silently
                                   # re-mirrors the world.
                                   "frame": lidar[-1][0].get("frame", "?"),
                                   **cloud.to_dict(),
                                   "lidar_imu": lidar[-1][0].get("lidar_imu", {})}
            # rgb360 pixels go via /mjpeg/rgb360; only metadata rides here.
            # (The deck shows no D435i rgb/depth even when a stream carries
            # them — the 360 is the live view.)
            if "rgb360" in latest:
                meta, _ = latest["rgb360"]
                out["rgb360_meta"] = {k: meta.get(k) for k in ("w", "h", "seq", "camera")}
            if "state" in latest:
                out["state"] = latest["state"][0]
            if "status" in latest:
                out["sysstatus"] = latest["status"][0]
            if drive is not None:
                # doubles as the drive server's deadman heartbeat while the page is open
                out["drive"] = drive.cached_state()
            # explicit connectivity: sensor stream events in the window (or a
            # ping answer)
            out["real_connected"] = bool(stats.get("rtt_ms") is not None
                                         or any(k != "rtt_ms" for k in stats))
            return out

        return JSONResponse(await asyncio.to_thread(render), headers=_API_HDRS)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Capra G1 deck")
    ap.add_argument("--robot-host", default="127.0.0.1")
    ap.add_argument("--pub-port", type=int, default=5561)
    ap.add_argument("--rep-port", type=int, default=5560)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to bind. Loopback by default (the Mac's groot-deck); "
                         "the robot's supervisor passes 0.0.0.0 so the deck answers on "
                         "the robot's address.")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--probe", default="",
                    help="facade read-only probe endpoint, e.g. "
                         "tcp://192.168.123.166:5566. Plans and reports; the "
                         "facade refuses anything that could move the robot.")
    ap.add_argument("--nav", default="",
                    help="facade nav-write endpoint tcp://host:port "
                         "(nav_leg, nav_campaign_go, nav_halt). "
                         "Enables the cards' GO and the composite HALT.")
    ap.add_argument("--drive", default="",
                    help="drive server endpoint, e.g. tcp://127.0.0.1:5562 "
                         "(omit for a read-only sensor viewer)")
    ap.add_argument("--stack", default="",
                    help="robot-side stack supervisor, e.g. "
                         "tcp://192.168.123.166:5564 — enables the STACK tab "
                         "(start/stop the sensor, SLAM, facade and device units). "
                         "No motion units by construction.")
    ap.add_argument("--theta-pub", default="",
                    help="extra PUB endpoint carrying the Theta camera topics, "
                         "e.g. 192.168.123.166:5571 — the camera runs as its "
                         "own process on its own port pair, independent of "
                         "the lidar, so restarting one never blinks the other.")
    ap.add_argument("--lidar-pub", default="",
                    help="extra PUB endpoint carrying the 'lidar' topic, e.g. "
                         "192.168.123.166:5561 — the lidar unit "
                         "(backends/g1_real/stream/stream_server.py --lidar), "
                         "its own process on its own port pair.")
    ap.add_argument("--plan-pub", default="",
                    help="extra PUB endpoint carrying the 'plan' topic, e.g. "
                         "192.168.123.166:5565 — the nav facade's "
                         "check/repair/truncate decisions plus the occupancy "
                         "grid each was made from. Enables the PLAN panel.")
    ap.add_argument("--oak-pub", default="",
                    help="extra PUB endpoint carrying the head OAK's 'oak_rgb' "
                         "topic, e.g. 192.168.123.166:5583 — the "
                         "agent deck's HEAD CAM pane on a grasp card "
                         "(/frame/oak). Colour only: depth has its own port "
                         "and never comes here. REC uses this source too.")
    ap.add_argument("--oak-depth-pub", default="",
                    help="head OAK depth endpoint for REC only, e.g. "
                         "192.168.123.166:5585; defaults to --robot-host:5585 "
                         "independently of --oak-pub (depth is not displayed live).")
    ap.add_argument("--body-pub", default="",
                    help="the drive's body wire ('state', 20 Hz; e.g. 192.168.123.166:5573), "
                         "read on a SUB of its own: /frame/oak reports the head "
                         "camera's pose at each frame's capture (X-Oak-Waist, X-Oak-Quat), "
                         "which the agent deck checks against a grasp card's marks before "
                         "drawing them. Without it no jaws are drawn.")
    ap.add_argument("--oak-rep", default="",
                    help="the head OAK unit's REP (e.g. 192.168.123.166:5584): pinged "
                         "for this host's offset to the robot's clock, so /frame/oak judges a "
                         "frame's capture age on that clock. Without it no frame is live for "
                         "the deck's jaws (the stream server's ping is absent in the SLAM "
                         "topology).")
    a = ap.parse_args()
    import uvicorn

    tap = StreamTap(a.robot_host, a.pub_port, a.rep_port,
                    extra_pubs=tuple(e for e in (a.lidar_pub, a.plan_pub,
                                                 a.theta_pub, a.oak_pub)
                                     if e))
    source = (f"robot stream tcp://{a.robot_host}:{a.pub_port} "
              f"(ping :{a.rep_port})")
    drive = DriveClient(a.drive) if a.drive else None
    probe = DriveClient(a.probe) if a.probe else None
    nav = DriveClient(a.nav) if a.nav else None
    print(f"[deck] http://{a.host}:{a.port}  <-  {source}"
          + (f"  drive -> {a.drive}" if a.drive else "  (read-only)"), flush=True)
    stack = StackClient(a.stack) if a.stack else None
    body_ring = _BodyRing(a.body_pub) if a.body_pub else None
    oak_clock = _OakClock(a.oak_rep) if a.oak_rep else None
    uvicorn.run(_Telemetry(build_app(tap, drive=drive, stack=stack,
                                     probe=probe, nav=nav, body_ring=body_ring,
                                     oak_clock=oak_clock, oak_pub=a.oak_pub,
                                     oak_depth_pub=a.oak_depth_pub)),
                host=a.host, port=a.port,
                log_level="warning")


if __name__ == "__main__":
    main()
