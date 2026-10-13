#!/usr/bin/env python3
"""The head OAK for the coding agent: the calibrated CAM_A image, depth aligned to it.

Runs ON the Thor as one of two on-demand supervisor units that exclude each other. Neither is in
groot-up or groot-mode: `just groot-oak-up [stereo]` starts one, `just groot-oak-stop`
stops both.

    oak         head_oak_server.py --fps 10 --jpeg-quality 90 --port 5583 --rep-port 5584
    oak_stereo  ... --depth --depth-port 5585 --depth-every 2 --mono-size 1280 800 --subpixel
                    --align imagealign

The image is the one the head calibration is solved in, built by head_calib/cam_a.py, the same
construction capture.py uses: CAM_A at its native size (1280x800) with the sensor mode pinned,
raw (distorted) NV12, undistortion off, MJPEG-encoded ON THE DEVICE. Nothing here decodes a JPEG
or a depth map (the Thor venv has no cv2): the bytes the device made are the bytes on the wire.

Wire (docs/WIRE.md), Capra multipart [topic, meta json, payload]:

    PUB :5583  oak_rgb     meta {seq, run, t = t_cap, t_cap, t_pub, w, h, format 'jpeg',
                           socket 'CAM_A', geometry, device_id, K, dist, model, fps, quality,
                           dev_seq, depth, frame_geometry}; payload the device's JPEG
               oak_status  meta {t, run, state, device_id, usb_speed, chip_temp_c, fps_rgb,
                           fps_depth, mbps, drops, reconnects, err}; payload b"", every 2 s
    PUB :5585  oak_depth   meta {seq, run, t, t_cap, t_pub, w, h, fmt 'u16', units 'mm',
                           invalid 0, aligned_to 'CAM_A', geometry, K, dist, baseline_m, fx_mono,
                           stereo, dt_rgb_ms}; payload u16 little-endian, h x w, row-major
    REP :5584  {"action": "ping" | "get_info"}; read-only, any other action is an error

(run, seq) names a frame. `seq` is this process's frame counter and `run` a random hex id per
process start, so a pinned seq can never name a different frame after the unit restarts. An
oak_depth frame carries the seq of the oak_rgb frame of the same exposure and is published for
every --depth-every'th seq; the rgb meta's `depth` says whether this seq has one. The status
topic is 'oak_status', never 'status': the deck's StreamTap keys frames by topic name across
merged PUBs, and :5561 and :5571 already publish 'status'. Depth has its own port so that
catch-all tap never pulls 2 MB frames.

`geometry` says which image a frame is: 'raw' (the distorted sensor image the calibration
describes) or 'pinhole' (undistorted). It is read from the frame's own ImgTransformation; the
aligned depth's geometry is not documented for depthai 3.8.0 (the "up" log line states it), so consumers map a
raw pixel to a ray and the ray to a depth pixel with the depth frame's own K and dist, and never
assume pixel identity. The fake source is a pinhole scene: zero dist, geometry 'pinhole'.

Stereo: 640x400 monos, the DEFAULT preset, LR check, subpixel. Subpixel and extended
disparity are documented as incompatible in depthai 3.8.0, so asking for both is refused. The
depth is aligned by ImageAlign to THE SAME CAM_A output the encoder encodes (--align stereo
uses StereoDepth.setDepthAlign(CAM_A) instead, the RVC2 fallback). A Sync node pairs colour
and depth at the full rate (Sync only emits complete groups), and this host publishes every
--depth-every'th depth: USB still carries depth at the device rate.

The unit fails fast and heals slowly:
  - preflight: another OAK holder (not this process or its parent), or no OAK on the bus, exits
    2 within 1 s of the process's start (imports included), inside the supervisor's 1.5 s
    survival window, so a start reports the failure instead of a phantom 'ok';
  - after that, an exception, a closed device or no frame for 3 s closes the device, backs off
    2/4/8/10 s and reopens, with the state and the error on oak_status;
  - SIGINT, SIGTERM and SIGHUP unwind through `finally`, which CLOSES the device: an un-closed
    Myriad X can drop off the USB bus (_install_sigterm).

Runs in backends/g1_real/venv with no PYTHONPATH: numpy, pyzmq, depthai (PIL for the fake). No
capra import, no cv2.

    python head_oak_server.py                                   # the `oak` unit's defaults
    python head_oak_server.py --depth --subpixel                # the `oak_stereo` unit
    python head_oak_server.py --source fake --bind 127.0.0.1    # no camera: the wire only
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import zmq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "head_calib"))
import cam_a  # noqa: E402

PORT, REP_PORT, DEPTH_PORT = 5583, 5584, 5585
STATUS_EVERY_S = 2.0
NO_FRAME_S = 3.0  # 30 frame periods at 10 fps: the pipeline is gone, not slow
BACKOFF_S = (2.0, 4.0, 8.0, 10.0)
PREFLIGHT_S = 0.8  # the supervisor calls a start ok once the child survives 1.5 s, from Popen
PROC_STAT, PROC_UPTIME = Path("/proc/self/stat"), Path("/proc/uptime")
SYNC_THRESHOLD_MS = 50  # half a frame at 10 fps: colour and depth of the same exposure
PRESET = "DEFAULT"
SNDHWM = 4  # drop stale frames rather than queue lag
USB_SYSFS = Path("/sys/bus/usb/devices")

# The fake scene: capra/sensors/oak.py's OAK-D-W CAM_A intrinsics, pinhole, looking 47 degrees
# down from 0.45 m above a counter at a chip bag 0.40 m ahead (0.20 m wide, 0.25 m tall). The
# bag is its front face only; the counter shows around and behind it.
FAKE_SIZE = (1280, 800)
FAKE_K = ((567.18, 0.0, 639.5), (0.0, 567.06, 388.3), (0.0, 0.0, 1.0))
FAKE_PITCH_DEG = 47.0
FAKE_CAM_H_M = 0.45
FAKE_BOX_M = (0.40, 0.20, 0.25)  # distance ahead (horizontal), width, height
FAKE_BASELINE_M = 0.075
FAKE_MAX_Z_M = 5.0


def fake_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(up, forward, left) of the fake world in the camera's optical frame (x right, y down)."""
    th = np.radians(FAKE_PITCH_DEG)
    up = np.array([0.0, -np.cos(th), -np.sin(th)])
    fwd = np.array([0.0, -np.sin(th), np.cos(th)])
    return up, fwd, np.array([-1.0, 0.0, 0.0])


def fake_scene(K, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """(depth in mm as '<u2' (h, w), bag mask (h, w)) ray-cast at pixel centres with pinhole K."""
    K = np.asarray(K, float)
    up, fwd, left = fake_axes()
    dist_m, width_m, height_m = FAKE_BOX_M
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t_plane = -FAKE_CAM_H_M / (rays @ up)  # up . X = -h: the counter
        t_box = dist_m / (rays @ fwd)  # fwd . X = D: the bag's front face
        t_plane[~(t_plane > 0)] = np.inf
        P = rays * t_box[..., None]
        rise = P @ up + FAKE_CAM_H_M
        box = (t_box > 0) & (rise >= 0) & (rise <= height_m) & (np.abs(P @ left) <= width_m / 2)
        box &= t_box < t_plane
    z = np.where(box, t_box, t_plane)  # rays have z = 1, so the ray parameter IS the depth
    z[~np.isfinite(z) | (z > FAKE_MAX_Z_M)] = 0.0
    return np.round(z * 1000.0).astype("<u2"), box


def _scaled_k(K, sx: float, sy: float) -> list[list[float]]:
    K = np.asarray(K, float)
    S = np.diag([sx, sy, 1.0])
    return (S @ K).tolist()


class FakeSource:
    """The counter-and-bag scene with no camera: the wire, the pairing and the depth decode.

    Self-contained (numpy + PIL): the unit runs with no PYTHONPATH, and a distorted synthetic
    scene would need the lens model this process deliberately does not carry (capra's
    oak_geometry tests build those).
    """

    def __init__(self, a):
        from PIL import Image  # noqa: PLC0415

        self._Image = Image
        self.a = a
        W, H = FAKE_SIZE
        K = [list(r) for r in FAKE_K]
        self.info = {
            "device_id": "FAKE",
            "depthai": None,
            "usb_speed": None,
            "K": K,
            "dist": [0.0] * 14,
            "model": "Perspective",
            "width": W,
            "height": H,
            "socket": "CAM_A",
            "sensor_resolution": [W, H],
            "geometry": "pinhole",
            "frame_geometry": None,
        }
        self._base = np.empty((H, W, 3), np.uint8)
        self._base[:] = (150, 120, 90)  # the counter
        self._base[fake_scene(K, W, H)[1]] = (220, 40, 40)  # the bag
        self._jpeg: dict[int, bytes] = {}
        self.depth_info = None
        self._depth = None
        if a.depth:
            dw, dh = (int(x) for x in a.depth_size)
            K_d = _scaled_k(K, dw / W, dh / H)
            self._depth = fake_scene(K_d, dw, dh)[0].tobytes()
            self.depth_info = {
                "w": dw,
                "h": dh,
                "geometry": "pinhole",
                "K": K_d,
                "dist": [0.0] * 14,
                "baseline_m": FAKE_BASELINE_M,
                "fx_mono": FAKE_K[0][0] * a.mono_size[0] / W,
            }
        self._n = 0
        self._next = time.monotonic()

    def _frame_jpeg(self) -> bytes:
        # a white bar that walks along the bottom edge: a frozen stream looks frozen
        slot = self._n % 16
        if slot not in self._jpeg:
            img = self._base.copy()
            W, H = FAKE_SIZE
            x = slot * (W // 16)
            img[H - H // 16 :, x : x + W // 16] = 255
            buf = io.BytesIO()
            self._Image.fromarray(img, "RGB").save(buf, format="JPEG", quality=self.a.jpeg_quality)
            self._jpeg[slot] = buf.getvalue()
        return self._jpeg[slot]

    def read(self, timeout_s: float = 0.1) -> dict | None:
        wait = self._next - time.monotonic()
        if wait > timeout_s:
            time.sleep(timeout_s)
            return None
        if wait > 0:
            time.sleep(wait)
        self._next = max(self._next + 1.0 / self.a.fps, time.monotonic() - 1.0 / self.a.fps)
        self._n += 1
        t = time.time()
        fr = {"jpeg": self._frame_jpeg(), "t_cap": t, "dev_seq": self._n}
        if self._depth is not None:
            fr.update(depth=self._depth, depth_t_cap=t)
            fr.update(depth_w=self.depth_info["w"], depth_h=self.depth_info["h"])
        return fr

    def alive(self) -> bool:
        return True

    def health(self) -> dict:
        return {"usb_speed": None, "chip_temp_c": None}

    def close(self) -> None:
        pass


class OakSource:
    """The head OAK: CAM_A (cam_a) -> on-device MJPEG, plus stereo depth aligned to that output.

    The encoder and the aligner hang off ONE CAM_A output, so the depth is aligned to exactly
    the frame that was encoded (gr00t requests a second output instead).
    """

    def __init__(self, a):
        import depthai as dai  # noqa: PLC0415

        self.dai, self.a = dai, a
        self._first = True
        self.depth_info = None
        self.dev = cam_a.open_device(dai, a.device_id)
        try:
            W, H = cam_a.native_size(self.dev, dai)
            intr = cam_a.intrinsics(self.dev, dai, W, H)
            self.info = {
                **intr,
                "sensor_resolution": [W, H],
                "usb_speed": self.health()["usb_speed"],
                "geometry": "raw",
                "frame_geometry": None,
            }
            self.pipe = dai.Pipeline(self.dev)
            _, out = cam_a.cam_a_output(self.pipe, dai, W, H, a.fps)
            enc = self.pipe.create(dai.node.VideoEncoder)
            enc.setDefaultProfilePreset(a.fps, dai.VideoEncoderProperties.Profile.MJPEG)
            enc.setQuality(a.jpeg_quality)
            out.link(enc.input)
            if a.depth:
                aligned = self._stereo(out)
                sync = self.pipe.create(dai.node.Sync)
                sync.setSyncThreshold(datetime.timedelta(milliseconds=SYNC_THRESHOLD_MS))
                enc.out.link(sync.inputs["rgb"])
                aligned.link(sync.inputs["depth"])
                self.q = sync.out.createOutputQueue(maxSize=4, blocking=False)
            else:
                self.q = enc.out.createOutputQueue(maxSize=4, blocking=False)
            self.pipe.start()
        except BaseException:
            self.close()
            raise

    def _stereo(self, out):
        """StereoDepth on CAM_B/CAM_C, aligned to `out`; returns the aligned depth output."""
        a, dai, S = self.a, self.dai, self.dai.CameraBoardSocket
        mono = (int(a.mono_size[0]), int(a.mono_size[1]))
        left = self.pipe.create(dai.node.Camera).build(S.CAM_B)
        right = self.pipe.create(dai.node.Camera).build(S.CAM_C)
        st = self.pipe.create(dai.node.StereoDepth)
        st.setDefaultProfilePreset(getattr(dai.node.StereoDepth.PresetMode, a.preset))
        # explicit after the preset, so the meta states what actually runs
        st.setLeftRightCheck(True)
        st.setSubpixel(bool(a.subpixel))
        st.setExtendedDisparity(bool(a.extended))
        cfg = getattr(st, "initialConfig", None)  # the tests' fake node has none
        if a.confidence is not None and cfg is not None:  # A/B only (depth checks)
            cfg.setConfidenceThreshold(int(a.confidence))
        self.stereo_effective = {"preset": a.preset, "confidence": a.confidence}
        if cfg is not None:
            self.stereo_effective.update(
                confidence=int(cfg.getConfidenceThreshold()),
                lr_threshold=int(cfg.getLeftRightCheckThreshold()),
                median=str(cfg.getMedianFilter()).split(".")[-1],
            )
        print(f"[head-oak] stereo {self.stereo_effective}", flush=True)
        left.requestOutput(mono, fps=a.fps).link(st.left)
        right.requestOutput(mono, fps=a.fps).link(st.right)
        dw, dh = (int(x) for x in a.depth_size)
        if a.align == "imagealign":
            al = self.pipe.create(dai.node.ImageAlign)
            al.setOutputSize(dw, dh)
            st.depth.link(al.input)
            out.link(al.inputAlignTo)  # THE output the encoder encodes
            aligned = al.outputAligned
        else:
            st.setDepthAlign(S.CAM_A)
            st.setOutputSize(dw, dh)
            aligned = st.depth
        baseline_m = fx_mono = None
        try:
            cal = self.dev.readCalibration()
            baseline_m = abs(float(cal.getBaselineDistance(S.CAM_C, S.CAM_B, False))) / 100.0
            fx_mono = float(cal.getCameraIntrinsics(S.CAM_C, mono[0], mono[1])[0][0])
        except Exception as e:
            print(f"[head-oak] no stereo calibration read ({e}); baseline_m/fx_mono unset")
        self.depth_info = {
            "w": dw,
            "h": dh,
            "geometry": None,
            "K": None,
            "dist": None,
            "baseline_m": baseline_m,
            "fx_mono": fx_mono,
        }
        return aligned

    def _learn_geometry(self, rgb, depth) -> None:
        """What the first frames say they are; the pipeline is fixed, so once is enough."""
        fg = cam_a.frame_geometry(rgb)
        self.info["frame_geometry"] = fg
        self.info["geometry"] = cam_a.geometry_label(fg, self.info["dist"])
        if depth is not None:
            dg = cam_a.frame_geometry(depth)
            if dg is None or not dg["dist"]:
                # the frame does not say: consumers must refuse, not guess raw or pinhole. Its K is
                # depthai's default then (the identity), so it is not passed on either
                self.depth_info.update(geometry="unknown", K=None, dist=None)
            else:
                geometry = cam_a.geometry_label(dg, self.info["dist"])
                self.depth_info.update(geometry=geometry, K=dg["K"], dist=dg["dist"])
        self._first = False

    def read(self, timeout_s: float = 0.1) -> dict | None:
        deadline = time.monotonic() + timeout_s
        while (msg := self.q.tryGet()) is None:
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.002)
        rgb, depth = (msg["rgb"], msg["depth"]) if self.a.depth else (msg, None)
        if self._first:
            self._learn_geometry(rgb, depth)
        fr = {
            "jpeg": np.asarray(rgb.getData(), np.uint8).tobytes(),
            "t_cap": cam_a.t_cap(self.dai, rgb),
            "dev_seq": int(rgb.getSequenceNum()),
        }
        if depth is not None:
            w, h = int(depth.getWidth()), int(depth.getHeight())
            buf = np.asarray(depth.getData(), np.uint8)
            if buf.size != w * h * 2:
                raise RuntimeError(f"a depth frame of {buf.size} bytes is not {w}x{h} u16")
            fr.update(depth=buf.tobytes(), depth_w=w, depth_h=h)
            fr["depth_t_cap"] = cam_a.t_cap(self.dai, depth)
        return fr

    def alive(self) -> bool:
        try:
            return not self.dev.isClosed()
        except Exception:
            return False

    def health(self) -> dict:
        out = {"usb_speed": None, "chip_temp_c": None}
        try:
            out["usb_speed"] = self.dev.getUsbSpeed().name
            out["chip_temp_c"] = round(float(self.dev.getChipTemperature().average), 1)
        except Exception:
            pass
        return out

    def close(self) -> None:
        for step in ("pipe", "dev"):
            obj = getattr(self, step, None)
            try:
                if obj is not None:
                    obj.stop() if step == "pipe" else obj.close()
            except Exception:
                pass


class Server:
    """The PUB sockets, the read-only REP thread, and the frame loop that heals the source."""

    def __init__(self, a, open_source, ctx: zmq.Context | None = None):
        self.a, self.open_source = a, open_source
        self.run = os.urandom(4).hex()
        self.t_start = time.time()
        self.seq = 0
        self.state, self.err = "starting", ""
        self.reconnects = 0
        self.totals = {"rgb": 0, "depth": 0, "drops": 0, "bytes": 0}
        self.src = None
        self._info: dict = {}
        self._depth_info: dict | None = None
        self._lock = threading.Lock()
        self._backoff_i = 0
        self._reopen_at = 0.0
        self._last_frame = 0.0
        self._last_dev_seq = None
        self._win = self._new_window()
        self._t_print = time.monotonic()
        self.stereo = (
            {
                "mono": [int(x) for x in a.mono_size],
                "preset": a.preset,
                "confidence": a.confidence,
                "lr_check": True,
                "subpixel": bool(a.subpixel),
                "extended": bool(a.extended),
                "align": a.align,
                "depth_every": int(a.depth_every),
            }
            if a.depth
            else None
        )
        ctx = ctx or zmq.Context.instance()
        self._socks = []
        self.pub = self._bind(ctx, zmq.PUB, a.port)
        self.pub_depth = self._bind(ctx, zmq.PUB, a.depth_port) if a.depth else None
        rep = self._bind(ctx, zmq.REP, a.rep_port)
        self._closing = threading.Event()
        # the REP socket is handed to its thread here and never used from this one again
        self._rep_thread = threading.Thread(target=self._rep_loop, args=(rep,), daemon=True)
        self._rep_thread.start()

    def _bind(self, ctx, kind, port: int):
        s = ctx.socket(kind)
        s.setsockopt(zmq.LINGER, 0)
        if kind == zmq.PUB:
            s.setsockopt(zmq.SNDHWM, SNDHWM)
        try:
            s.bind(f"tcp://{self.a.bind}:{port}")
        except zmq.ZMQError:
            s.close(linger=0)
            for other in self._socks:
                other.close(linger=0)
            raise
        if kind == zmq.PUB:
            self._socks.append(s)
        return s

    @staticmethod
    def _new_window() -> dict:
        return {"t": time.monotonic(), "rgb": 0, "depth": 0, "bytes": 0}

    # ---- the REP thread (read-only) -------------------------------------------------------

    def _rep_loop(self, rep) -> None:
        try:
            while not self._closing.is_set():
                if rep.poll(200):
                    rep.send_json(self.answer(rep.recv()))
        finally:
            rep.close(linger=0)

    def answer(self, raw: bytes) -> dict:
        try:
            req = json.loads(raw)
            if not isinstance(req, dict):
                raise ValueError("not a JSON object")
        except (ValueError, UnicodeDecodeError) as e:
            return {"status": "error", "error": f"bad request: {e}", "t_server": time.time()}
        action = req.get("action")
        if action == "ping":
            return {"status": "ok", "t_server": time.time(), "t_client": req.get("t_client")}
        if action == "get_info":
            return {"status": "ok", "t_server": time.time(), **self.info()}
        return {
            "status": "error",
            "error": f"unknown action {action!r}: this REP is read-only (ping, get_info)",
            "t_server": time.time(),
        }

    def info(self) -> dict:
        with self._lock:
            src, di = dict(self._info), dict(self._depth_info or {})
            totals = dict(self.totals, reconnects=self.reconnects)
            state, err = self.state, self.err
        return {
            "device_id": src.get("device_id"),
            "depthai": src.get("depthai"),
            "usb_speed": src.get("usb_speed"),
            "socket": "CAM_A",
            "K": src.get("K"),
            "dist": src.get("dist"),
            "model": src.get("model"),
            "w": src.get("width"),
            "h": src.get("height"),
            "sensor_resolution": src.get("sensor_resolution"),
            "geometry": src.get("geometry"),
            "frame_geometry": src.get("frame_geometry"),
            "fps": self.a.fps,
            "quality": self.a.jpeg_quality,
            "stereo": self.stereo,
            "depth": (
                {k: di.get(k) for k in ("w", "h", "K", "dist", "geometry")} if self.stereo else None
            ),
            "baseline_m": di.get("baseline_m"),
            "fx_mono": di.get("fx_mono"),
            "ports": {
                "rgb": self.a.port,
                "rep": self.a.rep_port,
                "depth": self.a.depth_port if self.stereo else None,
            },
            "run": self.run,
            "t_start": self.t_start,
            "state": state,
            "err": err,
            "counters": totals,
        }

    # ---- the frame loop ---------------------------------------------------------------------

    def _adopt(self) -> None:
        with self._lock:
            self._info = dict(self.src.info)
            self._depth_info = dict(self.src.depth_info) if self.src.depth_info else None

    def _set_state(self, state: str, err: str = "") -> None:
        with self._lock:
            self.state, self.err = state, err

    def _lost(self, why: str) -> None:
        """Close the source and schedule the reopen: 2, 4, 8, then every 10 s."""
        if self.src is not None:
            try:
                self.src.close()
            except Exception:
                pass
            self.src = None
        delay = BACKOFF_S[min(self._backoff_i, len(BACKOFF_S) - 1)]
        self._backoff_i += 1
        self._reopen_at = time.monotonic() + delay
        self._last_dev_seq = None  # the device counts again from its own start
        with self._lock:
            self.reconnects += 1
            self.state, self.err = "down", why
        print(f"[head-oak] down: {why}; reopening in {delay:g} s", flush=True)

    def serve(self, stop: threading.Event | None = None) -> None:
        next_status = 0.0
        while stop is None or not stop.is_set():
            now = time.monotonic()
            if now >= next_status:
                self.publish_status()
                next_status = now + STATUS_EVERY_S
            if self.src is None:
                if now < self._reopen_at:
                    time.sleep(min(0.1, self._reopen_at - now))
                    continue
                self._set_state("starting", self.err)
                try:
                    self.src = self.open_source(self.a)
                except Exception as e:
                    self._lost(f"open failed: {type(e).__name__}: {e}")
                    continue
                self._adopt()
                self._last_frame = time.monotonic()
                continue
            try:
                fr = self.src.read(0.1)
            except Exception as e:
                self._lost(f"read failed: {type(e).__name__}: {e}")
                continue
            if fr is None:
                if not self.src.alive():
                    self._lost("the device closed (unplugged, or it crashed)")
                elif time.monotonic() - self._last_frame > NO_FRAME_S:
                    self._lost(f"no frame for {NO_FRAME_S:g} s")
                continue
            self._last_frame = time.monotonic()
            if self.state != "up":
                self._up()
            self.publish(fr)

    def _up(self) -> None:
        """The first frame after an (re)open: the frame geometry is known now; say it once."""
        self._backoff_i = 0
        self._adopt()
        self._set_state("up", "")
        i, d = self._info, self._depth_info
        fg = i.get("frame_geometry") or {}
        print(
            f"[head-oak] up: {i.get('device_id')} CAM_A {i.get('width')}x{i.get('height')} "
            f"geometry {i.get('geometry')} (frame dist {fg.get('dist')})",
            flush=True,
        )
        if d:
            print(
                f"[head-oak] depth {d['w']}x{d['h']} aligned to CAM_A: geometry {d['geometry']} "
                f"K {d['K']} dist {d['dist']} baseline {d['baseline_m']} m",
                flush=True,
            )

    def publish(self, fr: dict) -> None:
        a, i, d = self.a, self._info, self._depth_info
        self.seq += 1
        seq = self.seq
        has_depth = fr.get("depth") is not None and self.pub_depth is not None
        has_depth = has_depth and seq % a.depth_every == 0
        dev_seq = fr["dev_seq"]
        if self._last_dev_seq is not None and dev_seq > self._last_dev_seq + 1:
            with self._lock:
                self.totals["drops"] += dev_seq - self._last_dev_seq - 1
        self._last_dev_seq = dev_seq
        nbytes = 0
        t_pub = time.time()
        if has_depth:
            dmeta = {
                "seq": seq,
                "run": self.run,
                "t": fr["depth_t_cap"],
                "t_cap": fr["depth_t_cap"],
                "t_pub": t_pub,
                "w": fr["depth_w"],
                "h": fr["depth_h"],
                "fmt": "u16",
                "units": "mm",
                "invalid": 0,
                "aligned_to": "CAM_A",
                "geometry": d.get("geometry"),
                "K": d.get("K"),
                "dist": d.get("dist"),
                "baseline_m": d.get("baseline_m"),
                "fx_mono": d.get("fx_mono"),
                "stereo": self.stereo,
                "dt_rgb_ms": round((fr["depth_t_cap"] - fr["t_cap"]) * 1000.0, 3),
            }
            # depth first: a consumer that sees `depth: true` on the rgb frame finds it waiting
            parts = [b"oak_depth", json.dumps(dmeta).encode(), fr["depth"]]
            nbytes += self._send(self.pub_depth, parts)
        meta = {
            "seq": seq,
            "run": self.run,
            "t": fr["t_cap"],
            "t_cap": fr["t_cap"],
            "t_pub": t_pub,
            "w": i.get("width"),
            "h": i.get("height"),
            "format": "jpeg",
            "socket": "CAM_A",
            "geometry": i.get("geometry"),
            "device_id": i.get("device_id"),
            "K": i.get("K"),
            "dist": i.get("dist"),
            "model": i.get("model"),
            "fps": a.fps,
            "quality": a.jpeg_quality,
            "dev_seq": dev_seq,
            "depth": has_depth,
            "frame_geometry": i.get("frame_geometry"),
        }
        nbytes += self._send(self.pub, [b"oak_rgb", json.dumps(meta).encode(), fr["jpeg"]])
        with self._lock:
            self.totals["rgb"] += 1
            self.totals["depth"] += int(has_depth)
            self.totals["bytes"] += nbytes
        self._win["rgb"] += 1
        self._win["depth"] += int(has_depth)
        self._win["bytes"] += nbytes

    @staticmethod
    def _send(sock, parts: list) -> int:
        try:
            sock.send_multipart(parts, zmq.NOBLOCK)
        except zmq.Again:
            return 0
        return sum(len(p) for p in parts)

    def publish_status(self) -> None:
        w, now = self._win, time.monotonic()
        dt = max(1e-6, now - w["t"])
        health = self.src.health() if self.src is not None else {}
        with self._lock:
            meta = {
                "t": time.time(),
                "run": self.run,
                "state": self.state,
                "device_id": self._info.get("device_id"),
                "usb_speed": health.get("usb_speed") or self._info.get("usb_speed"),
                "chip_temp_c": health.get("chip_temp_c"),
                "fps_rgb": round(w["rgb"] / dt, 2),
                "fps_depth": round(w["depth"] / dt, 2),
                "mbps": round(w["bytes"] * 8 / dt / 1e6, 3),
                "drops": self.totals["drops"],
                "reconnects": self.reconnects,
                "err": self.err,
            }
        self._send(self.pub, [b"oak_status", json.dumps(meta).encode(), b""])
        self._win = self._new_window()
        if self.a.stats_every and now - self._t_print >= self.a.stats_every:
            self._t_print = now
            print(
                f"[head-oak] {meta['state']:8s} {meta['fps_rgb']:5.1f} fps rgb "
                f"{meta['fps_depth']:5.1f} depth {meta['mbps']:6.2f} Mbps "
                f"drops {meta['drops']} reconnects {meta['reconnects']}"
                + (f" temp {meta['chip_temp_c']} C" if meta["chip_temp_c"] is not None else ""),
                flush=True,
            )

    def close(self) -> None:
        self._closing.set()
        if self.src is not None:
            try:
                self.src.close()
            finally:
                self.src = None
        self._rep_thread.join(timeout=1.0)
        for s in self._socks:
            s.close(linger=0)


def _device_ids(info) -> set[str]:
    ids = set()
    for name in ("getDeviceId", "getMxId"):
        try:
            ids.add(str(getattr(info, name)()))
        except Exception:
            pass
    for name in ("deviceId", "mxid", "name"):
        v = getattr(info, name, None)
        if isinstance(v, str) and v:
            ids.add(v)
    return ids


def usb_oaks(root: Path | None = None) -> int | None:
    """Movidius (03e7) devices on the USB bus, from sysfs; None where there is no sysfs.

    An OAK enumerates as 03e7 whether it is unbooted (2485) or booted (f63b), so this is the
    `lsusb | grep 03e7` answer (`just groot-oak-usb`), without importing depthai.
    """
    root = root or USB_SYSFS
    if not root.is_dir():
        return None
    n = 0
    for dev in root.iterdir():
        try:
            n += (dev / "idVendor").read_text().strip() == "03e7"
        except OSError:
            pass
    return n


def process_age_s() -> float:
    """Seconds since this process started, from /proc (0.0 where there is none).

    The supervisor's survival window runs from its Popen, so the preflight budget has to include
    the interpreter's start and the numpy / zmq imports, not only main()'s share
    (unmeasured on a loaded Thor; 0.10-0.16 s for the whole exit on a
    Mac). starttime is field 22 of /proc/self/stat, in clock ticks since boot; the fields are
    split after the last ')', since the command name may hold spaces and parentheses.
    """
    try:
        start_ticks = int(PROC_STAT.read_text().rsplit(")", 1)[1].split()[19])
        uptime_s = float(PROC_UPTIME.read_text().split()[0])
        return max(0.0, uptime_s - start_ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError):
        return 0.0


def preflight(a, t0: float) -> str | None:
    """Why this unit must not start (exit 2), or None. Returns within PREFLIGHT_S of t0 (the
    process's start when run as the unit), and always asks the bus at least once.

    Polled, not asked once: after a close the OAK drops off USB and re-enumerates for a moment,
    and a restart must not read that as "unplugged". Without --device-id the bus is read from
    sysfs, because importing depthai can take a good part of the supervisor's 1.5 s window.
    """
    held = cam_a.oak_holders(exclude_pids=cam_a.own_pids())
    if held:
        return (
            "the OAK is held by another process (access is exclusive):\n"
            + "".join(f"          {line}\n" for line in held)
            + "          stop it first: just groot-oak-stop"
        )
    if not a.device_id and usb_oaks() is not None:
        count = usb_oaks
    else:
        try:
            import depthai as dai  # noqa: PLC0415
        except ImportError as e:
            return f"depthai is not importable ({e}): run this from backends/g1_real/venv"
        lister = getattr(dai.Device, "getAllConnectedDevices", None)
        lister = lister or dai.Device.getAllAvailableDevices

        def count():
            found = list(lister())
            if a.device_id:
                found = [d for d in found if a.device_id in _device_ids(d)]
            return len(found)

    while not count():
        if time.monotonic() - t0 >= PREFLIGHT_S:
            which = f" with id {a.device_id}" if a.device_id else ""
            return (
                f"no OAK{which} on the USB bus: `just groot-oak-usb` shows whether 03e7 "
                "enumerates; `just groot-oak-recover` after a crash"
            )
        time.sleep(0.1)
    return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--source", choices=("oak", "fake"), default="oak")
    ap.add_argument("--port", type=int, default=PORT, help="PUB: oak_rgb and oak_status")
    ap.add_argument("--rep-port", type=int, default=REP_PORT, help="REP: ping, get_info")
    ap.add_argument(
        "--bind",
        default="0.0.0.0",
        help="0.0.0.0 like theta's :5571, so the Mac deck, recorder and wire_check reach it; "
        "127.0.0.1 keeps the head camera off the LAN",
    )
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--device-id", default="", help="the OAK's id when several are attached")
    ap.add_argument("--depth", action="store_true", help="stereo depth aligned to CAM_A")
    ap.add_argument("--depth-port", type=int, default=DEPTH_PORT, help="PUB: oak_depth")
    ap.add_argument(
        "--depth-every", type=int, default=2, help="publish depth for every Nth seq (host side)"
    )
    ap.add_argument("--mono-size", type=int, nargs=2, default=[640, 400], metavar=("W", "H"))
    ap.add_argument(
        "--depth-size",
        type=int,
        nargs=2,
        default=[1280, 800],
        metavar=("W", "H"),
        help="the aligned depth's size (640 400 is the fallback if the device cannot keep up)",
    )
    ap.add_argument("--subpixel", action="store_true", help="sub-pixel disparity (1/8 px)")
    ap.add_argument(
        "--extended", action="store_true", help="extended disparity (A/B only; not with subpixel)"
    )
    ap.add_argument("--align", choices=("imagealign", "stereo"), default="imagealign")
    ap.add_argument(
        "--preset",
        default=PRESET,
        choices=(
            "DEFAULT",
            "ACCURACY",
            "DENSITY",
            "FAST_ACCURACY",
            "FAST_DENSITY",
            "HIGH_DETAIL",
            "ROBOTICS",
        ),
        help="StereoDepth preset (A/B; the effective confidence is logged)",
    )
    ap.add_argument(
        "--confidence",
        type=int,
        default=None,
        help="A/B only: StereoDepth confidence threshold 0..255, set after the preset",
    )
    ap.add_argument(
        "--stats-every", type=float, default=5.0, help="seconds between log lines (0 = quiet)"
    )
    a = ap.parse_args(argv)
    if a.subpixel and a.extended:
        ap.error(
            "--subpixel and --extended cannot be combined: depthai 3.8.0 documents them as "
            "incompatible (StereoDepth.setSubpixel / setExtendedDisparity)"
        )
    if a.depth_every < 1:
        ap.error("--depth-every must be >= 1")
    if not 1 <= a.jpeg_quality <= 100:
        ap.error("--jpeg-quality must be 1..100")
    if a.fps <= 0:
        ap.error("--fps must be > 0")
    return a


def _install_sigterm() -> None:
    """Make SIGTERM unwind like Ctrl-C so the OAK is actually CLOSED.

    Python turns SIGINT into KeyboardInterrupt but lets SIGTERM kill the process
    outright, so `finally: src.close()` would never run under `pkill` — the way
    every stop and restart happens. An un-closed Myriad X can be left in a bad
    state and DROP OFF THE USB BUS entirely, which then reads as "camera
    unplugged": `lsusb` shows no 03e7 device at all and depthai reports zero,
    indistinguishable from a real cable fault. The crash it logs:
    "Device with id ... has crashed".

    Raising KeyboardInterrupt reuses the existing shutdown path rather than
    adding a second one that could drift from it.
    """
    def _term(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _term)
        except (ValueError, OSError):  # not on the main thread / unsupported
            pass


def _install_signals() -> None:
    # SIGINT explicitly too: a child started with SIGINT ignored (a background job) inherits
    # the ignore, and the supervisor stops its units with SIGINT to the process group.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    _install_sigterm()


def main(argv=None, t0: float | None = None) -> int:
    """t0 is time.monotonic() at the process's start: the script passes it; a caller inside a
    longer-lived process (the tests) gets now."""
    t0 = time.monotonic() if t0 is None else t0
    a = parse_args(argv)
    if a.source == "oak":
        why = preflight(a, t0)
        if why:
            print(f"[head-oak] {why}", flush=True)
            return 2
    _install_signals()
    srv = None
    try:
        try:
            srv = Server(a, OakSource if a.source == "oak" else FakeSource)
        except zmq.ZMQError as e:
            print(f"[head-oak] cannot bind on {a.bind}: {e}", flush=True)
            return 2
        depth = (
            f" · depth PUB :{a.depth_port} every {a.depth_every} ({a.align}, "
            f"{'subpixel' if a.subpixel else 'extended' if a.extended else 'integer'})"
            if a.depth
            else ""
        )
        print(
            f"[head-oak] PUB tcp://{a.bind}:{a.port} (oak_rgb, oak_status) · REP :{a.rep_port}"
            f"{depth} · source={a.source} {a.fps:g} fps q{a.jpeg_quality} run {srv.run}",
            flush=True,
        )
        srv.serve()
    except KeyboardInterrupt as e:
        print(f"[head-oak] stopping ({str(e) or 'SIGINT'})", flush=True)
    finally:
        if srv is not None:
            srv.close()
            print(f"[head-oak] closed the {a.source} source", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(t0=time.monotonic() - process_age_s()))
