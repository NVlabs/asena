"""Sensor streaming server. Runs ON the G1's Jetson. Read-only w.r.t. the robot.

Publishes over ZMQ PUB (tcp), multipart [topic, meta_json, payload]:
    rgb    JPEG-encoded color frame
    depth  PNG-16 encoded aligned depth (units: depth_scale metres)
    state  rt/lowstate summary (JSON meta only, empty payload)
Plus a REP socket answering {"action":"ping","t_client":..} -> {"status":"ok","t_server":..}
so the client can measure RTT and estimate clock offset.

    venv/bin/python stream_server.py [--hz 10] [--pub-port 5561] [--rep-port 5560]
                                     [--jpeg-quality 80] [--no-depth] [--no-state]
"""

import argparse
import collections
import json
import sys
import threading
import time

import numpy as np
import zmq

PYBIND_SDK = "/home/unitree/g1_teleop_deploy/unitree_sdk2_pybind"
CONFIGS = [(640, 480, 30), (640, 480, 15), (640, 480, 6), (424, 240, 15), (424, 240, 6)]

# ---- subsystem status registry (published on topic 'status' every 2 s) ---------
_STATUS_LOCK = threading.Lock()
_STATUS: dict = {"subsystems": {}, "log": collections.deque(maxlen=40),
                 "t_start": time.time()}


def slog(subsystem: str, state: str, msg: str) -> None:
    """Record a subsystem state transition + a timestamped log line (and print)."""
    with _STATUS_LOCK:
        _STATUS["subsystems"][subsystem] = state
        _STATUS["log"].append(f"{time.strftime('%H:%M:%S')} [{subsystem}] {msg}")
    # timestamp on the process log too — a camera stall found hours later is
    # only diagnosable if it can be correlated with the episode that hit it
    print(f"[server] {time.strftime('%H:%M:%S')} {subsystem}: {msg}", flush=True)


def set_state(subsystem: str, state: str) -> None:
    """Update a subsystem state without adding a log line (for rolling counters)."""
    with _STATUS_LOCK:
        _STATUS["subsystems"][subsystem] = state


def status_loop(pub: zmq.Socket, pub_lock: threading.Lock) -> None:
    while True:
        with _STATUS_LOCK:
            meta = {"t": time.time(),
                    "uptime_s": round(time.time() - _STATUS["t_start"], 0),
                    "subsystems": dict(_STATUS["subsystems"]),
                    "log": list(_STATUS["log"])}
        with pub_lock:
            pub.send_multipart([b"status", json.dumps(meta).encode(), b""])
        time.sleep(2)


def start_realsense():
    import pyrealsense2 as rs

    pipe = rs.pipeline()
    for w, h, fps in CONFIGS:
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        try:
            profile = pipe.start(cfg)
            slog("realsense", "up", f"streaming {w}x{h}@{fps}")
            break
        except RuntimeError:
            profile = None
    if profile is None:
        raise RuntimeError("no RealSense stream config accepted")
    align = rs.align(rs.stream.color)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    intrinsics = {"width": intr.width, "height": intr.height, "fx": intr.fx,
                  "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy}
    return pipe, align, scale, intrinsics


def start_lowstate(iface: str):
    """Subscribe rt/lowstate; returns a dict updated in-place by the DDS callback.

    Only on a NIC named by --iface: rt/lowstate is a single-owner subscription the drive
    server holds for the wireless e-stop, so it is never taken by default."""
    if not iface:
        raise RuntimeError("no --iface (the drive server owns rt/lowstate)")
    sys.path.insert(0, PYBIND_SDK)
    from unitree_sdk2py_fast.core.channel import (
        ChannelFactoryInitialize,
        ChannelSubscriber,
    )
    from unitree_sdk2py_fast.idl.unitree_hg.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, iface)
    latest = {}

    def on_msg(msg):
        imu = getattr(msg, "imu_state", None)
        latest.update(
            t=time.time(),
            mode_machine=getattr(msg, "mode_machine", None),
            rpy=list(getattr(imu, "rpy", [])) if imu else [],
            quat=list(getattr(imu, "quaternion", [])) if imu else [],
            gyro=list(getattr(imu, "gyroscope", [])) if imu else [],
            accel=list(getattr(imu, "accelerometer", [])) if imu else [],
            # full joint vector for the body-wire consumers:
            # motor order == MuJoCo hinge order (official Unitree model)
            joints=[float(m.q) for m in getattr(msg, "motor_state", [])[:29]],
        )

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_msg, 10)
    return latest, sub  # caller must hold `sub` — GC would tear down the subscription


def start_odometry(iface: str):
    """rt/odommodestate (firmware fused pose) for the base pose; optional.

    Runs in a SUBPROCESS (stream/odom_feed.py): the fast pybind (lowstate, in
    this process) and cyclonedds-python cannot share a process — both create
    CycloneDDS domain 0 and the second init fails, either order (verified on
    the Jetson). The child pipes JSON lines; a reader thread fills `latest`.
    """
    import os
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    dds_lib = os.path.normpath(os.path.join(here, "..", "thirdparty",
                                            "cyclonedds-install", "lib"))
    env["LD_LIBRARY_PATH"] = dds_lib + ":" + env.get("LD_LIBRARY_PATH", "")
    try:
        proc = subprocess.Popen(
            [sys.executable, os.path.join(here, "odom_feed.py"), iface],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, text=True)
    except Exception:  # noqa: BLE001
        return {}, None
    latest: dict = {}

    def reader():
        for line in proc.stdout:
            try:
                latest.update(json.loads(line))
            except ValueError:
                continue

    threading.Thread(target=reader, daemon=True).start()
    return latest, proc


def lidar_loop(pub: zmq.Socket, pub_lock: threading.Lock, host_ip: str,
               publish_hz: float = 10.0, max_pts: int = 12000,
               force: bool = False) -> None:
    """Claim the Mid-360 point/IMU streams and publish thinned batches on 'lidar'.

    Runs in its own thread on its own cadence (lidar is not camera-paced).

    TWO THINGS THAT LOOK LIKE REASONS TO GIVE UP, both benign in practice:

    *No beacon.* The beacon is an info-push to `state_info_host`, so it is
    silent whenever the lidar is aimed at some OTHER machine — which is exactly
    when we need to talk to it, to claim it back. And it reverts to the factory
    target on every power cycle, because the host config lives in runtime keys
    rather than flash. So a silent beacon is the NORMAL state after a reboot,
    not a fault. We fall back to the CRC variants recorded for this device, and
    the read-only query below is what proves them: the device drops frames with
    a wrong CRC silently, so an ACK IS byte-exact verification.

    *Another host owns the stream.* On the G1 that host is 192.168.123.161,
    measured dead (the DDS cloud carries no data). `force` is still required to take it,
    because "nobody is listening" is an observation, not an invariant.
    """
    import os
    import select as _select
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from livox import mid360

    # Empty means autodetect: our address on the lidar's subnet, taken from the
    # routing table rather than assumed.
    host_ip = host_ip or mid360.local_ip()
    if not host_ip:
        slog("lidar", "down", "disabled: no address on the lidar subnet")
        return

    li = mid360.Mid360(host_ip)
    fr, _, _ = li.listen_beacon()
    if fr is None or li.crc is None:
        li.crc = mid360.ASSUMED_CRC
        slog("lidar", "warn", "no beacon; assuming this device's recorded CRC")
    q = li.query()
    if not q:
        slog("lidar", "down", "disabled: no ACK to a read-only query — CRC "
                              "unverified, refusing to transmit config")
        return
    owner = q.get("pointcloud_host", {}).get("ip", "")
    if owner not in ("", "0.0.0.0", host_ip) and not force:
        slog("lidar", "down", f"disabled: point stream owned by {owner} "
                              f"(pass --lidar-force to take it)")
        return
    if owner not in ("", "0.0.0.0", host_ip):
        slog("lidar", "warn", f"claiming from {owner} (--lidar-force)")
    li.claim()
    ps, im = mid360.open_data_socket("point"), mid360.open_data_socket("imu")
    slog("lidar", "up", "claimed — streaming points")

    batches: list = []
    last_imu = {}
    #: FULL-RATE IMU relay (for the SLAM lane): the Mid-360's internal IMU
    #: at ~200 Hz, batched between publish ticks and shipped on its own topic
    #: as float32 rows [t_s, gx, gy, gz, ax, ay, az] in the RAW SENSOR frame.
    #: Deliberately NOT flipped like the point cloud: a SLAM consumes lidar +
    #: IMU in one consistent sensor frame with the factory identity extrinsic
    #: — flipping one and not the other breaks gravity alignment. Points on
    #: the "lidar" topic stay FLU for every existing consumer;
    #: an odometry bridge that wants matching frames un-flips the cloud.
    imu_rows: list = []
    t_pub = t_beat = time.monotonic()
    n_rx = 0
    try:
        while True:
            ready, _, _ = _select.select([ps, im], [], [], 0.2)
            for s in ready:
                try:
                    pkt, _ = s.recvfrom(65535)
                except OSError:
                    continue
                if s is ps:
                    out = mid360.parse_point_packet(pkt)
                    if out is not None:
                        batches.append(out[1])
                        n_rx += 1
                else:
                    out = mid360.parse_imu_packet(pkt)
                    if out is not None:
                        last_imu = {"gyro": list(out[1]), "accel": list(out[2])}
                        imu_rows.append((out[0] * 1e-9,) + tuple(out[1])
                                        + tuple(out[2]))
            now = time.monotonic()
            if now - t_beat >= 10.0:
                set_state("lidar", f"up ({n_rx} pkts/10s)" if n_rx else "silent (0 pkts/10s)")
                if not n_rx:
                    slog("lidar", "silent", "0 pkts/10s — lidar may be in error "
                         "state (mid360.py reboot)")
                n_rx, t_beat = 0, now
            if now - t_pub >= 1.0 / publish_hz and batches:
                pts = np.vstack(batches)
                pts = pts[np.any(pts[:, :3] != 0.0, axis=1)]  # drop Livox no-return
                if len(pts) > max_pts:
                    pts = pts[:: len(pts) // max_pts + 1]
                # The Mid-360 is mounted UPSIDE DOWN (dome to the floor): the
                # raw sensor frame is rolled 180 deg about x, so negate BOTH
                # y and z — the correction sensor_tests/test_lidar_extrinsic.py
                # establishes. Without it every consumer that derives frame
                # from meta treats the cloud as already-FLU: the deck's BEV
                # draws left-right mirrored, the obstacle band selects content
                # 2 m above the real floor (measured: dominant plane at body
                # z +2.25 where the floor must read 0.00), and only the
                # front/back symmetry of walls keeps straight-line guard stops
                # looking sane. Fix at the source, declare the frame, and let
                # downstream stay dumb.
                pts[:, 1] = -pts[:, 1]
                pts[:, 2] = -pts[:, 2]
                meta = {"t": time.time(), "n": int(len(pts)), "fmt": "f32x4",
                        "window_s": round(now - t_pub, 3), "lidar_imu": last_imu,
                        "frame": "flu"}
                with pub_lock:
                    pub.send_multipart([b"lidar", json.dumps(meta).encode(),
                                        pts.astype(np.float32).tobytes()])
                    if imu_rows:
                        arr = np.asarray(imu_rows, np.float32)
                        pub.send_multipart([
                            b"imu",
                            json.dumps({"t": time.time(), "n": len(imu_rows),
                                        "fmt": "f32x7",
                                        "cols": "t_s,gx,gy,gz,ax,ay,az",
                                        "frame": "raw_sensor"}).encode(),
                            arr.tobytes()])
                batches, imu_rows, t_pub = [], [], now
    except Exception:
        import traceback
        print("[server] lidar thread DIED:\n" + traceback.format_exc(), flush=True)


#: Runtime Theta resolution, as a LEASE rather than a mode switch.
#:
#: The default is 4K with no expiry. A 2K request lowers it; a consumer that
#: wants 4K (the facade, for a pano) re-asserts a time-limited 4K lease; and
#: --theta-mode is the unit's FLOOR. The panorama costs ~690 KB/frame at 4K
#: against ~185 KB at 2K.
#:
#: A LEASE, not a flag, because the alternative is a released-on-exit resource
#: held by a process that can crash, be SIGKILLed by the supervisor, or simply
#: stop mid-run. Any of those would strand the camera at 4K with nobody to turn
#: it down, and nothing would look wrong. Here the requester re-asserts while it
#: works and the camera drops back on its own.
#
# WHY 4K BY DEFAULT: a 2K->4K switch was MEASURED at 10.7 s — gstreamer tears
# the pipeline down and renegotiates with the camera, publishing nothing in
# between, and `_fresh` waits it out. Dead time at the worst possible moment.
# Holding 4K costs ~10.6 MB/s on the wire (707 KB x 15 Hz) — fine on localhost
# and ~85 Mb/s to the deck over gigabit.
_THETA = {"want": "4K", "until": float("inf"), "hz": {"2K": 10, "4K": 5}}
_THETA_LOCK = threading.Lock()


def theta_want() -> str:
    """The resolution the camera should be at right now."""
    with _THETA_LOCK:
        if _THETA["want"] == "4K" and time.time() >= _THETA["until"]:
            _THETA["want"] = "2K"
        return _THETA["want"]


def theta_lease(mode: str, lease_s: float) -> dict:
    with _THETA_LOCK:
        if mode == "4K":
            _THETA["want"] = "4K"
            # Extend, never shorten: two concurrent requesters must not be able
            # to cut each other's lease short.
            _THETA["until"] = max(_THETA["until"], time.time() + lease_s)
        else:
            _THETA["want"], _THETA["until"] = "2K", 0.0
        return {"mode": _THETA["want"],
                "expires_in_s": round(max(0.0, _THETA["until"] - time.time()), 1)}


#: Theta health via PTP, polled GENTLY (the Imaging interface coexists with
#: the UVC stream — verified on the robot, four probes, zero disturbance;
#: still, one short session per minute, never more). 0xD80D is the THETA
#: error register — its bits include the high-temperature warning, which is
#: the closest thing the camera offers to a thermometer and arrives BEFORE
#: the thermal stall. No register read = fields absent, never fatal.
_THETA_HEALTH: dict = {"t": 0.0}


def _theta_ptp_poll() -> None:
    import re
    import subprocess
    while True:
        time.sleep(60)
        try:
            out = subprocess.run(
                ["gphoto2", "--get-config", "/main/other/d80d",
                 "--get-config", "/main/status/batterylevel"],
                capture_output=True, text=True, timeout=15).stdout
            cur = re.findall(r"Current:\s*(\S+)", out)
            if len(cur) >= 2:
                err = int(cur[0], 0)
                _THETA_HEALTH.update(
                    t=time.time(), cam_err=err,
                    cam_hot=bool(err),          # any error bit = say so
                    cam_batt=cur[1])
        except Exception:  # noqa: BLE001 — health is a garnish
            pass


threading.Thread(target=_theta_ptp_poll, daemon=True).start()



def roll_equirect(jpg: bytes, lon_deg: float, quality: int = 88) -> bytes:
    """Yaw an equirectangular JPEG about the vertical axis by ``lon_deg``.

    THE MOUNT, NOT THE CAMERA. Everything downstream assumes the robot's
    forward sits at the frame's horizontal CENTRE — `equirect_to_cardinals`
    crops the front view there, and the deck ticks FRONT there. A 360 camera
    clamped to the mast facing backwards satisfies
    none of that while producing views that look perfectly reasonable and
    point 180 degrees from where they claim. That is the failure this undoes,
    and it is worse than no camera: a wrong view is still actionable.

    ``lon_deg`` is how far the camera's optical forward sits to the RIGHT of
    the robot's forward. The robot's forward therefore appears at column
    ``0.5 - lon/360``, and bringing it to the centre means shifting content
    RIGHT by ``lon/360`` of the width — positive np.roll on axis 1.

    lon_deg == 0 returns the input BYTES UNCHANGED. That matters: the Insta
    path is a pure MJPEG pass-through, and a correctly mounted camera must not
    pay a decode and a re-encode (nor the generation loss) for a no-op.

    RE-ENCODED WITH THE SOURCE'S OWN QUANTIZATION TABLES, not a quality
    number. Measured on a real 2880x1440 X5 frame: qtables give 510 KB and
    53.6 dB against the ideal roll, where quality=88 gave 704 KB (+38 % on the
    wire, and this frame goes to the deck over the network and into the flight
    recorder) at 49.7 dB — worse on both axes. The reason it is nearly free is
    alignment: a 180 degree shift of a 2880-wide frame is 1440 px, an exact
    multiple of the 8 px DCT block, so the blocks land back on themselves and
    the same tables reproduce almost the same coefficients. An offset that is
    NOT a multiple of 8 px loses that and simply re-encodes normally.
    """
    shift_frac = (float(lon_deg) / 360.0) % 1.0
    if shift_frac == 0.0:
        return jpg
    import io

    from PIL import Image
    im = Image.open(io.BytesIO(jpg))
    qtables = getattr(im, "quantization", None)
    arr = np.asarray(im.convert("RGB"))
    out = np.roll(arr, int(round(arr.shape[1] * shift_frac)), axis=1)
    buf = io.BytesIO()
    kw = {"qtables": qtables} if qtables else {"quality": quality}
    Image.fromarray(out).save(buf, format="JPEG", **kw)
    return buf.getvalue()


def insta_loop(pub: zmq.Socket, pub_lock: threading.Lock,
               publish_hz: int = 5, device: str = "/dev/video0",
               width: int = 2880, height: int = 1440,
               lon_deg: float = 180.0) -> None:
    """Stream an Insta360 X5 (WEBCAM mode) as topic 'rgb360' (equirect JPEG).

    SAME WIRE AS THE THETA, deliberately: topic, meta keys and the
    equirectangular contract are identical, so the facade, the agent's pano
    and the deck do not know or care which camera is on the mast.

    IT IS NOT AN UPGRADE — IT IS A TRADE, and the trade goes against
    resolution. The Theta X runs 3840x1920 (7.4 MP, 10.7 px/deg) at a
    measured 6.1 Hz; the X5 tops out at 2880x1440 (4.1 MP, 8.0 px/deg) but
    sustains 29. So the Theta is the sharper sensor by ~1.8x in pixels and
    ~33% angularly, which is what tells when reading a sign across a room or
    cropping a tight detection box. Do not let `--theta-mode 2K` mislead you
    into thinking otherwise: that flag is a FLOOR, `_THETA["want"]` is "4K"
    with `until` at infinity, and the deployed Theta runs 4K permanently.

    What the X5 wins is everything else: 4.8x the frame rate, and no LIVE-mode
    dropouts (the Theta falls asleep and leaves USB several times an hour,
    which is the whole reason theta_loop carries so much self-healing).

    Simpler than the Theta path in PLUMBING, then. Ricoh's USB protocol is
    non-standard — H.264 over a vendor interface, needing the patched
    `gstthetauvc` plugin, a hardware decode and a re-encode. The X5 in webcam
    mode is a plain UVC device that already emits MJPEG, so this pipeline
    DECODES NOTHING: v4l2src straight to fdsink, and the same SOI/EOI split
    below. Measured on the Thor: image/jpeg 2880x1440 @30 and
    1920x1080 @30 are the only two caps offered.

    Take the 2:1 mode. 2880x1440 is the full equirect (verified by eye — the
    ceiling stretches across the top, the floor across the bottom, and the
    same wall wraps to both edges); 1920x1080 is 16:9 and is NOT a full
    sphere, so feeding it to equirect_to_cardinals would yield four crops
    that look like views and point nowhere real.

    ORIENTATION IS A MOUNT PROPERTY, NOT A CAMERA ONE. Everything downstream
    assumes lon=0 (the robot's forward) sits at the horizontal CENTRE of the
    frame. That holds for the Theta as mounted; it does NOT hold for the X5 —
    checked on the robot, the frame comes back with front and
    back swapped, exactly what a camera clamped to the mast facing backwards
    produces. `lon_deg` corrects it, defaulting to the 180 that this mount
    measures, and the applied value rides in the meta so a frame can always be
    interrogated for how it was rotated.

    The correction costs a decode and a re-encode on PUBLISHED frames only —
    5/s, not the producer's 30 — and nothing at all when lon_deg is 0. Set it
    to 0 if the camera is ever remounted facing forward; do not leave it
    guessing, because a wrong view is still actionable and is therefore worse
    than no view. Verify it: face the robot at something
    recognisable and check it lands in the middle column.
    """
    import os
    import subprocess

    def pipeline() -> list[str]:
        # Same leaky, shallow queue as the Theta path and for the same reason:
        # on a LIVE feed a full queue must drop frames, not block upstream and
        # accumulate latency the freshness gate cannot see.
        return ["gst-launch-1.0", "-q",
                "v4l2src", f"device={device}", "!",
                f"image/jpeg,width={width},height={height},framerate=30/1", "!",
                "queue", "leaky=downstream", "max-size-buffers=2",
                "max-size-time=0", "max-size-bytes=0", "!",
                "fdsink", "fd=1"]

    INSTA_USB_ID = "2e1a:0005"      # X5 in webcam mode
    seq = 0
    state = ""

    def log_state(new: str, msg: str) -> None:
        nonlocal state
        if state != new:
            slog("insta360", new, msg)
            state = new

    import select as _select

    def read_chunk(proc) -> bytes:
        r, _, _ = _select.select([proc.stdout], [], [], 5.0)
        if not r:
            raise RuntimeError("no data for 5s (camera unplugged/stalled)")
        chunk = os.read(proc.stdout.fileno(), 1 << 16)
        if not chunk:
            raise RuntimeError(f"pipeline ended (rc={proc.poll()})")
        return chunk

    SOI, EOI = b"\xff\xd8\xff", b"\xff\xd9"
    while True:      # self-healing, like the Theta: USB cameras come and go
        # Look before touching (as on the Theta): opening the stream while
        # the camera is absent or mode-switching can wedge its USB stack.
        if subprocess.run(["lsusb", "-d", INSTA_USB_ID],
                          capture_output=True).returncode != 0:
            log_state("waiting", "no Insta360 in WEBCAM mode on USB "
                      f"({INSTA_USB_ID}) — checking every 10s. The X5 defaults "
                      "to U-Disk; webcam mode is chosen on the camera itself.")
            time.sleep(10)
            continue
        proc = None
        try:
            proc = subprocess.Popen(pipeline(), stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL)
            buf = bytearray()
            PRODUCER_FPS = 30                    # the caps say 30 and it holds
            every = max(1, round(PRODUCER_FPS / max(1, publish_hz)))
            n_raw = 0
            while True:
                buf += read_chunk(proc)
                while True:
                    soi = buf.find(SOI)
                    if soi < 0:
                        del buf[:-2]
                        break
                    eoi = buf.find(EOI, soi + 3)
                    if eoi < 0:
                        if soi > 0:
                            del buf[:soi]
                        break
                    jpg = bytes(buf[soi:eoi + 2])
                    del buf[:eoi + 2]
                    log_state("up", f"streaming {width}x{height} (publishing "
                                    f"<={publish_hz}/s of {PRODUCER_FPS})")
                    n_raw += 1
                    if n_raw % every:
                        continue
                    jpg = roll_equirect(jpg, lon_deg)
                    meta = {"seq": seq, "t": time.time(), "w": width,
                            "h": height, "format": "jpeg",
                            "projection": "equirectangular",
                            "camera": "insta360_x5",
                            # what was applied, not what was configured
                            "lon_offset_deg": float(lon_deg)}
                    with pub_lock:
                        pub.send_multipart([b"rgb360",
                                            json.dumps(meta).encode(), jpg])
                    seq += 1
        except Exception as e:  # noqa: BLE001
            log_state("down", f"down: {e} — retrying every 10s")
        finally:
            if proc is not None:
                proc.kill()
        time.sleep(10)


def theta_loop(pub: zmq.Socket, pub_lock: threading.Lock,
               publish_hz: int = 5, mode: str = "2K") -> None:
    """Stream the Ricoh Theta X (LIVE mode) as topic 'rgb360' (equirect JPEG).

    Fully hardware path: gstthetauvc (patched for Theta X) -> Jetson H264 decoder
    -> Jetson JPEG encoder (nvjpegenc). Python only splits the JPEG byte stream
    into frames and throttles publishing — no per-pixel work, so 2K/4K both run
    at the camera's full 30 fps upstream of the throttle.
    """
    import os
    import subprocess

    third = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "thirdparty")
    env = dict(os.environ)
    env["GST_PLUGIN_PATH"] = f"{third}/gst-plugins"
    env["LD_LIBRARY_PATH"] = (f"{third}/theta-install/lib:"
                              + env.get("LD_LIBRARY_PATH", ""))
    # No videorate: thetauvcsrc doesn't timestamp buffers, which breaks it (verified
    # empirically). Throttling happens Python-side on the encoded JPEG stream.
    def pipeline(m: str) -> list[str]:
        # LEAKY, SHALLOW QUEUE. A bare `queue` takes GStreamer's defaults —
        # 200 buffers / 1 s of video / 10 MB, leaky=no — which for a LIVE feed
        # is the wrong trade in the worst way: when it fills it BLOCKS upstream
        # and grows latency instead of dropping frames. The reader only ever
        # drains at real time, so one transient hiccup in the Python loop turns
        # into a PERMANENT lag of however many frames backed up. That shows
        # as "the frame is a step behind the robot", and it is
        # invisible to the freshness gate because meta["t"] is stamped when the
        # JPEG leaves this pipeline, not when the photons landed.
        #
        # leaky=downstream drops the OLDEST buffer, so a stall costs frames and
        # not currency, which for navigation is the right way round. 2 buffers
        # is ~66 ms at the camera's 30 fps.
        return ["gst-launch-1.0", "-q",
                "thetauvcsrc", f"mode={m}", "!",
                "queue", "leaky=downstream", "max-size-buffers=2",
                "max-size-time=0", "max-size-bytes=0", "!",
                "h264parse", "!",
                "nvv4l2decoder", "!", "nvvidconv", "!", "nvjpegenc",
                "quality=80", "!", "fdsink", "fd=1"]

    # The launch flag is the FLOOR, not the setting: --theta-mode 4K means
    # "never drop below 4K", so an operator can still pin it for a calibration
    # session without racing the lease.
    pinned = mode
    seq = 0
    state = ""
    THETA_LIVE_USB_ID = "05ca:2717"  # LIVE-mode PID (still mode = 05ca:0373)

    def log_state(new: str, msg: str) -> None:
        nonlocal state
        if state != new:
            slog("theta360", new, msg)
            state = new

    import select as _select

    def read_chunk(proc) -> bytes:
        """Read whatever is available; 5 s of silence means the camera stalled
        (e.g. unplugged mid-stream — the pipe does NOT close by itself, which
        would leave this thread blocked in a read forever)."""
        r, _, _ = _select.select([proc.stdout], [], [], 5.0)
        if not r:
            raise RuntimeError("no data for 5s (camera unplugged/stalled)")
        chunk = os.read(proc.stdout.fileno(), 1 << 16)
        if not chunk:
            raise RuntimeError(f"pipeline ended (rc={proc.poll()})")
        return chunk

    SOI, EOI = b"\xff\xd8\xff", b"\xff\xd9"
    while True:  # self-healing: the Theta X drops out of LIVE mode on auto-sleep
        # Resolution is chosen HERE, on the relaunch path, because gstreamer
        # negotiates it at pipeline start. Switching therefore means tearing the
        # pipeline down — which this loop already knows how to do, since the
        # camera drops out on its own several times an hour.
        live = pinned if pinned == "4K" else theta_want()
        w, h = (3840, 1920) if live == "4K" else (1920, 960)
        cmd = pipeline(live)
        publish_hz = _THETA["hz"][live]
        # Look before touching: opening the UVC stream while the camera is absent,
        # asleep, or mode-switching can wedge its USB stack (requires power-cycle).
        probe = subprocess.run(["lsusb", "-d", THETA_LIVE_USB_ID],
                               capture_output=True)
        if probe.returncode != 0:
            log_state("waiting", "no camera in LIVE mode on USB "
                      f"({THETA_LIVE_USB_ID}) — checking every 10s")
            time.sleep(10)
            continue
        proc = None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, env=env,
                                    stderr=subprocess.DEVNULL)
            buf = bytearray()
            # count-based decimation: arrivals are bursty (pipe buffering), which
            # defeats time-threshold throttling. PRODUCER_FPS is measured, not spec:
            # the Theta X delivers ~10 fps over UVC on this driver (not the Z1's 30).
            PRODUCER_FPS = 10
            every = max(1, round(PRODUCER_FPS / publish_hz))
            n_raw = 0
            while True:
                if (pinned != "4K") and theta_want() != live:
                    log_state("switching",
                              f"resolution {live} -> {theta_want()}; "
                              "restarting the pipeline")
                    break
                buf += read_chunk(proc)
                while True:  # extract complete JPEGs from the byte stream
                    soi = buf.find(SOI)
                    if soi < 0:
                        del buf[:-2]
                        break
                    eoi = buf.find(EOI, soi + 3)
                    if eoi < 0:
                        if soi > 0:
                            del buf[:soi]
                        break
                    jpg = bytes(buf[soi:eoi + 2])
                    del buf[:eoi + 2]
                    log_state("up", f"streaming {w}x{h} (publishing "
                              f"≤{publish_hz}/s of 30)")
                    n_raw += 1
                    if n_raw % every:
                        continue  # consume at 30 fps, publish every Nth frame
                    now = time.time()
                    meta = {"seq": seq, "t": now, "w": w, "h": h,
                            "format": "jpeg", "projection": "equirectangular"}
                    if now - _THETA_HEALTH.get("t", 0) < 180:
                        meta["cam_err"] = _THETA_HEALTH.get("cam_err", 0)
                        meta["cam_batt"] = _THETA_HEALTH.get("cam_batt")
                    with pub_lock:
                        pub.send_multipart([b"rgb360", json.dumps(meta).encode(),
                                            jpg])
                    seq += 1
        except Exception as e:
            log_state("down", f"down: {e} — retrying every 10s")
        finally:
            if proc is not None:
                proc.kill()
        time.sleep(10)


def rep_loop(ctx: zmq.Context, port: int) -> None:
    rep = ctx.socket(zmq.REP)
    rep.bind(f"tcp://0.0.0.0:{port}")
    while True:
        try:
            req = rep.recv_json()
        except Exception:
            continue
        out = {"status": "ok", "t_server": time.time(),
               "t_client": req.get("t_client")}
        if req.get("action") == "theta_mode":
            # Lease seconds, not a toggle — see _THETA. A caller that wants 4K
            # for a whole run re-asserts as it works rather than promising to
            # release, because it cannot promise to still be alive.
            out.update(theta_lease(str(req.get("mode", "2K")),
                                   float(req.get("lease_s", 15.0))))
        elif req.get("action") == "theta_status":
            out.update(mode=theta_want(),
                       expires_in_s=round(max(0.0, _THETA["until"] - time.time()), 1))
        rep.send_json(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--pub-port", type=int, default=5561)
    ap.add_argument("--rep-port", type=int, default=5560)
    ap.add_argument("--jpeg-quality", type=int, default=80)
    # rt/lowstate only on a NIC named here (empty = lowstate off): the drive
    # server owns that single-owner subscription for the wireless e-stop.
    ap.add_argument("--iface", default="")
    # Autodetected, not hardcoded: a hardcoded host address (an Orin's
    # 192.168.123.164 where the Thor is.166) addresses every lidar command
    # from an address this machine does not have (livox/mid360.py autodetects
    # the same way).
    ap.add_argument("--host-ip", default="",
                    help="this machine's IP on the lidar network (for --lidar)")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-state", action="store_true")
    # 10 Hz = the sensor's own rate. Everything runs on the Thor and the
    # facade reads this over loopback, so thinning (to 5 Hz, say) conserves
    # nothing and costs 200 ms of reaction time.
    ap.add_argument("--lidar-hz", type=float, default=10.0,
                    help="lidar publish rate (sensor itself is 10 Hz)")
    ap.add_argument("--lidar-force", action="store_true",
                    help="claim the Mid-360 even if another host owns the "
                         "point stream (see lidar_loop docstring)")
    ap.add_argument("--lidar", action="store_true",
                    help="claim the Mid-360 and publish point batches (topic 'lidar')")
    ap.add_argument("--theta", action="store_true",
                    help="stream the Ricoh Theta X 360 camera (topic 'rgb360'; "
                         "camera must be on and in LIVE mode)")
    ap.add_argument("--theta-hz", type=int, default=0,
                    help="rgb360 publish rate; 0 = auto (all ~10 fps at 2K, "
                         "~5 fps at 4K — the Theta X delivers ~10 fps over UVC)")
    ap.add_argument("--insta", action="store_true",
                    help="Stream an Insta360 X5 in WEBCAM mode as 'rgb360' "
                         "(equirect JPEG) instead of the Theta. Mutually "
                         "exclusive with --theta: both publish the same topic.")
    ap.add_argument("--insta-device", default="/dev/video0",
                    help="V4L2 node for the Insta360 (default /dev/video0).")
    ap.add_argument("--insta-lon-deg", type=float, default=180.0,
                    help="mount yaw: how far the camera's optical forward "
                         "sits RIGHT of the robot's forward, degrees. 180 "
                         "(the default) is this mast's measured value — the "
                         "X5 is clamped facing backwards. 0 disables the "
                         "correction and passes the MJPEG through untouched.")
    ap.add_argument("--insta-size", default="2880x1440",
                    help="Capture size. MUST be the 2:1 mode — the X5 also "
                         "offers 1920x1080, which is NOT a full sphere and "
                         "would give cardinal crops that point nowhere real.")
    ap.add_argument("--insta-hz", type=int, default=6,
                    help="Publish rate (the camera produces 30/s).")
    ap.add_argument("--theta-mode", choices=["2K", "4K"], default="4K",
                    help="360 resolution: 2K=1920x960 (~185 KB/f), "
                         "4K=3840x1920 (~690 KB/f)")
    ap.add_argument("--no-realsense", action="store_true",
                    help="skip the D435i (SysNav G1 sensor set = Mid-360 + Theta)")
    args = ap.parse_args()

    # cv2 is used ONLY to encode the RealSense colour/depth frames. The Theta
    # path never touches it — gstreamer emits JPEG directly — so importing it
    # unconditionally would make a Theta-only run (a G1 without a D435i)
    # die on `No module named 'cv2'` for a codec it is not going to use.
    cv2 = None
    if not args.no_realsense:
        import cv2  # noqa: PLC0415 — optional, RealSense-only dependency

    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.bind(f"tcp://0.0.0.0:{args.pub_port}")
    pub_lock = threading.Lock()
    threading.Thread(target=rep_loop, args=(ctx, args.rep_port), daemon=True).start()
    threading.Thread(target=status_loop, args=(pub, pub_lock), daemon=True).start()
    if args.lidar:
        threading.Thread(target=lidar_loop,
                         args=(pub, pub_lock, args.host_ip, args.lidar_hz,
                               12000, args.lidar_force),
                         daemon=True).start()
    if args.insta and args.theta:
        raise SystemExit("--insta and --theta both publish 'rgb360'; pick one")
    if args.insta:
        try:
            iw, ih = (int(v) for v in args.insta_size.lower().split("x"))
        except ValueError:
            raise SystemExit(f"--insta-size {args.insta_size!r} "
                             "is not WxH (e.g. 2880x1440)") from None
        if abs(iw - 2 * ih) > 1:
            # Not a hint — a refusal. A 16:9 frame through
            # equirect_to_cardinals yields four crops that LOOK like views and
            # point nowhere real, which is far worse than no camera at all.
            raise SystemExit(f"--insta-size {iw}x{ih} is not 2:1; an "
                             "equirectangular frame must be (e.g. 2880x1440)")
        threading.Thread(target=insta_loop,
                         args=(pub, pub_lock, args.insta_hz,
                               args.insta_device, iw, ih, args.insta_lon_deg),
                         daemon=True).start()
    if args.theta:
        # 4K is the default and the steady state, so its publish rate is
        # what an episode actually runs at (the table's 5/s suits 4K only as
        # a brief, leased excursion).
        #
        # NB the rate is read PER FRAME from _THETA["hz"][live], not
        # from this argument: theta_loop re-reads it so a lease switch changes
        # rate with resolution. Setting only the local is a no-op (5.3 Hz
        # measured where 10 was meant), so write the table.
        #
        # 10 here means "do not throttle": with PRODUCER_FPS = 10 it makes
        # `every` = 1, so every frame the pipeline yields is published. The
        # actual rate is then whatever the camera sustains, MEASURED at 6.1 Hz
        # at 4K (~164 ms between frames, comfortably inside the facade's
        # FRAME_MAX_AGE_S = 1.0). 4K costs frame rate for pixels, and for a
        # 120 deg crop that is the right trade.
        theta_hz = args.theta_hz or 10
        _THETA["hz"]["4K"] = theta_hz
        threading.Thread(target=theta_loop,
                         args=(pub, pub_lock, theta_hz, args.theta_mode),
                         daemon=True).start()

    use_realsense = not args.no_realsense
    pipe = align = depth_scale = None
    intrinsics = {}
    if use_realsense:
        pipe, align, depth_scale, intrinsics = start_realsense()
    else:
        slog("realsense", "off", "disabled (--no-realsense)")
    state, state_sub = None, None
    odom, odom_sub = {}, None
    if not args.no_state:
        try:
            state, state_sub = start_lowstate(args.iface)
            slog("lowstate", "up", "rt/lowstate subscribed")
            odom, odom_sub = start_odometry(args.iface)
            if odom_sub is not None:
                slog("odometry", "up", "rt/odommodestate subscribed (base pose)")
        except Exception as e:  # DDS optional — camera streaming still useful without it
            slog("lowstate", "off", f"disabled: {e}")

    print(f"[server] PUB tcp://0.0.0.0:{args.pub_port}  REP :{args.rep_port}  "
          f"{args.hz} Hz  realsense={'on' if use_realsense else 'off'} "
          f"intrinsics={intrinsics}")
    seq = 0
    period = 1.0 / args.hz
    jpeg_params = ([int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
                   if cv2 is not None else None)
    try:
        while True:
            t_next = time.monotonic() + period
            if not use_realsense:
                t = time.time()
                if state:
                    meta = dict(state, seq=seq, t_pub=t)
                    if odom:
                        meta["odom_position"] = odom.get("position")
                        if odom.get("bms"):
                            meta["bms"] = odom["bms"]
                    with pub_lock:
                        pub.send_multipart([b"state", json.dumps(meta).encode(), b""])
                seq += 1
                time.sleep(max(0.0, t_next - time.monotonic()))
                continue
            try:
                frames = align.process(pipe.wait_for_frames(5000))
            except RuntimeError as e:
                # USB hiccups (e.g. the Theta re-enumerating on the shared bus)
                # stall the RealSense — restart its pipeline instead of dying.
                slog("realsense", "down", f"hiccup: {e} — restarting pipeline")
                try:
                    pipe.stop()
                except Exception:  # noqa: BLE001 — already-dead pipeline
                    pass
                time.sleep(3)
                try:
                    pipe, align, depth_scale, intrinsics = start_realsense()
                    slog("realsense", "up", "recovered")
                except Exception as e2:  # noqa: BLE001 — retry next loop
                    slog("realsense", "down",
                         f"restart failed: {e2} — retrying in 10s")
                    time.sleep(10)
                continue
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            t = time.time()
            if c:
                color = np.asanyarray(c.get_data())
                ok, jpg = cv2.imencode(".jpg", color, jpeg_params)
                if ok:
                    meta = {"seq": seq, "t": t, "w": color.shape[1], "h": color.shape[0],
                            "format": "jpeg", "intrinsics": intrinsics}
                    with pub_lock:
                        pub.send_multipart([b"rgb", json.dumps(meta).encode(),
                                            jpg.tobytes()])
            if d and not args.no_depth:
                depth = np.asanyarray(d.get_data())
                ok, png = cv2.imencode(".png", depth)
                if ok:
                    meta = {"seq": seq, "t": t, "w": depth.shape[1], "h": depth.shape[0],
                            "format": "png16", "depth_scale_m": depth_scale}
                    with pub_lock:
                        pub.send_multipart([b"depth", json.dumps(meta).encode(),
                                            png.tobytes()])
            if state:
                meta = dict(state, seq=seq, t_pub=t)
                if odom:
                    meta["odom_position"] = odom.get("position")
                    if odom.get("bms"):
                        meta["bms"] = odom["bms"]
                with pub_lock:
                    pub.send_multipart([b"state", json.dumps(meta).encode(), b""])
            seq += 1
            time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if pipe is not None:
            pipe.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
