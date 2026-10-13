"""DDS odometry reader: the G1 firmware's fused state estimate.

`rt/odommodestate` (unitree_go SportModeState_) publishes at ~500 Hz with real
world-frame position, velocity, yaw rate, and IMU rpy — verified on the robot.
This is the feedback that closes delta-x/y loops;
SONIC's own :5557 stream has no real position (hardcoded constant).

Requires cyclonedds in the venv and LD_LIBRARY_PATH pointing at
thirdparty/cyclonedds-install/lib (the just recipe sets it). Message definitions
come from the GR00T checkout's vendored official SDK (definitions only).
"""

import threading
import time

# Resolved per machine (SDK checkouts differ between robots) — see sdk_path.py.
from sdk_path import add_sdk_to_path, resolve_iface

FRESH_S = 0.5  # odometry older than this is considered stale


class OdometryReader:
    """Holds the latest fused state. Thread-safe reads via snapshot()."""

    def __init__(self, iface: str = "", init_factory: bool = True) -> None:
        add_sdk_to_path()
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

        if init_factory:  # empty iface = the NIC on the robot's switch
            ChannelFactoryInitialize(0, resolve_iface(iface))
        self._lock = threading.Lock()
        self._latest: dict | None = None

        def on_msg(msg):
            imu = getattr(msg, "imu_state", None)
            with self._lock:
                self._latest = {
                    "t_mono": time.monotonic(),
                    "position": list(msg.position),        # world frame, metres
                    "velocity": list(msg.velocity),        # world frame, m/s
                    "yaw": float(imu.rpy[2]) if imu else 0.0,  # world yaw, rad
                    "yaw_speed": float(msg.yaw_speed),     # rad/s
                    "rpy": list(imu.rpy) if imu else [],
                }

        self._sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
        self._sub.Init(on_msg, 20)  # keep self._sub — GC tears down the subscription

        # Fallback: the GEAR-SONIC MuJoCo sim bridge (sim2sim) publishes
        # `rt/odostate` (unitree_hg OdoState_) instead of the firmware's
        # rt/odommodestate. Subscribe to both; whichever world is on the wire
        # feeds the same snapshot. NOTE: the sim bridge fills `orientation`
        # w,x,y,z from MuJoCo qpos (the IDL comment says x,y,z,w — trust the fill).
        try:
            import math

            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import OdoState_

            def on_odo(msg):
                qw, qx, qy, qz = msg.orientation
                yaw = math.atan2(2.0 * (qw * qz + qx * qy),
                                 1.0 - 2.0 * (qy * qy + qz * qz))
                roll = math.atan2(2.0 * (qw * qx + qy * qz),
                                  1.0 - 2.0 * (qx * qx + qy * qy))
                pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                with self._lock:
                    self._latest = {
                        "t_mono": time.monotonic(),
                        "position": list(msg.position),
                        "velocity": list(msg.linear_velocity),
                        "yaw": yaw,
                        "yaw_speed": float(msg.angular_velocity[2]),
                        "rpy": [roll, pitch, yaw],
                    }

            self._sub_odo = ChannelSubscriber("rt/odostate", OdoState_)
            self._sub_odo.Init(on_odo, 20)
        except Exception:  # noqa: BLE001 — older SDK without unitree_hg OdoState_
            self._sub_odo = None

        # Battery (BMS): rides the odom snapshot -> drive state -> the deck's
        # batt pill. Guarded end to end — battery is a garnish; odometry
        # must never die for it (an unguarded hg import kills the stream
        # server's odom feed).
        self._bms: dict | None = None
        try:
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import BmsState_

            def on_bms(msg):
                # temperature[12]: NTC probes; 0 / -32768 = unpopulated; some
                # firmware reports 0.1 degC units (values > 200 scale down)
                temps = [t for t in list(msg.temperature) if t not in (0, -32768)]
                tmax = max(temps) if temps else None
                if tmax is not None and tmax > 200:
                    tmax = tmax / 10.0
                with self._lock:
                    self._bms = {"soc": int(msg.soc),
                                 "current_a": round(int(msg.current) / 1000.0, 2),
                                 "temp_c": tmax,
                                 "t_mono": time.monotonic()}

            self._sub_bms = []
            for topic in ("rt/lf/bmsstate", "rt/bmsstate"):
                b = ChannelSubscriber(topic, BmsState_)
                b.Init(on_bms, 5)
                self._sub_bms.append(b)   # hold refs — GC tears down subs
        except Exception:  # noqa: BLE001 — no BmsState_ in this SDK tree
            self._sub_bms = None

    def snapshot(self) -> dict | None:
        with self._lock:
            s = dict(self._latest) if self._latest else None
            bms = dict(self._bms) if self._bms else None
        if s is not None:
            s["age_s"] = time.monotonic() - s["t_mono"]
            s["fresh"] = s["age_s"] < FRESH_S
            if bms and time.monotonic() - bms.pop("t_mono") < 30.0:
                s["bms"] = bms
        return s


class SimOdometryReader:
    """Digital-twin odometry: same snapshot() schema as OdometryReader, fed from
    a MuJoCo backend's `get_state` (quat_wxyz, position, lin_vel, ang_vel) at
    the --sim socket instead of DDS.

    Polls `get_state` over ZMQ REQ at ~50 Hz in a background thread. Yaw comes
    from the base quaternion; yaw_speed from the body-frame angular velocity
    (z ≈ world yaw rate for an upright walker — well within SETTLE_VYAW
    tolerance). No DDS / unitree SDK / robot required — this is the drive
    server's sim seam: one injected edge, the servo logic never knows which
    world it is in.
    """

    def __init__(self, socket_path: str, hz: float = 25.0,
                 fresh_s: float = 1.0) -> None:
        # fresh_s is wider than the DDS reader's FRESH_S: a MuJoCo backend
        # that serves physics + renders + several clients on ONE REP socket
        # has poll latency spikes under load (a render holds the lock ~80 ms).
        # 1 s is still 10x the servo's control period.
        import math

        import zmq
        self._fresh_s = fresh_s
        self._lock = threading.Lock()
        self._latest: dict | None = None

        def loop() -> None:
            ctx = zmq.Context.instance()
            sock = None
            while True:
                try:
                    if sock is None:
                        sock = ctx.socket(zmq.REQ)
                        sock.setsockopt(zmq.RCVTIMEO, 1000)
                        sock.setsockopt(zmq.SNDTIMEO, 1000)
                        sock.setsockopt(zmq.LINGER, 0)
                        sock.connect(socket_path)
                    sock.send_json({"action": "get_state", "params": {}})
                    st = sock.recv_json()
                    w, x, y, z = st["quat_wxyz"]
                    yaw = math.atan2(2.0 * (w * z + x * y),
                                     1.0 - 2.0 * (y * y + z * z))
                    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
                    roll = math.atan2(2.0 * (w * x + y * z),
                                      1.0 - 2.0 * (x * x + y * y))
                    ang = st.get("ang_vel") or [0.0, 0.0, 0.0]
                    with self._lock:
                        self._latest = {
                            "t_mono": time.monotonic(),
                            "position": [float(v) for v in st["position"]],
                            "velocity": [float(v) for v in st["lin_vel"]],
                            "yaw": yaw,
                            "yaw_speed": float(ang[2]),
                            "rpy": [roll, math.asin(sinp), yaw],
                        }
                except Exception:
                    if sock is not None:  # REQ is broken after a timeout — rebuild
                        sock.close(linger=0)
                        sock = None
                    time.sleep(0.5)
                    continue
                time.sleep(1.0 / hz)

        threading.Thread(target=loop, daemon=True).start()

    def snapshot(self) -> dict | None:
        with self._lock:
            s = dict(self._latest) if self._latest else None
        if s is not None:
            s["age_s"] = time.monotonic() - s["t_mono"]
            s["fresh"] = s["age_s"] < self._fresh_s
        return s
