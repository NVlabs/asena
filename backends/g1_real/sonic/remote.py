"""Physical wireless-remote e-stop monitor — and the body.

The Unitree remote's buttons arrive in `rt/lowstate.wireless_remote` (40 B, ~1 kHz)
regardless of what consumes them: a 16-bit button word at offset 2 (layout from
gear_sonic_deploy's gamepad.hpp). SONIC in zmq_manager mode ignores the remote
entirely, so we watch it ourselves and turn X / Select into a hard e-stop — an
independent human channel that needs no terminal. (X matches this robot's teleop
stack convention; Select matches SONIC's own gamepad-mode e-stop.)

The same `rt/lowstate` message carries the robot's BODY — 29 motor positions
and the IMU quaternion — and this subscription is the only one the process may
hold (a second subscriber in another process silences the first, which is why
the stream server runs with --no-state). So the monitor also keeps the latest
body sample, decimated to ~100 Hz, for the drive server's body wire (:5573):
the flight recorder writes it as /robot/lowstate. Motor order is the official
Unitree model's (`backends/g1_mujoco/g1_joints.py` maps it by name onto a
MuJoCo model).
"""

import struct
import threading
import time

# Resolved per machine (SDK checkouts differ between robots) — see sdk_path.py.
from sdk_path import add_sdk_to_path, resolve_iface

BTN = {"R1": 0, "L1": 1, "start": 2, "select": 3, "R2": 4, "L2": 5, "F1": 6,
       "F2": 7, "A": 8, "B": 9, "X": 10, "Y": 11, "up": 12, "right": 13,
       "down": 14, "left": 15}
ESTOP_MASK = (1 << BTN["X"]) | (1 << BTN["select"])

#: keep every Nth lowstate as the body sample: 1 kHz / 10 = 100 Hz, plenty
#: for a 20-30 Hz replay and cheap enough for a DDS callback
BODY_EVERY = 10
#: the G1's actuated joints in `motor_state` (35 slots on the wire; 29 real)
N_JOINTS = 29


def body_from_lowstate(msg, t: float | None = None) -> dict:
    """The body sample the wire carries: joint q/dq (rad, rad/s) in Unitree
    motor order, IMU quaternion (w, x, y, z — Unitree's order), rpy, gyro, and the mode machine. Pure; duck-typed for tests."""
    imu = getattr(msg, "imu_state", None)
    motors = list(getattr(msg, "motor_state", []) or [])[:N_JOINTS]
    return {
        "t": time.time() if t is None else t,
        "mode_machine": getattr(msg, "mode_machine", None),
        "q": [float(m.q) for m in motors],
        "dq": [float(getattr(m, "dq", 0.0)) for m in motors],
        "quat_wxyz": [float(v) for v in getattr(imu, "quaternion", [])] if imu else [],
        "rpy": [float(v) for v in getattr(imu, "rpy", [])] if imu else [],
        "gyro": [float(v) for v in getattr(imu, "gyroscope", [])] if imu else [],
        "order": "unitree_hg motor_state[:29] == mujoco hinge order",
    }


class RemoteMonitor:
    """Fires on_estop(button_name) on the rising edge of X or Select; keeps
    the latest body sample (see `snapshot`)."""

    def __init__(self, on_estop, iface: str = "",
                 init_factory: bool = False) -> None:
        add_sdk_to_path()
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        if init_factory:  # empty iface = the NIC on the robot's switch
            ChannelFactoryInitialize(0, resolve_iface(iface))
        self.on_estop = on_estop
        self.keys = 0
        self.seen_data = False
        self._lock = threading.Lock()
        self._body: dict | None = None
        self._n = 0

        def on_msg(msg):
            # the e-stop first, every message, before anything else can fail
            buf = bytes(msg.wireless_remote)
            if len(buf) >= 4:
                keys = struct.unpack_from("<H", buf, 2)[0]
                with self._lock:
                    prev, self.keys = self.keys, keys
                    if keys or prev:
                        self.seen_data = True
                rising = keys & ~prev
                if rising & ESTOP_MASK:
                    name = "X" if rising & (1 << BTN["X"]) else "select"
                    self.on_estop(name)
            self._n += 1
            if self._n % BODY_EVERY:
                return
            try:
                body = body_from_lowstate(msg)
            except Exception:  # noqa: BLE001 — a body glitch never touches the e-stop
                return
            with self._lock:
                self._body = body

        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(on_msg, 10)  # keep ref — GC tears down the subscription

    def snapshot(self) -> dict | None:
        """The latest body sample (a copy), or None before the first message."""
        with self._lock:
            return dict(self._body) if self._body else None


class NullRemote:
    """Sim-twin stand-in: no physical remote exists off-robot. Same read surface
    as RemoteMonitor; never fires an e-stop (the twin's stop paths are exercised
    through the API tiers instead)."""

    seen_data = False
    keys = 0

    def snapshot(self) -> dict | None:
        return None                     # the twin's body lives in MuJoCo
