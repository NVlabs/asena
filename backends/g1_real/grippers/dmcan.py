"""YAM gripper CAN layer: dongle pinning, Damiao DM4310 frames, and a stdlib SocketCAN bus.

Standard library only, so the Thor runs it with the system python3 (the
backend venv has no python-can). Each gripper's CANable dongle is pinned by its
USB serial: the udev rule generated here names the dongle with a side's serial
can_right / can_left (before the rule is installed the kernel calls them
can4/can5 in probe order), and the bring-up helper checks the serial again
before it brings a link up. The serials are this robot's, so they are not in
the code: gripper_serial() reads them from CAPRA_GRIPPER_SERIAL_RIGHT / _LEFT,
else ~/.capra/grippers.json. Only what matches a dongle by its serial reads
them (the rule and helper generators, the installer, the probe); the gripper
service and the motion test open the side's udev name.

Every frame leaves through `DamiaoMotor.send`, which only admits:
  - to the motor id: ENABLE, DISABLE, and torque-only MIT frames whose torque
    code is inside the ceiling;
  - to 0x7FF: register READS (0x33) of an allow-listed register.
"""

import fcntl
import json
import math
import os
import re
import select
import socket
import stat
import struct
import time
from pathlib import Path

GRIPPERS = {
    "right": {"iface": "can_right"},
    "left": {"iface": "can_left"},
}
#: where a side's dongle serial is configured when CAPRA_GRIPPER_SERIAL_<SIDE> is not set:
#: {"right": "<USB serial>", "left": "<USB serial>"}
SERIALS_FILE = Path.home() / ".capra" / "grippers.json"
#: a USB serial as the CANable reports it; anything else never reaches a rule or a root script
SERIAL_RE = re.compile(r"[A-Za-z0-9]{4,64}")
BITRATE = 1_000_000
HARMLESS_CTRLMODES = {"CC-LEN8-DLC", "BERR-REPORTING"}
MOTOR_ID = 0x07
FEEDBACK_ID = MOTOR_ID + 16
REGISTER_ID = 0x7FF
CMD_READ = 0x33

# DM4310 MIT encoding ranges; must equal the motor's PMAX/VMAX/TMAX registers.
P_MAX, V_MAX, T_MAX = 12.5, 30.0, 10.0
KP_MAX, KD_MAX = 500.0, 5.0
TORQUE_CEILING_NM = 0.5

ENABLE = bytes([0xFF] * 7 + [0xFC])
DISABLE = bytes([0xFF] * 7 + [0xFD])
STATUS_DISABLED, STATUS_ENABLED = 0x0, 0x1
STATUS_NAMES = {0x0: "disabled", 0x1: "enabled", 0x8: "over-voltage", 0x9: "under-voltage",
                0xA: "over-current", 0xB: "MOS over-temp", 0xC: "coil over-temp",
                0xD: "comm loss", 0xE: "overload"}

# name -> (register id, uint32?)
REGISTERS = {
    "ESC_ID": (8, True), "MST_ID": (7, True), "hw_ver": (13, True), "sw_ver": (14, True),
    "sub_ver": (36, True), "SN": (15, True), "CTRL_MODE": (10, True), "TIMEOUT": (9, True),
    "can_br": (35, True), "PMAX": (21, False), "VMAX": (22, False), "TMAX": (23, False),
    "Gr": (20, False), "UV_Value": (0, False), "OV_Value": (29, False), "OT_Value": (2, False),
    "OC_Value": (3, False), "p_m": (80, False), "xout": (81, False),
}
READABLE_RIDS = {rid for rid, _ in REGISTERS.values()}
REGISTER_OPCODES = (0x33, 0x55, 0xAA)
# Created at boot by systemd-tmpfiles (tmpfiles_conf(), installed by install_grippers.sh), 2770
# root:unitree: the jailed agent user cannot even enter it. Never /run/lock, which anyone
# can write.
LOCK_DIR = "/run/capra-grippers"
LOCK_GROUP = "unitree"
# Python does not export SO_TIMESTAMP; 29 is its value in the generic Linux ABI (aarch64, x86-64).
SO_TIMESTAMP = getattr(socket, "SO_TIMESTAMP", 29)


def f2u(x: float, lo: float, hi: float, bits: int) -> int:
    x = min(max(x, lo), hi)
    return int((x - lo) * ((1 << bits) - 1) / (hi - lo))


def u2f(u: int, lo: float, hi: float, bits: int) -> float:
    return u * (hi - lo) / ((1 << bits) - 1) + lo


TQ_CODE_MIN = math.ceil((T_MAX - TORQUE_CEILING_NM) * 4095 / (2 * T_MAX))
TQ_CODE_MAX = math.floor((T_MAX + TORQUE_CEILING_NM) * 4095 / (2 * T_MAX))
_P0 = f2u(0.0, -P_MAX, P_MAX, 16)
_V0 = f2u(0.0, -V_MAX, V_MAX, 12)
_TORQUE_HEAD = bytes([_P0 >> 8, _P0 & 0xFF, _V0 >> 4, (_V0 & 0xF) << 4, 0, 0])


def torque_code_bounds(limit: float = TORQUE_CEILING_NM):
    """Torque codes whose decoded value lies within +-limit (limit capped at the ceiling)."""
    lim = min(abs(limit), TORQUE_CEILING_NM) if math.isfinite(limit) else 0.0
    lo, hi = math.ceil((T_MAX - lim) * 4095 / (2 * T_MAX)), math.floor((T_MAX + lim) * 4095 / (2 * T_MAX))
    if lo > hi:
        raise ValueError(f"torque limit {limit} is below one torque code")
    return lo, hi


def torque_code(torque: float, limit: float = TORQUE_CEILING_NM) -> int:
    t = torque if math.isfinite(torque) else 0.0
    lo, hi = torque_code_bounds(limit)
    return min(hi, max(lo, f2u(t, -T_MAX, T_MAX, 12)))


def torque_frame(torque: float, limit: float = TORQUE_CEILING_NM) -> bytes:
    """MIT frame with pos/vel/kp/kd = 0 and a feed-forward torque within +-limit on the wire."""
    tq = torque_code(torque, limit)
    return _TORQUE_HEAD + bytes([tq >> 8, tq & 0xFF])


def frame_torque(d: bytes) -> float:
    return u2f(((d[6] & 0xF) << 8) | d[7], -T_MAX, T_MAX, 12)


def is_torque_only(d: bytes) -> bool:
    return (len(d) == 8 and d[:6] == _TORQUE_HEAD and (d[6] >> 4) == 0
            and TQ_CODE_MIN <= (((d[6] & 0xF) << 8) | d[7]) <= TQ_CODE_MAX)


def register_read(rid: int) -> bytes:
    return bytes([MOTOR_ID, 0, CMD_READ, rid, 0, 0, 0, 0])


def allowed(arb_id: int, d: bytes) -> bool:
    if arb_id == MOTOR_ID:
        return d in (ENABLE, DISABLE) or is_torque_only(d)
    if arb_id == REGISTER_ID:
        return len(d) == 8 and d[:3] == bytes([MOTOR_ID, 0, CMD_READ]) and d[3] in READABLE_RIDS and d[4:] == bytes(4)
    return False


class Frame:
    __slots__ = ("arbitration_id", "data", "is_extended_id", "is_remote_frame", "is_error_frame", "timestamp")

    def __init__(self, arbitration_id, data, is_extended_id=False, is_remote_frame=False, is_error_frame=False,
                 timestamp=None):
        self.arbitration_id = arbitration_id
        self.data = bytes(data)
        self.is_extended_id = is_extended_id
        self.is_remote_frame = is_remote_frame
        self.is_error_frame = is_error_frame
        self.timestamp = time.monotonic() if timestamp is None else timestamp  # monotonic receive time


def std_data(f: Frame) -> bool:
    return not (f.is_error_frame or f.is_extended_id or f.is_remote_frame) and len(f.data) == 8


def is_register_reply(f: Frame) -> bool:
    """A register reply shares 0x17 with MIT feedback; tell it apart by its layout
    [id_lo, id_hi, opcode, rid, value]. An ENABLED motor's feedback starts with 0x17,
    so it can never match; only disabled-status feedback at the -12.5 rad end could."""
    d = f.data
    return (f.arbitration_id == FEEDBACK_ID and std_data(f) and d[0] == MOTOR_ID and d[1] == 0
            and d[2] in REGISTER_OPCODES and d[3] in READABLE_RIDS)


def parse_feedback(f: Frame):
    """MIT feedback from the motor, or None if the frame is not one. Out-of-range
    positions are returned as they are, for the caller's guards to judge."""
    if f.arbitration_id != FEEDBACK_ID or not std_data(f) or is_register_reply(f):
        return None
    d = f.data
    if (d[0] & 0x0F) != MOTOR_ID:
        return None
    pos = u2f((d[1] << 8) | d[2], -P_MAX, P_MAX, 16)
    return {"status": d[0] >> 4, "pos": pos,
            "vel": u2f((d[3] << 4) | (d[4] >> 4), -V_MAX, V_MAX, 12),
            "torque": u2f(((d[4] & 0xF) << 8) | d[5], -T_MAX, T_MAX, 12),
            "t_mos": d[6], "t_rotor": d[7], "t": f.timestamp}


def parse_register_reply(f: Frame, rid: int):
    """The register value if `f` is the motor's reply to a read of `rid`, else None."""
    if f.arbitration_id != FEEDBACK_ID or not std_data(f):
        return None
    d = f.data
    if d[:4] != bytes([MOTOR_ID, 0, CMD_READ, rid]):
        return None
    is_uint = next((u for r, u in REGISTERS.values() if r == rid), False)
    return struct.unpack("<I" if is_uint else "<f", d[4:8])[0]


class SocketCanBus:
    """Minimal SocketCAN raw socket: classic frames, no own-message echo, no error frames."""

    _FMT = "=IB3x8s"
    _EFF, _RTR, _ERR = 0x80000000, 0x40000000, 0x20000000

    def __init__(self, iface: str):
        self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMP, 1)
        self.sock.bind((iface,))
        self.sock.setblocking(False)

    def send(self, f: Frame, timeout: float = 0.02) -> None:
        if (f.is_remote_frame or f.is_error_frame or len(f.data) > 8
                or f.arbitration_id > (0x1FFFFFFF if f.is_extended_id else 0x7FF)):
            raise ValueError("unsupported frame for this bus")
        can_id = f.arbitration_id | (self._EFF if f.is_extended_id else 0)
        raw = struct.pack(self._FMT, can_id, len(f.data), f.data.ljust(8, b"\x00"))
        _, writable, _ = select.select([], [self.sock], [], timeout)
        if not writable:
            raise OSError("CAN send timed out (TX queue full: frames not ACKed?)")
        self.sock.send(raw)

    def recv(self, timeout: float):
        readable, _, _ = select.select([self.sock], [], [], max(0.0, timeout))
        if not readable:
            return None
        raw, ancdata, _, _ = self.sock.recvmsg(16, socket.CMSG_SPACE(16))
        stamp = time.monotonic()
        for level, kind, cdata in ancdata:
            if level == socket.SOL_SOCKET and kind == SO_TIMESTAMP and len(cdata) >= 16:
                sec, usec = struct.unpack("=qq", cdata[:16])
                stamp -= max(0.0, time.time() - (sec + usec * 1e-6))  # kernel receive time, on the monotonic clock
        can_id, dlc, data = struct.unpack(self._FMT, raw)
        return Frame(can_id & 0x1FFFFFFF, data[:dlc], is_extended_id=bool(can_id & self._EFF),
                     is_remote_frame=bool(can_id & self._RTR), is_error_frame=bool(can_id & self._ERR),
                     timestamp=stamp)

    def close(self) -> None:
        self.sock.close()


class Backlog(Exception):
    """The receive queue could not be emptied, so a reply could not be told apart from an old frame."""


class DamiaoMotor:
    """Request/response access to the one gripper motor on a bus.

    `on_feedback`, when set, sees every MIT feedback frame received on any path
    (drain, reply wait, register wait) and may raise to stop the caller.
    """

    DRAIN_MAX_FRAMES = 512
    DRAIN_MAX_S = 0.02

    def __init__(self, bus):
        self.bus = bus
        self.faults = []
        self.frames_sent = 0
        self.on_feedback = None

    def send(self, arb_id: int, d: bytes) -> None:
        if not allowed(arb_id, d):
            raise ValueError(f"refusing frame to 0x{arb_id:X}: {d.hex()}")
        self.bus.send(Frame(arb_id, d))
        self.frames_sent += 1

    def recv(self, timeout: float):
        """One frame or None on timeout. Receive errors propagate: they are never 'nothing received'."""
        return self.bus.recv(timeout)

    def _seen(self, f):
        fb = parse_feedback(f)
        if fb is None:
            return None
        if fb["status"] not in (STATUS_DISABLED, STATUS_ENABLED):
            self.faults.append(STATUS_NAMES.get(fb["status"], hex(fb["status"])))
        if self.on_feedback is not None:
            self.on_feedback(fb)
        return fb

    def drain(self) -> bool:
        """Empty the receive queue. True only if it is verifiably empty now; False on a
        backlog or a receive error. Every frame read here goes through _seen."""
        end = time.monotonic() + self.DRAIN_MAX_S
        try:
            for _ in range(self.DRAIN_MAX_FRAMES):
                f = self.recv(0.0)
                if f is None:
                    return True
                self._seen(f)
                if time.monotonic() > end:
                    break
            f = self.recv(0.0)
        except OSError:
            return False
        if f is None:
            return True
        self._seen(f)
        return False

    def await_feedback(self, timeout: float):
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                f = self.recv(remaining)
            except OSError:
                return None
            if f is None:
                return None
            fb = self._seen(f)
            if fb is not None:
                return fb
        return None

    def exchange(self, d: bytes, timeout: float = 0.05):
        if not self.drain():
            raise Backlog("receive queue not empty after draining")
        self.send(MOTOR_ID, d)
        return self.await_feedback(timeout)

    def read_register(self, rid: int, timeout: float = 0.03, attempts: int = 3):
        for _ in range(attempts):
            if not self.drain():
                raise Backlog("receive queue not empty after draining")
            self.send(REGISTER_ID, register_read(rid))
            deadline = time.monotonic() + timeout
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    f = self.recv(remaining)
                except OSError:
                    break
                if f is None:
                    break
                v = parse_register_reply(f, rid)
                if v is not None:
                    return v
                self._seen(f)
        return None


# The comm-loss watchdog is the fallback for a hung or killed controller. 8000 is the I2RT factory
# value: 400 ms per their README (50 us units), after which the motor enters damping mode.
WATCHDOG_MAX = 8000


def encoding_problem(motor: DamiaoMotor):
    """Why this motor must not be enabled, or None: its PMAX/VMAX/TMAX must equal the encoding
    ranges (else every frame means something else) and its comm-loss watchdog must be on and at
    most WATCHDOG_MAX (else a dead controller's last torque persists)."""
    for name, expect in (("PMAX", P_MAX), ("VMAX", V_MAX), ("TMAX", T_MAX)):
        v = motor.read_register(REGISTERS[name][0])
        if v is None or not math.isfinite(v) or abs(v - expect) > 1e-3:
            return f"{name} register is {v}, expected {expect}: encoding would be wrong"
    watchdog = motor.read_register(REGISTERS["TIMEOUT"][0])
    if not watchdog or watchdog > WATCHDOG_MAX:
        return f"comm-loss watchdog TIMEOUT is {watchdog}; need 1..{WATCHDOG_MAX} before enabling"
    return None


def disable_confirmed(motor: DamiaoMotor, last_pos) -> bool:
    """Send DISABLE until two consecutive attempts are each answered, on an empty
    queue and after a successful send, by a plausible status-0 feedback frame."""
    motor.on_feedback = None
    streak = 0
    for _ in range(10):
        clean = False
        t_sent = time.monotonic()
        try:
            clean = motor.drain()
            t_sent = time.monotonic()
            motor.send(MOTOR_ID, DISABLE)
        except BaseException:
            clean = False
        fb = motor.await_feedback(0.05)
        plausible = (clean and fb is not None and fb["t"] >= t_sent and fb["status"] == STATUS_DISABLED
                     and (last_pos is None or abs(fb["pos"] - last_pos) < 1.0))
        streak = streak + 1 if plausible else 0
        if streak >= 2:
            return True
        time.sleep(0.01)
    return False


class Busy(Exception):
    pass


class LockDirUnsafe(Busy):
    """The lock directory is missing or others could reach it. A Busy, so every caller that
    refuses a busy gripper refuses this too; no retry clears it."""


def lock_path(side: str) -> str:
    return os.path.join(LOCK_DIR, f"capra-gripper-{side}.lock")


def _check_lock_dir() -> None:
    try:
        st = os.lstat(LOCK_DIR)
    except FileNotFoundError:
        raise LockDirUnsafe(f"{LOCK_DIR} is missing — run just groot-grippers-install "
                            "(systemd-tmpfiles creates it at every boot)") from None
    if not stat.S_ISDIR(st.st_mode):
        raise LockDirUnsafe(f"{LOCK_DIR} is not a directory — refusing it as the lock directory")
    if st.st_mode & 0o007:
        raise LockDirUnsafe(f"{LOCK_DIR} is open to every user (mode "
                            f"{stat.S_IMODE(st.st_mode):o}); want 2770 root:{LOCK_GROUP} — re-run "
                            "just groot-grippers-install")
    if st.st_uid not in (0, os.getuid()):
        raise LockDirUnsafe(f"{LOCK_DIR} is owned by uid {st.st_uid}, not root — refusing it")


def side_lock(side: str):
    """Hold an exclusive lock on one gripper for the life of the process (or until closed).
    The installer takes the same lock before touching that gripper's link. Fails closed with
    LockDirUnsafe when the lock directory is missing or others could reach it."""
    _check_lock_dir()
    path = lock_path(side)
    # read-only: works whichever member of the group created the file
    fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o660)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise Busy(f"{side} gripper is in use by another process ({path})")
    return fd


def usb_serial_of(iface: str) -> str:
    try:
        return (Path(f"/sys/class/net/{iface}/device").resolve().parent / "serial").read_text().strip()
    except OSError:
        return ""


def usb_node_of(iface: str, sys_class_net="/sys/class/net"):
    """The dongle's raw USB device node (/dev/bus/usb/BBB/DDD) behind this netdev, or None.
    The netdev's `device` is the USB interface; its parent is the USB device, which carries
    busnum/devnum. The agent jail blocks CAN sockets; a writable node here is raw USB to
    the dongle — the jail probe and the gripper probe both read its mode."""
    try:
        dev = (Path(sys_class_net) / iface / "device").resolve().parent
        bus = int((dev / "busnum").read_text().strip())
        num = int((dev / "devnum").read_text().strip())
    except (OSError, ValueError):
        return None
    return f"/dev/bus/usb/{bus:03d}/{num:03d}"


class SerialUnset(LookupError):
    """A side's dongle serial is configured nowhere."""


def gripper_serial(side: str, env=None, path=None) -> str:
    """This side's CANable USB serial: $CAPRA_GRIPPER_SERIAL_<SIDE>, else the side's entry in
    SERIALS_FILE. Raises SerialUnset, naming both places, when neither has one, and ValueError
    for a value that is not a USB serial."""
    if side not in GRIPPERS:
        raise KeyError(f"unknown gripper side {side!r} (right|left)")
    env = os.environ if env is None else env
    var = f"CAPRA_GRIPPER_SERIAL_{side.upper()}"
    value = str(env.get(var) or "").strip()
    where = var
    if not value:
        f = Path(SERIALS_FILE if path is None else path).expanduser()
        where = str(f)
        try:
            value = str(json.loads(f.read_text()).get(side) or "").strip()
        except (OSError, ValueError, AttributeError):
            value = ""
    if not value:
        raise SerialUnset(
            f"the {side} gripper's dongle serial is not set: export {var}=<USB serial> (the "
            f"installer takes it on the sudo command line) or put {{\"{side}\": \"<USB serial>\"}} "
            f"in {Path(SERIALS_FILE if path is None else path).expanduser()} "
            "(`lsusb -v -d 1d50:606f | grep iSerial` lists the plugged-in CANables)")
    if not SERIAL_RE.fullmatch(value):
        raise ValueError(f"{where}: {value!r} is not a USB serial (letters and digits only)")
    return value


def find_iface(side: str):
    """The netdev whose CANable carries this side's serial (gripper_serial), under whatever name
    it has now, or None. Raises SerialUnset when the serial is not configured. The dongle match
    of the installer and the probe."""
    want = gripper_serial(side)
    net = Path("/sys/class/net")
    for p in sorted(net.iterdir()) if net.exists() else []:
        if usb_serial_of(p.name) == want:
            return p.name
    return None


def named_iface(side: str):
    """This side's netdev under its udev name (can_right / can_left), or None when there is none.
    The installed rule gives that name only to the dongle with the side's serial, and the
    bring-up helper checks the serial before it brings the link up, so the gripper service and
    the motion test need no serial."""
    iface = GRIPPERS[side]["iface"]
    return iface if (Path("/sys/class/net") / iface).exists() else None


def iface_state(iface: str) -> dict:
    """operstate / CAN state / bitrate / ctrlmode from `ip -details -json`."""
    import json
    import subprocess
    out = subprocess.run(["ip", "-details", "-json", "link", "show", iface], capture_output=True, text=True).stdout
    try:
        info = json.loads(out)[0]
    except (ValueError, IndexError):
        return {}
    data = info.get("linkinfo", {}).get("info_data", {})
    return {"operstate": info.get("operstate"), "state": data.get("state"),
            "bitrate": data.get("bittiming", {}).get("bitrate"), "ctrlmode": data.get("ctrlmode", [])}


def ready_problems(state: dict) -> list:
    problems = []
    if state.get("operstate") != "UP":
        problems.append(f"link {state.get('operstate') or 'missing'}")
    if state.get("state") != "ERROR-ACTIVE":
        problems.append(f"CAN state {state.get('state')}")
    if state.get("bitrate") != BITRATE:
        problems.append(f"bitrate {state.get('bitrate')}")
    extra = set(state.get("ctrlmode", [])) - HARMLESS_CTRLMODES
    if extra:
        problems.append(f"mode {','.join(sorted(extra))}")
    return problems


CAN_UP_HELPER = r"""#!/bin/sh
# Generated from backends/g1_real/grippers/dmcan.py. Brings ONE Capra
# gripper interface up: classic CAN, 1 Mbit/s, normal mode, no auto-restart.
# Accepts only the gripper names below and checks the device behind the name
# (CAN netdev, CANable 1d50:606f, the pinned serial) before touching it.
set -eu
case "${1:-}" in
@CASES@
  *) echo "capra-can-up: refusing '${1:-}' (only @NAMES@)" >&2; exit 2 ;;
esac
iface="$1"
dev="/sys/class/net/$iface"
[ "$(cat "$dev/type" 2>/dev/null)" = "280" ] || { echo "capra-can-up: $iface is not a CAN netdev" >&2; exit 3; }
usb="$(readlink -f "$dev/device")/.."
[ "$(cat "$usb/idVendor" 2>/dev/null):$(cat "$usb/idProduct" 2>/dev/null)" = "1d50:606f" ] \
  || { echo "capra-can-up: $iface is not a CANable" >&2; exit 3; }
[ "$(cat "$usb/serial" 2>/dev/null)" = "$want" ] \
  || { echo "capra-can-up: $iface is not dongle $want" >&2; exit 3; }
ip link set "$iface" down 2>/dev/null || true
ip link set "$iface" type can bitrate 1000000 listen-only off loopback off restart-ms 0
ip link set "$iface" txqueuelen 100
ip link set "$iface" up
mode="$(ip -details link show "$iface")" || { ip link set "$iface" down; echo "capra-can-up: cannot read $iface mode; left down" >&2; exit 4; }
case "$mode" in
  *"can <"*LOOPBACK*|*"can <"*LISTEN-ONLY*|*"can <"*ONE-SHOT*|*"can <"*FD*|*"can <"*PRESUME-ACK*|*"can <"*TRIPLE-SAMPLING*)
    ip link set "$iface" down
    echo "capra-can-up: $iface came up in an unexpected mode; left down" >&2
    exit 4 ;;
esac
"""


def can_up_helper() -> str:
    cases = "\n".join(f'  {g["iface"]}) want="{gripper_serial(side)}" ;;'
                      for side, g in GRIPPERS.items())
    names = "|".join(g["iface"] for g in GRIPPERS.values())
    return CAN_UP_HELPER.replace("@CASES@", cases).replace("@NAMES@", names)


def udev_rules() -> str:
    lines = ["# Generated from backends/g1_real/grippers/dmcan.py: YAM gripper CANable",
             "# dongles get stable names by USB serial and come up at 1 Mbit/s on every boot."]
    for side, g in GRIPPERS.items():
        lines.append(
            f'SUBSYSTEM=="net", ACTION=="add", ATTRS{{idVendor}}=="1d50", ATTRS{{idProduct}}=="606f", '
            f'ATTRS{{serial}}=="{gripper_serial(side)}", NAME="{g["iface"]}", '
            f'RUN+="/usr/local/sbin/capra-can-up.sh {g["iface"]}"')
    # The agent jail blocks CAN sockets, but a world-writable usbfs node is raw USB to
    # the dongle: the first Thor run's self-test found a stray 80-gs_usb.rules giving
    # every 1d50:606f MODE 0666. The service drives SocketCAN through the kernel driver and needs
    # no usbfs access, so the node is root-only; this file sorts after 80-, so its MODE wins.
    lines.append("# The dongles' raw USB nodes stay root-only: the agent jail blocks CAN sockets,")
    lines.append("# and a writable node would be raw USB to the dongle.")
    for side in GRIPPERS:
        lines.append(
            f'SUBSYSTEM=="usb", ENV{{DEVTYPE}}=="usb_device", ATTRS{{idVendor}}=="1d50", '
            f'ATTRS{{idProduct}}=="606f", ATTRS{{serial}}=="{gripper_serial(side)}", '
            f'MODE="0600", GROUP="root"')
    return "\n".join(lines) + "\n"


def tmpfiles_conf() -> str:
    return ("# Generated from backends/g1_real/grippers/dmcan.py: the per-side\n"
            "# gripper locks, reachable by the operator's group only.\n"
            f"d {LOCK_DIR} 2770 root {LOCK_GROUP} -\n")


def _main(argv) -> int:
    import sys
    if argv == ["--udev-rules"]:
        sys.stdout.write(udev_rules())
    elif argv == ["--can-up-helper"]:
        sys.stdout.write(can_up_helper())
    elif argv == ["--tmpfiles"]:
        sys.stdout.write(tmpfiles_conf())
    elif argv[:1] == ["--iface"] and len(argv) == 2:
        print(find_iface(argv[1]) or "")
    elif argv[:1] == ["--usb-node"] and len(argv) == 2:
        iface = find_iface(argv[1])
        print((usb_node_of(iface) if iface else None) or "")
    else:
        sys.exit("usage: dmcan.py --udev-rules | --can-up-helper | --tmpfiles | --iface right|left "
                 "| --usb-node right|left")
    return 0


if __name__ == "__main__":
    import sys
    try:
        sys.exit(_main(sys.argv[1:]))
    except (SerialUnset, ValueError) as e:  # a clear line, not a traceback, for the installer
        sys.exit(f"dmcan.py: {e}")
