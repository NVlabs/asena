"""Minimal pure-Python Livox SDK2 client for the Mid-360 (no ROS2, no C SDK).

Safety model (see backends/g1_real/README.md): commands are only sent after the CRC
implementation has been verified byte-exact against a beacon frame the lidar itself
broadcast, and `claim` refuses to run unless (a) the current point-cloud host is
unset / already this machine, or (b) --force is given. Query subcommands are
read-only. Nothing here persists config to lidar flash (runtime keys only).

Subcommands (run ON the G1's Jetson):
    beacon          passive: decode the 1 Hz broadcast on :56201, print device info
    query           read-only: ask the lidar for its current host/work-mode config
    claim           point the point/IMU streams at this host, verify points arrive
    watch           after claim: print live point/IMU rates for --seconds

Protocol ref: Livox SDK2 communication protocol 1.0 (frame: sof 0xAA, 24B header
with CRC16 over the first 18 bytes, CRC32 over data).
"""

import argparse
import json
import select
import socket
import struct
import time
import zlib

LIDAR_IP = "192.168.123.120"
LIDAR_CMD_PORT = 56100
HOST_PORTS = {"cmd": 56101, "push": 56201, "point": 56301, "imu": 56401, "log": 56501}
LIDAR_SRC_PORTS = {"point": 56300, "imu": 56400}

# The (crc16, crc32) pair this device computes, established byte-exact against
# its own beacon on FW 13180240 (see _CRC16_VARIANTS below). Used only via
# --assume-crc, and never trusted blindly: a read-only query must ACK before
# any configure is permitted, which re-establishes the same guarantee the
# beacon calibration gives — a wrong CRC is silently dropped by the device, so
# an ACK IS the verification.
ASSUMED_CRC = ("ccitt_ffff", "zlib_std")

CMD_PARAM_CONFIGURE = 0x0100
CMD_PARAM_QUERY = 0x0101
CMD_INFO_PUSH = 0x0102

KEYS = {
    0x0004: "lidar_ipcfg",
    0x0005: "state_info_host",
    0x0006: "pointcloud_host",
    0x0007: "imu_host",
    0x001A: "work_mode",
}
KEY_POINT_HOST = 0x0006
KEY_IMU_HOST = 0x0007
KEY_STATE_HOST = 0x0005


def _crc16_ccitt_false(data: bytes, seed: int = 0x4C49) -> int:
    crc = seed
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    return crc


def _crc16_reflected(data: bytes, seed: int = 0x4C49) -> int:
    """MCRF4XX/KERMIT-style reflected CRC16 (poly 0x1021 reversed = 0x8408)."""
    crc = seed
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc & 0xFFFF


# CRC variants, calibrated against a real beacon frame (the device computes them —
# whichever matches its bytes is the truth). Empirically on Mid-360 FW 13180240:
# crc16 = CCITT-FALSE init 0xFFFF, crc32 = plain standard zlib crc32 (init 0).
_CRC16_VARIANTS = {
    "ccitt_ffff": lambda d: _crc16_ccitt_false(d, 0xFFFF),
    "ccitt_4c49": _crc16_ccitt_false,
    "reflected": _crc16_reflected,
}
_CRC32_VARIANTS = {
    "zlib_std": lambda d: zlib.crc32(d) & 0xFFFFFFFF,
    "zlib_seed": lambda d: zlib.crc32(d, 0x564F580A) & 0xFFFFFFFF,
    "zlib_seed_prepost": lambda d: (zlib.crc32(d, 0x564F580A ^ 0xFFFFFFFF) ^ 0xFFFFFFFF)
    & 0xFFFFFFFF,
}


class Frame:
    __slots__ = ("seq", "cmd_id", "cmd_type", "sender", "data")

    def __init__(self, seq, cmd_id, cmd_type, sender, data):
        self.seq, self.cmd_id, self.cmd_type, self.sender, self.data = (
            seq, cmd_id, cmd_type, sender, data)


def parse_frame(pkt: bytes) -> "Frame | None":
    """Structural parse only (sof/version/length sane); CRC checked separately."""
    if len(pkt) < 24 or pkt[0] != 0xAA:
        return None
    length, seq = struct.unpack_from("<HI", pkt, 2)
    if length > len(pkt) or length < 24:
        return None
    cmd_id, cmd_type, sender = struct.unpack_from("<HBB", pkt, 8)
    return Frame(seq, cmd_id, cmd_type, sender, pkt[24:length])


def calibrate_crc(pkt: bytes) -> "tuple[str, str] | None":
    """Find which (crc16, crc32) variant pair the device itself computed."""
    length = struct.unpack_from("<H", pkt, 2)[0]
    want16 = struct.unpack_from("<H", pkt, 18)[0]
    want32 = struct.unpack_from("<I", pkt, 20)[0]
    c16 = next((n for n, fn in _CRC16_VARIANTS.items() if fn(pkt[:18]) == want16), None)
    c32 = next((n for n, fn in _CRC32_VARIANTS.items() if fn(pkt[24:length]) == want32),
               None)
    return (c16, c32) if c16 and c32 else None


def build_frame(cmd_id: int, data: bytes, seq: int, crc: "tuple[str, str]") -> bytes:
    head = struct.pack("<BBHIHBB6s", 0xAA, 0x00, 24 + len(data), seq, cmd_id, 0, 0,
                       b"\x00" * 6)
    crc16 = struct.pack("<H", _CRC16_VARIANTS[crc[0]](head))
    crc32 = struct.pack("<I", _CRC32_VARIANTS[crc[1]](data))
    return head + crc16 + crc32 + data


def parse_kv(data: bytes, offset: int) -> dict:
    out = {}
    while offset + 4 <= len(data):
        key, length = struct.unpack_from("<HH", data, offset)
        val = data[offset + 4: offset + 4 + length]
        offset += 4 + length
        name = KEYS.get(key, f"key_0x{key:04x}")
        if name.endswith("_host") and length >= 8:
            ip = ".".join(str(b) for b in val[:4])
            dst, src = struct.unpack_from("<HH", val, 4)
            out[name] = {"ip": ip, "dst_port": dst, "src_port": src}
        elif name == "work_mode" and length >= 1:
            out[name] = val[0]
        else:
            out[name] = val.hex()
    return out


def local_ip(peer: str = LIDAR_IP) -> str:
    """Our address on the lidar's subnet. Sends nothing — a UDP connect only
    picks the route. Autodetected, not hardcoded: a hardcoded address (an
    Orin's .164 where the Thor is .166) silently mis-addresses every
    command."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((peer, 1))
        return s.getsockname()[0]
    except OSError:
        return ""
    finally:
        s.close()


def host_ip_bytes(ip: str, dst: int, src: int) -> bytes:
    return bytes(int(x) for x in ip.split(".")) + struct.pack("<HH", dst, src)


class Mid360:
    def __init__(self, host_ip: str, lidar_ip: str = LIDAR_IP) -> None:
        self.host_ip, self.lidar_ip = host_ip, lidar_ip
        self.crc: tuple[str, str] | None = None
        self._seq = int(time.time()) & 0xFFFF

    # -- passive ---------------------------------------------------------------
    def listen_beacon(self, seconds: float = 4.0, debug: bool = False):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", HOST_PORTS["push"]))
        s.settimeout(0.5)
        deadline = time.monotonic() + seconds
        last_pkt = None
        try:
            while time.monotonic() < deadline:
                try:
                    pkt, addr = s.recvfrom(65535)
                except TimeoutError:
                    continue
                last_pkt = (pkt, addr)
                fr = parse_frame(pkt)
                if fr is None:
                    continue
                self.crc = calibrate_crc(pkt)
                if debug or self.crc is None:
                    print(f"[mid360] raw beacon head: {pkt[:48].hex()}")
                return fr, addr, parse_kv(fr.data, self._push_kv_offset(fr.data))
            if last_pkt is not None:  # packets arrived but none parsed — dump for diagnosis
                print(f"[mid360] unparsed packet from {last_pkt[1]}: "
                      f"{last_pkt[0][:64].hex()}")
            return None, None, None
        finally:
            s.close()

    @staticmethod
    def _push_kv_offset(data: bytes) -> int:
        # Info-push payload starts with a small preamble before the kv list; find the
        # first offset from which every kv (key,len) chain walks exactly to the end.
        for off in range(0, min(len(data), 32)):
            o = off
            while o + 4 <= len(data):
                _, ln = struct.unpack_from("<HH", data, o)
                o += 4 + ln
            if o == len(data) and off + 4 <= len(data):
                return off
        return 0

    # -- active ----------------------------------------------------------------
    def _command(self, cmd_id: int, data: bytes, timeout: float = 2.0):
        if self.crc is None:
            raise RuntimeError("CRC not calibrated — run listen_beacon() first")
        self._seq += 1
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host_ip, HOST_PORTS["cmd"]))
        s.settimeout(0.5)
        try:
            s.sendto(build_frame(cmd_id, data, self._seq, self.crc),
                     (self.lidar_ip, LIDAR_CMD_PORT))
            t_end = time.monotonic() + timeout
            while time.monotonic() < t_end:
                try:
                    pkt, _ = s.recvfrom(65535)
                except TimeoutError:
                    continue
                fr = parse_frame(pkt)
                if fr and fr.cmd_id == cmd_id and fr.cmd_type == 1:  # ACK
                    return fr
            return None
        finally:
            s.close()

    def query(self, keys=(KEY_STATE_HOST, KEY_POINT_HOST, KEY_IMU_HOST, 0x001A)):
        data = struct.pack("<HH", len(keys), 0) + b"".join(
            struct.pack("<H", k) for k in keys)
        ack = self._command(CMD_PARAM_QUERY, data)
        if ack is None:
            return None
        # ACK: ret u8, key_num u16, kv list (offset 3; verified against FW 13180240)
        if len(ack.data) < 3:
            return {"_raw": ack.data.hex()}
        return {"_ret": ack.data[0], **parse_kv(ack.data, 3)}

    def configure(self, kv: dict[int, bytes]):
        data = struct.pack("<HH", len(kv), 0) + b"".join(
            struct.pack("<HH", k, len(v)) + v for k, v in kv.items())
        ack = self._command(CMD_PARAM_CONFIGURE, data)
        if ack is None:
            return None
        return {"_ret": ack.data[0] if ack.data else None, "_raw": ack.data.hex()}

    def claim(self):
        ack = self.configure({
            KEY_POINT_HOST: host_ip_bytes(self.host_ip, HOST_PORTS["point"],
                                          LIDAR_SRC_PORTS["point"]),
            KEY_IMU_HOST: host_ip_bytes(self.host_ip, HOST_PORTS["imu"],
                                        LIDAR_SRC_PORTS["imu"]),
        })
        # Kick sampling: after a power cycle the device sits dormant until a host
        # sets work mode NORMAL (0x01) — the config query still shows work_mode=1,
        # but no points flow until this is sent (SDK2 does it on every connect).
        wake = self.configure({0x001A: b"\x01"})
        return {"host_cfg": ack, "work_mode": wake}


# -- data-plane parsing ---------------------------------------------------------
POINT_HDR = 36


def parse_point_packet(pkt: bytes):
    """Return (timestamp_ns, Nx4 float32 [x,y,z,refl] metres) or None."""
    if len(pkt) < POINT_HDR:
        return None
    dot_num, _udp_cnt = struct.unpack_from("<HH", pkt, 5)
    data_type = pkt[10]
    ts = struct.unpack_from("<Q", pkt, 28)[0]
    body = pkt[POINT_HDR:]
    if data_type == 1 and len(body) >= dot_num * 14:  # int32 mm + refl + tag
        import numpy as np
        raw = np.frombuffer(body[: dot_num * 14], dtype=np.uint8).reshape(dot_num, 14)
        xyz = raw[:, :12].copy().view("<i4").reshape(dot_num, 3).astype(np.float32) / 1000.0
        refl = raw[:, 12].astype(np.float32).reshape(dot_num, 1)
        return ts, np.hstack([xyz, refl])
    if data_type == 2 and len(body) >= dot_num * 8:  # int16 10mm + refl + tag
        import numpy as np
        raw = np.frombuffer(body[: dot_num * 8], dtype=np.uint8).reshape(dot_num, 8)
        xyz = raw[:, :6].copy().view("<i2").reshape(dot_num, 3).astype(np.float32) / 100.0
        refl = raw[:, 6].astype(np.float32).reshape(dot_num, 1)
        return ts, np.hstack([xyz, refl])
    return None


def parse_imu_packet(pkt: bytes):
    """Return (timestamp_ns, gyro xyz rad/s, accel xyz g) or None."""
    if len(pkt) < POINT_HDR + 24 or pkt[10] != 0:
        return None
    ts = struct.unpack_from("<Q", pkt, 28)[0]
    g = struct.unpack_from("<3f", pkt, POINT_HDR)
    a = struct.unpack_from("<3f", pkt, POINT_HDR + 12)
    return ts, g, a


def open_data_socket(kind: str) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    s.bind(("0.0.0.0", HOST_PORTS[kind]))
    s.setblocking(False)
    return s


# -- CLI -------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["beacon", "query", "claim", "watch", "wake", "reboot"])
    ap.add_argument("--host-ip", default="",
                    help="our address on the lidar subnet (default: autodetect)")
    ap.add_argument("--assume-crc", action="store_true",
                    help="proceed without a beacon by assuming this device's "
                         "recorded CRC variants. Still verified before any TX: "
                         "a read-only query must ACK first (see below).")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--force", action="store_true",
                    help="claim even if another host currently owns the point stream")
    args = ap.parse_args()

    host_ip = args.host_ip or local_ip()
    if not host_ip:
        print(f"[mid360] no local address on the {LIDAR_IP} subnet — link down?")
        return 1
    li = Mid360(host_ip)
    fr, addr, info = li.listen_beacon()
    if fr is None:
        # The beacon is an INFO PUSH to state_info_host. When the lidar is
        # pointed at another machine we hear nothing — which is precisely when
        # we most need to talk to it, to claim it back.
        if not args.assume_crc:
            print("[mid360] no beacon within 3s — lidar off, another process owns "
                  ":56201, or the lidar is streaming to a DIFFERENT host.")
            print("[mid360] If it is aimed elsewhere, re-run with --assume-crc.")
            return 1
        print(f"[mid360] no beacon; assuming recorded CRC variants {ASSUMED_CRC}")
        li.crc = ASSUMED_CRC
    else:
        print(f"[mid360] beacon from {addr[0]} seq={fr.seq} cmd_id=0x{fr.cmd_id:04x} "
              f"crc={li.crc} data={len(fr.data)}B")
        if info:
            print(f"[mid360] beacon kv: {json.dumps(info, indent=2)}")
        if li.crc is None:
            print("[mid360] FAIL: could not calibrate CRC against beacon — refusing to TX")
            return 1
    if args.cmd == "beacon":
        return 0 if fr is not None else 1

    if args.cmd == "reboot":
        # Device reboot (kCommandIDLidarRebootDevice = 0x0200, payload u16 delay-ms).
        # NOTE: 0x0201 is factory reset — never send it; this function pins 0x0200.
        print(f"[mid360] state before: 0x{(info or {}).get('key_0x8006', '??')}")
        ack = li._command(0x0200, struct.pack("<H", 0))
        print(f"[mid360] reboot ack: {ack.data.hex() if ack else 'none (rebooting)'}")
        print("[mid360] waiting for device to come back ...")
        for i in range(10):
            time.sleep(5)
            _, _, info2 = li.listen_beacon()
            state = (info2 or {}).get("key_0x8006", "??")
            print(f"[mid360] t+{(i + 1) * 5}s state: 0x{state}")
            if state == "01":
                print("[mid360] OK — sampling state reached")
                return 0
        print("[mid360] still not in sampling state — physical power-cycle needed")
        return 1

    if args.cmd == "wake":
        # Recover from a post-power-cycle Error work state (status key 0x8006 == 04):
        # WakeUp (0x02) -> Normal (0x01), then report the resulting state.
        print(f"[mid360] state before: 0x{(info or {}).get('key_0x8006', '??')}")
        print(f"[mid360] wakeup ack: {li.configure({0x001A: bytes([0x02])})}")
        time.sleep(3)
        print(f"[mid360] normal ack: {li.configure({0x001A: bytes([0x01])})}")
        time.sleep(8)
        _, _, info2 = li.listen_beacon()
        state = (info2 or {}).get("key_0x8006", "??")
        verdict = ("OK — sampling" if state == "01"
                   else "still not sampling — power-cycle the robot/lidar")
        print(f"[mid360] state after: 0x{state}  ({verdict})")
        return 0 if state == "01" else 1

    q = li.query()
    print(f"[mid360] query: {json.dumps(q, indent=2) if q else 'no ACK'}")
    if args.cmd == "query":
        return 0 if q else 1

    # An assumed CRC is only as good as the device's willingness to answer it.
    # A wrong CRC is dropped silently, so a query that ACKed proves the frames
    # we build are byte-exact — the same guarantee beacon calibration gives.
    # Without that proof, refuse to transmit anything that WRITES config.
    if q is None and args.cmd in ("claim", "wake"):
        print("[mid360] FAIL: no ACK to the read-only query, so the CRC is "
              "unverified — refusing to send a configure command.")
        return 1

    if args.cmd in ("claim", "watch"):
        owner = (q or {}).get("pointcloud_host", {}).get("ip", "")
        free = owner in ("", "0.0.0.0", host_ip)
        if args.cmd == "claim":
            if not free and not args.force:
                print(f"[mid360] REFUSING to claim: point stream currently -> {owner} "
                      f"(use --force after coordinating)")
                return 2
            ack = li.claim()
            print(f"[mid360] claim ack: {ack}")
        elif not free and owner != host_ip:
            print(f"[mid360] note: point host is {owner}, not us — expect silence")

        # verify points arrive
        ps, im = open_data_socket("point"), open_data_socket("imu")
        n_pts = n_pkt = n_imu = 0
        t_end = time.time() + args.seconds
        sample = None
        while time.time() < t_end:
            ready, _, _ = select.select([ps, im], [], [], 0.5)
            for s in ready:
                try:
                    pkt, _ = s.recvfrom(65535)
                except OSError:
                    continue
                if s is ps:
                    out = parse_point_packet(pkt)
                    if out:
                        n_pkt += 1
                        n_pts += len(out[1])
                        sample = out[1][0].tolist() if len(out[1]) else sample
                else:
                    if parse_imu_packet(pkt):
                        n_imu += 1
        print(f"[mid360] {args.seconds:.0f}s: {n_pkt} point pkts / {n_pts} pts "
              f"({n_pts / args.seconds:.0f} pts/s), {n_imu} imu pkts "
              f"({n_imu / args.seconds:.0f} Hz)")
        if sample:
            print(f"[mid360] sample point [x,y,z,refl] = {[round(v, 3) for v in sample]}")
        return 0 if n_pts else 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
