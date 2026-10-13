#!/usr/bin/env python3
"""READ-ONLY status of the YAM grippers: interface health + motor registers.

Sends nothing but Damiao register reads (0x7FF, opcode 0x33). Never enables,
disables, zeroes, clears or moves a motor. Before its first frame it listens
0.3 s and refuses a busy bus (something else is driving the gripper), and it
stops at the first unacknowledged frame (no powered motor on that bus).

    python3 probe.py            # both sides, one summary line each
    python3 probe.py --full     # every register
    python3 probe.py right      # one side

Before the per-side rows it prints the coexistence section: whether another gripper service (yam_gripper_server) is live,
whether a udev rule other than ours names the dongles, and whether each dongle
carries its udev name (can_right or can_left). Matching a dongle by its USB serial needs the serials
(dmcan.gripper_serial: CAPRA_GRIPPER_SERIAL_RIGHT / _LEFT or
~/.capra/grippers.json); without them the rows use the udev names and the
section says what it could not check. Its `***` lines are warnings, like the
register warnings on a row: they do not change the exit code.

Exit 0 when every requested gripper answered, 1 otherwise.
"""

import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dmcan  # noqa: E402

SUMMARY = ["ESC_ID", "MST_ID", "hw_ver", "sw_ver", "sub_ver", "SN", "CTRL_MODE", "TIMEOUT",
           "can_br", "PMAX", "VMAX", "TMAX", "p_m"]
QUIET_LISTEN_S = 0.3
ACK_WAIT_S = 0.2

# the per-session coexistence check. install_grippers.sh refuses a foreign udev rule only when IT
# runs, and dmcan.ready_problems reads link state only, so a dongle renamed by another rule went
# unreported at bring-up — and another gripper service, yam_gripper_server, auto-calibrates any
# can_gripper_l/_r link it finds. The.timer's name is not confirmed: check once on the Thor with
# `systemctl list-units --all 'yam*'` — a timer named otherwise reads ".timer not installed"
# below, quietly.
FOREIGN_UNITS = ("yam_gripper_server.service", "yam_gripper_server.timer")
FOREIGN_NAMES = ("can_gripper_l", "can_gripper_r")
UDEV_RULES_DIRS = ("/etc/udev/rules.d", "/lib/udev/rules.d")  # what install_grippers.sh scans
OUR_RULES = "90-capra-grippers.rules"  # what install_grippers.sh writes (its RULES=)
SYSTEMCTL_TIMEOUT_S = 5.0
NOT_RUNNING = ("inactive", "failed")  # any other ActiveState (active, activating, ...) is live


class Skip(Exception):
    pass


def tx_completed(iface: str) -> int:
    return int(Path(f"/sys/class/net/{iface}/statistics/tx_packets").read_text())


def probe_side(side: str, names, bus_factory=dmcan.SocketCanBus) -> dict:
    try:
        lock = dmcan.side_lock(side)
    except dmcan.Busy as e:
        raise Skip(str(e))
    try:
        return _probe_side(side, names, bus_factory)
    finally:
        os.close(lock)


def dongle_iface(side: str):
    """This side's netdev: found by its dongle's USB serial when the serial is configured (under
    whatever name it has), else under its udev name (dmcan.named_iface)."""
    try:
        return dmcan.find_iface(side)
    except (dmcan.SerialUnset, ValueError):
        return dmcan.named_iface(side)


def _probe_side(side: str, names, bus_factory) -> dict:
    iface = dongle_iface(side)
    if iface is None:
        raise Skip("no interface: dongle unplugged or gs_usb not loaded (just groot-grippers-install)")
    problems = dmcan.ready_problems(dmcan.iface_state(iface))
    if problems:
        raise Skip(f"{iface}: {', '.join(problems)} (just groot-grippers-install brings it up)")
    bus = bus_factory(iface)
    try:
        motor = dmcan.DamiaoMotor(bus)
        end = time.monotonic() + QUIET_LISTEN_S
        while (remaining := end - time.monotonic()) > 0:
            f = motor.recv(remaining)
            if f is not None and not f.is_error_frame:
                raise Skip(f"{iface}: bus busy (saw 0x{f.arbitration_id:03X}) — something is driving this gripper")
        before = tx_completed(iface)
        motor.send(dmcan.REGISTER_ID, dmcan.register_read(dmcan.REGISTERS["ESC_ID"][0]))
        time.sleep(ACK_WAIT_S)
        if tx_completed(iface) == before:
            raise Skip(f"{iface}: first read never ACKed — motor unpowered or disconnected "
                       f"(clear the queued frame: sudo ip link set {iface} down && sudo capra-can-up.sh {iface})")
        values = {"iface": iface}
        for name in names:
            v = None
            for _ in range(3):
                before = tx_completed(iface)
                v = motor.read_register(dmcan.REGISTERS[name][0], attempts=1)
                if v is not None:
                    break
                if tx_completed(iface) == before:
                    raise Skip(f"{iface}: frames stopped being ACKed at {name} — motor lost power or link?")
            values[name] = v
        if values.get("ESC_ID") != dmcan.MOTOR_ID:
            raise Skip(f"{iface}: no motor answered at id 0x{dmcan.MOTOR_ID:02X} (ESC_ID read {values.get('ESC_ID')})")
        return values
    finally:
        bus.close()


def fmt(name: str, v) -> str:
    if v is None:
        return "?"
    rid, is_uint = dmcan.REGISTERS[name]
    if is_uint:
        return f"0x{v:X}" if name in ("hw_ver", "sw_ver", "SN", "ESC_ID", "MST_ID") else str(v)
    return f"{v:.4g}" if math.isfinite(v) else "nan(unwritten)"


def summary_line(side: str, v: dict) -> str:
    warn = []
    if v.get("MST_ID") != dmcan.FEEDBACK_ID:
        warn.append(f"MST_ID {fmt('MST_ID', v.get('MST_ID'))} != 0x{dmcan.FEEDBACK_ID:X}")
    if v.get("CTRL_MODE") != 1:
        warn.append(f"CTRL_MODE {v.get('CTRL_MODE')} (not MIT)")
    if not v.get("TIMEOUT"):
        warn.append("comm-loss watchdog OFF (TIMEOUT 0)")
    for name, want in (("PMAX", dmcan.P_MAX), ("VMAX", dmcan.V_MAX), ("TMAX", dmcan.T_MAX)):
        if v.get(name) is None or not math.isfinite(v[name]) or abs(v[name] - want) > 1e-3:
            warn.append(f"{name} {fmt(name, v.get(name))} != {want}")
    line = (f"{side:<5} {v['iface']:<9} motor 0x{dmcan.MOTOR_ID:02X}/0x{dmcan.FEEDBACK_ID:02X}  "
            f"fw {fmt('hw_ver', v.get('hw_ver'))}/{fmt('sw_ver', v.get('sw_ver'))}/{fmt('sub_ver', v.get('sub_ver'))}  "
            f"SN {fmt('SN', v.get('SN'))}  watchdog {v.get('TIMEOUT')}  shaft {fmt('p_m', v.get('p_m'))} rad")
    return line + ("  *** " + "; ".join(warn) if warn else "  ok")


# --- the coexistence section ------------------------------------

def unit_status(unit: str) -> dict:
    """LoadState / ActiveState / UnitFileState of a systemd unit, or {"error": why}."""
    argv = ["systemctl", "show", "-p", "LoadState,ActiveState,UnitFileState", unit]
    try:
        out = subprocess.run(argv, capture_output=True, text=True,
                             timeout=SYSTEMCTL_TIMEOUT_S).stdout
    except FileNotFoundError:
        return {"error": "no systemctl on this host"}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": f"systemctl failed: {e}"}
    props = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
    if not props.get("ActiveState"):
        return {"error": f"systemctl said nothing about {unit}"}
    return {"load": props.get("LoadState", ""), "active": props["ActiveState"],
            "file": props.get("UnitFileState", "")}


def foreign_service_lines() -> list:
    """(a) another gripper service's units must not be live: yam_gripper_server auto-calibrates
    (full open, full close) the moment a can_gripper_l/_r link exists."""
    status = {u: unit_status(u) for u in FOREIGN_UNITS}
    errors = [f"{u}: {s['error']}" for u, s in status.items() if "error" in s]
    if errors:
        return ["*** cannot tell whether another gripper service (yam_gripper_server) is live ("
                + "; ".join(errors) + ") — check by hand: systemctl is-active "
                + " ".join(FOREIGN_UNITS)]
    live = [f"{u} {s['active']}" for u, s in status.items()
            if s["load"] != "not-found" and s["active"] not in NOT_RUNNING]
    if live:
        return ["*** another gripper service, yam_gripper_server, is ACTIVE — it will "
                "auto-calibrate any can_gripper_l/_r link: stop and disable it before powering "
                "the grippers (" + ", ".join(live) + ")"]
    parts = []
    for u, s in status.items():
        short = "." + u.rsplit(".", 1)[1]
        if s["load"] == "not-found":
            parts.append(f"{short} not installed")
        else:
            parts.append(f"{short} {s['active']}" + (f" ({s['file']})" if s["file"] else ""))
    return ["other service yam_gripper_server: " + " · ".join(parts)]


def our_rules_file():
    """Our rule file (install_grippers.sh step 2), wherever UDEV_RULES_DIRS has it, or None."""
    for d in UDEV_RULES_DIRS:
        if (Path(d) / OUR_RULES).is_file():
            return Path(d) / OUR_RULES
    return None


def rules_lines() -> list:
    """(b) every *.rules under UDEV_RULES_DIRS that mentions a dongle serial, or assigns one of
    our names, must be OUR_RULES: install_grippers.sh step 1 refuses that, but only when it runs.
    Without the serials (dmcan.gripper_serial) only the names are checked, and it says so."""
    serials, unset = {}, []
    for side in dmcan.GRIPPERS:
        try:
            serials[dmcan.gripper_serial(side)] = side
        except (dmcan.SerialUnset, ValueError):
            unset.append(side)
    names = {g["iface"]: side for side, g in dmcan.GRIPPERS.items()}
    lines, ours = [], our_rules_file()
    for d in UDEV_RULES_DIRS:
        if not Path(d).is_dir():
            continue
        for f in sorted(Path(d).glob("*.rules")):
            try:
                text = f.read_text(errors="replace")
            except OSError as e:
                lines.append(f"*** cannot read {f} ({e.strerror}) — it may name the dongles")
                continue
            if f == ours:
                if not unset and text != dmcan.udev_rules():
                    lines.append(f"*** {f} is not what dmcan.py generates — re-run "
                                 "just groot-grippers-install")
                continue
            for serial, side in serials.items():
                if serial in text:
                    lines.append(f"*** {f} also names dongle {serial} ({side}) — another rule "
                                 "would rename it (another service's can_gripper_l/_r names wake "
                                 "its auto-calibrating server): remove that rule, then "
                                 "just groot-grippers-install")
            for name, side in names.items():
                if f'NAME="{name}"' in text:
                    lines.append(f'*** {f} also assigns NAME="{name}" — two rules would fight '
                                 f"over the {side} dongle's name; resolve first")
    if unset:
        lines.append(f"*** no dongle serial configured for {', '.join(unset)} "
                     "(CAPRA_GRIPPER_SERIAL_RIGHT / _LEFT, or ~/.capra/grippers.json): the rules "
                     "are checked by name only, and a dongle under another name is not found")
    if ours is None:
        lines.append(f"udev  {OUR_RULES} not installed: the dongles keep their probe-order names "
                     "(just groot-grippers-install)")
    elif not lines:
        lines.append(f"udev  {ours} names the dongles; no other rule mentions them")
    return lines


def name_lines(sides) -> list:
    """(c) each plugged-in dongle, found by serial, must carry its udev name (a side without
    a configured serial is skipped: rules_lines says so once)."""
    lines, ours = [], our_rules_file()
    for side in sides:
        want = dmcan.GRIPPERS[side]["iface"]
        try:
            serial = dmcan.gripper_serial(side)
        except (dmcan.SerialUnset, ValueError):
            continue
        iface = dmcan.find_iface(side)
        if iface is None or iface == want:
            continue  # unplugged is the per-side row's business
        if iface in FOREIGN_NAMES:
            why = ("another service's name: its yam_gripper_server will auto-calibrate this "
                   "gripper — stop and disable it and remove its rule before powering the grippers")
        elif ours is None:
            why = "the udev names are not installed (just groot-grippers-install)"
        else:
            why = ("renamed by another rule, or plugged in before ours was installed "
                   "(just groot-grippers-install renames it)")
        lines.append(f"*** {side}: dongle {serial} is {iface}, not {want} — {why}")
    return lines


def usbfs_lines(sides) -> list:
    """(d) each plugged-in dongle's raw USB node must be root-only: the agent jail blocks CAN
    sockets, but a writable /dev/bus/usb node is raw USB to the dongle (a stray 80-gs_usb.rules can
    give every 1d50:606f MODE 0666; our rule file closes it). One quiet line when every node is closed."""
    lines, closed = [], []
    for side in sides:
        iface = dongle_iface(side)
        node = dmcan.usb_node_of(iface) if iface else None
        if node is None:
            continue  # unplugged is the per-side row's business
        try:
            st = os.stat(node)
        except OSError as e:
            lines.append(f"*** {side}: raw USB node {node} unreadable ({e.strerror}) — re-check "
                         f"the dongle")
            continue
        mode = st.st_mode & 0o777
        if mode & 0o077:
            lines.append(f"*** {side}: raw USB node {node} is {mode:03o} (want 600 root): the "
                         f"jailed agent could drive the dongle over USB around the CAN block — "
                         f"a foreign udev rule opens it (grep -l 606f /etc/udev/rules.d/*); "
                         f"re-run just groot-grippers-install")
        else:
            closed.append(f"{iface} {node} {mode:03o}")
    if closed:
        lines.append("usbfs " + " · ".join(closed) + " (root-only, as the jail needs)")
    return lines


def coexistence_report(sides) -> list:
    """The coexistence section: (a) another gripper service's units, (b) foreign udev rules,
    (c) the dongles' names, (d) the dongles' raw USB nodes. Its `***` lines are warnings and leave
    the exit code alone."""
    return foreign_service_lines() + rules_lines() + name_lines(sides) + usbfs_lines(sides)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    full = "--full" in sys.argv
    sides = args or list(dmcan.GRIPPERS)
    names = list(dmcan.REGISTERS) if full else SUMMARY
    ok = True
    for line in coexistence_report([s for s in sides if s in dmcan.GRIPPERS]):
        print(f"[grippers] {line}")
    for side in sides:
        if side not in dmcan.GRIPPERS:
            print(f"[grippers] unknown side {side!r} (right|left)")
            ok = False
            continue
        try:
            v = probe_side(side, names)
        except Skip as e:
            print(f"[grippers] {side:<5} *** {e}")
            ok = False
            continue
        except (OSError, dmcan.Backlog) as e:
            print(f"[grippers] {side:<5} *** CAN error: {e}")
            ok = False
            continue
        print(f"[grippers] {summary_line(side, v)}")
        missing = [n for n in names if v.get(n) is None]
        if missing:
            print(f"[grippers] {side:<5} *** no answer for {', '.join(missing)}")
            ok = False
        if full:
            for name in names:
                print(f"            {name:<10} {fmt(name, v.get(name))}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
