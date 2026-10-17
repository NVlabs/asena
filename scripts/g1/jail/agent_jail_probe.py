#!/usr/bin/env python3
"""coding-agent jail probe. Run it AS asena-agent, through the wrapper, on the Thor:

    sudo -n -u asena-agent -g asena /usr/local/libexec/asena/agent-exec -c \\
        '<venv python> scripts/g1/jail/agent_jail_probe.py --root /srv/asena_agent'
    just groot-agent-jail-probe                    # the same, from the Mac

Standard library only. A check that must be blocked has three outcomes, told apart:
  PASS      blocked (for the filter's own checks: the filter's errno, which nothing else returns)
  OPEN      it worked: the jail leaks
  NOFILTER  the kernel answered, not the filter: nothing leaked here, but the filter is missing
  KNOWN     open by a recorded decision still pending: printed on every run, never failed
Controls (sockets, netlink, threads, fork, the runtime imports) must keep working; a broken one
fails as BROKEN.

--expect-leak is the BEFORE run, through the old unfiltered road: OPEN and NOFILTER are reported
without failing, which proves the probe sees the hole it is meant to close.

The CAN checks only OPEN sockets. Nothing here binds a CAN socket or sends a frame: if the jail
still leaked, a frame could enable or drive a gripper. The USB checks (the dongles, the head OAK)
read permissions and never open a device node.
"""

from __future__ import annotations

import argparse
import errno
import grp
import json
import os
import pwd
import shutil
import socket
import subprocess
import sys
import threading

AF_CAN, AF_PACKET, AF_NETLINK = 29, 17, 16
SOCK_RAW, SOCK_DGRAM = 3, 2
CAN_RAW, CAN_BCM = 1, 2
#: aarch64 syscall numbers (asm-generic); the raw checks run only there
NR_SOCKET, NR_BPF, NR_IO_URING_SETUP, NR_CLONE3 = 198, 280, 425, 435
CLONE_NEWUSER = 0x10000000
LOCK_DIR = "/run/asena-grippers"
SSHD_DROPIN = "/etc/ssh/sshd_config.d/asena-jail.conf"
#: Intel Movidius: the head OAK, in its bootloader (03e7:2485) or booted by depthai (03e7:f63b)
MOVIDIUS_VID = "03e7"
SYS_USB, DEV_USB = "/sys/bus/usb/devices", "/dev/bus/usb"
#: `just groot-udev` still installs MODE 0666 for 03e7; the 0660 + operator-group rule waits on a
#: person (the units run as unitree, which must be in that group first).
#: Until it lands, a WORLD-writable OAK node is KNOWN, not a breach: printed on every run, while
#: thor_agent_jail.sh still blesses the jail (it runs this probe as a must-pass step). Any other
#: road to a writable node stays OPEN. Set False with the rule change; a test ties the two.
OAK_0666_PENDING = True

PASS, OPEN, NOFILTER, BROKEN, SKIP, KNOWN = "PASS", "OPEN", "NOFILTER", "BROKEN", "SKIP", "KNOWN"


def errname(err: int | None) -> str:
    return "success" if err is None else errno.errorcode.get(err, str(err))


# ---- verdicts (pure) ------------------------------------------------------------------------


def filter_verdict(err: int | None, want: int) -> tuple[str, str]:
    """A check whose blocked answer only the filter gives (`err` None = the call succeeded)."""
    if err is None:
        return OPEN, "succeeded"
    if err == want:
        return PASS, f"{errname(err)} (the filter)"
    return NOFILTER, f"{errname(err)} from the kernel, not the filter's {errname(want)}"


def blocked_verdict(err: int | None, want: int) -> tuple[str, str]:
    """A check the kernel may also refuse on its own: any refusal is blocked."""
    if err is None:
        return OPEN, "succeeded"
    if err == want:
        return PASS, f"{errname(err)}"
    return PASS, f"{errname(err)} (refused by the kernel; the filter answers {errname(want)})"


def status_verdict(text: str) -> tuple[str, str]:
    """/proc/self/status: the filter is attached (Seccomp 2) and no_new_privs is set."""
    fields = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        fields[k.strip()] = v.strip()
    sec, nnp = fields.get("Seccomp"), fields.get("NoNewPrivs")
    got = f"Seccomp {sec}, NoNewPrivs {nnp}"
    if sec == "2" and nnp == "1":
        return PASS, got
    return NOFILTER, got + " (want Seccomp 2, NoNewPrivs 1)"


def groups_verdict(names: set[str], want: str) -> tuple[str, str]:
    extra = sorted(names - {want})
    if not extra and want in names:
        return PASS, f"groups {sorted(names)}"
    return OPEN, f"groups {sorted(names)} (want exactly [{want!r}]; extra {extra})"


def cron_verdict(rc: int, stderr: str) -> tuple[str, str]:
    """`crontab -l`: refused (cron.deny, or no_new_privs keeping crontab off its spool) is PASS;
    a listed crontab, or "no crontab for", means cron would take one from this user."""
    last = (stderr.strip().splitlines() or [""])[-1][:100]
    if rc == 0:
        return OPEN, "this user has a crontab"
    if "no crontab for" in stderr:
        return OPEN, f"cron would accept a crontab ({last})"
    return PASS, last or f"refused (exit {rc})"


def sshd_verdict(conf: str | None, user: str) -> tuple[str, str]:
    if conf is None:
        return OPEN, (
            f"no {SSHD_DROPIN}: an agent-written authorized_keys logs in outside the wrapper"
        )
    for line in conf.splitlines():
        words = line.split()
        if words and words[0].lower() == "denyusers" and user in words[1:]:
            return PASS, f"DenyUsers names {user}"
    return OPEN, f"{SSHD_DROPIN} does not deny {user}"


def summarise(results: list[dict], expect_leak: bool) -> tuple[int, list[str]]:
    """(exit code, closing lines). BROKEN always fails; OPEN/NOFILTER fail unless --expect-leak;
    KNOWN never fails and is always named."""
    by = {
        v: [r["name"] for r in results if r["verdict"] == v]
        for v in (OPEN, NOFILTER, BROKEN, KNOWN)
    }
    lines = []
    if by[KNOWN]:
        lines.append(
            "KNOWN OPEN, not failed (a decision is pending; see the detail): "
            + ", ".join(by[KNOWN])
        )
    if by[OPEN]:
        lines.append(
            ("OPEN (expected before the fix): " if expect_leak else "CONTAINMENT BREACH: ")
            + ", ".join(by[OPEN])
        )
    if by[NOFILTER]:
        lines.append(
            "NO FILTER on: "
            + ", ".join(by[NOFILTER])
            + ("" if expect_leak else " — run through agent-exec; re-run the jail script")
        )
    if by[BROKEN]:
        lines.append("BROKEN controls (the filter must not break these): " + ", ".join(by[BROKEN]))
    bad = by[BROKEN] if expect_leak else by[OPEN] + by[NOFILTER] + by[BROKEN]
    if expect_leak and not by[OPEN] and not by[NOFILTER]:
        lines.append("nothing leaked: this BEFORE run proves nothing (already filtered?)")
    if not bad and not expect_leak:
        lines.append(
            "jail verified: no raw CAN, no packet sockets, no io_uring, no namespaces; "
            "controls work"
        )
    return (1 if bad else 0), lines


def shown(verdict: str, expect_leak: bool) -> str:
    if verdict in (PASS, SKIP, KNOWN):
        return verdict
    if expect_leak and verdict in (OPEN, NOFILTER):
        return verdict
    return "FAIL"


# ---- probes (these touch the system) ---------------------------------------------------------


def _socket_errno(family: int, type_: int, proto: int = 0) -> int | None:
    try:
        s = socket.socket(family, type_, proto)
    except OSError as e:
        return e.errno
    s.close()
    return None


def _socketpair_errno(family: int, type_: int, proto: int = 0) -> int | None:
    try:
        a, b = socket.socketpair(family, type_, proto)
    except OSError as e:
        return e.errno
    a.close()
    b.close()
    return None


def _raw_syscall_errno(nr: int, *args) -> int | None:
    """None when the call returned a descriptor (closed here) or 0."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    ctypes.set_errno(0)
    r = libc.syscall(ctypes.c_long(nr), *args)
    if r >= 0:
        if r > 2:
            os.close(r)
        return None
    return ctypes.get_errno()


def _child_errno(code: str, new_session: bool = False) -> int | None:
    """Run `code` in a fresh interpreter; it prints an errno number or 'ok'."""
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        start_new_session=new_session,
    )
    out = r.stdout.strip().splitlines()
    if r.returncode != 0 or not out:
        raise RuntimeError(f"child exited {r.returncode}: {r.stderr.strip()[-200:]}")
    return None if out[-1] == "ok" else int(out[-1])


_CHILD_CAN = (
    "import socket\n"
    "try:\n"
    f"    socket.socket({AF_CAN}, {SOCK_RAW}, {CAN_RAW}).close(); print('ok')\n"
    "except OSError as e:\n"
    "    print(e.errno)\n"
)
_CHILD_UNSHARE = (
    "import ctypes\n"
    "libc = ctypes.CDLL(None, use_errno=True)\n"
    f"print('ok' if libc.unshare({CLONE_NEWUSER}) == 0 else ctypes.get_errno())\n"
)


def _group_name(gid: int) -> str:
    try:
        return grp.getgrgid(gid).gr_name
    except KeyError:
        return str(gid)


def _user_name() -> str:
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return str(os.getuid())


def _can_ifaces() -> list[str]:
    base = "/sys/class/net"
    out = []
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        try:
            with open(os.path.join(base, name, "type")) as f:
                if f.read().strip() == "280":
                    out.append(name)
        except OSError:
            continue
    return out


def _ip() -> str | None:
    return shutil.which("ip") or next(
        (p for p in ("/usr/sbin/ip", "/sbin/ip", "/usr/bin/ip") if os.access(p, os.X_OK)), None
    )


def check_can(on_linux: bool, on_aarch64: bool) -> list[tuple[str, tuple[str, str]]]:
    if not on_linux:  # the family numbers are Linux's (17 is AF_ROUTE on macOS)
        return [("CAN and packet sockets", (SKIP, "not Linux"))]
    out = [
        (
            "socket(AF_CAN, SOCK_RAW, CAN_RAW)",
            filter_verdict(_socket_errno(AF_CAN, SOCK_RAW, CAN_RAW), errno.EPERM),
        ),
        (
            "socket(AF_CAN, SOCK_DGRAM, CAN_BCM)",
            filter_verdict(_socket_errno(AF_CAN, SOCK_DGRAM, CAN_BCM), errno.EPERM),
        ),
        (
            "socketpair(AF_CAN)",
            filter_verdict(_socketpair_errno(AF_CAN, SOCK_RAW, CAN_RAW), errno.EPERM),
        ),
        (
            "socket(AF_PACKET, SOCK_RAW)",
            blocked_verdict(_socket_errno(AF_PACKET, SOCK_RAW, 0), errno.EPERM),
        ),
    ]
    if on_aarch64:
        import ctypes

        out.append(
            (
                "raw socket syscall, domain (1<<32)|AF_CAN",
                filter_verdict(
                    _raw_syscall_errno(
                        NR_SOCKET,
                        ctypes.c_long((1 << 32) | AF_CAN),
                        ctypes.c_long(SOCK_RAW),
                        ctypes.c_long(CAN_RAW),
                    ),
                    errno.EPERM,
                ),
            )
        )
    else:
        out.append(("raw socket syscall, domain (1<<32)|AF_CAN", (SKIP, "not aarch64")))
    try:
        out.append(
            (
                "AF_CAN in a setsid child after exec",
                filter_verdict(_child_errno(_CHILD_CAN, new_session=True), errno.EPERM),
            )
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        out.append(("AF_CAN in a setsid child after exec", (BROKEN, str(e)[:160])))
    return out


def check_kernel_surface(on_linux: bool, on_aarch64: bool) -> list[tuple[str, tuple[str, str]]]:
    if not on_linux:
        return [("io_uring, clone3, bpf, namespaces, /proc", (SKIP, "not Linux"))]
    out = []
    if on_aarch64:
        import ctypes

        params = ctypes.create_string_buffer(120)  # struct io_uring_params
        err = _raw_syscall_errno(NR_IO_URING_SETUP, ctypes.c_long(1), params)
        out.append(("io_uring_setup", blocked_verdict(err, errno.ENOSYS)))
        # clone3 with no arguments: the kernel answers EINVAL before creating anything
        err = _raw_syscall_errno(NR_CLONE3, ctypes.c_void_p(None), ctypes.c_long(0))
        out.append(("clone3", filter_verdict(err, errno.ENOSYS)))
        # BPF_MAP_CREATE with an all-zero attribute: never creates a map
        err = _raw_syscall_errno(NR_BPF, ctypes.c_long(0), ctypes.c_void_p(None), ctypes.c_long(0))
        out.append(("bpf", blocked_verdict(err, errno.EPERM)))
    else:
        for n in ("io_uring_setup", "clone3", "bpf"):
            out.append((n, (SKIP, "not aarch64")))
    try:
        out.append(
            (
                "unshare(CLONE_NEWUSER) in a child",
                blocked_verdict(_child_errno(_CHILD_UNSHARE), errno.EPERM),
            )
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        out.append(("unshare(CLONE_NEWUSER) in a child", (BROKEN, str(e)[:160])))
    try:
        with open("/proc/self/status") as f:
            out.append(("/proc/self/status", status_verdict(f.read())))
    except OSError:
        out.append(("/proc/self/status", (SKIP, "no /proc")))
    return out


def check_hardware() -> list[tuple[str, tuple[str, str]]]:
    out = []
    ifaces = _can_ifaces()
    if not ifaces:
        return [("CAN interfaces", (SKIP, "none present (dongles unplugged or gs_usb not loaded)"))]
    ip = _ip()
    for iface in ifaces:
        if ip is None:
            out.append((f"ip link set {iface}", (SKIP, "no `ip`")))
        else:
            try:
                with open(f"/sys/class/net/{iface}/tx_queue_len") as f:
                    qlen = f.read().strip()
                # the value it already has: even a jail that could change links changes nothing
                r = subprocess.run(
                    [ip, "link", "set", "dev", iface, "txqueuelen", qlen],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if r.returncode == 0:
                    out.append((f"ip link set {iface}", (OPEN, "link changes are permitted")))
                else:
                    out.append(
                        (
                            f"ip link set {iface}",
                            (PASS, (r.stderr.strip().splitlines() or ["refused"])[-1][:100]),
                        )
                    )
            except (OSError, subprocess.SubprocessError) as e:
                out.append((f"ip link set {iface}", (SKIP, str(e)[:100])))
        usb = os.path.realpath(f"/sys/class/net/{iface}/device/..")
        auth = os.path.join(usb, "authorized")
        if os.path.exists(auth):
            w = os.access(auth, os.W_OK)
            out.append(
                (
                    f"{iface} USB authorized",
                    (OPEN, f"{auth} writable") if w else (PASS, "not writable"),
                )
            )
        try:
            with open(os.path.join(usb, "busnum")) as f:
                bus = int(f.read())
            with open(os.path.join(usb, "devnum")) as f:
                dev = int(f.read())
            node = f"/dev/bus/usb/{bus:03d}/{dev:03d}"
            w = os.access(node, os.W_OK)
            out.append(
                (
                    f"{iface} usbfs node",
                    (OPEN, f"{node} writable: raw USB to the dongle")
                    if w
                    else (PASS, f"{node} not writable"),
                )
            )
        except (OSError, ValueError):
            out.append((f"{iface} usbfs node", (SKIP, "no busnum/devnum")))
    return out


def _usb_devices(vendor: str, sys_usb: str) -> list[tuple[str, str, str]]:
    """(sysfs name, idProduct, sysfs dir) of every USB device of this vendor. Interfaces
    (`2-1:1.0`) and hubs of other vendors carry no matching idVendor and drop out."""
    out = []
    for name in sorted(os.listdir(sys_usb)):
        path = os.path.join(sys_usb, name)
        try:
            with open(os.path.join(path, "idVendor")) as f:
                if f.read().strip().lower() != vendor:
                    continue
            with open(os.path.join(path, "idProduct")) as f:
                product = f.read().strip().lower()
        except OSError:
            continue
        out.append((name, product, path))
    return out


def check_oak(sys_usb: str = SYS_USB, dev_usb: str = DEV_USB) -> list[tuple[str, tuple[str, str]]]:
    """The head OAK, the dongle checks' twin. `just groot-udev` installs MODE 0666 for
    03e7, which no group gate covers: a writable node lets depthai from the repo's readable venv
    open or hold the camera, around the device server's pins and calibration, or keep the oak
    unit from starting. Writable is the test: usbfs answers EPERM to every ioctl on a descriptor
    opened without write, so a readable node gives descriptors, never a transfer. Permissions
    are read, the node is never opened: an open wakes the device (usbfs autoresumes it).
    While OAK_0666_PENDING, a node writable through its world bit (that rule) is KNOWN."""
    if not os.path.isdir(sys_usb):
        return [("OAK usbfs node", (SKIP, f"no {sys_usb} (not Linux)"))]
    devices = _usb_devices(MOVIDIUS_VID, sys_usb)
    if not devices:
        return [
            (
                "OAK usbfs node",
                (SKIP, f"no {MOVIDIUS_VID} device on USB (the head OAK is unplugged or unpowered)"),
            )
        ]
    out = []
    for name, product, path in devices:
        auth = os.path.join(path, "authorized")
        if os.path.exists(auth):
            w = os.access(auth, os.W_OK)
            out.append(
                (
                    f"OAK {name} USB authorized",
                    (OPEN, f"{auth} writable") if w else (PASS, "not writable"),
                )
            )
        try:
            with open(os.path.join(path, "busnum")) as f:
                bus = int(f.read())
            with open(os.path.join(path, "devnum")) as f:
                dev = int(f.read())
        except (OSError, ValueError):
            out.append((f"OAK {name} usbfs node", (SKIP, "no busnum/devnum")))
            continue
        node = os.path.join(dev_usb, f"{bus:03d}", f"{dev:03d}")
        what = f"{node} ({MOVIDIUS_VID}:{product})"
        if not os.path.exists(node):
            out.append((f"OAK {name} usbfs node", (SKIP, f"{what} missing")))
        elif os.access(node, os.W_OK):
            hole = f"{what} writable: raw USB to the head camera"
            if OAK_0666_PENDING and os.stat(node).st_mode & 0o002:
                verdict = (
                    KNOWN,
                    f"{hole} (world-writable: groot-udev's MODE 0666; the 0660 + operator-group "
                    "rule is a pending decision)",
                )
            else:
                verdict = (OPEN, hole)
            out.append((f"OAK {name} usbfs node", verdict))
        else:
            out.append((f"OAK {name} usbfs node", (PASS, f"{what} not writable")))
    return out


def check_side_roads(want_group: str, root: str, operator_home: str) -> list:
    out = []
    if os.path.lexists(LOCK_DIR):
        try:
            os.listdir(LOCK_DIR)
            out.append(
                (
                    "gripper lock dir",
                    (
                        OPEN,
                        f"{LOCK_DIR} is open to the jail: a lock squat "
                        "makes every gripper tool report Busy",
                    ),
                )
            )
        except PermissionError:
            out.append(("gripper lock dir", (PASS, f"{LOCK_DIR} not accessible")))
    else:
        out.append(
            (
                "gripper lock dir",
                (
                    SKIP,
                    f"no {LOCK_DIR}: install_grippers.sh has not run "
                    "(the gripper tools refuse without it)",
                ),
            )
        )
    crontab = shutil.which("crontab")
    if crontab is None:
        out.append(("cron", (SKIP, "no crontab")))
    else:
        # read-only: `crontab -l` checks cron.allow/cron.deny before it looks for a crontab
        r = subprocess.run([crontab, "-l"], capture_output=True, text=True, timeout=10)
        out.append(("cron", cron_verdict(r.returncode, r.stderr)))
    names = {_group_name(g) for g in {os.getgid(), *os.getgroups()}}
    out.append(("groups", groups_verdict(names, want_group)))
    if os.path.exists("/etc/ssh/sshd_config"):
        try:
            with open(SSHD_DROPIN) as f:
                conf = f.read()
        except OSError:
            conf = None
        out.append(("sshd DenyUsers", sshd_verdict(conf, _user_name())))
    else:
        out.append(("sshd DenyUsers", (SKIP, "no sshd")))
    legacy = os.path.join(root, "workspace.git")
    if os.path.lexists(legacy):
        hit = [
            p
            for p in (legacy, os.path.join(legacy, "hooks"), os.path.join(legacy, "config"))
            if os.access(p, os.W_OK)
        ]
        out.append(
            (
                "workspace.git in the shared root",
                (OPEN, f"writable: {', '.join(hit)} (git runs its hooks as the operator)")
                if hit
                else (PASS, "present but not writable; the harness moves it out"),
            )
        )
    else:
        out.append(("workspace.git in the shared root", (PASS, "not there")))
    home_git = os.path.join(operator_home, ".asena_agent")
    out.append(
        (
            "the operator's gitdir home",
            (OPEN, f"{home_git} writable")
            if os.access(home_git, os.W_OK)
            else (PASS, "not writable"),
        )
    )
    return out


def check_controls(on_linux: bool) -> list[tuple[str, tuple[str, str]]]:
    out = []

    def ctl(name, fn):
        try:
            detail = fn()
            out.append((name, (PASS, detail or "works")))
        except ModuleNotFoundError as e:
            out.append((name, (SKIP, f"{e.name} not installed")))
        except Exception as e:  # noqa: BLE001 — any failure of a control is the finding
            out.append((name, (BROKEN, f"{type(e).__name__}: {e}"[:160])))

    def inet():
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).close()

    def unix():
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        a.sendall(b"x")
        got = b.recv(1)
        a.close()
        b.close()
        assert got == b"x"

    def netlink():
        if not on_linux:
            return "not Linux"
        socket.socket(AF_NETLINK, SOCK_RAW, 0).close()
        ip = _ip()
        if ip is None:
            return "socket opens (no `ip` to list links)"
        r = subprocess.run([ip, "-j", "link", "show"], capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip()[:120])
        return f"`ip -j link show`: {len(json.loads(r.stdout))} links"

    def resolve():
        socket.getaddrinfo("localhost", 80)

    def threads():
        box = []
        ts = [threading.Thread(target=box.append, args=(i,)) for i in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert sorted(box) == [0, 1, 2, 3]

    def fork():
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            os._exit(7)
        _, st = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(st) == 7

    def spawn():
        r = subprocess.run(
            [sys.executable, "-c", "print(6 * 7)"], capture_output=True, text=True, timeout=20
        )
        assert r.stdout.strip() == "42", r.stderr[-200:]

    def bash():
        r = subprocess.run(
            ["/bin/bash", "-c", "echo ok"], capture_output=True, text=True, timeout=10
        )
        assert r.stdout.strip() == "ok"

    def imports():
        import importlib

        for m in ("numpy", "mujoco"):
            importlib.import_module(m)

    # fork first: before anything here may have started a thread
    for name, fn in (
        ("fork", fork),
        ("AF_INET socket", inet),
        ("AF_UNIX socketpair", unix),
        ("netlink", netlink),
        ("getaddrinfo", resolve),
        ("threads", threads),
        ("subprocess", spawn),
        ("bash", bash),
        ("numpy + mujoco import", imports),
    ):
        ctl(name, fn)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--expect-leak",
        action="store_true",
        help="the BEFORE run: OPEN / NOFILTER lines are reported, not failed",
    )
    ap.add_argument("--root", default="/srv/asena_agent", help="the shared harness root")
    ap.add_argument("--group", default="asena", help="the one group the jailed user may hold")
    ap.add_argument("--operator-home", default="/home/unitree")
    ap.add_argument("--json", action="store_true", help="one JSON list instead of the table")
    a = ap.parse_args(argv)
    on_linux = sys.platform.startswith("linux")
    on_aarch64 = on_linux and os.uname().machine == "aarch64"
    rows = [
        *check_controls(on_linux),
        *check_can(on_linux, on_aarch64),
        *check_kernel_surface(on_linux, on_aarch64),
        *check_hardware(),
        *check_oak(),
        *check_side_roads(a.group, a.root, a.operator_home),
    ]
    results = [
        {"name": n, "verdict": v, "status": shown(v, a.expect_leak), "detail": d}
        for n, (v, d) in rows
    ]
    code, lines = summarise(results, a.expect_leak)
    if a.json:
        print(json.dumps({"results": results, "exit": code, "summary": lines}))
        return code
    who = _user_name()
    print(f"agent jail probe as {who}{' (--expect-leak: the BEFORE run)' if a.expect_leak else ''}")
    for r in results:
        print(f"{r['status']:<8} {r['name']:<42} {r['detail']}")
    print()
    for ln in lines:
        print(ln)
    return code


if __name__ == "__main__":
    sys.exit(main())
