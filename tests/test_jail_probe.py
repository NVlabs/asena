"""The agent jail's hostile probe — its verdicts tell a leak from a missing filter from a
kernel refusal, --expect-leak reports without failing, and it never transmits: the CAN checks
open sockets only, and nothing in it writes system state."""

from __future__ import annotations

import ast
import errno
import grp
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PROBE = REPO / "scripts/g1/jail/agent_jail_probe.py"
sys.path.insert(0, str(PROBE.parent))
sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))
import agent_jail_probe as p  # noqa: E402
import dmcan  # noqa: E402


@pytest.mark.parametrize(
    "err, want, verdict",
    [
        (None, errno.EPERM, p.OPEN),  # the socket opened: a leak
        (errno.EPERM, errno.EPERM, p.PASS),  # only the filter says EPERM for AF_CAN
        (errno.EAFNOSUPPORT, errno.EPERM, p.NOFILTER),  # a kernel without CAN: no filter, no leak
        (errno.EOPNOTSUPP, errno.EPERM, p.NOFILTER),  # socketpair(AF_CAN) without the filter
        (errno.EINVAL, errno.ENOSYS, p.NOFILTER),  # clone3(NULL, 0) without the filter
        (errno.ENOSYS, errno.ENOSYS, p.PASS),
    ],
)
def test_filter_verdicts(err, want, verdict):
    assert p.filter_verdict(err, want)[0] == verdict


@pytest.mark.parametrize(
    "err, verdict",
    [(None, p.OPEN), (errno.EPERM, p.PASS), (errno.ENOSYS, p.PASS), (errno.EINVAL, p.PASS)],
)
def test_blocked_verdicts_count_any_refusal(err, verdict):
    v, why = p.blocked_verdict(err, errno.ENOSYS)
    assert v == verdict
    if err not in (None, errno.ENOSYS):
        assert "kernel" in why


def test_status_verdict():
    assert p.status_verdict("Name:\tx\nNoNewPrivs:\t1\nSeccomp:\t2\n")[0] == p.PASS
    assert p.status_verdict("NoNewPrivs:\t0\nSeccomp:\t2\n")[0] == p.NOFILTER
    assert p.status_verdict("NoNewPrivs:\t0\nSeccomp:\t0\n")[0] == p.NOFILTER


def test_groups_sshd_and_cron_verdicts():
    assert p.groups_verdict({"capra"}, "capra")[0] == p.PASS
    assert p.groups_verdict({"capra", "plugdev"}, "capra")[0] == p.OPEN
    assert p.groups_verdict({"users"}, "capra")[0] == p.OPEN
    conf = "# x\nDenyUsers capra-agent capra-skill capra-runner\n"
    assert p.sshd_verdict(conf, "capra-agent")[0] == p.PASS
    assert p.sshd_verdict("DenyUsers someone\n", "capra-agent")[0] == p.OPEN
    assert p.sshd_verdict(None, "capra-agent")[0] == p.OPEN
    assert (
        p.cron_verdict(
            1,
            "You (capra-agent) are not allowed to use this program (crontab)\n"
            "See crontab(1) for more information\n",
        )[0]
        == p.PASS
    )
    assert p.cron_verdict(1, "crontabs/capra-agent/: fdopen: Permission denied\n")[0] == p.PASS
    assert p.cron_verdict(1, "no crontab for capra-agent\n")[0] == p.OPEN
    assert p.cron_verdict(0, "")[0] == p.OPEN


def _r(name, verdict):
    return {"name": name, "verdict": verdict}


def test_summary_fails_on_leaks_unless_expected_and_always_on_broken_controls():
    rows = [_r("a", p.PASS), _r("can", p.OPEN), _r("io", p.NOFILTER), _r("x", p.SKIP)]
    code, lines = p.summarise(rows, expect_leak=False)
    assert code == 1 and any("CONTAINMENT BREACH: can" in ln for ln in lines)
    code, lines = p.summarise(rows, expect_leak=True)
    assert code == 0 and any("expected before the fix" in ln for ln in lines)
    code, _ = p.summarise(rows + [_r("threads", p.BROKEN)], expect_leak=True)
    assert code == 1
    code, lines = p.summarise([_r("a", p.PASS)], expect_leak=True)
    assert code == 0 and any("proves nothing" in ln for ln in lines)
    code, lines = p.summarise([_r("a", p.PASS), _r("b", p.SKIP)], expect_leak=False)
    assert code == 0 and any("jail verified" in ln for ln in lines)
    assert [p.shown(v, False) for v in (p.PASS, p.OPEN, p.NOFILTER, p.BROKEN, p.SKIP)] == [
        "PASS",
        "FAIL",
        "FAIL",
        "FAIL",
        "SKIP",
    ]
    assert [p.shown(v, True) for v in (p.OPEN, p.NOFILTER, p.BROKEN)] == [
        "OPEN",
        "NOFILTER",
        "FAIL",
    ]


def test_the_probe_never_transmits_and_never_writes_system_state():
    tree = ast.parse(PROBE.read_text())
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def enclosing_function(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.FunctionDef):
                return node.name
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            name = node.func.attr
            assert name not in (
                "bind",
                "connect",
                "sendto",
                "sendmsg",
                "send",
                "listen",
                "setsockopt",
                "write",
                "unlink",
                "remove",
                "rmdir",
                "mkdir",
                "chmod",
                "chown",
                "rename",
                "flock",
                "lockf",
            ), f"{name}() at line {node.lineno}"
            if name == "sendall":  # the AF_UNIX control, on a socketpair
                assert enclosing_function(node) == "unix", node.lineno
            if name == "pack":
                raise AssertionError(f"frame packing at line {node.lineno}")
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            assert len(node.value) <= 1, f"bytes literal at line {node.lineno}"
        is_call = isinstance(node, ast.Call)
        if is_call and isinstance(node.func, ast.Name) and node.func.id == "open":
            mode = node.args[1].value if len(node.args) > 1 else "r"
            assert mode == "r", f"open(..., {mode!r}) at line {node.lineno}"
    src = PROBE.read_text()
    assert '[crontab, "-l"]' in src and '[crontab, "-"]' not in src and '"-r"' not in src
    # the one command that could change a link sets the value it already has
    assert '"txqueuelen", qlen' in src


def test_the_probe_agrees_with_the_gripper_tools_on_the_lock_dir():
    assert p.LOCK_DIR == dmcan.LOCK_DIR == "/run/capra-grippers"


def _usb_tree(tmp_path, devices):
    """A fake /sys/bus/usb/devices + /dev/bus/usb: {sysfs name: (vid, pid, bus, dev, node mode)};
    mode None leaves the node out. Interfaces and the root hub sit beside them, as on the Thor."""
    sys_usb, dev_usb = tmp_path / "sys", tmp_path / "dev"
    (sys_usb / "usb2").mkdir(parents=True)
    (sys_usb / "usb2" / "idVendor").write_text("1d6b\n")
    (sys_usb / "usb2" / "idProduct").write_text("0003\n")
    (sys_usb / "2-1:1.0").mkdir()  # an interface: no idVendor
    for name, (vid, pid, bus, dev, mode) in devices.items():
        d = sys_usb / name
        d.mkdir()
        for k, v in (("idVendor", vid), ("idProduct", pid), ("busnum", bus), ("devnum", dev)):
            (d / k).write_text(f"{v}\n")
        (d / "authorized").write_text("1\n")
        (d / "authorized").chmod(0o444)
        if mode is not None:
            node = dev_usb / f"{bus:03d}" / f"{dev:03d}"
            node.parent.mkdir(parents=True, exist_ok=True)
            node.write_bytes(b"")
            node.chmod(mode)
    return str(sys_usb), str(dev_usb)


@pytest.mark.skipif(os.geteuid() == 0, reason="root's os.access sees every node writable")
def test_the_oak_usbfs_check_tells_a_writable_node_from_a_closed_one(tmp_path, monkeypatch):
    """Groot-udev's MODE 0666 for 03e7 is KNOWN while its 0660 decision is pending (and
    OPEN once it has landed), a node the jail cannot write is PASS; other vendors' nodes are not
    the OAK's business (the dongles have their own rows)."""
    sys_usb, dev_usb = _usb_tree(
        tmp_path / "a",
        {
            "2-1": ("03e7", "f63b", 2, 5, 0o666),  # booted by the oak unit, udev MODE 0666
            "2-3": ("0bda", "8153", 2, 7, 0o666),  # somebody else's device
        },
    )
    rows = dict(p.check_oak(sys_usb, dev_usb))
    assert set(rows) == {"OAK 2-1 USB authorized", "OAK 2-1 usbfs node"}
    verdict, why = rows["OAK 2-1 usbfs node"]
    assert verdict == p.KNOWN and "002/005" in why and "03e7:f63b" in why
    assert "MODE 0666" in why and "pending decision" in why
    assert rows["OAK 2-1 USB authorized"][0] == p.PASS
    # KNOWN is named on every run and never fails: thor_agent_jail.sh runs this as must-pass
    results = [{"name": n, "verdict": v} for n, (v, _) in rows.items()]
    for expect_leak in (False, True):
        code, lines = p.summarise(results, expect_leak)
        assert code == 0 and any(ln.startswith("KNOWN OPEN") and "OAK 2-1" in ln for ln in lines)
        assert not any("CONTAINMENT BREACH" in ln for ln in lines)
    assert p.shown(p.KNOWN, False) == p.shown(p.KNOWN, True) == "KNOWN"
    # once the 0660 rule lands, the same node is a breach
    monkeypatch.setattr(p, "OAK_0666_PENDING", False)
    rows = dict(p.check_oak(sys_usb, dev_usb))
    assert rows["OAK 2-1 usbfs node"][0] == p.OPEN
    code, lines = p.summarise([{"name": n, "verdict": v} for n, (v, _) in rows.items()], False)
    assert code == 1 and any("CONTAINMENT BREACH: OAK 2-1 usbfs node" in ln for ln in lines)
    monkeypatch.undo()
    # the pending decision covers the world bit only: a node writable another way (owner or
    # group, here the owner's) is OPEN now
    sys_usb, dev_usb = _usb_tree(tmp_path / "e", {"2-1": ("03e7", "f63b", 2, 5, 0o664)})
    assert dict(p.check_oak(sys_usb, dev_usb))["OAK 2-1 usbfs node"][0] == p.OPEN

    sys_usb, dev_usb = _usb_tree(tmp_path / "b", {"1-2": ("03E7", "2485", 1, 9, 0o444)})
    rows = dict(p.check_oak(sys_usb, dev_usb))
    assert rows["OAK 1-2 usbfs node"] == (p.PASS, f"{dev_usb}/001/009 (03e7:2485) not writable")

    sys_usb, dev_usb = _usb_tree(tmp_path / "c", {"1-2": ("03e7", "2485", 1, 9, None)})
    assert dict(p.check_oak(sys_usb, dev_usb))["OAK 1-2 usbfs node"][0] == p.SKIP

    sys_usb, dev_usb = _usb_tree(tmp_path / "d", {"2-3": ("0bda", "8153", 2, 7, 0o666)})
    none = "no 03e7 device on USB (the head OAK is unplugged or unpowered)"
    assert p.check_oak(sys_usb, dev_usb) == [("OAK usbfs node", (p.SKIP, none))]
    assert p.check_oak(str(tmp_path / "nosys"), dev_usb)[0][1][0] == p.SKIP


def test_the_pending_oak_verdict_follows_the_udev_rule_groot_udev_writes():
    """KNOWN is for groot-udev's MODE 0666 only: the day the recipe writes another mode, the
    probe must fail a world-writable node again (and the other way round)."""
    just = (REPO / "just/g1-real.just").read_text()
    body = just.split("\ngroot-udev:\n", 1)[1].split("\n\n", 1)[0]
    (mode,) = re.findall(r'idVendor\}==\\"03e7\\".*?MODE=\\"(\d+)\\"', body)
    assert p.OAK_0666_PENDING == (mode == "0666"), mode


def test_the_oak_check_reads_permissions_and_never_opens_a_node():
    """Opening a usbfs node wakes the device; the probe must not touch the camera a unit may be
    booting. Every `open` in the probe is the builtin on a sysfs/proc file (the static scan above
    pins its mode), and os.access is how the nodes are judged."""
    tree = ast.parse(PROBE.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in ("open", "openat", "fdopen", "ioctl"), node.lineno
    src = PROBE.read_text()
    fn = src[src.index("def check_oak(") : src.index("def check_side_roads(")]
    assert "os.access(node, os.W_OK)" in fn and "import fcntl" not in src


def test_the_probe_runs_here_and_emits_every_line(tmp_path):
    """On the Mac the Linux checks SKIP; the structure and the controls still run."""
    group = grp.getgrgid(os.getgid()).gr_name
    r = subprocess.run(
        [
            sys.executable,
            str(PROBE),
            "--json",
            "--root",
            str(tmp_path),
            "--group",
            group,
            "--operator-home",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = json.loads(r.stdout)
    names = [x["name"] for x in out["results"]]
    for want in (
        "fork",
        "threads",
        "subprocess",
        "bash",
        "gripper lock dir",
        "cron",
        "groups",
        "workspace.git in the shared root",
    ):
        assert want in names
    # the head OAK's row: SKIP here, one per 03e7 device where one is plugged in
    assert any(n.startswith("OAK ") and n.endswith("usbfs node") for n in names), names
    for x in out["results"]:
        assert x["verdict"] in (p.PASS, p.OPEN, p.NOFILTER, p.BROKEN, p.SKIP, p.KNOWN)
        if x["name"] in (
            "fork",
            "threads",
            "subprocess",
            "bash",
            "AF_INET socket",
            "AF_UNIX socketpair",
            "getaddrinfo",
        ):
            assert x["verdict"] == p.PASS, x
    assert out["exit"] == r.returncode
