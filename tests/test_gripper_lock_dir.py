"""The per-side gripper locks live in /run/asena-grippers (2770 root:unitree, created by
tmpfiles at every boot), never in the world-writable /run/lock; a missing or unsafe directory
fails closed and every gripper tool reports it like Busy."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GRIPPERS = REPO / "backends/g1_real/grippers"
sys.path.insert(0, str(GRIPPERS))
import dmcan  # noqa: E402
import probe  # noqa: E402


@pytest.fixture
def lock_dir(tmp_path, monkeypatch):
    d = tmp_path / "asena-grippers"
    d.mkdir(mode=0o770)
    d.chmod(0o770)
    monkeypatch.setattr(dmcan, "LOCK_DIR", str(d))
    return d


def test_the_lock_dir_is_the_tmpfiles_one():
    assert dmcan.LOCK_DIR == "/run/asena-grippers" and dmcan.LOCK_GROUP == "unitree"
    assert dmcan.lock_path("right") == "/run/asena-grippers/asena-gripper-right.lock"
    conf = dmcan.tmpfiles_conf()
    assert [ln for ln in conf.splitlines() if not ln.startswith("#")] == \
        ["d /run/asena-grippers 2770 root unitree -"]
    out = subprocess.run([sys.executable, str(GRIPPERS / "dmcan.py"), "--tmpfiles"],
                         capture_output=True, text=True, check=True).stdout
    assert out == conf


def test_a_healthy_dir_locks_and_the_file_is_not_open_to_others(lock_dir):
    fd = dmcan.side_lock("left")
    try:
        with pytest.raises(dmcan.Busy) as e:
            dmcan.side_lock("left")
        assert not isinstance(e.value, dmcan.LockDirUnsafe)
        mode = stat.S_IMODE(os.stat(lock_dir / "asena-gripper-left.lock").st_mode)
        assert mode & 0o007 == 0 and mode & 0o660 == mode
    finally:
        os.close(fd)


def test_a_missing_dir_fails_closed_with_the_install_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(dmcan, "LOCK_DIR", str(tmp_path / "absent"))
    with pytest.raises(dmcan.LockDirUnsafe, match="groot-grippers-install"):
        dmcan.side_lock("right")
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("mode", [0o777, 0o775, 0o771, 0o1777])
def test_a_dir_open_to_everyone_is_refused(lock_dir, mode):
    lock_dir.chmod(mode)
    with pytest.raises(dmcan.LockDirUnsafe, match="every user"):
        dmcan.side_lock("right")
    assert not (lock_dir / "asena-gripper-right.lock").exists()


def test_a_symlink_or_a_file_is_refused(tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(real)
    monkeypatch.setattr(dmcan, "LOCK_DIR", str(tmp_path / "link"))
    with pytest.raises(dmcan.LockDirUnsafe, match="not a directory"):
        dmcan.side_lock("right")
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(dmcan, "LOCK_DIR", str(tmp_path / "file"))
    with pytest.raises(dmcan.LockDirUnsafe, match="not a directory"):
        dmcan.side_lock("right")


def test_a_dir_owned_by_someone_else_is_refused(lock_dir, monkeypatch):
    me = os.getuid()
    monkeypatch.setattr(dmcan.os, "getuid", lambda: me + 1 if me else 4242)
    with pytest.raises(dmcan.LockDirUnsafe, match="owned by uid"):
        dmcan.side_lock("right")


def test_the_probe_reports_an_unsafe_dir_as_a_skip_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(dmcan, "LOCK_DIR", str(tmp_path / "absent"))
    with pytest.raises(probe.Skip, match="missing"):
        probe.probe_side("right", probe.SUMMARY, bus_factory=lambda iface: pytest.fail("opened"))


def test_the_installer_uses_the_tmpfiles_dir_and_never_run_lock():
    sh = (GRIPPERS / "install_grippers.sh").read_text()
    code = "\n".join(ln for ln in sh.splitlines() if not ln.lstrip().startswith("#"))
    assert "/run/lock" not in code
    assert "TMPFILES=/etc/tmpfiles.d/asena-grippers.conf" in sh
    assert '"$DMCAN" --tmpfiles > "$TMPFILES.tmp"' in sh
    assert 'systemd-tmpfiles --create "$TMPFILES"' in sh
    assert "root:$LOCK_GROUP 2770" in sh
    assert 'exec {lockfd}>"$(py "print(dmcan.lock_path(' in sh
    uninstall = sh.split('if [ "${1:-}" = "--uninstall" ]; then', 1)[1].split("fi", 1)[0]
    assert '"$TMPFILES"' in uninstall
    # the lock dir exists before step 4 takes the per-side locks
    assert sh.index("systemd-tmpfiles --create") < sh.index("exec {lockfd}>")
    assert subprocess.run(["bash", "-n", str(GRIPPERS / "install_grippers.sh")]).returncode == 0
