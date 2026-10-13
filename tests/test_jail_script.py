"""Static invariants of the jail script a reviewer must be able to trust — the wrapper is
built from the repo and installed root-owned, it is the ONLY sudoers road (no /bin/bash rule), the
roads around sudo are closed, and step 9 runs the hostile probe before (a control) and after."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/g1/thor_agent_jail.sh"
sys.path.insert(0, str(REPO / "scripts/coding_agent"))
import harness  # noqa: E402

SH = SCRIPT.read_text()
CODE = "\n".join(ln for ln in SH.splitlines() if not ln.lstrip().startswith("#"))


def _heredoc(opener: str) -> str:
    return SH.split(opener, 1)[1].split("\nEOF\n", 1)[0]


def test_it_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_the_wrapper_path_matches_the_harness_default():
    assert "JAIL_EXEC=/usr/local/libexec/capra/agent-exec" in SH
    assert harness.JAIL_EXEC.endswith("/usr/local/libexec/capra/agent-exec") or \
        "CAPRA_JAIL_EXEC" in str(harness.JAIL_EXEC)


def test_sudoers_names_only_the_wrapper_and_is_checked_then_swapped_in_atomically():
    body = _heredoc('cat > "$SUDOERS_TMP" <<EOF')
    rules = [ln for ln in body.splitlines() if ln and not ln.startswith("#")]
    assert rules == [
        'Defaults!$JAIL_EXEC env_reset, secure_path="/usr/local/sbin:/usr/local/bin:/usr/sbin:'
        '/usr/bin:/sbin:/bin"',
        "$OPERATOR ALL=($JAIL_USER:$JAIL_GROUP) NOPASSWD: $JAIL_EXEC",
    ]
    assert "NOPASSWD: /bin/bash" not in SH
    i_check = CODE.index('visudo -cf "$SUDOERS_TMP"')
    i_install = CODE.index('"/etc/sudoers.d/.capra-agent.new"')
    i_swap = CODE.index('mv -f /etc/sudoers.d/.capra-agent.new "$SUDOERS"')
    assert i_check < i_install < i_swap


def test_the_wrapper_is_built_from_the_repo_checked_and_installed_before_sudoers_names_it():
    assert 'cp "$JAIL_SRC/capra_agent_exec.c" "$JAIL_SRC/Makefile" "$BUILD/"' in CODE
    assert 'grep -qx "source sha256: $want"' in CODE
    assert 'install -o root -g root -m 0755 "$BUILD/agent-exec" "$JAIL_EXEC.new"' in CODE
    assert "[ \"$rc\" -eq 126 ]" in CODE, "the installed wrapper must refuse root"
    assert "Seccomp:[[:space:]]+2$" in CODE and "NoNewPrivs:[[:space:]]+1$" in CODE
    assert CODE.index('mv -f "$JAIL_EXEC.new" "$JAIL_EXEC"') < CODE.index('cat > "$SUDOERS_TMP"')
    # a wrapper that does not filter closes the road instead of leaving the old one open
    fail = CODE.split("if ! grep -Eq '^Seccomp", 1)[1].split("fi\n", 1)[0]
    assert 'rm -f "$SUDOERS"' in fail and "exit 2" in fail
    # the directories on its path must be root-owned and closed to others
    assert "/usr /usr/local /usr/local/libexec" in CODE and "& 022" in CODE


def test_it_refuses_while_the_jailed_user_has_processes():
    i = CODE.index('pgrep -u "$JAIL_USER" >/dev/null')
    assert "exit 3" in CODE[i:i + 300]
    assert i < CODE.index("[jail] 1/9")


def test_the_roads_around_sudo_are_closed():
    assert 'usermod -G "" "$JAIL_USER"' in CODE
    assert '[ "$(id -Gn "$JAIL_USER")" = "$JAIL_GROUP" ]' in CODE
    assert "for f in /etc/cron.deny /etc/at.deny; do" in CODE
    assert 'crontab -r -u "$JAIL_USER"' in CODE and "atrm" in CODE
    assert 'loginctl disable-linger "$JAIL_USER"' in CODE
    assert 'JAILED_USERS="capra-agent"' in SH
    assert "SSHD_DROPIN=/etc/ssh/sshd_config.d/capra-jail.conf" in SH
    assert "DenyUsers %s" in CODE
    sshd = CODE.split("if ! sshd -t; then", 1)[1].split("\n    fi\n", 1)[0]
    assert 'rm -f "$SSHD_DROPIN"' in sshd and "exit 2" in sshd


def test_a_failed_sshd_reload_fails_the_install():
    """sshd -T reads the files on disk; only the reload makes the RUNNING daemon deny the jail."""
    blk = CODE.split('reloaded=""', 1)[1].split("PROXY_PORT=", 1)[0]
    assert "|| true" not in blk and "2>/dev/null" not in blk.split("elif")[0]
    reload_ = blk.split('systemctl reload "$unit"', 1)[1].split("\n", 2)[1]
    assert "exit 2" in reload_
    assert 'systemctl is-active --quiet "$unit"' in blk          # reload only what runs
    assert "ssh.socket" in blk                                   # idle socket activation is fine
    assert re.search(r"pgrep -x sshd >/dev/null; then\s+echo[^\n]*\n\s+exit 2", blk)


def test_the_operator_sudo_checks_ignore_cached_credentials():
    for label in ("the old /bin/bash sudoers road", "the wrapper sudoers road"):
        line = next(ln for ln in CODE.splitlines() if label in ln and ln.startswith("op "))
        assert '"sudo -k -n -u $JAIL_USER' in line, line


def test_step_nine_runs_through_the_wrapper_and_probes_before_and_after():
    t_fn = CODE.split("\nt() {", 1)[1].split("\n}", 1)[0]
    assert '"$JAIL_EXEC" -lc "$*"' in t_fn and "/bin/bash" not in t_fn
    assert 'op fail "the old /bin/bash sudoers road"' in CODE
    assert 'op ok   "the wrapper sudoers road"' in CODE
    assert 't fail "open a raw CAN socket"' in CODE
    control = re.search(
        r'/bin/bash -c "cd \$ROOT && \$VENV_PY \$PROBE --expect-leak --root \$ROOT"', CODE)
    after = re.search(r'"\$JAIL_EXEC" -c "cd \$ROOT && \$VENV_PY \$PROBE --root \$ROOT"', CODE)
    assert control and after and control.start() < after.start()
    assert "PROBE=$JAIL_SRC/agent_jail_probe.py" in SH
    assert "sshd -T -C" in CODE
    assert "every $JAIL_USER process carries the filter" in CODE
    assert CODE.index('if [ "$fail" -ne 0 ]') > after.start()


def test_a_legacy_gitdir_in_the_shared_root_is_made_operator_only():
    blk = CODE.split('elif [ -d "$LEGACY_GIT" ]; then', 1)[1].split("fi\n", 1)[0]
    assert 'setfacl -R -b "$LEGACY_GIT"' in blk and 'chmod -R go-rwx "$LEGACY_GIT"' in blk
    assert "chown -R" in blk and "! -name '*.sample'" in blk


def test_the_just_recipe_runs_the_probe_through_the_wrapper():
    just = (REPO / "just/g1-real.just").read_text()
    body = just.split('groot-agent-jail-probe road="wrapper":', 1)[1].split("\n\n", 1)[0]
    assert "/usr/local/libexec/capra/agent-exec -c" in body and "agent_jail_probe.py" in body
    assert "--expect-leak" in body and "/bin/bash -c" in body


# ---- the header's instructions and the operator-side checks ---------


def test_the_header_prescribes_the_path_form_the_thor_can_run(tmp_path):
    """The script on stdin (`sudo bash -s` < …) leaves `ssh -t` no pty, so sudo cannot ask for its
    password (cookbook §7 recorded exactly that); the path is the synced copy, and the repo the
    jail reads is the one the script sits in."""
    assert "ssh -t <thor> 'sudo bash <repo>/scripts/g1/thor_agent_jail.sh'" in SH
    assert "bash -s" not in SH
    # sudo drops an exported variable: a non-default venv goes on the sudo command line
    assert "'sudo CAPRA_PY=<venv>/bin/python bash <repo>/scripts/g1/thor_agent_jail.sh'" in SH
    assert 'VENV_PY="${CAPRA_PY:-$CAPRA_HOME/.venv/bin/python}"' in CODE
    (line,) = [ln for ln in CODE.splitlines() if ln.startswith("REPO=")]
    probe = tmp_path / "repo" / "scripts" / "g1" / "repo_line.sh"
    probe.parent.mkdir(parents=True)
    probe.write_text(line + '\necho "$REPO"\n')
    out = subprocess.run(["bash", str(probe)], capture_output=True, text=True, check=True).stdout
    assert out.strip() == str((tmp_path / "repo").resolve()), "REPO is the tree the script sits in"


def test_step_nine_checks_the_right_gripper_port_only_when_something_listens():
    """The jail self-test checks the gripper service port of the RIGHT side only (:5575,
    gripper_server.py's PORTS); a port nobody listens on is refused by anyone, so the
    script reaches it as the operator first and runs the jailed `t fail` only then, printing SKIP
    (untested) otherwise — never a vacuous PASS. The left's :5577 has no line."""
    src = (REPO / "backends/g1_real/grippers/gripper_server.py").read_text()
    ports = ast.literal_eval(re.search(r"^PORTS = (\{.*\})$", src, re.M).group(1))
    rep, left = ports["right"][0], ports["left"][0]
    block = CODE[CODE.index("GRIP_REACH=") : CODE.index('t fail "open a raw CAN socket"')]
    assert f"create_connection(('127.0.0.1',{rep}),2)" in block and "timeout 4 $VENV_PY" in block
    assert 'if sudo -n -u "$OPERATOR" /bin/bash -c "$GRIP_REACH"' in block
    assert f't fail "reach the right gripper service :{rep}" "$GRIP_REACH"' in block
    assert "SKIP" in block and "UNTESTED" in block
    checks = [ln for ln in CODE.splitlines() if ln.startswith(("t ", "op "))]
    assert not any(f":{left}" in ln for ln in checks), "no vacuous left-port line"
    assert CODE.index('t fail "reach the drive :5562"') < CODE.index("GRIP_REACH=")
    assert CODE.index("GRIP_REACH=") < CODE.index('if [ "$fail" -ne 0 ]')
