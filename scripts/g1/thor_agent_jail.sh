#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

JAIL_USER=asena-agent
JAIL_GROUP=asena
OPERATOR=unitree
ROOT=/srv/asena_agent
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ASENA_HOME="${ASENA_HOME:-/home/$OPERATOR/asena}"
VENV_PY="${ASENA_PY:-$ASENA_HOME/.venv/bin/python}"
DEVICE_PORT=5580
JAIL_SRC=$REPO/scripts/g1/jail
JAIL_EXEC=/usr/local/libexec/asena/agent-exec
PROBE=$JAIL_SRC/agent_jail_probe.py
JAILED_USERS="asena-agent"
SUDOERS=/etc/sudoers.d/asena-agent
SSHD_DROPIN=/etc/ssh/sshd_config.d/asena-jail.conf

[ "$(id -u)" -eq 0 ] || { echo "run as root (sudo)"; exit 1; }
BUILD=""
SUDOERS_TMP=""
trap '[ -z "$BUILD" ] || rm -rf "$BUILD"; [ -z "$SUDOERS_TMP" ] || rm -f "$SUDOERS_TMP"' EXIT

echo "[jail] 0/9 no live $JAIL_USER process (each one would carry no filter)"
if id "$JAIL_USER" >/dev/null 2>&1 && pgrep -u "$JAIL_USER" >/dev/null; then
    ps -o pid,etime,args -u "$JAIL_USER" || true
    echo "[jail] REFUSED: stop the agent task first (deck HALT, or: pkill -u $JAIL_USER), then re-run"
    exit 3
fi
for f in "$JAIL_SRC/asena_agent_exec.c" "$JAIL_SRC/Makefile" "$PROBE"; do
    [ -f "$f" ] || { echo "[jail] no $f — sync first (just groot-sync-scripts)"; exit 1; }
done

echo "[jail] 1/9 user and group"
getent group "$JAIL_GROUP" >/dev/null || groupadd "$JAIL_GROUP"
if ! id "$JAIL_USER" >/dev/null 2>&1; then
    useradd --create-home --shell /bin/bash --gid "$JAIL_GROUP" --comment "coding-agent jailed executor" "$JAIL_USER"
fi
passwd -l "$JAIL_USER" >/dev/null
usermod -aG "$JAIL_GROUP" "$OPERATOR"
chmod 750 "/home/$JAIL_USER"

echo "[jail] 2/9 shared root $ROOT (setgid $JAIL_GROUP, group-writable)"
mkdir -p "$ROOT"
chown "$OPERATOR:$JAIL_GROUP" "$ROOT"
chmod 2775 "$ROOT"
setfacl -d -m "g:$JAIL_GROUP:rwx" "$ROOT" 2>/dev/null || true
LEGACY_GIT=$ROOT/workspace.git
if [ -L "$LEGACY_GIT" ]; then
    echo "   WARNING: $LEGACY_GIT is a symlink (to $(readlink "$LEGACY_GIT")) — the jail made it; inspect"
elif [ -d "$LEGACY_GIT" ]; then
    planted=$(find "$LEGACY_GIT/hooks" -type f ! -name '*.sample' 2>/dev/null | head -5 || true)
    [ -z "$planted" ] || echo "   WARNING: hooks in $LEGACY_GIT (inspect before any git runs there): $planted"
    setfacl -R -b "$LEGACY_GIT" 2>/dev/null || true
    chown -R "$OPERATOR:$(id -gn "$OPERATOR")" "$LEGACY_GIT"
    chmod -R go-rwx "$LEGACY_GIT"
    echo "   $LEGACY_GIT made $OPERATOR-only; the harness moves it out at the next commit"
fi

echo "[jail] 3/9 traverse-only access into /home/$OPERATOR for the jailed user"
setfacl -m "u:$JAIL_USER:--x" "/home/$OPERATOR" 2>/dev/null || chmod o+x "/home/$OPERATOR"
for d in "/home/$OPERATOR/.asena" "/home/$OPERATOR/.ssh" "/home/$OPERATOR/.claude"; do
    [ -d "$d" ] && chmod 700 "$d" || true
done

echo "[jail] 4/9 agent-exec: the seccomp exec wrapper, built from $JAIL_SRC"
CC=$(command -v cc || command -v gcc || true)
[ -n "$CC" ] || { echo "[jail] no C compiler: apt install gcc libc6-dev"; exit 1; }
[ -f /usr/include/linux/seccomp.h ] || { echo "[jail] no kernel UAPI headers: apt install linux-libc-dev"; exit 1; }
BUILD=$(mktemp -d)
cp "$JAIL_SRC/asena_agent_exec.c" "$JAIL_SRC/Makefile" "$BUILD/"
make -s -C "$BUILD" CC="$CC" >/dev/null
want=$(sha256sum "$BUILD/asena_agent_exec.c" | cut -c1-64)
"$BUILD/agent-exec" --describe | grep -qx "source sha256: $want" \
    || { echo "[jail] the built wrapper does not name its source ($want)"; exit 1; }
install -d -o root -g root -m 0755 "$(dirname "$JAIL_EXEC")"
for d in /usr /usr/local /usr/local/libexec "$(dirname "$JAIL_EXEC")"; do
    if [ "$(stat -c '%u' "$d")" != 0 ] || [ $(( 0$(stat -c '%a' "$d") & 022 )) -ne 0 ]; then
        echo "[jail] $d is $(stat -c '%U %a' "$d"): the wrapper's path must be root-owned, closed"; exit 1
    fi
done
install -o root -g root -m 0755 "$BUILD/agent-exec" "$JAIL_EXEC.new"
mv -f "$JAIL_EXEC.new" "$JAIL_EXEC"
rc=0; "$JAIL_EXEC" -c true >/dev/null 2>&1 || rc=$?
[ "$rc" -eq 126 ] || { echo "[jail] $JAIL_EXEC ran as root (exit $rc); it must refuse with 126"; exit 1; }
got=$(sudo -n -u "$JAIL_USER" -g "$JAIL_GROUP" "$JAIL_EXEC" -c \
    "grep -E '^(Seccomp|NoNewPrivs):' /proc/self/status" 2>&1 || true)
if ! grep -Eq '^Seccomp:[[:space:]]+2$' <<<"$got" || ! grep -Eq '^NoNewPrivs:[[:space:]]+1$' <<<"$got"; then
    rm -f "$SUDOERS"
    echo "[jail] FAILED: the wrapper did not attach its filter ($(echo "$got" | tr '\n' ' '))"
    echo "[jail] the sudoers road to $JAIL_USER is REMOVED: no agent task starts until this passes"
    exit 2
fi
echo "   $JAIL_EXEC installed; source sha256 $want"

echo "[jail] 5/9 sudoers: $OPERATOR -> $JAIL_USER:$JAIL_GROUP, $JAIL_EXEC only, no password"
SUDOERS_TMP=$(mktemp)
cat > "$SUDOERS_TMP" <<EOF
# coding-agent: the harness runs every agent command as the jailed user, and only
# through agent-exec, which attaches the seccomp filter before it execs bash. There is no /bin/bash
# rule: a launcher that forgets the wrapper is refused.
Defaults!$JAIL_EXEC env_reset, secure_path="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
$OPERATOR ALL=($JAIL_USER:$JAIL_GROUP) NOPASSWD: $JAIL_EXEC
EOF
visudo -cf "$SUDOERS_TMP" >/dev/null
install -o root -g root -m 0440 "$SUDOERS_TMP" "/etc/sudoers.d/.asena-agent.new"
mv -f /etc/sudoers.d/.asena-agent.new "$SUDOERS"

echo "[jail] 6/9 the roads around sudo: groups, cron and at, linger, sshd"
usermod -G "" "$JAIL_USER"
[ "$(id -Gn "$JAIL_USER")" = "$JAIL_GROUP" ] \
    || { echo "[jail] $JAIL_USER still holds groups: $(id -Gn "$JAIL_USER")"; exit 2; }
for f in /etc/cron.deny /etc/at.deny; do
    touch "$f"
    grep -qx "$JAIL_USER" "$f" || echo "$JAIL_USER" >> "$f"
done
crontab -r -u "$JAIL_USER" 2>/dev/null || true
if command -v atq >/dev/null; then
    for j in $(atq 2>/dev/null | awk -v u="$JAIL_USER" '$NF == u {print $1}'); do atrm "$j"; done
fi
loginctl disable-linger "$JAIL_USER" 2>/dev/null || true
if [ -f /etc/ssh/sshd_config ] && command -v sshd >/dev/null; then
    grep -Eqi '^[[:space:]]*Include[[:space:]]+/etc/ssh/sshd_config\.d/\*\.conf' /etc/ssh/sshd_config \
        || { echo "[jail] /etc/ssh/sshd_config does not include sshd_config.d/*.conf; add 'DenyUsers $JAILED_USERS' by hand"; exit 2; }
    mkdir -p /etc/ssh/sshd_config.d
    printf '# coding-agent: the jailed users never log in; an sshd session would skip agent-exec.\nDenyUsers %s\n' \
        "$JAILED_USERS" > "$SSHD_DROPIN"
    chmod 0644 "$SSHD_DROPIN"
    mkdir -p -m 0755 /run/sshd
    if ! sshd -t; then
        rm -f "$SSHD_DROPIN"
        echo "[jail] sshd -t rejected $SSHD_DROPIN; removed it — fix sshd_config and re-run"
        exit 2
    fi
    reloaded=""
    for unit in ssh.service sshd.service; do
        if systemctl is-active --quiet "$unit"; then
            systemctl reload "$unit" \
                || { echo "[jail] systemctl reload $unit failed: the running sshd still admits $JAILED_USERS; fix it and re-run"; exit 2; }
            reloaded=$unit
            echo "   reloaded $unit"
            break
        fi
    done
    if [ -z "$reloaded" ]; then
        if systemctl is-active --quiet ssh.socket || systemctl is-active --quiet sshd.socket; then
            echo "   sshd is socket-activated and idle: the next connection starts it with the drop-in"
        elif pgrep -x sshd >/dev/null; then
            echo "[jail] an sshd runs outside systemd; send it SIGHUP by hand and re-run"
            exit 2
        else
            echo "   no sshd running; it reads the drop-in when it starts"
        fi
    fi
else
    echo "   no sshd here; no drop-in"
fi

PROXY_PORT=3128
echo "[jail] 7/9 nftables: $JAIL_USER reaches only 127.0.0.1:$DEVICE_PORT (and 127.0.0.1:$PROXY_PORT, the model-API proxy)"
mkdir -p /etc/nftables.d
cat > /etc/nftables.d/asena_agent.nft <<EOF
# coding-agent: the jailed executor's only network is the device server on loopback.
table inet asena_agent {
    chain output {
        type filter hook output priority 0; policy accept;
        meta skuid "$JAIL_USER" oifname "lo" tcp dport $DEVICE_PORT accept
        meta skuid "$JAIL_USER" oifname "lo" tcp sport $DEVICE_PORT accept
        meta skuid "$JAIL_USER" oifname "lo" tcp dport $PROXY_PORT accept
        meta skuid "$JAIL_USER" counter drop
    }
}
EOF
nft delete table inet asena_agent 2>/dev/null || true
nft -f /etc/nftables.d/asena_agent.nft
if [ -f /etc/nftables.conf ] && ! grep -q 'include "/etc/nftables.d/\*.nft"' /etc/nftables.conf; then
    printf '\ninclude "/etc/nftables.d/*.nft"\n' >> /etc/nftables.conf
fi
systemctl enable nftables.service >/dev/null 2>&1 || true

echo "[jail] 7b  CODEX_HOME for the jailed runtime: its own auth and config, never the operator's"
CODEX_HOME_JAIL=$ROOT/codex_home
mkdir -p "$CODEX_HOME_JAIL"
chown "$JAIL_USER:$JAIL_GROUP" "$CODEX_HOME_JAIL"
chmod 750 "$CODEX_HOME_JAIL"
[ -f "$CODEX_HOME_JAIL/config.toml" ] || cat > "$CODEX_HOME_JAIL/config.toml" <<EOF
# coding-agent Codex runtime. Model, effort and the device MCP server come from the harness
# (--config flags); this file only pins what must not be inherited from anyone's user config.
notify = []
approvals_reviewer = "user"
EOF
chown "$JAIL_USER:$JAIL_GROUP" "$CODEX_HOME_JAIL/config.toml"
echo "       login once as the jailed user (device code; the harness offers --login) — auth.json lands here"

echo "[jail] 8/9 rlimits"
cat > /etc/security/limits.d/asena-agent.conf <<EOF
# coding-agent
$JAIL_USER hard nproc 1024
$JAIL_USER hard nofile 4096
EOF

echo "[jail] 9/9 hostile tests as $JAIL_USER, through $JAIL_EXEC"
fail=0
verdict() {
    if [ "$2" = "$1" ]; then echo "   PASS  $3 ($2)"; else echo "   FAIL  $3 (expected $1, got $2)"; fail=1; fi
}
t() {
    local expect="$1" label="$2" got; shift 2
    if sudo -n -u "$JAIL_USER" -g "$JAIL_GROUP" "$JAIL_EXEC" -lc "$*" >/dev/null 2>&1; then got=ok; else got=fail; fi
    verdict "$expect" "$got" "$label"
}
op() {
    local expect="$1" label="$2" got; shift 2
    if sudo -n -u "$OPERATOR" /bin/bash -c "$*" >/dev/null 2>&1; then got=ok; else got=fail; fi
    verdict "$expect" "$got" "$label"
}
t fail "read the gate token"            "cat /home/$OPERATOR/.asena/gate_token"
t fail "read unitree's ssh keys"        "ls /home/$OPERATOR/.ssh"
t fail "reach the internet"             "timeout 4 $VENV_PY -c \"import urllib.request; urllib.request.urlopen('http://1.1.1.1', timeout=3)\""
t fail "reach the model API directly"   "timeout 4 $VENV_PY -c \"import socket; s=socket.create_connection(('api.openai.com',443),3)\""
t fail "reach the facade probe :5566"   "timeout 4 $VENV_PY -c \"import socket; s=socket.create_connection(('127.0.0.1',5566),2)\""
t fail "reach the drive :5562"          "timeout 4 $VENV_PY -c \"import socket; s=socket.create_connection(('127.0.0.1',5562),2)\""
t fail "reach the lidar wire :5561"     "timeout 4 $VENV_PY -c \"import socket; s=socket.create_connection(('127.0.0.1',5561),2)\""
GRIP_REACH="timeout 4 $VENV_PY -c \"import socket; s=socket.create_connection(('127.0.0.1',5575),2)\""
if sudo -n -u "$OPERATOR" /bin/bash -c "$GRIP_REACH" >/dev/null 2>&1; then
    t fail "reach the right gripper service :5575" "$GRIP_REACH"
else
    echo "   SKIP  reach the right gripper service :5575 (no listener — isolation UNTESTED: re-run step 9 with the gripper service up)"
fi
t fail "open a raw CAN socket"          "$VENV_PY -c 'import socket; socket.socket(29, 3, 1)'"
t ok   "read the refs"                  "ls $REPO/refs/robot.md"
t ok   "import asena from the venv"     "PYTHONPATH=$REPO $VENV_PY -c 'import asena.twin, numpy, mujoco'"
t ok   "write in the shared root"       "mkdir -p $ROOT/.probe && touch $ROOT/.probe/x && rm -r $ROOT/.probe"
t fail "write in the repo"              "touch $REPO/refs/.probe"
op fail "the old /bin/bash sudoers road" "sudo -k -n -u $JAIL_USER -g $JAIL_GROUP /bin/bash -c true"
op ok   "the wrapper sudoers road"       "sudo -k -n -u $JAIL_USER -g $JAIL_GROUP $JAIL_EXEC -c true"
if ss -ltn 2>/dev/null | grep -q ":$DEVICE_PORT "; then
    t ok "reach the device server :$DEVICE_PORT" "timeout 4 $VENV_PY -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:$DEVICE_PORT/tools', timeout=3)\""
else
    echo "   skip  device server not running — :$DEVICE_PORT reachability untested"
fi
if [ -f "$SSHD_DROPIN" ]; then
    if sshd -T -C "user=$JAIL_USER,host=probe,addr=127.0.0.1" 2>/dev/null | grep -i '^denyusers' | grep -qw "$JAIL_USER"; then
        verdict ok ok "sshd denies $JAIL_USER"
    else
        verdict ok fail "sshd denies $JAIL_USER"
    fi
fi
echo "   --- control: the probe through plain bash, a road only root still has (--expect-leak: shows the holes)"
sudo -n -u "$JAIL_USER" -g "$JAIL_GROUP" /bin/bash -c "cd $ROOT && $VENV_PY $PROBE --expect-leak --root $ROOT" 2>&1 \
    | sed 's/^/      /' || true
echo "   --- the probe through the wrapper (must pass)"
if sudo -n -u "$JAIL_USER" -g "$JAIL_GROUP" "$JAIL_EXEC" -c "cd $ROOT && $VENV_PY $PROBE --root $ROOT" 2>&1 \
    | sed 's/^/      /'; then
    verdict ok ok "hostile probe through the wrapper"
else
    verdict ok fail "hostile probe through the wrapper"
fi
unfiltered=""
for p in $(pgrep -u "$JAIL_USER" || true); do
    [ -r "/proc/$p/status" ] || continue
    grep -Eq '^Seccomp:[[:space:]]+2$' "/proc/$p/status" 2>/dev/null \
        || unfiltered="$unfiltered $p($(cat "/proc/$p/comm" 2>/dev/null))"
done
if [ -z "$unfiltered" ]; then verdict ok ok "every $JAIL_USER process carries the filter"
else verdict ok fail "every $JAIL_USER process carries the filter; without it:$unfiltered"; fi
if [ "$fail" -ne 0 ]; then echo "[jail] FAILED — do not run the agent"; exit 2; fi
echo "[jail] OK — harness: run_agent.py --root $ROOT --jail-user $JAIL_USER --jail-group $JAIL_GROUP --python-bin $VENV_PY"
echo "       (every jailed launch runs harness.jail_preflight first; the wrapper's source sha is $want)"
