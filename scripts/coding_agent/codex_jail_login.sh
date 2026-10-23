#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -u
PY=${ASENA_PY:-${ASENA_HOME:-$HOME/asena}/.venv/bin/python}
REPO=${ASENA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
JAIL_USER=${ASENA_JAIL_USER:-asena-agent}
JAIL_GROUP=${ASENA_JAIL_GROUP:-asena}
JAIL_EXEC=${ASENA_JAIL_EXEC:-/usr/local/libexec/asena/agent-exec}
ROOT=${ASENA_AGENT_ROOT:-/srv/asena_agent}
CODEX_HOME_JAIL=$ROOT/codex_home
LOG=$HOME/codex_login.log
PROXY=http://127.0.0.1:3128
cmd=${1:-start}

BIN=$(cd "$REPO" && "$PY" -c 'import sys; sys.path.insert(0, "scripts/coding_agent"); import run_agent_codex as r; print(r.resolve_codex_bin("") or "")' 2>/dev/null || true)
[ -n "$BIN" ] || { echo "no codex runtime: pip install openai-codex into $PY's venv" >&2; exit 2; }
echo "codex runtime: $BIN ($("$BIN" --version 2>/dev/null | head -1))"

as_jailed() { sudo -n -u "$JAIL_USER" -g "$JAIL_GROUP" "$JAIL_EXEC" -c "$1"; }

status() {
  echo "proxy unit:  $(systemctl --user is-active asena-api-proxy 2>/dev/null)"
  echo "login unit:  $(systemctl --user is-active asena-codex-login 2>/dev/null)"
  if as_jailed "test -s $CODEX_HOME_JAIL/auth.json"; then
    echo "auth.json:   present in $CODEX_HOME_JAIL — logged in"
  else
    echo "auth.json:   absent — not logged in"
  fi
  [ -s "$LOG" ] && { echo "--- last login output:"; cat "$LOG"; }
  return 0
}

case "$cmd" in
  status) status; exit 0 ;;
  stop)
    systemctl --user stop asena-codex-login asena-api-proxy 2>/dev/null
    systemctl --user reset-failed asena-codex-login asena-api-proxy 2>/dev/null
    echo "stopped"; exit 0 ;;
  start) ;;
  *) echo "usage: $0 [start|status|stop]" >&2; exit 2 ;;
esac

if ! systemctl --user is-active --quiet asena-api-proxy; then
  systemctl --user reset-failed asena-api-proxy 2>/dev/null
  systemd-run --user --unit asena-api-proxy --quiet "$PY" "$REPO/scripts/coding_agent/api_proxy.py" \
    --host 127.0.0.1 --port 3128
  sleep 1.5
fi
ss -ltn | grep -q ':3128 ' || {
  echo "the proxy did not bind 127.0.0.1:3128" >&2
  journalctl --user -u asena-api-proxy -n 5 --no-pager 2>/dev/null; exit 3; }

if systemctl --user is-active --quiet asena-codex-login; then
  echo "a login is already waiting for you:"; cat "$LOG"; exit 0
fi
systemctl --user reset-failed asena-codex-login 2>/dev/null
: > "$LOG"; chmod 644 "$LOG"
inner="export HOME=/home/$JAIL_USER CODEX_HOME=$CODEX_HOME_JAIL HTTPS_PROXY=$PROXY HTTP_PROXY=$PROXY NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost; cd $ROOT; exec $BIN login --device-auth"
systemd-run --user --unit asena-codex-login --quiet \
  -p StandardOutput=file:$LOG -p StandardError=file:$LOG \
  sudo -n -u "$JAIL_USER" -g "$JAIL_GROUP" "$JAIL_EXEC" -c "$inner"
sleep 8
echo "--- open the URL on your machine and enter the code; auth.json lands in $CODEX_HOME_JAIL"
cat "$LOG"
