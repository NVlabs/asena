#!/usr/bin/env bash
# coding-agent Codex runtime: log the JAILED user in, once per Thor. Runs ON the Thor as
# unitree, no root: the model-API proxy as a transient user unit, then `codex login --device-auth`
# as capra-agent THROUGH it (the jail's only road out). Prints the URL and the code to enter on
# your own machine; the tokens land in the jailed user's CODEX_HOME/auth.json — never the operator's.
#
#   bash scripts/coding_agent/codex_jail_login.sh          # start the login (or show the pending code)
#   bash scripts/coding_agent/codex_jail_login.sh status   # logged in? units?
#   bash scripts/coding_agent/codex_jail_login.sh stop     # stop the proxy + login units when done
set -u
# the runtime venv (CAPRA_PY, default $CAPRA_HOME/.venv) and the repo this script sits in
PY=${CAPRA_PY:-${CAPRA_HOME:-$HOME/capra}/.venv/bin/python}
REPO=${CAPRA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
JAIL_USER=${CAPRA_JAIL_USER:-capra-agent}
JAIL_GROUP=${CAPRA_JAIL_GROUP:-capra}
# the only program sudo runs as the jailed user: seccomp filter, then bash
JAIL_EXEC=${CAPRA_JAIL_EXEC:-/usr/local/libexec/capra/agent-exec}
ROOT=${CAPRA_AGENT_ROOT:-/srv/capra_agent}
CODEX_HOME_JAIL=$ROOT/codex_home
LOG=$HOME/codex_login.log
PROXY=http://127.0.0.1:3128
cmd=${1:-start}

# the runtime the harness itself would pick: <venv>/bin/codex (an operator-installed newer
# release) else the one bundled with the SDK — both inside the venv the jailed user may traverse;
# a ~/.local symlink is behind a 0700 directory it may not
BIN=$(cd "$REPO" && "$PY" -c 'import sys; sys.path.insert(0, "scripts/coding_agent"); import run_agent_codex as r; print(r.resolve_codex_bin("") or "")' 2>/dev/null || true)
[ -n "$BIN" ] || { echo "no codex runtime: pip install openai-codex into $PY's venv" >&2; exit 2; }
echo "codex runtime: $BIN ($("$BIN" --version 2>/dev/null | head -1))"

as_jailed() { sudo -n -u "$JAIL_USER" -g "$JAIL_GROUP" "$JAIL_EXEC" -c "$1"; }

status() {
  echo "proxy unit:  $(systemctl --user is-active capra-api-proxy 2>/dev/null)"
  echo "login unit:  $(systemctl --user is-active capra-codex-login 2>/dev/null)"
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
    systemctl --user stop capra-codex-login capra-api-proxy 2>/dev/null
    systemctl --user reset-failed capra-codex-login capra-api-proxy 2>/dev/null
    echo "stopped"; exit 0 ;;
  start) ;;
  *) echo "usage: $0 [start|status|stop]" >&2; exit 2 ;;
esac

if ! systemctl --user is-active --quiet capra-api-proxy; then
  systemctl --user reset-failed capra-api-proxy 2>/dev/null
  systemd-run --user --unit capra-api-proxy --quiet "$PY" "$REPO/scripts/coding_agent/api_proxy.py" \
    --host 127.0.0.1 --port 3128
  sleep 1.5
fi
ss -ltn | grep -q ':3128 ' || {
  echo "the proxy did not bind 127.0.0.1:3128" >&2
  journalctl --user -u capra-api-proxy -n 5 --no-pager 2>/dev/null; exit 3; }

if systemctl --user is-active --quiet capra-codex-login; then
  echo "a login is already waiting for you:"; cat "$LOG"; exit 0
fi
systemctl --user reset-failed capra-codex-login 2>/dev/null
: > "$LOG"; chmod 644 "$LOG"
# ONE string, built here: no shell in between to lose an expansion (a binary path that expands
# on the wrong machine execs the system `login` instead of codex)
inner="export HOME=/home/$JAIL_USER CODEX_HOME=$CODEX_HOME_JAIL HTTPS_PROXY=$PROXY HTTP_PROXY=$PROXY NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost; cd $ROOT; exec $BIN login --device-auth"
systemd-run --user --unit capra-codex-login --quiet \
  -p StandardOutput=file:$LOG -p StandardError=file:$LOG \
  sudo -n -u "$JAIL_USER" -g "$JAIL_GROUP" "$JAIL_EXEC" -c "$inner"
sleep 8
echo "--- open the URL on your machine and enter the code; auth.json lands in $CODEX_HOME_JAIL"
cat "$LOG"
