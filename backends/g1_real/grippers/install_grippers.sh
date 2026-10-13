#!/bin/bash
# One-time, as root: make the YAM gripper CAN dongles work across reboots.
#   1. refuse if another udev rule would name these dongles (e.g. another
#      service's can_gripper_l/r, which would wake its auto-sweeping server)
#   2. install the generated bring-up helper and the udev rule that names the
#      dongles can_right / can_left by USB serial and keeps their raw USB nodes
#      root-only (the agent jail blocks CAN sockets; a 0666 usbfs node would be
#      raw USB to the dongle — a stray 80-gs_usb.rules can do that),
#      and reload udev; install the
#      tmpfiles.d entry for the per-side locks' directory /run/capra-grippers
#      (2770 root:unitree, recreated at every boot; never /run/lock)
#   3. build gs_usb.ko from the vendored NVIDIA source against the running kernel
#      (skipped when the kernel provides gs_usb), install under updates/capra, load
#   4. apply to dongles already plugged in: leave correctly configured links alone,
#      refuse a link with an open CAN socket, roll back a failed rename
# Idempotent. `--uninstall` removes everything it installed, for every kernel.
# After a kernel (JetPack) update, run it again.
#
# The two dongles' USB serials are this robot's: CAPRA_GRIPPER_SERIAL_RIGHT and
# CAPRA_GRIPPER_SERIAL_LEFT, given on the sudo command line (sudo drops an exported
# variable; dmcan.gripper_serial also reads ~/.capra/grippers.json, which is root's
# under sudo). Without them it refuses before it changes anything.
#
#   just groot-grippers-install            (ssh -t; sudo asks for the password)
set -euo pipefail

KVER="$(uname -r)"
RULES=/etc/udev/rules.d/90-capra-grippers.rules
HELPER=/usr/local/sbin/capra-can-up.sh
LOADCONF=/etc/modules-load.d/capra-gs_usb.conf
TMPFILES=/etc/tmpfiles.d/capra-grippers.conf

log() { echo "[grippers] $*"; }
die() { echo "[grippers] ERROR: $*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "run as root: just groot-grippers-install"

if [ "${1:-}" = "--uninstall" ]; then
  rm -f "$RULES" "$HELPER" "$LOADCONF" "$TMPFILES"
  for ko in /lib/modules/*/updates/capra/gs_usb.ko; do
    [ -e "$ko" ] || continue
    k="$(echo "$ko" | cut -d/ -f4)"
    rm -f "$ko"
    rmdir "$(dirname "$ko")" 2>/dev/null || true
    depmod -a "$k"
    log "removed $ko"
  done
  udevadm control --reload-rules
  log "uninstalled; a loaded gs_usb and /run/capra-grippers stay until reboot (or: modprobe -r gs_usb)"
  exit 0
fi

REPO="${REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}"
HERE="$REPO/backends/g1_real/grippers"
MOD_DIR="/lib/modules/$KVER/updates/capra"
DMCAN="$HERE/dmcan.py"
[ -f "$DMCAN" ] || die "no $DMCAN — sync the repo first (just groot-sync)"
py() { python3 -c "import sys; sys.path.insert(0, '$HERE'); import dmcan; $1"; }

# --- 1. conflicting naming rules ----------------------------------------------
SERIALS="$(py "
try:
    print(' '.join(dmcan.gripper_serial(s) for s in dmcan.GRIPPERS))
except (dmcan.SerialUnset, ValueError) as e:
    sys.exit(str(e))")" || die "set CAPRA_GRIPPER_SERIAL_RIGHT and CAPRA_GRIPPER_SERIAL_LEFT (on the sudo command line) and re-run"
NAMES="$(py "print(' '.join(g['iface'] for g in dmcan.GRIPPERS.values()))")"
for f in /etc/udev/rules.d/*.rules /lib/udev/rules.d/*.rules; do
  [ -e "$f" ] || continue
  [ "$f" = "$RULES" ] && continue
  for s in $SERIALS; do
    if grep -q "$s" "$f"; then
      die "$f also matches dongle $s — two rules would fight over its name; resolve first"
    fi
  done
  for n in $NAMES; do
    if grep -q "NAME=\"$n\"" "$f"; then
      die "$f also assigns NAME=\"$n\"; resolve first"
    fi
  done
done

# --- 2. helper + names --------------------------------------------------------
python3 "$DMCAN" --can-up-helper > "$HELPER.tmp"
chmod 0755 "$HELPER.tmp"
mv "$HELPER.tmp" "$HELPER"
python3 "$DMCAN" --udev-rules > "$RULES.tmp"
chmod 0644 "$RULES.tmp"
mv "$RULES.tmp" "$RULES"
udevadm control --reload-rules
udevadm settle || true
# the raw USB nodes of dongles already plugged in take the rule's MODE now (a replug would too)
udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=1d50 --attr-match=idProduct=606f 2>/dev/null || true
udevadm settle || true
log "installed $RULES and $HELPER"

# --- 2b. the lock directory ------------------------------------------
LOCK_DIR="$(py "print(dmcan.LOCK_DIR)")"
LOCK_GROUP="$(py "print(dmcan.LOCK_GROUP)")"
getent group "$LOCK_GROUP" >/dev/null || die "no group $LOCK_GROUP for $LOCK_DIR"
python3 "$DMCAN" --tmpfiles > "$TMPFILES.tmp"
chmod 0644 "$TMPFILES.tmp"
mv "$TMPFILES.tmp" "$TMPFILES"
systemd-tmpfiles --create "$TMPFILES"
[ -d "$LOCK_DIR" ] && [ ! -L "$LOCK_DIR" ] || die "$LOCK_DIR was not created"
[ "$(stat -c '%U:%G %a' "$LOCK_DIR")" = "root:$LOCK_GROUP 2770" ] \
  || die "$LOCK_DIR is $(stat -c '%U:%G %a' "$LOCK_DIR"), want root:$LOCK_GROUP 2770"
log "installed $TMPFILES ($LOCK_DIR 2770 root:$LOCK_GROUP, recreated at every boot)"

# --- 3. driver ----------------------------------------------------------------
existing="$(modinfo -n gs_usb 2>/dev/null || true)"
if [ -n "$existing" ] && [ "$existing" != "$MOD_DIR/gs_usb.ko" ]; then
  log "kernel already provides gs_usb ($existing); not building our copy"
else
  KBUILD="/lib/modules/$KVER/build"
  [ -e "$KBUILD/Makefile" ] || die "kernel headers for $KVER are missing ($KBUILD)"
  BUILD="$(mktemp -d)"
  trap 'rm -rf "$BUILD"' EXIT
  cp "$HERE/gs_usb/gs_usb.c" "$HERE/gs_usb/Makefile" "$BUILD/"
  log "building gs_usb for $KVER"
  make -s -C "$KBUILD" M="$BUILD" modules >/dev/null
  vermagic="$(modinfo -F vermagic "$BUILD/gs_usb.ko")"
  case "$vermagic" in
    "$KVER "*) ;;
    *) die "built module vermagic '$vermagic' does not match $KVER" ;;
  esac
  install -D -m 0644 "$BUILD/gs_usb.ko" "$MOD_DIR/gs_usb.ko"
  depmod -a "$KVER"
  echo gs_usb > "$LOADCONF"
  log "installed $MOD_DIR/gs_usb.ko (loads at boot)"
fi
if lsmod | grep -q '^gs_usb '; then
  log "gs_usb already loaded"
else
  modprobe gs_usb || die "modprobe gs_usb failed (dmesg | tail)"
  udevadm settle || true
  log "gs_usb loaded"
fi

# --- 4. apply to dongles plugged in now ----------------------------------------
for side in right left; do
  # The probe and the motion test hold this lock while they use the gripper.
  exec {lockfd}>"$(py "print(dmcan.lock_path('$side'))")"
  flock -n "$lockfd" || die "$side: gripper in use (probe or motion test running); stop it and re-run"
  target="$(py "print(dmcan.GRIPPERS['$side']['iface'])")"
  cur="$(python3 "$DMCAN" --iface "$side")"
  if [ -z "$cur" ]; then
    log "$side: dongle not plugged in; the rule applies when it is"
    continue
  fi
  if [ "$cur" = "$target" ] && [ -z "$(py "print(', '.join(dmcan.ready_problems(dmcan.iface_state('$target'))))")" ]; then
    log "$side: $target already configured; left alone"
    continue
  fi
  if [ -d /proc/net/can ]; then
    rcv="$(cat /proc/net/can/rcvlist_*)" || die "$side: cannot read /proc/net/can receive lists"
    # Data rows start with the device name, or "all" for a socket bound to every
    # interface; empty lists print "(<dev>: no entry)" (net/can/proc.c).
    use="$(awk -v d="$cur" '$1 == d || $1 == "all" {f = 1} END {print f ? "busy" : "free"}' <<<"$rcv")"
    if [ "$use" != "free" ]; then
      die "$side: a CAN socket is open on $cur or on all interfaces (a controller, probe or candump); stop it and re-run"
    fi
  fi
  if [ "$cur" != "$target" ]; then
    if ip link show "$target" >/dev/null 2>&1; then
      die "$side: another interface is already called $target"
    fi
    was_up=0
    ip -o link show "$cur" | grep -q '[<,]UP[,>]' && was_up=1
    ip link set "$cur" down
    if ! ip link set "$cur" name "$target"; then
      if [ "$was_up" = 1 ] && ! ip link set "$cur" up; then
        die "$side: could not rename $cur -> $target, and could not bring $cur back up"
      fi
      die "$side: could not rename $cur -> $target (left $cur as it was)"
    fi
    log "$side: renamed $cur -> $target"
  fi
  "$HELPER" "$target" || die "$side: bring-up of $target failed"
  log "$side: $(ip -details link show "$target" | grep -oE 'can (<[^>]*> )?state [A-Z-]+' || echo "$target up")"
  # the dongle's raw USB node must be root-only (the jail blocks CAN sockets, not usbfs)
  node="$(python3 "$DMCAN" --usb-node "$side")"
  if [ -n "$node" ]; then
    perm="$(stat -c '%a %U:%G' "$node")"
    case "$perm" in
      "600 root:root") log "$side: raw USB node $node $perm" ;;
      *) die "$side: raw USB node $node is $perm, want 600 root:root — another rule opens it (grep -l 606f /etc/udev/rules.d/*); the jailed agent would reach the dongle over USB" ;;
    esac
  fi
  exec {lockfd}>&-
done
log "done. Status any time (read-only): just groot-grippers"
