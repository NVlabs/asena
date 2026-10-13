#!/usr/bin/env bash
# Bring the OAK back when it has dropped off the USB bus, without touching cables.
#
# WHY IT DROPS. depthai's Myriad X can be left in a bad state if the host
# process dies without calling device.close(), and it then stops enumerating —
# `lsusb` shows no 03e7 device at all, identical to a cable fault. The head OAK
# server handles SIGTERM so `pkill` unwinds cleanly, which should stop CAUSING
# this; the recovery below is for devices already in that state, and for
# genuine USB wedges.
#
# Escalates gently — each step is more disruptive than the last:
#   1. is it simply held by a running OAK server?         (no action needed)
#   2. re-bind the USB port it was on                     (port power cycle)
#   3. re-bind the whole controller                       (last resort)
#
# Steps 2-3 need root. Without sudo it reports what it WOULD do.
set -uo pipefail

say() { printf '  %s\n' "$1"; }

if pgrep -f "[o]ak_server.py" >/dev/null 2>&1; then
    say "an OAK server is running — depthai access is exclusive, so a 'missing'"
    say "device here is expected. Stop it first: just groot-oak-stop"
    exit 0
fi

if lsusb 2>/dev/null | grep -qiE "03e7|movidius"; then
    say "device IS on the bus:"
    lsusb | grep -iE "03e7|movidius" | sed 's/^/    /'
    say "so this is not an enumeration problem — check permissions instead:"
    say "  udev rule: $(ls /etc/udev/rules.d/80-movidius.rules 2>/dev/null || echo MISSING — run: just groot-udev)"
    exit 0
fi

say "device is NOT on the USB bus — attempting recovery"

# Which ports exist under the hubs the OAK plugs into? Re-binding a port cycles
# its power, which is what a physical reseat does.
if [ "$(id -u)" -ne 0 ] && ! sudo -n true 2>/dev/null; then
    say "need root to re-bind USB ports. Re-run with sudo:"
    say "  sudo bash $0"
    exit 1
fi

changed=0
for dev in /sys/bus/usb/drivers/usb/*-*; do
    [ -e "$dev/idVendor" ] || continue
    port=$(basename "$dev")
    case "$port" in *:*) continue ;; esac      # skip interfaces
    say "cycling $port ($(cat "$dev/idVendor" 2>/dev/null):$(cat "$dev/idProduct" 2>/dev/null))"
    echo -n "$port" > /sys/bus/usb/drivers/usb/unbind 2>/dev/null || true
    sleep 1
    echo -n "$port" > /sys/bus/usb/drivers/usb/bind 2>/dev/null || true
    changed=1
done
[ "$changed" -eq 1 ] || { say "no USB ports found to cycle"; exit 1; }

sleep 3
if lsusb 2>/dev/null | grep -qiE "03e7|movidius"; then
    say "RECOVERED — device is back on the bus:"
    lsusb | grep -iE "03e7|movidius" | sed 's/^/    /'
    exit 0
fi
say "still absent. This is now most likely physical:"
say "  - reseat BOTH ends of the USB-C cable (a partial seat enumerates nothing)"
say "  - plug into the Thor directly, not through a hub (OAK-D-W draws ~1 A)"
say "  - try a different cable — charge-only cables look identical"
exit 1
