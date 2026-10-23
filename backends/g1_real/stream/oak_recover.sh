#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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

if [ "$(id -u)" -ne 0 ] && ! sudo -n true 2>/dev/null; then
    say "need root to re-bind USB ports. Re-run with sudo:"
    say "  sudo bash $0"
    exit 1
fi

changed=0
for dev in /sys/bus/usb/drivers/usb/*-*; do
    [ -e "$dev/idVendor" ] || continue
    port=$(basename "$dev")
    case "$port" in *:*) continue ;; esac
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
