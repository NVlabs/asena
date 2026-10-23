#!/usr/bin/env sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

found=""
for d in /sys/bus/usb/devices/*/; do
    [ -r "$d/product" ] || continue
    case "$(cat "$d/product" 2>/dev/null)" in
        *"RICOH THETA"*) ;;
        *) continue ;;
    esac
    v=$(cat "$d/idVendor" 2>/dev/null)
    p=$(cat "$d/idProduct" 2>/dev/null)
    found="$v:$p"
    break
done

if [ -z "$found" ]; then
    echo "  FAIL no Theta on the USB bus at all"
    echo "       cable, power, or the camera is off. lsusb shows nothing"
    echo "       calling itself RICOH THETA."
    exit 2
fi

case "$found" in
    05ca:2717)
        echo "  OK   Theta X in LIVE mode ($found) — streamable"
        exit 0 ;;
    05ca:0373)
        echo "  WARN Theta X in STILL/file mode ($found)"
        echo "       Switch to Live Streaming ON THE DEVICE. Nothing publishes"
        echo "       until the id becomes 05ca:2717."
        exit 1 ;;
    05c6:*)
        echo "  WARN Theta X in ANDROID/charging mode ($found)"
        echo "       05c6 is QUALCOMM (the chipset), not Ricoh — the camera is"
        echo "       plugged in and awake but is not presenting its UVC"
        echo "       interface. Select Live Streaming on the device; the vendor"
        echo "       id should flip 05c6 -> 05ca."
        exit 1 ;;
    *)
        echo "  WARN Theta X present with an UNKNOWN id ($found)"
        echo "       Not a mode this script knows. It streams only as"
        echo "       05ca:2717 — check the device's mode selector."
        exit 1 ;;
esac
