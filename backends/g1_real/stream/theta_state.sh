#!/usr/bin/env sh
#
# What state is the Theta X in? Runs ON the Thor. Read-only.
#
# WHY THIS IS NOT A ONE-LINE lsusb GREP. The camera exposes THREE different USB
# identities and only one of them can stream:
#
#   05ca:2717   Live Streaming     <- the only mode gstthetauvc can open
#   05ca:0373   still / file       Ricoh's own vendor id, no UVC interface
#   05c6:f000   Android composite  QUALCOMM's vendor id — the chipset, not Ricoh
#
# A check on Ricoh's vendor id alone misses that last one: a camera sitting
# plugged in and awake then reports as "no Theta on the USB bus" and sends
# people looking at cables. lsusb makes it worse by resolving 05c6:f000 out
# of its ids database as "Nokia 8".
#
# So identify by the string the DEVICE reports (sysfs `product`), not by vendor
# id, and let the id decide the mode. A future firmware can change the id; it is
# not going to stop calling itself RICOH THETA.
#
# Exit: 0 streamable, 1 present but wrong mode, 2 absent.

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
