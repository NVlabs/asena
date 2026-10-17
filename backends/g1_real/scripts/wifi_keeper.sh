#!/bin/bash
# Bring the wifi profile back when the device is not connected. Runs from
# unitree's crontab every minute (wifi_keeper_install.sh); quiet when connected. Needs the polkit
# rule the installer writes, or it prints "Not authorized" and does nothing.
#
# The adapter (rtl8852ce) wedges: its scan returns no network at all and no profile can come up.
# When that lasts WEDGED_RUNS runs in a row, the driver is reloaded — the only thing that clears it
# short of a reboot — through the sudoers line the installer adds (modprobe, nothing else).
# the NetworkManager connection to keep up: no default (the cron line the installer writes sets it)
PROFILE="${PROFILE:-${ASENA_WIFI_PROFILE:-}}"
[ -n "$PROFILE" ] || { echo "wifi_keeper: set PROFILE (or ASENA_WIFI_PROFILE) to the NetworkManager connection name" >&2; exit 2; }
DEV="${DEV:-wlP1p1s0}"
DRIVER="${DRIVER:-rtl8852ce}"
WEDGED_RUNS="${WEDGED_RUNS:-3}"
STAMP=/tmp/wifi_keeper.wedged
state="$(nmcli -t -f GENERAL.STATE dev show "$DEV" 2>/dev/null | cut -d: -f2 | cut -d' ' -f1)"
if [ "$state" = "100" ]; then
    rm -f "$STAMP"
    exit 0
fi
seen="$(nmcli -t -f SSID dev wifi list --rescan yes 2>/dev/null | grep -c .)"
echo "$(date '+%F %T') $DEV state ${state:-?}, $seen network(s) in the scan"
if [ "${seen:-0}" -le 1 ]; then
    n=$(( $(cat "$STAMP" 2>/dev/null || echo 0) + 1 ))
    echo "$n" > "$STAMP"
    if [ "$n" -ge "$WEDGED_RUNS" ]; then
        echo "$(date '+%F %T') the adapter has seen nothing for $n runs: reloading $DRIVER"
        sudo -n /usr/sbin/modprobe -r "$DRIVER" 2>&1 | tail -1
        sleep 2
        sudo -n /usr/sbin/modprobe "$DRIVER" 2>&1 | tail -1
        rm -f "$STAMP"
        sleep 8
    fi
else
    rm -f "$STAMP"
fi
echo "$(date '+%F %T') nmcli con up $PROFILE"
nmcli con up "$PROFILE" 2>&1 | tail -1
