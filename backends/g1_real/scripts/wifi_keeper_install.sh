#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
PROFILE="${PROFILE:-${ASENA_WIFI_PROFILE:-}}"
USER_NAME="${USER_NAME:-unitree}"
RULE=/etc/polkit-1/rules.d/50-asena-wifi.rules
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEEPER="$HERE/wifi_keeper.sh"
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 2; }

if [ "${1:-}" = "--remove" ]; then
    rm -f "$RULE" /etc/sudoers.d/asena-wifi
    su - "$USER_NAME" -c "crontab -l 2>/dev/null | grep -v wifi_keeper | crontab -" || true
    echo "[wifi] rule and cron line removed; the profile's retries are left as they are"
    exit 0
fi
[ -n "$PROFILE" ] || { echo "[wifi] set PROFILE to the NetworkManager connection name: sudo PROFILE=<name> bash $0"; exit 2; }

cat > "$RULE" <<EOF
// asena: the robot's own user controls NetworkManager without a password, so the wifi
// keeper and an ssh session can bring the wifi profile back up. The jailed agent users are not it.
polkit.addRule(function(action, subject) {
    if (action.id.indexOf("org.freedesktop.NetworkManager.") == 0 && subject.user == "$USER_NAME") {
        return polkit.Result.YES;
    }
});
EOF
chmod 0644 "$RULE"
echo "[wifi] polkit rule: $RULE (NetworkManager control for $USER_NAME)"

nmcli con modify "$PROFILE" connection.autoconnect yes connection.autoconnect-retries 0
echo "[wifi] profile $PROFILE: autoconnect, retries forever; band $(nmcli -t -f 802-11-wireless.band con show "$PROFILE" | cut -d: -f2), bssid '$(nmcli -t -f 802-11-wireless.bssid con show "$PROFILE" | cut -d: -f2)'"

SUDOERS=/etc/sudoers.d/asena-wifi
printf '%s\n' "$USER_NAME ALL=(root) NOPASSWD: /usr/sbin/modprobe -r rtl8852ce, /usr/sbin/modprobe rtl8852ce" > "$SUDOERS"
chmod 0440 "$SUDOERS"
visudo -cf "$SUDOERS" >/dev/null && echo "[wifi] sudoers: $SUDOERS (the keeper may reload the wifi driver, nothing else)" || { rm -f "$SUDOERS"; echo "[wifi] sudoers line rejected by visudo; removed"; }

chmod 0755 "$KEEPER"
line="* * * * * PROFILE=$PROFILE $KEEPER >> /tmp/wifi_keeper.log 2>&1"
su - "$USER_NAME" -c "{ crontab -l 2>/dev/null | grep -v wifi_keeper; echo '$line'; } | crontab -"
echo "[wifi] cron (every minute, as $USER_NAME): $KEEPER"
nmcli con up "$PROFILE" >/dev/null 2>&1 && echo "[wifi] $PROFILE is up: $(ip -br addr show wlP1p1s0 | awk '{print $3}')" || echo "[wifi] $PROFILE did not come up now; the keeper retries every minute"
