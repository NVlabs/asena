#!/bin/bash
# The Thor's wifi keeper: the Realtek rtl8852ce association times out
# now and then, NetworkManager gives up after its default four retries, and with the wifi go the
# robot's wireless paths (the model route, the deck). Three things, once, as root:
#   1. the profile retries forever (connection.autoconnect-retries 0 = infinite);
#   2. a polkit rule letting the robot's own user (unitree) control NetworkManager without a
#      password, so `nmcli con up` works from a plain ssh session and from cron — the jailed
#      agent users are not unitree and keep their per-UID firewall;
#   3. a one-minute cron line (unitree's crontab) that brings the profile up whenever the device is
#      not connected: backends/g1_real/scripts/wifi_keeper.sh — and, when the adapter has stopped
#      seeing any network for three runs (the rtl8852ce wedge), reloads the driver through
#   4. a sudoers line for exactly those two modprobe commands (/etc/sudoers.d/capra-wifi).
# Install:  sudo PROFILE=<NetworkManager connection> bash backends/g1_real/scripts/wifi_keeper_install.sh
# Remove:   sudo bash backends/g1_real/scripts/wifi_keeper_install.sh --remove
# (sudo drops exported variables: give PROFILE on the sudo command line; it has no default)
set -euo pipefail
PROFILE="${PROFILE:-${CAPRA_WIFI_PROFILE:-}}"
USER_NAME="${USER_NAME:-unitree}"
RULE=/etc/polkit-1/rules.d/50-capra-wifi.rules
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEEPER="$HERE/wifi_keeper.sh"
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 2; }

if [ "${1:-}" = "--remove" ]; then
    rm -f "$RULE" /etc/sudoers.d/capra-wifi
    su - "$USER_NAME" -c "crontab -l 2>/dev/null | grep -v wifi_keeper | crontab -" || true
    echo "[wifi] rule and cron line removed; the profile's retries are left as they are"
    exit 0
fi
[ -n "$PROFILE" ] || { echo "[wifi] set PROFILE to the NetworkManager connection name: sudo PROFILE=<name> bash $0"; exit 2; }

cat > "$RULE" <<EOF
// capra: the robot's own user controls NetworkManager without a password, so the wifi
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

SUDOERS=/etc/sudoers.d/capra-wifi
printf '%s\n' "$USER_NAME ALL=(root) NOPASSWD: /usr/sbin/modprobe -r rtl8852ce, /usr/sbin/modprobe rtl8852ce" > "$SUDOERS"
chmod 0440 "$SUDOERS"
visudo -cf "$SUDOERS" >/dev/null && echo "[wifi] sudoers: $SUDOERS (the keeper may reload the wifi driver, nothing else)" || { rm -f "$SUDOERS"; echo "[wifi] sudoers line rejected by visudo; removed"; }

chmod 0755 "$KEEPER"
line="* * * * * PROFILE=$PROFILE $KEEPER >> /tmp/wifi_keeper.log 2>&1"
su - "$USER_NAME" -c "{ crontab -l 2>/dev/null | grep -v wifi_keeper; echo '$line'; } | crontab -"
echo "[wifi] cron (every minute, as $USER_NAME): $KEEPER"
nmcli con up "$PROFILE" >/dev/null 2>&1 && echo "[wifi] $PROFILE is up: $(ip -br addr show wlP1p1s0 | awk '{print $3}')" || echo "[wifi] $PROFILE did not come up now; the keeper retries every minute"
