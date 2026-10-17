#!/usr/bin/env python3
"""net_status — the Thor's network, in one block, for `just groot-up` and
`just groot-network`.

"The deck is not on" has several causes, and each costs a minute of guessing:
a rebooted Thor, a wire unplugged for a walk, a wifi connection that is
associated but has no address, and the Realtek rtl8852ce driver roaming between
the radios (2.4 GHz / 5 GHz) of ONE access point every few seconds from boot,
until the AP rejects the association and wpa_supplicant temp-disables the SSID.
The device then sits "associated, no address": no DNS, no model provider, no
deck. This prints what the operator needs:

  wifi        connection + address the Thor is on, the radio it sits on, and how
              often it roamed in the last 5 min (a roam storm is the tell)
  wire        the Thor's address on the robot LAN (192.168.123.x)
  reach       which deck URLs THIS Mac can open right now (wire / wifi)
  provider    the Thor's TCP round trip to the coding agent's model API host

Read-only. ssh in BatchMode; every probe is short and failure-tolerant.
The fix for the roam storm is a band lock on the profile (needs sudo, so it
is printed, not run): nmcli con modify <con> 802-11-wireless.band bg.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import urllib.request

SSH = ["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes"]
#: the coding agent's model API (Claude); pass --provider-host chatgpt.com for Codex
PROVIDER_HOST = "api.anthropic.com"
REMOTE = r"""
W=$(nmcli -t -f DEVICE,TYPE dev status 2>/dev/null | grep ':wifi' | cut -d: -f1 | head -1)
echo "WIFI_DEV=$W"
C=$(nmcli -t -f DEVICE,CONNECTION dev status 2>/dev/null | grep "^$W:" | cut -d: -f2)
echo "WIFI_CON=$C"
echo "WIFI_STATE=$(nmcli -t -f DEVICE,STATE dev status 2>/dev/null | grep "^$W:" | cut -d: -f2)"
echo "WIFI_IP=$(ip -4 addr show "$W" 2>/dev/null | grep -o 'inet [0-9.]*' | cut -d' ' -f2)"
echo "WIFI_LINK=$(iw dev "$W" link 2>/dev/null \
  | awk '/Connected to/{b=$3} /freq:/{f=$2} /signal:/{s=$2} END{print b, f, s}')"
P=$C
if [ -z "$P" ]; then
  P=$(nmcli -t -f NAME,TYPE,AUTOCONNECT-PRIORITY con show 2>/dev/null | grep ':802-11-wireless:' \
    | sort -t: -k3 -nr | head -1 | cut -d: -f1)
fi
echo "WIFI_PROFILE=$P"
if [ -n "$P" ]; then
  echo "WIFI_BAND=$(nmcli -t -f 802-11-wireless.band con show "$P" 2>/dev/null | cut -d: -f2)"
fi
J=$(journalctl -u wpa_supplicant --since '-5 min' --no-pager 2>/dev/null)
echo "ROAMS_5M=$(printf '%s\n' "$J" | grep -c 'Associated with')"
echo "REJECTS_5M=$(printf '%s\n' "$J" | grep -cE 'ASSOC-REJECT|TEMP-DISABLED')"
echo "DRVFAIL_5M=$(printf '%s\n' "$J" | grep -c 'request to the driver failed')"
echo "WIRE_IP=$(ip -4 -o addr show 2>/dev/null | grep -o 'inet 192\.168\.123\.[0-9]*' \
  | head -1 | cut -d' ' -f2)"
echo "DECK_PORT=$(ss -ltn 2>/dev/null | grep -c ':8092 ')"
python3 - <<'PY'
import socket, time
for host in ("__PROVIDER_HOST__",):
    t0 = time.monotonic()
    try:
        s = socket.create_connection((host, 443), timeout=5); s.close()
        print(f"PROVIDER_MS={(time.monotonic()-t0)*1000:.0f}")
    except Exception as e:
        print(f"PROVIDER_MS=fail:{type(e).__name__}")
PY
"""

ROAM_STORM = 4  # associations in 5 min; a parked robot on one AP should show 0–1


def remote_script(provider_host: str) -> str:
    """The facts script the Thor runs, asking for one provider host (a host name only:
    it lands inside the script)."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", provider_host):
        raise ValueError(f"not a host name: {provider_host!r}")
    return REMOTE.replace("__PROVIDER_HOST__", provider_host)


def ssh_facts(host: str, provider_host: str = PROVIDER_HOST) -> dict[str, str]:
    try:
        out = subprocess.run(
            SSH + [host, remote_script(provider_host)], capture_output=True, text=True,
            timeout=40,
        ).stdout
    except Exception as exc:  # noqa: BLE001
        return {"SSH": f"fail:{type(exc).__name__}"}
    facts = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            facts[k.strip()] = v.strip()
    return facts or {"SSH": "no reply"}


def http_ok(url: str, timeout: float = 4.0) -> str:
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return f"{r.status} in {(time.monotonic() - t0) * 1000:.0f} ms"
    except Exception as exc:  # noqa: BLE001
        return f"no ({type(exc).__name__})"


def _int(s: str | None) -> int:
    try:
        return int((s or "0").strip())
    except ValueError:
        return 0


def link_words(link: str) -> str:
    """'a0:ad:9f:0f:21:28 2457 -55' -> '2.4 GHz ch10 -55 dBm' (pure)."""
    parts = link.split()
    if len(parts) < 2:
        return ""
    try:
        freq = int(float(parts[1]))  # iw prints "freq: 2457.0" on newer builds
    except ValueError:
        return ""
    if 2400 <= freq < 2500:
        band, ch = "2.4 GHz", (freq - 2407) // 5
    elif 5000 <= freq < 5900:
        band, ch = "5 GHz", (freq - 5000) // 5
    elif freq >= 5900:
        band, ch = "6 GHz", (freq - 5950) // 5
    else:
        band, ch = f"{freq} MHz", 0
    out = f"{band} ch{ch}" if ch else band
    if len(parts) >= 3 and re.fullmatch(r"-?\d+", parts[2]):
        out += f" {parts[2]} dBm"
    return out


def verdict(facts: dict[str, str], wire_ok: str, wifi_ok: str = "",
            port: str = "8092") -> list[str]:
    """Human sentences from the facts — pure, tested. `wire_ok` / `wifi_ok` are what
    http_ok said for the deck at the Thor's wire and wifi addresses ('' = not tried)."""
    out: list[str] = []
    wifi_ip = facts.get("WIFI_IP") or ""
    con = facts.get("WIFI_CON") or ""
    provider = facts.get("PROVIDER_MS") or ""
    provider_ok = provider.isdigit()
    roams = _int(facts.get("ROAMS_5M"))
    rejects = _int(facts.get("REJECTS_5M"))
    drvfail = _int(facts.get("DRVFAIL_5M"))
    band = facts.get("WIFI_BAND") or ""

    profile = facts.get("WIFI_PROFILE") or con or "<profile>"
    state = facts.get("WIFI_STATE") or "?"

    # The wifi itself first: without an address there is no provider and no deck over wifi.
    if facts.get("WIFI_DEV") and not wifi_ip:
        what = f"wifi '{con}' is associated but has NO address" if con else "wifi is DOWN"
        out.append(
            f"{what} (state: {state}) — the Thor has no internet and the agent cannot "
            "reach the model"
        )
    if drvfail:
        # A band lock cannot fix a driver that refuses to send the association.
        out.append(
            f"the wifi DRIVER refused {drvfail} association request(s) in 5 min (rtl8852ce "
            "wedged; the AP is never reached) — reset the radio (sudo, on the Thor): "
            "nmcli radio wifi off; sleep 3; nmcli radio wifi on — or reload it: "
            "modprobe -r rtl8852ce && modprobe rtl8852ce"
        )
    if roams >= ROAM_STORM or rejects:
        bits = []
        if roams:
            bits.append(f"roamed {roams}×")
        if rejects:
            bits.append(f"was refused by the AP {rejects}×")
        why = (
            "the wifi "
            + " and ".join(bits)
            + " in 5 min — the Realtek driver ping-pongs between the access point's"
            " 2.4/5 GHz radios until the AP refuses it and wpa_supplicant temp-disables the SSID"
        )
        if band:
            out.append(why + f" even with the band locked to '{band}' (robot walking between APs?)")
        else:
            out.append(
                why + f". Lock the band (sudo, on the Thor): nmcli con modify {profile} "
                f"802-11-wireless.band bg && nmcli con up {profile}"
            )

    if wifi_ip and not provider_ok:
        out.append(
            f"the Thor cannot reach the provider host ({provider or '?'}) — "
            "the agent will stall on every turn"
        )
    if facts.get("DECK_PORT", "0") == "0":
        out.append(f"deck NOT listening on :{port} (stack down? run just groot-up)")
    elif wire_ok.startswith("no") and wifi_ok and not wifi_ok.startswith("no"):
        out.append(f"this Mac reaches the deck over the Thor's WIFI only: "
                   f"http://{wifi_ip}:{port}")
    elif wire_ok.startswith("no") and (not wifi_ok or wifi_ok.startswith("no")):
        out.append("this Mac cannot open the deck: put it on the robot LAN (192.168.123.x) "
                   "or on the Thor's wifi")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_HOST", "thor"),
                    help="the Thor's ssh alias (default: ASENA_THOR_HOST, else thor)")
    ap.add_argument("--ip", default=os.environ.get("ASENA_THOR_IP", "192.168.123.166"),
                    help="the Thor's robot-LAN address (default: ASENA_THOR_IP)")
    ap.add_argument("--port", default="8092")
    ap.add_argument("--provider-host", default=PROVIDER_HOST,
                    help="the coding agent's model API host (Codex: chatgpt.com)")
    a = ap.parse_args()
    facts = ssh_facts(a.host, a.provider_host)
    wire_ok = http_ok(f"http://{a.ip}:{a.port}/")
    wifi_ip = facts.get("WIFI_IP") or ""
    wifi_ok = http_ok(f"http://{wifi_ip}:{a.port}/") if wifi_ip else ""
    wifi = [
        facts.get("WIFI_CON") or "—",
        facts.get("WIFI_IP") or f"NO ADDRESS ({facts.get('WIFI_STATE') or '?'})"
        if facts.get("WIFI_CON")
        else "",
        f"({facts.get('WIFI_DEV') or '?'})",
    ]
    lw = link_words(facts.get("WIFI_LINK") or "")
    if lw:
        wifi.append(f"· {lw}")
    if facts.get("WIFI_BAND"):
        wifi.append(f"· band locked {facts['WIFI_BAND']}")
    if "ROAMS_5M" in facts:
        wifi.append(f"· roams 5m: {facts['ROAMS_5M']}")
        if _int(facts.get("REJECTS_5M")):
            wifi.append(f"rejects: {facts['REJECTS_5M']}")
        if _int(facts.get("DRVFAIL_5M")):
            wifi.append(f"driver refusals: {facts['DRVFAIL_5M']}")
    print("[net] wifi     ", " ".join(w for w in wifi if w))
    print("[net] wire     ", facts.get("WIRE_IP") or "—")
    print("[net] reach    ", f"wire {wire_ok}" + (f" · wifi {wifi_ok}" if wifi_ok else ""))
    print(
        "[net] provider ", f"Thor -> {a.provider_host}: {facts.get('PROVIDER_MS', '?')} ms"
    )
    if facts.get("SSH"):
        print("[net] ssh      ", facts["SSH"])
    for line in verdict(facts, wire_ok, wifi_ok, a.port):
        print("[net] →", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
