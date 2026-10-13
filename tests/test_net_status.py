"""scripts/g1/net_status.py — the verdicts are pure and say the right thing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("net_status", REPO / "scripts/g1/net_status.py")
ns = importlib.util.module_from_spec(spec)
sys.modules["net_status"] = ns
spec.loader.exec_module(ns)


def test_a_healthy_thor_says_nothing():
    facts = {
        "WIFI_DEV": "wlP1p1s0",
        "WIFI_CON": "lab-wifi",
        "WIFI_IP": "198.51.100.20",
        "WIRE_IP": "192.168.123.166",
        "ROAMS_5M": "0",
        "REJECTS_5M": "0",
        "PROVIDER_MS": "40",
        "DECK_PORT": "1",
    }
    assert ns.verdict(facts, "200 in 90 ms", "200 in 120 ms") == []


def test_a_down_deck_is_named():
    facts = {"WIFI_IP": "198.51.100.20", "WIRE_IP": "192.168.123.166", "PROVIDER_MS": "40",
             "DECK_PORT": "0"}
    v = ns.verdict(facts, "no (URLError)", "no (URLError)")
    assert any("NOT listening" in x for x in v), v
    assert not any("cannot open the deck" in x for x in v), "the deck is down: say that only"


def test_the_wifi_address_is_named_when_the_wire_does_not_reach():
    facts = {"WIFI_IP": "198.51.100.20", "PROVIDER_MS": "40", "DECK_PORT": "1"}
    v = ns.verdict(facts, "no (URLError)", "200 in 30 ms")
    assert any("WIFI only: http://198.51.100.20:8092" in x for x in v), v
    v = ns.verdict(facts, "no (URLError)", "no (URLError)")
    assert any("cannot open the deck" in x and "192.168.123" in x for x in v), v


def test_groot_up_and_groot_net_run_it():
    recipe = (REPO / "just/g1-real.just").read_text()
    assert "scripts/g1/net_status.py --host {{groot_host}} --ip {{groot_host_ip}}" in recipe
    assert "groot-network:" in recipe and "[up] 7   network" in recipe


def test_associated_without_an_address_is_said_first():
    facts = {
        "WIFI_CON": "lab-wifi",
        "WIFI_STATE": "connecting (configuring)",
        "WIFI_IP": "",
        "WIRE_IP": "192.168.123.166",
        "PROVIDER_MS": "fail:gaierror",
        "DECK_PORT": "1",
    }
    facts["WIFI_DEV"] = "wlP1p1s0"
    v = ns.verdict(facts, "200 in 17 ms")
    assert "NO address" in v[0] and "cannot reach the model" in v[0], v
    assert not any("provider host" in x for x in v), "no address: the provider verdict is noise"


def test_wifi_down_with_rejects_names_the_profile_to_lock():
    # device disconnected, SSID temp-disabled, no active connection — the advice must
    # still name the profile
    facts = {
        "WIFI_DEV": "wlP1p1s0",
        "WIFI_CON": "",
        "WIFI_STATE": "disconnected",
        "WIFI_IP": "",
        "WIFI_PROFILE": "lab-wifi",
        "WIFI_BAND": "",
        "ROAMS_5M": "0",
        "REJECTS_5M": "3",
        "WIRE_IP": "192.168.123.166",
        "PROVIDER_MS": "fail:gaierror",
        "DECK_PORT": "1",
    }
    v = ns.verdict(facts, "200 in 28 ms")
    assert v[0].startswith("wifi is DOWN"), v
    storm = [x for x in v if "refused by the AP 3×" in x]
    assert storm and "roamed" not in storm[0], v
    assert "nmcli con modify lab-wifi 802-11-wireless.band bg" in storm[0], v


def test_a_roam_storm_names_the_band_lock_with_the_profile():
    facts = {
        "WIFI_CON": "lab-wifi",
        "WIFI_IP": "198.51.100.20",
        "WIFI_BAND": "",
        "ROAMS_5M": "8",
        "REJECTS_5M": "1",
        "WIRE_IP": "192.168.123.166",
        "PROVIDER_MS": "36",
        "DECK_PORT": "1",
    }
    v = ns.verdict(facts, "200 in 17 ms", "200 in 20 ms")
    storm = [x for x in v if "roamed 8×" in x]
    assert storm and "refused by the AP 1×" in storm[0], v
    assert "nmcli con modify lab-wifi 802-11-wireless.band bg" in storm[0]


def test_band_locked_storm_does_not_repeat_the_advice():
    facts = {
        "WIFI_CON": "lab-wifi",
        "WIFI_IP": "198.51.100.20",
        "WIFI_BAND": "bg",
        "ROAMS_5M": "5",
        "REJECTS_5M": "0",
        "PROVIDER_MS": "40",
        "DECK_PORT": "1",
    }
    v = ns.verdict(facts, "200 in 17 ms", "200 in 20 ms")
    storm = [x for x in v if "roamed" in x]
    assert storm and "locked to 'bg'" in storm[0] and "nmcli" not in storm[0], v


def test_quiet_wifi_says_nothing_about_roaming():
    facts = {
        "WIFI_CON": "lab-wifi",
        "WIFI_IP": "198.51.100.20",
        "WIFI_BAND": "bg",
        "ROAMS_5M": "1",
        "REJECTS_5M": "0",
        "PROVIDER_MS": "40",
        "DECK_PORT": "1",
    }
    v = ns.verdict(facts, "200 in 17 ms", "200 in 20 ms")
    assert not any("roam" in x for x in v), v


def test_address_but_no_provider_is_a_stall_warning():
    facts = {
        "WIFI_CON": "guest-wifi",
        "WIFI_IP": "198.51.100.30",
        "PROVIDER_MS": "fail:timeout",
        "ROAMS_5M": "0",
        "REJECTS_5M": "0",
        "DECK_PORT": "1",
    }
    v = ns.verdict(facts, "200 in 20 ms")
    assert any("cannot reach the provider" in x and "stall" in x for x in v), v


def test_link_words_reads_band_channel_and_signal():
    assert ns.link_words("a0:ad:9f:0f:21:28 2457 -55") == "2.4 GHz ch10 -55 dBm"
    assert ns.link_words("a0:ad:9f:0f:21:28 2457.0 -60") == "2.4 GHz ch10 -60 dBm", "iw 6.x float"
    assert ns.link_words("a0:ad:9f:0f:21:2c 5240 -70") == "5 GHz ch48 -70 dBm"
    assert ns.link_words("") == ""
    assert ns.link_words("bogus") == ""


def test_driver_refusals_name_the_radio_reset_not_the_band_lock():
    # band already locked, the driver refuses every association before the AP is reached
    facts = {
        "WIFI_DEV": "wlP1p1s0",
        "WIFI_CON": "lab-wifi",
        "WIFI_STATE": "connecting (configuring)",
        "WIFI_IP": "",
        "WIFI_PROFILE": "lab-wifi",
        "WIFI_BAND": "bg",
        "ROAMS_5M": "0",
        "REJECTS_5M": "4",
        "DRVFAIL_5M": "6",
        "WIRE_IP": "192.168.123.166",
        "PROVIDER_MS": "fail:gaierror",
        "DECK_PORT": "1",
    }
    v = ns.verdict(facts, "200 in 28 ms")
    drv = [x for x in v if "DRIVER refused 6" in x]
    assert drv and "nmcli radio wifi off" in drv[0] and "modprobe -r rtl8852ce" in drv[0], v
    assert v.index(drv[0]) < v.index([x for x in v if "refused by the AP" in x][0]), (
        "the driver verdict comes before the roam story: it is the one to act on"
    )


def test_the_remote_script_asks_for_the_provider_host_it_was_given():
    script = ns.remote_script("chatgpt.com")
    assert 'for host in ("chatgpt.com",):' in script
    assert "__PROVIDER_HOST__" not in script
    assert ns.remote_script(ns.PROVIDER_HOST).count("api.anthropic.com") == 1
    with pytest.raises(ValueError):
        ns.remote_script("x; rm -rf /")


def test_the_wire_is_found_by_its_robot_lan_address_not_by_a_nic_name():
    script = ns.remote_script(ns.PROVIDER_HOST)
    assert "inet 192\\.168\\.123\\." in script
    assert "enP" not in script
