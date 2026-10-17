"""mode_check — the one derivation, pure and pinned."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "scripts", "g1"))
import mode_check as mc  # noqa: E402


def _sup(*running):
    names = ["theta", "lidar", "slamlane", "facade", "drive", "stt", "device"]
    return {"status": "ok",
            "units": {n: {"running": n in running} for n in names}}


def test_platform_when_no_operator_runs():
    out = mc.derive(_sup("facade", "slamlane"), None, {})
    assert out["mode"] == "platform" and out["arm"] is None


def test_down_when_the_supervisor_is_unreachable_is_not_red():
    out = mc.derive(None, None, None)
    assert out["mode"] == "down" and "unreachable" in out["why"]


def test_the_device_unit_and_the_served_toolset_agree():
    out = mc.derive(_sup("facade", "device"), {"toolset": "raw"}, {})
    assert out["mode"] == "coding_agent" and out["arm"] == "raw"
    assert out["units"] == ["device", "facade"]


def test_the_twin_tools_still_count_as_the_raw_arm():
    out = mc.derive(_sup("device"), {"toolset": "raw+twin"}, {})
    assert out["mode"] == "coding_agent"


def test_unit_and_served_arm_disagree_is_mixed():
    out = mc.derive(_sup("device"), {"toolset": "full"}, {})
    assert out["mode"] == "MIXED" and "serves" in out["why"]


def test_stt_is_a_platform_unit_not_an_operator():
    assert mc.derive(_sup("stt", "facade"), None, {})["mode"] == "platform"
    assert mc.derive(_sup("stt", "device"), {"toolset": "raw"}, {})["mode"] == "coding_agent"


def test_an_unowned_external_device_server_is_mixed():
    """A hand-launched device server is invisible to the supervisor; a device
    answering with no device unit running must not read as platform."""
    out = mc.derive(_sup("facade"), {"toolset": "raw"}, {})
    assert out["mode"] == "MIXED" and "external" in out["why"]


def test_a_pending_proposal_rides_along():
    out = mc.derive(_sup("device"), {"toolset": "raw"},
                    {"state": "proposed", "t": 1.0})
    assert out["pending_proposal"] == "proposed"
    assert mc.derive(_sup("device"), {"toolset": "raw"}, {})["pending_proposal"] is None


def test_the_answer_carries_only_the_two_state_keys():
    out = mc.derive(_sup("device"), {"toolset": "raw"}, {})
    assert set(out) == {"mode", "arm", "units", "device_toolset", "pending_proposal", "why"}


def test_expect_semantics(monkeypatch, capsys):
    monkeypatch.setattr(mc, "check", lambda host: mc.derive(
        _sup("device"), {"toolset": "raw"}, {}))
    monkeypatch.setattr(sys, "argv", ["mode_check", "--expect", "coding_agent"])
    assert mc.main() == 0
    monkeypatch.setattr(sys, "argv", ["mode_check", "--expect", "platform"])
    assert mc.main() == 3
    assert "mode mismatch" in capsys.readouterr().err


def test_the_host_defaults_to_the_thor_ip_variable(monkeypatch):
    seen = []
    monkeypatch.setattr(mc, "check", lambda host: seen.append(host) or mc.derive(None, None, None))
    monkeypatch.setattr(sys, "argv", ["mode_check"])
    monkeypatch.setenv("ASENA_THOR_IP", "10.0.0.7")
    assert mc.main() == 0
    monkeypatch.delenv("ASENA_THOR_IP")
    assert mc.main() == 0
    assert seen == ["10.0.0.7", "192.168.123.166"]


def test_every_hop_is_three_seconds_not_twenty_five():
    assert mc.HOP_TIMEOUT_S == 3.0


def test_down_still_reports_what_the_device_and_facade_say():
    out = mc.derive(None, {"toolset": "raw"}, {"state": "proposed"})
    assert out["mode"] == "down"
    assert out["device_toolset"] == "raw" and out["pending_proposal"] == "proposed"
