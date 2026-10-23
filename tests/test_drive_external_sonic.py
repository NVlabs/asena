# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A person starts SONIC in a terminal of their own: a drive launched with --keep-external-sonic
(every drive unit and recipe is) refuses `sonic_load`, so no button on the deck can start SONIC —
neither a second writer on rt/lowcmd nor a first one without a person at its keyboard."""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/sonic"))
sys.path.insert(0, str(REPO / "tests"))
pytest.importorskip("zmq")

from test_drive_keep_window import _server  # noqa: E402


@pytest.fixture(scope="module")
def ds():
    return importlib.import_module("drive_server")


def _counting_supervisor(s):
    loads = []
    s.supervisor.load = lambda: loads.append(1) or {"status": "ok", "pid": 1}
    return loads


def test_an_external_sonic_drive_never_loads_sonic(ds):
    s = _server(ds)
    loads = _counting_supervisor(s)
    assert s.keep_external and s.armed and s.allow_motion
    r = s.handle("sonic_load", {})
    assert r["status"] == "error" and "person" in r["message"] and loads == []


def test_a_drive_without_the_flag_loads_only_when_armed(ds):
    s = _server(ds)
    s.keep_external = False
    loads = _counting_supervisor(s)
    s.armed = False
    assert s.handle("sonic_load", {})["status"] == "error" and loads == []
    s.armed = True
    assert s.handle("sonic_load", {})["status"] == "ok" and loads == [1]


def test_every_drive_launch_passes_the_flag():
    sup = (REPO / "backends/g1_real/stack_supervisor.py").read_text()
    for unit in ("drive", "drive_motion", "drive_twin"):
        block = sup[sup.index(f'"{unit}": {{') :][:600]
        assert "--keep-external-sonic" in block, unit
    just = (REPO / "just/g1-real.just").read_text().replace("\\\n", " ")
    launches = [ln for ln in just.splitlines() if "drive_server.py" in ln and not ln.lstrip().startswith("#")]
    assert launches and all("--keep-external-sonic" in ln for ln in launches), launches


def test_the_deck_never_offers_to_load_an_external_sonic():
    deck = (REPO / "asena/web/static/g1_agent_deck.html").read_text()
    body = deck[deck.index("function toggleLoad()") :][:600]
    assert re.search(r"sonic_external && !driveSt\.sonic_loaded\) \{ sysLine\(", body)
    assert "START SONIC IN ITS TERMINAL" in deck
