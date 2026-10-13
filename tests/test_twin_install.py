"""The physics twin's sim side installs on the Thor, inside the mirror,
motion-free, at the pin; the controller stays human-launched."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECIPE = (REPO / "just/g1-real.just").read_text()
WORKER = (REPO / "scripts/g1/twin_install.sh").read_text()
INSTALLER = (REPO / "scripts/install_gear_sonic.sh").read_text()


def _denylist() -> re.Pattern:
    m = re.search(r'^thor_denylist := "(.*)"$', RECIPE, re.M)
    assert m, "the just-thor denylist moved"
    return re.compile(m.group(1).replace("\\\\", "\\"), re.I)


def test_worker_pins_the_adr017_commit():
    pin = re.search(r'^PIN_SHA="([0-9a-f]{40})"', INSTALLER, re.M).group(1)
    assert f"PIN_SHA={pin}" in WORKER


def test_worker_is_motion_free_by_the_thor_denylist():
    assert not _denylist().search(WORKER), "the sim-side install must pass `just thor-sh`"
    assert _denylist().search(INSTALLER), "the full installer names the binary and is refused"
    assert "TensorRT" not in WORKER and "cmake" not in WORKER, "no binary build on the sim side"


def test_worker_installs_inside_the_mirror_at_the_canonical_path():
    # the mirror root defaults to the repo the worker sits in (it is copied into
    # {{groot_root}}/scripts/g1/), so no Thor path is spelled in the script
    here = '$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)'
    assert f'CAPRA_ROOT="${{CAPRA_ROOT:-{here}}}"' in WORKER
    assert 'DEST="$CAPRA_ROOT/backends/gear_sonic/GR00T-WholeBodyControl"' in WORKER
    assert 'groot_twin_root := groot_root + "/backends/gear_sonic/GR00T-WholeBodyControl"' in RECIPE
    assert 'groot_root := env_var_or_default("CAPRA_ROOT", capra_home + "/Capra")' in RECIPE
    assert 'capra_home := env_var_or_default("CAPRA_HOME", "/home/unitree/capra")' in RECIPE
    assert "No --delete by design" in (REPO / "scripts/g1_real_sync.sh").read_text()


def test_worker_stages_are_clone_simvenv_verify_only():
    assert "STAGES=(clone simvenv verify)" in WORKER
    assert "download_from_hf" not in WORKER, "the twin uses the robot's deployed models"
    assert 'lfs pull --exclude="motionbricks/out/**"' in WORKER


def test_recipe_runs_detached_and_copies_only_the_worker():
    i = RECIPE.index('groot-twin-install stages="clone simvenv verify":')
    body = RECIPE[i : RECIPE.index("\n\n", i)]
    assert "tmux new -d -s twin-install" in body
    assert "scripts/g1/twin_install.sh {{groot_host}}:{{groot_root}}/scripts/g1/" in body
    assert "groot-sync-scripts" not in body, "one file travels, not the working tree"
    assert "groot-twin-install-log" in RECIPE and "groot-twin-status" in RECIPE


# --- the twin's units, world and wrapper -----------------------

import importlib.util  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import types  # noqa: E402


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _units():
    sup = _load("backends/g1_real/stack_supervisor.py", "stack_supervisor_adr113")
    return sup, sup.Supervisor(log_dir=REPO / ".pytest_cache" / "adr113-sup").units


def test_twin_units_bind_loopback_on_their_own_ports_beside_the_real_drive():
    sup, u = _units()
    sl, dt = u["sim_loop"], u["drive_twin"]
    assert sl["argv"][0].endswith("/.venv_sim/bin/python") and sl["argv"][2].endswith(
        "sonic/sim_loop.py"
    )
    assert "--robot-scene" in sl["argv"] and sup.TWIN_SCENE.endswith("capra_twin_box.xml")
    assert sl["argv"][sl["argv"].index("--twin-sonic-port") + 1] == "5656"
    assert sl["cwd"] == str(sup.GEAR) and "gear_sonic/GR00T-WholeBodyControl" in str(sup.GEAR)
    for flag in ("--profile", "twin", "--iface", "lo", "--allow-motion", "--keep-external-sonic"):
        assert flag in dt["argv"]
    a = dt["argv"]
    assert a[a.index("--iface") + 1] == "lo"
    # ports of its own: the real drive keeps 5562/5556/5557/5573
    assert a[a.index("--port") + 1] == "5662"
    assert a[a.index("--sonic-port") + 1] == "5656"
    assert a[a.index("--sonic-state-port") + 1] == "5657"
    assert a[a.index("--body-port") + 1] == "5673"
    for real in ("drive", "drive_motion"):
        assert "--port" not in u[real]["argv"], "the real drive keeps its default ports"
        assert not ({"drive_twin", "sim_loop"} & set(u[real]["excludes"])), (
            "both worlds live at once"
        )
        assert u[real]["match_not"] == "--profile twin"
    assert dt["match_extra"] == "--profile twin" and "excludes" not in dt
    assert "deck_twin" not in u and "excludes" not in u["deck"]
    for name, unit in u.items():
        for o in unit.get("excludes", []):
            assert o in u, f"{name} excludes unknown unit {o}"


def test_external_pid_tells_the_twin_drive_from_the_real_one(monkeypatch):
    sup, _ = _units()
    s = sup.Supervisor(log_dir=REPO / ".pytest_cache" / "adr113-sup")
    line = (
        "4242 /py -u /x/sonic/drive_server.py --wire legacy --keep-external-sonic "
        "--allow-motion --profile twin --iface lo\n"
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=line, returncode=0)
    )
    assert s._external_pid("drive_twin") == 4242
    assert s._external_pid("drive_motion") is None, "match_not keeps the twin out of the real unit"
    assert s._external_pid("drive") is None


def test_twin_guard_refuses_only_a_real_interface_sonic_on_the_twin_port(tmp_path):
    src = (REPO / "backends/g1_real/sonic/sim_loop.py").read_text()
    assert 'wbc["INTERFACE"] = "lo"' in src
    assert "sys.exit(2)" in src and "wrong_world_sonic(args.twin_sonic_port)" in src
    drv = (REPO / "backends/g1_real/sonic/drive_server.py").read_text()
    assert "twin = self._twin_cross_wiring()" in drv and 'if self.profile_world != "twin"' in drv
    assert drv.index("def _twin_cross_wiring") < drv.index("def _guard_motion")
    tg = _load("backends/g1_real/sonic/twin_guard.py", "twin_guard_adr114")
    pat = str(tmp_path / "[0-9]*/cmdline")

    def proc(pid: int, *argv: str) -> None:
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")

    proc(100, "/usr/bin/python3", "-u", "stack_supervisor.py")
    assert tg.wrong_world_sonic(5656, pat) is None
    # the REAL SONIC on the real port beside the twin: fine, that is the concurrent mode
    proc(200, "/d/g1_deploy_onnx_ref", "enP2p1s0", "m.onnx", "--zmq-port", "5556")
    assert tg.wrong_world_sonic(5656, pat) is None
    assert tg.real_sonic_running(pat) == "200 enP2p1s0"
    # the sim SONIC on the twin's port: fine
    proc(300, "/d/g1_deploy_onnx_ref", "lo", "m.onnx", "--zmq-port", "5656", "--disable-crc-check")
    assert tg.wrong_world_sonic(5656, pat) is None
    # a real-interface SONIC pointed at the twin's port: the one thing refused
    proc(400, "/d/g1_deploy_onnx_ref", "enP2p1s0", "m.onnx", "--zmq-port=5656")
    assert tg.wrong_world_sonic(5656, pat) == "400 enP2p1s0"
    # no --zmq-port means the binary's default 5556
    procs = {p["pid"]: p for p in tg.sonic_processes(pat)}
    assert procs["200"]["zmq_port"] == 5556 and procs["400"]["zmq_port"] == 5656


def test_twin_profile_is_the_real_tunables_tagged_twin():
    real = json.loads((REPO / "backends/g1_real/sonic/profiles/real.json").read_text())
    twin = json.loads((REPO / "backends/g1_real/sonic/profiles/twin.json").read_text())
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}  # noqa: E731
    assert strip(twin) == strip(real), (
        "the controller is the real one; tunables differ only when measured"
    )
    assert twin["_world"] == "twin" and twin["SEND_UPPER_BODY"] is True


def test_twin_scene_puts_a_free_carton_on_the_bag_table():
    import xml.etree.ElementTree as ET

    sc = _load("scripts/g1/twin_box_scene.py", "twin_box_scene_adr113")
    xml = sc.render_xml(
        sc.TABLE_CENTER,
        sc.TABLE_SIZE,
        sc.CARTON_CENTER,
        sc.CARTON_SIZE,
        sc.CARTON_MASS_KG,
        sc.CARTON_FRICTION,
    )
    root = ET.fromstring(xml)
    assert root.find("include").get("file") == "scene_43dof.xml"
    # the pool: the carton is free_0, the table static_0; the rest parked
    body = root.find("worldbody/body[@name='free_0']")
    assert body is not None and body.find("freejoint") is not None
    geom = body.find("geom")
    assert geom.get("mass") == "1" and geom.get("contype") == "1"
    table = root.find("worldbody/body[@name='static_0']")
    assert table is not None and table.get("mocap") == "true"
    tgeom = table.find("geom")
    assert tgeom.get("contype") == "2" and tgeom.get("conaffinity") == "1"
    assert len(root.findall("worldbody/body[@mocap='true']")) == sc.N_STATIC
    assert len(root.findall("worldbody/body/freejoint")) == sc.N_FREE
    # geometry: the carton rests 1 cm above the table top, inside its footprint, upright
    table_top = sc.TABLE_CENTER[2] + sc.TABLE_SIZE[2] / 2
    assert abs((sc.CARTON_CENTER[2] - sc.CARTON_SIZE[2] / 2) - (table_top + 0.01)) < 1e-9
    assert (
        abs(sc.CARTON_CENTER[0] - sc.TABLE_CENTER[0]) + sc.CARTON_SIZE[0] / 2
        <= sc.TABLE_SIZE[0] / 2
    )
    assert sc.CARTON_SIZE == (0.14, 0.27, 0.67), "upright, the 0.27 m face toward the robot"
    assert abs(table_top - 0.8055) < 1e-9 and table_top == sc.TABLE_TOP, "the bag's table"


def test_twin_recipes_run_beside_the_real_world_and_keep_sonic_human():
    i = RECIPE.index("groot-twin-up:")
    body = RECIPE[i : RECIPE.index("\n\n", i)]
    assert "start sim_loop drive_twin" in body and "stop drive_motion" not in body
    assert "--zmq-port 5656 --zmq-out-port 5657" in body and "sonic_load" not in body
    assert "just groot-twin-arm" in body and "groot-twin-ctl drop" in body
    i = RECIPE.index('groot-twin-arm *args="":')
    arm = RECIPE[i : RECIPE.index("\n\n", i)]
    assert "drive_ctl.py arm --drive tcp://127.0.0.1:5662" in arm
    assert (
        "groot-twin-down:" in RECIPE and "groot-twin-scene" in RECIPE and "groot-twin-set" in RECIPE
    )


def test_drive_predecessor_cleanup_is_scoped_to_its_own_world(monkeypatch):
    """Two drives on one Thor: a drive kills only a stale instance holding ITS REP
    port. Without that, the real and the twin drive kill each other at every start."""
    import os
    import subprocess
    import sys
    import types

    sys.path.insert(0, str(REPO / "backends/g1_real/sonic"))
    import importlib

    ds = importlib.import_module("drive_server")
    assert ds._argv_port("py drive_server.py --wire legacy") == 5562
    assert ds._argv_port("py drive_server.py --profile twin --port 5662") == 5662
    assert ds._argv_port("py drive_server.py --port=5700") == 5700
    lines = (
        "111 /usr/bin/python3 -u /x/sonic/drive_server.py --wire legacy --allow-motion\n"
        "222 /usr/bin/python3 -u /x/sonic/drive_server.py --profile twin --port 5662\n"
        "333 /d/target/release/g1_deploy_onnx_ref lo m.onnx --zmq-port 5656\n"
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=lines, returncode=0)
    )
    killed: list = []

    def fake_kill(pid, sig):
        if sig == 0:
            raise ProcessLookupError  # "gone" right after the first signal
        killed.append((pid, sig))

    monkeypatch.setattr(os, "kill", fake_kill)
    monkeypatch.setattr(ds.time, "sleep", lambda *_: None)
    ds.cleanup_predecessors(keep_external_sonic=True, port=5562)
    assert [p for p, _ in killed] == [111], (
        "only the stale REAL drive; the twin and SONIC are left alone"
    )
    killed.clear()
    ds.cleanup_predecessors(keep_external_sonic=True, port=5662)
    assert [p for p, _ in killed] == [222], "the twin drive cleans only its own predecessor"
