"""The drive server is the grippers' gateway — every jaw motion is token-gated and refused
unless armed, above the battery floor and not walking; the tokenless release; and every existing
stop tier reaches the jaws (STOP, HALT and the remote X freeze; KILL and the remote Select go limp,
even when the SONIC stop fails)."""

from __future__ import annotations

import importlib
import sys
import threading
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/sonic"))
sys.path.insert(0, str(REPO / "backends/g1_real/grippers"))
pytest.importorskip("zmq")


@pytest.fixture(scope="module")
def ds():
    return importlib.import_module("drive_server")


class FakeLink:
    def __init__(self, side="right", reply=None):
        self.side = side
        self.calls = []
        self.fired = []
        self.seqs = []
        self.stale = False
        self.instance = 4242
        self.reply = reply or {"status": "ok", "state": "GRASPING"}

    def call(self, action, params=None, token=False, timeout_s=0.3):
        self.calls.append((action, dict(params or {}), token))
        return dict(self.reply)

    def submit(self, action, params=None, token=False):
        self.calls.append((action, dict(params or {}), token))

    def fire(self, action, params=None):
        self.fired.append(action)
        self.seqs.append((params or {}).get("seq"))

    def state(self):
        return {
            "side": self.side,
            "state": "HOLDING",
            "width_mm": 36.0,
            "stale": self.stale,
            "instance": self.instance,
        }


class Odom:
    def __init__(self, soc=80):
        self.soc = soc

    def snapshot(self):
        return {
            "fresh": True,
            "yaw": 0.0,
            "velocity": [0.0, 0.0, 0.0],
            "position": [0, 0, 0.7],
            "bms": {"soc": self.soc},
        }


class Sonic:
    def __init__(self, raises=False):
        self.raises, self.sent = raises, []
        self.connected = self.alive = True

    def send(self, msg):
        if self.raises:
            raise RuntimeError("SONIC socket gone")
        self.sent.append(msg)


def _server(ds, link=None):
    s = ds.DriveServer.__new__(ds.DriveServer)
    s._lock = threading.Lock()
    s.job = None
    s.last_result = None
    s.abort_reason = ""
    s._battery_floor = False
    s._floor_check_t = 0.0
    s.allow_motion = True
    s.armed = True
    s.sonic_started = True
    s.anchor_suspect = False
    s.keep_external = True
    s.world = "real"
    s._auth_token = None
    s.last_request_t = time.monotonic()
    s._pl_last = None
    s._path_len = 0.0
    s.anchor_yaw = s.anchor_err = 0.0
    s.odom = Odom()
    s.link = Sonic()
    s.remote = types.SimpleNamespace(seen_data=True)
    s.supervisor = types.SimpleNamespace(loaded=True, init_done=True, press_o=lambda: None)
    s.announce = lambda *a, **k: None
    s.allow_motion = True
    s.grippers = {"right": link or FakeLink()}
    return s


def test_every_jaw_motion_needs_the_token_and_release_does_not(ds):
    assert "gripper" in ds.DRIVE_TOKEN_REQUIRED and "gripper_release" not in ds.DRIVE_TOKEN_REQUIRED
    assert ds.check_drive_auth("gripper", {"verb": "close"}, "secret")["error"] == "auth"
    assert ds.check_drive_auth("gripper", {"verb": "close", "token": "secret"}, "secret") is None
    assert ds.check_drive_auth("gripper_release", {}, "secret") is None


def test_the_drive_forwards_a_jaw_motion_with_the_token_and_only_its_parameters(ds):
    link = FakeLink()
    s = _server(ds, link)
    r = s.handle(
        "gripper",
        {"side": "right", "verb": "close", "hold_nm": 0.4, "expect_width_mm": 40, "rogue": 1},
    )
    assert r["status"] == "ok" and r["queued"] == "close" and r["epoch"] > 0
    assert link.calls == [
        (
            "close",
            {"hold_nm": 0.4, "expect_width_mm": 40, "epoch": r["epoch"], "instance": 4242},
            True,
        )
    ]


@pytest.mark.parametrize(
    "setup, why",
    [
        (lambda s: setattr(s, "armed", False), "not armed"),
        (lambda s: setattr(s, "allow_motion", False), "without --allow-motion"),
        (lambda s: setattr(s, "_battery_floor", True), "battery floor"),
        (lambda s: setattr(s, "job", object()), "the base is moving"),
    ],
)
def test_a_jaw_motion_is_refused_when_the_robot_may_not_move_it(ds, setup, why):
    link = FakeLink()
    s = _server(ds, link)
    setup(s)
    r = s.handle("gripper", {"side": "right", "verb": "close"})
    assert r["status"] == "error" and why in r["message"] and link.calls == []


def test_a_grasp_may_happen_while_an_arm_motion_keeps_its_pose(ds):
    link = FakeLink()
    s = _server(ds, link)
    s.job = ds.UpperBodyJob({"yaw": 0.0}, [[0.0] + [0.0] * 17, [1.0] + [0.0] * 17])
    assert s.handle("gripper", {"side": "right", "verb": "close"})["status"] == "ok"


def test_unknown_verbs_and_sides_are_refused(ds):
    s = _server(ds)
    assert "verb must be one of" in s.handle("gripper", {"verb": "squeeze_hard"})["message"]
    assert "no left gripper" in s.handle("gripper", {"side": "left", "verb": "close"})["message"]
    assert "no left gripper" in s.handle("gripper_release", {"side": "left"})["message"]


def test_release_is_one_tokenless_tap_even_disarmed_or_below_the_floor(ds):
    link = FakeLink(reply={"status": "ok", "state": "RELEASING"})
    s = _server(ds, link)
    s.armed, s._battery_floor = False, True
    r = s.handle("gripper_release", {"side": "right"})
    assert r["status"] == "ok" and link.calls == [] and link.fired == ["release"]
    assert link.seqs == [r["seq"]] and r["seq"] >= 1  # a release invalidates older motions


def test_stop_and_halt_freeze_the_jaws(ds):
    link = FakeLink()
    s = _server(ds, link)
    s.handle("stop", {})
    assert link.fired == ["halt"]
    s.handle("halt", {"source": "deck"})
    assert link.fired == ["halt", "halt"] and s.armed is False


def test_kill_makes_the_jaws_limp_even_when_the_sonic_stop_fails(ds):
    link = FakeLink()
    s = _server(ds, link)
    s.link = Sonic(raises=True)
    with pytest.raises(RuntimeError):
        s._kill("deck")
    assert link.fired == ["halt", "kill"]


def test_the_remote_x_freezes_and_select_goes_limp(ds):
    a, b = FakeLink(), FakeLink()
    s = _server(ds, a)
    s._remote_estop("X")
    assert a.fired == ["halt"]
    s2 = _server(ds, b)
    s2._remote_estop("select")
    assert b.fired == ["halt", "kill"]


def test_the_battery_floor_freezes_the_jaws_once(ds):
    link = FakeLink()
    s = _server(ds, link)
    s.odom = Odom(soc=15)
    s._check_battery_floor(10.0, None)
    s._check_battery_floor(12.0, None)
    assert link.fired == ["halt"] and s._battery_floor


def test_get_state_reports_the_grippers(ds):
    s = _server(ds)
    st = s.handle("get_state", {})
    assert (
        st["grippers"]["right"]["state"] == "HOLDING" and st["grippers"]["right"]["width_mm"] == 36
    )


def test_a_drive_without_grippers_is_unchanged(ds):
    s = _server(ds)
    s.grippers = {}
    s.handle("stop", {})
    assert s.handle("get_state", {})["grippers"] == {}


def test_the_grippers_flag_builds_started_links_and_refuses_unknown_sides(ds):
    with pytest.raises(SystemExit, match="unknown side"):
        ds.gripper_links("right,middle", None)
    links = ds.gripper_links("right", "tok")
    try:
        assert set(links) == {"right"} and links["right"].token == "tok"
        assert links["right"].req_ep.endswith(":5575") and links["right"]._thread.is_alive()
    finally:
        for link in links.values():
            link.close()
    assert ds.gripper_links("", None) == {}


# ---- the supervisor units and the operator CLI


def _units():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "stack_supervisor_adr120", REPO / "backends/g1_real/stack_supervisor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._units()


def test_the_gripper_units_mirror_the_drive_pair():
    u = _units()
    # both sides: the same two units per side, each pair excluding each other
    for side, tele_name, motion_name in (("right", "grippers", "grippers_motion"),
                                         ("left", "grippers_left", "grippers_left_motion")):
        tele, motion = u[tele_name], u[motion_name]
        assert "--allow-motion" not in tele["argv"] and "--allow-motion" in motion["argv"]
        for unit in (tele, motion):
            assert unit["argv"][2].endswith("grippers/gripper_server.py")
            assert unit["argv"][3] == side
            assert "~/.capra/gate_token" in unit["argv"]  # token-gated even when permitted
            assert unit["match"] == f"gripper_server.py {side}"
        assert tele["excludes"] == [motion_name] and motion["excludes"] == [tele_name]
    for name in ("drive", "drive_motion"):
        argv = u[name]["argv"]
        assert argv[argv.index("--grippers") + 1] == "right,left"


def test_the_operator_cli_needs_the_token_file_for_motion(tmp_path):
    import subprocess

    ctl = REPO / "backends/g1_real/grippers/gripper_ctl.py"
    out = subprocess.run(
        [sys.executable, str(ctl), "right", "close", "--token-file", str(tmp_path / "absent")],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert out.returncode == 2 and "cannot read the gate token" in out.stdout
    assert (
        subprocess.run(
            [sys.executable, str(ctl), "--help"], capture_output=True, timeout=20
        ).returncode
        == 0
    )


# ---- ordering across sockets


def test_every_stop_tier_carries_a_new_sequence_and_motions_carry_the_epoch_they_saw(ds):
    link = FakeLink()
    s = _server(ds, link)
    s.handle("gripper", {"verb": "close"})
    s.handle("stop", {})
    s.handle("halt", {})
    s.armed = True
    s.handle("gripper", {"verb": "open"})
    first, second = (c[1]["epoch"] for c in link.calls)
    assert first < link.seqs[0] < link.seqs[1] < second  # one strict order on the Thor's clock


def test_a_halt_landing_between_the_guard_and_the_dispatch_leaves_the_motion_stale(ds):
    """The race Codex reproduced: close authorized, remote X fires, then the close is sent. The
    close carries the epoch it was authorized under; the halt's sequence is newer, so the service
    refuses the close whichever socket arrives first."""
    import gripper_core as gc

    link = FakeLink()
    s = _server(ds, link)
    real_submit = link.submit

    def submit_after_a_halt(action, params=None, token=False):
        s._remote_estop("X")  # lands after the guard, before the send
        real_submit(action, params, token)

    link.submit = submit_after_a_halt
    s.handle("gripper", {"verb": "close"})
    (verb, params, _), seq = link.calls[0], link.seqs[0]
    assert verb == "close" and params["epoch"] < seq
    core = gc.GripperCore("right", allow_motion=True)
    core.request("halt", {"seq": seq}, 0.0)
    r = core.request("close", {"epoch": params["epoch"]}, 0.1)
    assert r["status"] == "refused" and "stale" in r["reason"]


def test_a_home_authorized_before_a_kill_is_refused_after_it(ds):
    import gripper_core as gc

    link = FakeLink()
    s = _server(ds, link)
    s.handle("gripper", {"verb": "home"})
    s._kill("deck")
    core = gc.GripperCore("right", allow_motion=True)
    for seq in link.seqs:
        core.request("kill", {"seq": seq}, 0.0)
    assert core.request("home", link.calls[0][1], 0.1)["status"] == "refused"


def test_disarming_and_the_halt_stamp_are_one_step(ds):
    """Codex: the halt was stamped before the disarm, so a home judged in between took the new
    stamp and survived the halt."""
    link = FakeLink()
    s = _server(ds, link)
    seen = []
    real = s._grip_stamp_locked

    def stamp():
        seen.append(s.armed)
        return real()

    s._grip_stamp_locked = stamp
    s._halt("deck")
    assert seen == [False]  # the stamp is taken already disarmed, inside the same lock
    assert s.handle("gripper", {"verb": "home"})["message"] == "not armed"


def test_a_silent_gripper_service_refuses_motion_at_the_drive(ds):
    link = FakeLink()
    link.stale = True
    s = _server(ds, link)
    r = s.handle("gripper", {"verb": "close"})
    assert r["status"] == "error" and "not answering" in r["message"] and link.calls == []


def test_a_restarted_drive_can_still_command_a_service_that_remembers_old_stops(ds):
    """Codex: a counter restarting at 0 was refused as stale until enough new stops."""
    import gripper_core as gc

    core = gc.GripperCore("right", allow_motion=True)
    old, new = FakeLink(), FakeLink()
    before = _server(ds, old)
    before._halt("deck")
    for seq in old.seqs:
        core.request("halt", {"seq": seq}, 0.0)
    after = _server(ds, new)  # a new drive process: its own stamps, the same clock
    after.handle("gripper", {"verb": "home"})
    params = dict(new.calls[0][1], instance=core.instance)
    assert core.request("home", params, 0.1)["status"] == "ok"
