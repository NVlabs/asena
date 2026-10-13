"""The facade's read-only probe endpoint (backends/g1_mujoco/nav_facade.py).

The deck runs on the laptop; the facade's main REP is ipc-only and on the
robot. This second endpoint bridges that WITHOUT exposing a socket that can
move the robot. The property under test is structural: an action absent from
PROBE_OK cannot be reached, whatever the caller sends.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

_SRC = pathlib.Path("backends/g1_mujoco/nav_facade.py")


def _probe_ok() -> frozenset:
    """PROBE_OK read from SOURCE, not by importing.

    nav_facade pulls in robot-side modules (zmq, the planner stack), so
    importing it on a laptop can fail — and a whitelist that can only be checked
    on the robot is one nobody checks. ast also means the test cannot be fooled
    by anything executing at import time.
    """
    tree = ast.parse(_SRC.read_text())
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(getattr(t, "id", None) == "PROBE_OK" for t in node.targets)):
            v = node.value
            # frozenset({...}) is a Call, which literal_eval refuses; unwrap it.
            if isinstance(v, ast.Call) and getattr(v.func, "id", "") == "frozenset":
                v = v.args[0]
            return frozenset(ast.literal_eval(v))
    raise AssertionError("PROBE_OK not found in nav_facade.py")


PROBE_OK = _probe_ok()


def test_probe_allows_only_planning_and_reporting():
    assert PROBE_OK == frozenset({
        "nav_upper_body",   # proposes an upper-body motion, commands nothing
        "nav_gripper",   # proposes one jaw motion as its own card, commands nothing
        "nav_upper_body_pose",   # reads the commanded arm pose
        "set_lane",   # the lane assertion only restricts, and expires
        "nav_plan_goal", "get_state",
        "nav_state", "lidar_floor_status",  # reports session calibration
        # the proposal slot: pixel_proposal reads it; pixel_proposal_respond
        # clears or denies a pending plan — it can STOP a proposal from
        # executing, never start one.
        "pixel_proposal", "pixel_proposal_respond",
        # nudge PROPOSES an atomic micro-motion; nav_campaign
        # PROPOSES a walk — its GO lives on the write port.
        "nudge", "nav_campaign",
        # the ticked equirect — a pure read. listen_result polls the async
        # listen (async so a 15 s recording cannot make HALT unavailable).
        "pano", "listen_result",
        # the raw SLAM grid planes for agent-written skill code (the
        # compute loop: an LLM cannot read a million points, but the
        # numpy in a skill it writes can) — a pure read
        "slam_grid_raw"})


@pytest.mark.parametrize("action", [
    "execute_trajectory", "vln_traj_execute", "move_to", "set_velocity",
    "step", "vln_waypoint_execute", "stop", "reset", "set_episode_pose",
    # nav_tick can plan AND submit, so it is motion however read-only its
    # name looks. nav_state, which only reports, is on the probe.
    "nav_tick",
    # the GO paths and the other writes live on the token-gated write port
    "nav_set_goal", "nav_leg", "nav_campaign_go", "nav_halt", "nav_abandon",
    "reset_map", "lidar_floor_align",
])
def test_every_motion_action_is_refused(action):
    """The list is explicit rather than derived: a new motion action added to
    dispatch must not become reachable here by default."""
    assert action not in PROBE_OK


def test_no_probe_action_names_a_motion_verb():
    """Cheap structural guard against a future rename sneaking one in."""
    for a in PROBE_OK:
        assert not any(v in a for v in ("execute", "move", "step", "velocity",
                                        "reset", "stop"))


def test_the_probe_set_is_a_literal_frozenset():
    """Declared as a frozenset literal so it cannot be widened at runtime, and
    so this test can read it without executing anything."""
    assert isinstance(PROBE_OK, frozenset)
    assert "frozenset({" in _SRC.read_text()


def test_planning_actions_are_present_or_the_probe_is_pointless():
    for a in ("nav_plan_goal", "nudge", "nav_campaign", "pixel_proposal"):
        assert a in PROBE_OK


# --------------------------------------------------------------------------- #
# the deck's own whitelist — the second, independent one
# --------------------------------------------------------------------------- #
def test_the_viewer_forwards_only_probe_actions():
    """Two independent lists on purpose. The facade's is the one that HOLDS,
    because it refuses by name even if this process is bypassed; this one
    exists so a mistake here cannot widen what the deck offers."""
    from capra.web.g1_real_viewer import _PROBE_ACTIONS
    assert _PROBE_ACTIONS <= PROBE_OK, "the deck offers something the facade refuses"
    # exactly what the agent deck sends: the card poll, its DISMISS, and the
    # read-only pose for the BEV overlay
    assert _PROBE_ACTIONS == {"pixel_proposal", "pixel_proposal_respond", "get_state"}


def test_the_viewer_cannot_forward_a_drive_action_to_the_probe():
    from capra.web.g1_real_viewer import _DRIVE_ACTIONS, _NAV_ACTIONS, _PROBE_ACTIONS
    moving = {"move_delta", "move_forward", "turn_by", "set_velocity", "follow_path"}
    # the deck moves the robot only through a card's GO: it relays no raw motion verb at all
    assert not (moving & _DRIVE_ACTIONS)
    assert _DRIVE_ACTIONS == {"ping", "get_state", "stop", "halt", "kill", "estop", "arm",
                              "disarm", "sonic_load", "sonic_unload", "sonic_status",
                              "sonic_start", "sonic_stop", "gripper_release"}
    assert _NAV_ACTIONS == {"nav_leg", "nav_campaign_go", "nav_halt"}
    assert not ((moving | {"arm", "estop"}) & _PROBE_ACTIONS)


def test_the_viewer_relays_the_tokenless_release_and_never_the_jaw_motion_verb():
    """The deck's RELEASE R is the drive's tokenless gripper_release. 'gripper' is a jaw MOTION verb (DRIVE_TOKEN_REQUIRED) and the
    deck attaches the browser's gate token to every drive call — listed, any
    page could command the jaws around the card. Neither list may carry it."""
    from capra.web.g1_real_viewer import _DRIVE_ACTIONS, _PROBE_ACTIONS
    assert "gripper_release" in _DRIVE_ACTIONS
    assert "gripper" not in _DRIVE_ACTIONS
    assert "gripper" not in _PROBE_ACTIONS and "gripper_release" not in _PROBE_ACTIONS
    assert "nav_gripper" not in _PROBE_ACTIONS, "the card is the facade's, raised by the device"
