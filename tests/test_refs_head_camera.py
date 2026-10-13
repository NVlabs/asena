"""The agent's head-camera text: the refs tell the agent what the head camera is, what it may
measure, and that pointing and the jaw drawings refuse without a calibration — and they
give away nothing the platform serves (no camera pose numbers, no withheld tool names)."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REFS = REPO / "refs"


def _t(name: str) -> str:
    return (REFS / name).read_text()


def test_brief_lists_walk_head_look_point_to_3d_and_the_uncalibrated_rule():
    b = _t("brief_coding_agent.md")
    tools = b[b.index("**A few tools.**") : b.index("## Your model of the world")]
    for name in ("`walk(", "`head_look`", "`point_to_3d`", "grasp=", "`observe`", "`halt`"):
        assert name in tools, name
    assert "That is the whole list" in tools
    # D13, in the brief itself: pointing and the drawings refuse, the picture still works
    assert "calibration" in tools and "refuse" in tools and "picture itself still works" in tools
    # the routing line and the habit exception
    assert "a grasp needs `robot.md`, `frames.md` and `sensors.md`" in b
    assert "within your reach" in b and "`point_to_3d`" in b


def test_frames_rule_admits_torso_points_and_full_frame_head_pixels():
    f = _t("frames.md")
    rule = f[f.index("## The one rule") : f.index("## The map frame, precisely")]
    assert "MAP frame" in rule and "TORSO frame" in rule and "point_to_3d" in rule
    assert "## Head-camera pixels and points" in f
    head = f[f.index("## Head-camera pixels and points") : f.index("## The 360 camera")]
    assert "full-frame camera pixels" in head and "torso_link" in head
    assert 'solve_hands(frame="torso", anchor="grip")' in head
    assert "scene boxes only" in head and "moved" in head
    # panorama pointing (0..1) and head pixels (0..1279) are told apart
    assert "PANORAMA" in f and "0..1279" in f


def test_safety_depth_rule_has_the_point_to_3d_exception_and_keeps_carpet():
    s = _t("safety.md")
    i = s.index("Stereo/mono depth is unreliable")
    rule = s[i : i + 700]
    assert "carpet" in rule and "point_to_3d" in rule and "MIXED" in rule
    assert "within the grasp budget" in rule
    refusals = s[s.index("## When a tool refuses you") :]
    assert "not calibrated" in refusals and "moved since the frame" in refusals
    assert "names two pictures" in refusals


def test_sensors_forbids_self_derived_head_camera_geometry():
    s = _t("sensors.md")
    sec = s[s.index("## The head camera") : s.index("## Your ears")]
    assert "On demand" in sec and "1280×800" in sec and "not undistorted" in sec
    flat = " ".join(sec.split())  # the refs wrap at 80 columns
    assert "Never derive the pose of the camera yourself" in flat
    assert "refuse by name, and the picture still works" in flat
    assert "MIXED" in sec and "Robot.raw_oak_calib()" in sec and "raw_oak_depth" in sec
    assert "calibrated head camera measures too" in " ".join(s.split())


def test_robot_md_routes_a_seen_target_through_the_torso_frame_and_names_no_pose():
    r = _t("robot.md")
    assert "**A target that you SAW.**" in r
    bullet = r[r.index("**A target that you SAW") : r.index("**z is the height above the real floor**")]
    assert 'solve_hands(frame="torso",' in bullet and "grasp={" in bullet
    assert 'gripper="proposal"' in bullet and 'gripper="now"' in bullet
    sensors = r[r.index("## Where your sensors sit on you") :]
    assert "The head camera" in sensors and "raw_oak_calib" in sensors


def test_codex_discipline_lists_the_head_tools():
    src = (REPO / "scripts/coding_agent/run_agent_codex.py").read_text()
    m = re.search(r"Call the device tools \(([^)]*)\)", src)
    assert m, "the tool discipline line"
    names = {n.strip() for n in m.group(1).replace("\n", " ").split(",")}
    assert {"head_look", "point_to_3d", "walk", "upper_body"} <= names


def test_refs_publish_no_head_camera_pose_numbers():
    """The camera's pose relative to the torso comes from the installed calibration, served by
    /raw/oak_calib — never from the refs, where a stale number would outlive a remount."""
    text = "\n".join(p.read_text() for p in REFS.rglob("*.md"))
    for needle in ("d435_prior", "0.430", "47.6", "D435_BODY_TO_OPTICAL", "T_torso_cam"):
        assert needle not in text, needle


def test_index_routes_the_head_camera():
    ix = _t("INDEX.md")
    assert "the head camera" in ix and "pointing in the head camera" in ix
