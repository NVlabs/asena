"""observe() — one look in one call: pose, per-sector ranges, a contact sheet of levelled
views and a top-down of the scan, files into the agent's scratch."""

from __future__ import annotations

import io
import time

import numpy as np
import pytest

pytest.importorskip("PIL")
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from asena.device.config import DeviceConfig  # noqa: E402
from asena.device.server import build_toolbox, tool_names  # noqa: E402
from asena.device.tools import Toolbox  # noqa: E402


class FakeTap:
    """A wall 2 m ahead-right, a person-height post 1.5 m to the left, floor everywhere."""

    def __init__(self, pano_jpeg: bytes | None):
        self.t0 = time.time()
        self.pano = pano_jpeg
        self.calls = 0

    def latest(self, topic):
        if topic == "rgb360":
            return ({"t": self.t0}, self.pano, time.time()) if self.pano else None
        if topic == "slam_scan":
            self.calls += 1
            rng = np.random.default_rng(self.calls)
            # the wire is the RAW map frame, as the bridge publishes it (y RIGHT, z DOWN — the
            # goto frame): the floor 1.23 m below the lidar's start height
            floor = np.column_stack(
                [rng.uniform(-6, 6, 3000), rng.uniform(-6, 6, 3000), np.full(3000, 1.23)]
            )
            # a wall at x=2, y in [0.5, 1.5] (to the RIGHT), from the floor to 1.8 m up
            wall = np.column_stack(
                [np.full(400, 2.0), rng.uniform(0.5, 1.5, 400), rng.uniform(-0.6, 1.2, 400)]
            )
            # a post 1.5 m to the LEFT
            post = np.column_stack(
                [rng.uniform(-0.1, 0.1, 200), np.full(200, -1.5), rng.uniform(-0.6, 1.2, 200)]
            )
            pts = np.concatenate([floor, wall, post]).astype("<f4")
            return ({"t": self.t0 + self.calls}, pts.tobytes(), time.time())
        return None


def _pano():
    from PIL import Image

    im = Image.new("RGB", (2880, 1440), (120, 140, 160))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=60)
    return b.getvalue()


def _box(tmp_path, pano=True):
    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    box.probe = FakeEndpoint(
        {
            "get_state": {
                "status": "ok",
                "map_pose": {"position": [1.0, 0.5], "heading_deg": 0.0},
                "soc": 77,
            }
        }
    )
    box.tap = FakeTap(_pano() if pano else None)
    box.agent_scratch_root = str(tmp_path)
    attached = []
    box._attach = lambda data, label, fmt="jpeg": attached.append((label, fmt, len(data)))
    return box, attached


def test_observe_is_a_lane_tool_of_the_rawnav_arm():
    assert "observe" in tool_names(build_toolbox(DeviceConfig(events_pub="", toolset="raw")))
    # a lane tool: a box that serves no lanes does not list it
    bare = Toolbox(FakeEndpoint(), FakeEndpoint(), FakeEvents())
    assert "observe" not in tool_names(bare)
    with pytest.raises(ValueError, match="raw"):
        build_toolbox(DeviceConfig(events_pub="", toolset="full"))


@pytest.mark.asyncio
async def test_observe_reports_sectors_views_topdown_and_saves_files(tmp_path):
    box, attached = _box(tmp_path)
    out = await box.observe(views=4, still_s=0.25, save_dir="task-x/look1")
    assert out.startswith("observe @ map (1.00, 0.50) hdg 0.0° · soc=77%")
    # the wall stands 1 m ahead of the robot (x=2 vs x0=1), to its RIGHT in the goto frame
    assert "nearest obstacle per 30° sector" in out
    assert "ahead" in out and "right" in out
    line = [ln for ln in out.splitlines() if ln.startswith("nearest")][0]
    right = [
        seg
        for seg in line.split(" · ")
        if seg.startswith("30° right") or seg.startswith("60° right")
    ]
    assert any(float(seg.split()[-1]) < 1.6 for seg in right), line
    # ...and NOTHING on the left within 1.6 m but the post (the old code mirrored the wall there)
    left = [
        seg
        for seg in line.split(" · ")
        if "left" in seg and seg.split()[-1] != ">8" and float(seg.split()[-1]) < 1.6
    ]
    assert all(seg.startswith("90° left") for seg in left), line
    assert "floor at z_down 1.23" in out
    assert "free straight ahead" in out
    labels = [a[0] for a in attached]
    assert labels == ["observe_views", "observe_topdown"]
    d = tmp_path / "task-x" / "look1"
    assert (
        (d / "sheet.jpg").exists() and (d / "topdown.png").exists() and (d / "points.npz").exists()
    )
    assert len(list((d / "views").glob("*.jpg"))) == 4
    z = np.load(d / "points.npz")
    assert z["xyz_map"].shape[1] == 3 and z["pose"].tolist() == [1.0, 0.5, 0.0]


@pytest.mark.asyncio
async def test_observe_refuses_paths_outside_the_scratch_and_survives_no_camera(tmp_path):
    box, attached = _box(tmp_path, pano=False)
    out = await box.observe(views=4, still_s=0.1, save_dir="/etc")
    assert out.startswith("ERROR: save_dir must be inside your scratch")
    out = await box.observe(views=4, still_s=0.1)
    assert "views: no camera frame" in out and [a[0] for a in attached] == ["observe_topdown"]


@pytest.mark.asyncio
async def test_observe_never_follows_a_planted_symlink_out_of_the_scratch(tmp_path):
    """The agent owns its scratch; the device server runs as the operator. A link planted where
    observe writes must be refused, not followed."""
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    secret = outside / "gate_token"
    secret.write_text("TOKEN")
    elsewhere = outside / "views_elsewhere"
    elsewhere.mkdir()
    scratch = tmp_path / "scratch"
    look = scratch / "task-y" / "look"
    look.mkdir(parents=True)
    (look / "topdown.png").symlink_to(secret)
    (look / "points.npz").symlink_to(secret)
    (look / "views").symlink_to(elsewhere)
    box, attached = _box(scratch)
    out = await box.observe(views=2, still_s=0.2, save_dir="task-y/look")
    assert secret.read_text() == "TOKEN", "the link target was written through"
    assert not list(elsewhere.iterdir()), "the views directory link was followed"
    assert "not written" in out and "views failed" in out
    assert (look / "sheet.jpg").exists() is False
    # a plain directory beside it still receives everything
    out = await box.observe(views=2, still_s=0.2, save_dir="task-y/look2")
    d = look.parent / "look2"
    assert (d / "topdown.png").exists() and (d / "points.npz").exists()
    assert len(list((d / "views").glob("*.jpg"))) == 2
