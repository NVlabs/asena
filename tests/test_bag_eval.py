"""bag_eval: a synthetic bag with a KNOWN story must read back.

The fixture bag is written by the recorder's own Mcap writer and contains
one agent task (its /operator/events rows) with a walk (out 4 m, back 4 m),
one crafted collision (velocity collapse + a close lidar wall), guard
verdicts, a slam map and track. The evaluator must recover: the session's
provenance, exactly ONE incident at the crafted moment, the
locomotion/safety aggregates and the explored area.
"""
from __future__ import annotations

import base64
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "g1"))
from flight_recorder import Mcap  # noqa: E402

from asena.eval.bag.core import run  # noqa: E402
from asena.eval.bag.extractors import DEFAULT  # noqa: E402
from asena.eval.bag.report import markdown, trend_row  # noqa: E402

T0 = 1_700_000_000_000_000_000
S = 1_000_000_000


def _grid(n=200):
    """20 m open floor at 0.1 m — all seen, no walls: geodesic == straight."""
    hits = np.zeros((n, n), np.uint8)
    seen = np.ones((n, n), np.uint8)
    height = np.zeros((n, n), np.uint8)
    base = np.zeros((n, n), np.uint8)
    return hits.tobytes() + seen.tobytes() + height.tobytes() + base.tobytes()


def _wall_sweep(r=0.3, n=400):
    ys = np.linspace(-0.5, 0.5, n)
    pts = np.stack([np.full(n, r), ys, np.zeros(n), np.zeros(n)], 1)
    return base64.b64encode(pts.astype(np.float32).tobytes()).decode()


def _far_sweep(n=200):
    ys = np.linspace(-1, 1, n)
    pts = np.stack([np.full(n, 3.0), ys, np.zeros(n), np.zeros(n)], 1)
    return base64.b64encode(pts.astype(np.float32).tobytes()).decode()


@pytest.fixture
def bag(tmp_path: Path) -> Path:
    p = tmp_path / "deck-19990101-000000.mcap"
    mc = Mcap(p)
    mc.write("/session/meta", "json",
             {"git": {"commit": "cafebabe1", "dirty": False},
              "units": {"facade": True}}, T0)
    ev = [
        (1, {"src": "watchdog", "kind": "task_start", "text": "find X and return"}),
        (2, {"src": "device", "kind": "tool_result", "tool": "pano", "result": "ok"}),
        (33, {"src": "device", "kind": "tool_result", "tool": "goto", "result": "arrived"}),
        (61, {"src": "device", "kind": "tool_result", "tool": "goto", "result": "arrived"}),
        (119, {"src": "watchdog", "kind": "task_verdict", "verdict": "success"}),
    ]
    for seq, (t, m) in enumerate(ev, 1):
        mc.write("/operator/events", "json",
                 {"v": 1, "seq": seq, "t": (T0 + t * S) / S, **m}, T0 + t * S)
    # WALK: out +x 4 m over 0-60 s, back over 60-118 s; a mid-walk collision
    # at t=40: speed 0.4 -> 0.02 in one sample beside a 0.30 m wall.
    for half in range(0, 238):          # drive at 2 Hz, like the real wire
        t = half / 2.0
        frac = t / 60.0 if t <= 60 else (118 - t) / 58.0
        x = 4.0 * max(min(frac, 1.0), 0.0)
        v = 0.02 if t == 40.0 else 0.4
        mc.write("/drive/state", "json",
                 {"status": "ok", "job_active": 5 <= t <= 115,
                  "odom": {"position": [x, 0.0, 0.79], "yaw": 0.0,
                           "velocity": [v, 0, 0]},
                  "last_result": {"status": "done",
                                  "traveled_m": 1.9 + int(t) // 20,
                                  "cross_track_max_m": 0.15}},
                 T0 + int(half * S / 2))
    for t in range(0, 119):
        frac = t / 60.0 if t <= 60 else (118 - t) / 58.0
        x = 4.0 * max(min(frac, 1.0), 0.0)
        mc.write("/slam/pose", "json",
                 {"pos": [x, 0.0, 0.0], "quat_xyzw": [0, 0, 0, 1]},
                 T0 + t * S)
        mc.write("/lidar/points", "json",
                 {"data": _wall_sweep() if 39 <= t <= 41 else _far_sweep()},
                 T0 + t * S)
        mc.write("/nav/plan", "json",
                 {"meta": {"kind": "live", "guard_on": False,
                           "guard": ({"action": "stop"} if t == 40
                                     else {"action": "continue"})}},
                 T0 + t * S)
    mc.write("/slam/map", "json",
             {"meta": {"n": 200, "res": 0.1, "half": 10.0, "planes": 4},
              "encoding": "zlib",
              "data": base64.b64encode(zlib.compress(_grid())).decode()},
             T0 + 115 * S)
    mc.close()
    return p


def test_the_story_reads_back(bag: Path):
    out = run(str(bag), [cls() for cls in DEFAULT])
    m = out["metrics"]
    assert m["session"]["commit"] == "cafebabe1"
    assert m["session"]["units_up"] == ["facade"]
    lo = m["locomotion"]
    assert 7.5 < lo["distance_m"] < 8.5, lo
    assert lo["jobs"].get("done", 0) == 6   # one per traveled_m step
    assert m["safety"]["verdict_frames"] > 100
    assert m["perception"]["explored_m2"] == 400  # the 20 m x 20 m map, all seen
    assert m["slam"]["pose_jumps"] == 0


def test_exactly_the_crafted_collision_is_found(bag: Path):
    out = run(str(bag), [cls() for cls in DEFAULT])
    inc = out["incidents"]
    assert len(inc) == 1, inc
    assert inc[0]["kind"] == "impact_decel"
    assert 38 <= inc[0]["t"] <= 42
    assert inc[0]["n_close"] >= 20


def test_report_and_trend_render(bag: Path):
    out = run(str(bag), [cls() for cls in DEFAULT])
    md = markdown(bag.name, out)
    assert "Incidents: 1" in md and "`cafebabe1`" in md and "## Locomotion" in md
    row = trend_row(bag.name, out)
    assert row["collisions"] == 1 and row["commit"] == "cafebabe1"
    assert 7.5 < row["dist_m"] < 8.5


def test_a_torn_bag_still_evaluates(bag: Path, tmp_path: Path):
    """Recorder deaths are a fact of life: chop the footer AND part of the
    last chunk — the evaluator must produce a report from what remains."""
    torn = tmp_path / "torn.mcap"
    data = bag.read_bytes()
    torn.write_bytes(data[:int(len(data) * 0.8)])
    out = run(str(torn), [cls() for cls in DEFAULT])
    assert out["metrics"]["session"]["commit"] == "cafebabe1"
    assert out["metrics"]["locomotion"]["distance_m"] > 3.0


def test_two_passes_share_one_clock(bag: Path):
    """t0 anchors to the first message of ANY topic — a camera-only second
    pass (incident frames) must agree with the full pass about what
    'ts=40' means, or the extracted frame shows the wrong moment."""
    from asena.eval.bag.reader import stream_messages
    full = next(iter(stream_messages(str(bag), {"/operator/events"})))
    only_drive = next(iter(stream_messages(str(bag), {"/drive/state"})))
    # session/meta is the first record (T0); events start at T0+1s, drive at
    # T0+0s — both passes must report those offsets, not zero.
    assert abs(full[1] - 1.0) < 0.01
    assert abs(only_drive[1] - 0.0) < 0.01


def test_the_bag_page_serves_and_renders_the_report():
    """The report lives ON the bag page: /api/eval serves the
    JSON, /api/evaluate runs the evaluator as a single-flight subprocess,
    and the page renders incidents as CLICK-TO-SEEK rows — the one thing
    the CLI report cannot do."""
    replay = (REPO / "asena/web/bag_replay.py").read_text()
    assert '"/api/eval"' in replay and '"/api/evaluate"' in replay
    assert "subprocess.Popen" in replay
    assert "_EVAL_PROCS" in replay, "evaluate must be single-flight per bag"
    page = (REPO / "asena/web/static/g1_bags.html").read_text()
    assert "evalLoad(" in page
    assert "EVALUATE THIS BAG" in page
    i = page.index("for (const i of inc)")
    assert "seek(i.t)" in page[i:i + 400], "incidents must click-to-seek"
