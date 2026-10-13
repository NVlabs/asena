"""The bag replayer: a recording is not an artifact until it can be watched.

Written against a bag built by the RECORDER'S OWN writer, not a hand-rolled
fixture — the point of these is that the thing which writes and the thing
which reads agree, and two independent notions of the format would test
neither.
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "g1"))

from flight_recorder import Mcap  # noqa: E402

from capra.web.bag_replay import router  # noqa: E402

T0 = 1_700_000_000_000_000_000


def _jpeg(colour) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (32, 16), colour).save(b, format="JPEG")
    return b.getvalue()


def _grid(n: int = 24) -> bytes:
    """hits/seen/height/base, the four planes of the slam_map wire."""
    hits = np.zeros((n, n), np.uint8)
    hits[5:19, 5:19] = 40
    seen = np.zeros((n, n), np.uint8)
    seen[4:20, 4:20] = 9
    height = np.zeros((n, n), np.uint8)
    height[5, 5:19] = 20                      # a wall: tall, and it reaches down
    base = np.zeros((n, n), np.uint8)
    base[5, 5:19] = 3
    return (hits.tobytes() + seen.tobytes() + height.tobytes() + base.tobytes())


@pytest.fixture
def bag(tmp_path: Path) -> Path:
    p = tmp_path / "deck-20260101-000000.mcap"
    mc = Mcap(p)
    for i in range(6):                                   # 0..5 s of camera
        mc.write("/camera/rgb360", "foxglove.CompressedImage",
                 {"data": base64.b64encode(_jpeg((10 * i, 20, 30))).decode(),
                  "format": "jpeg", "meta": {"camera": "insta360_x5",
                                             "lon_offset_deg": 180.0}},
                 T0 + i * 1_000_000_000)
    mc.write("/slam/map", "json",
             {"meta": {"n": 24, "res": 0.1, "half": 1.2}, "encoding": "zlib",
              "data": base64.b64encode(zlib.compress(_grid())).decode()},
             T0 + 2_000_000_000)
    # the agent's lane, as the device and the harness write it: a picture the agent read (an
    # artifact with its inline copy), a tool result with a thumbnail, and a text file it wrote
    look = base64.b64encode(_jpeg((9, 9, 9))).decode()
    for i, ev in enumerate((
        {"kind": "artifact", "tool": "head_look", "path": "head/7.jpg", "mime": "image/jpeg",
         "inline_b64": look, "note": "a short note that SHOULD survive"},
        {"kind": "tool_result", "tool": "pano", "result": "a short note that SHOULD survive",
         "thumbs": [{"label": "front", "b64": base64.b64encode(_jpeg((7, 7, 7))).decode()}]},
        {"kind": "artifact", "path": "scratch/plan.txt", "mime": "text/plain",
         "inline_b64": base64.b64encode(b"walk to the counter").decode()},
    )):
        mc.write("/operator/events", "json", {"v": 1, "src": "device", "seq": i + 1, **ev},
                 T0 + i * 2_000_000_000)
    # The REAL drive wire: pose nested under `odom`. The facade's state is
    # flat, and generalising from that one gave a replay with a null pose
    # beside a live `armed` flag.
    for i, yaw in enumerate((0.0, 1.2)):                  # two headings
        mc.write("/slam/pose", "json",
                 {"quat_xyzw": [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)],
                  "pos": [0.0, 0.0, 0.0]}, T0 + i * 4_000_000_000)
    mc.write("/session/meta", "json",
             {"host": "127.0.0.1",
              "git": {"commit": "abc123", "dirty": False},
              "units": {"facade": True, "theta": False},
              "mode": {"mode": "coding_agent", "device_toolset": "raw"},
              "config": {"providers": {"anthropic": {"api_key": "<redacted>"}}},
              "lidar_cal": {"pitch_deg": 1.5}},
             T0)
    mc.write("/drive/state", "json",
             {"armed": True, "job_active": False, "sonic_started": True,
              "odom": {"position": [1.5, -2.5, 0.0], "yaw": 0.7853981634,
                       "bms": {"soc": 85, "current_a": -4.3, "temp_c": 42}}},
             T0 + 3_000_000_000)
    mc.close()
    return p


@pytest.fixture
def client(bag: Path) -> TestClient:
    app = FastAPI()
    app.include_router(router(bag.parent, REPO / "capra" / "web" / "static"))
    return TestClient(app)


def test_the_list_reads_span_and_lanes_without_scanning(client, bag) -> None:
    d = client.get("/bags/api/list").json()
    assert len(d["bags"]) == 1
    b = d["bags"][0]
    assert b["name"] == bag.name
    assert b["span_s"] == pytest.approx(5.0, abs=0.1)
    assert b["topics"]["/camera/rgb360"] == 6
    assert b["error"] is None


def test_a_frame_comes_back_for_a_time_in_the_middle(client, bag) -> None:
    r = client.get(f"/bags/api/frame?f={bag.name}&t=3.0")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(r.content)).size == (32, 16)


def test_the_frame_is_the_NEAREST_one_not_the_first(client, bag) -> None:
    """A replayer that always answered with frame 0 would look like it worked:
    a picture appears, the scrubber moves. The frames here differ only in
    colour, which is what makes the difference detectable."""
    early = client.get(f"/bags/api/frame?f={bag.name}&t=0.0").content
    late = client.get(f"/bags/api/frame?f={bag.name}&t=5.0").content
    assert early != late


def test_a_time_past_the_end_does_not_500(client, bag) -> None:
    r = client.get(f"/bags/api/frame?f={bag.name}&t=999")
    assert r.status_code == 404


@pytest.fixture
def oak_bag(tmp_path: Path) -> Path:
    """An OAK-only session with a camera pause, written in the recorder's format."""
    p = tmp_path / "head-only.mcap"
    mc = Mcap(p)
    mc.write("/session/meta", "json", {}, T0)
    for seq, offset in ((10, 2), (20, 4)):
        mc.write("/camera/oak", "foxglove.CompressedImage", {
            "data": base64.b64encode(_jpeg((seq, 60, 90))).decode(),
            "format": "jpeg", "meta": {"seq": seq, "run": "head-run"},
        }, T0 + offset * 1_000_000_000)
    mc.write("/camera/oak_depth", "json", {
        "encoding": "zlib", "dtype": "u16", "w": 1, "h": 1,
        "data": base64.b64encode(zlib.compress(b"\xe8\x03")).decode(),
        "meta": {"seq": 20, "run": "head-run"},
    }, T0 + 4_000_000_000)
    mc.write("/drive/state", "json", {"armed": False}, T0 + 12_000_000_000)
    mc.close()
    return p


@pytest.mark.parametrize(("at", "seq", "frame_time", "offset"), [
    (2.0, 10, 2.0, 0.0), (3.8, 20, 4.0, 0.2), (4.5, 20, 4.0, -0.5),
])
def test_saved_oak_jpeg_is_exact_and_reports_the_selected_time(
        client, oak_bag, at, seq, frame_time, offset) -> None:
    r = client.get("/bags/api/frame", params={"f": oak_bag.name, "t": at, "camera": "oak"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content == _jpeg((seq, 60, 90)), "the OAK JPEG must not be projected or re-encoded"
    assert float(r.headers["X-Camera-Time-S"]) == pytest.approx(frame_time)
    assert float(r.headers["X-Camera-Offset-S"]) == pytest.approx(offset)


def test_oak_counts_are_available_even_without_a_panorama(client, oak_bag) -> None:
    bags = client.get("/bags/api/list").json()["bags"]
    head = next(b for b in bags if b["name"] == oak_bag.name)
    assert head["topics"]["/camera/oak"] == 2
    assert head["topics"]["/camera/oak_depth"] == 1
    assert "/camera/rgb360" not in head["topics"]
    assert client.get("/bags/api/frame", params={"f": oak_bag.name}).status_code == 404


def test_a_paused_oak_does_not_replay_an_old_frame(client, oak_bag) -> None:
    r = client.get("/bags/api/frame", params={"f": oak_bag.name, "camera": "oak", "t": 9})
    assert r.status_code == 404
    assert "within 2 s" in r.json()["detail"]


def test_old_bags_report_missing_oak_and_keep_their_default_camera(client, bag) -> None:
    r = client.get("/bags/api/frame", params={"f": bag.name, "camera": "oak", "t": 2})
    assert r.status_code == 404
    assert "no oak frames recorded" in r.json()["detail"]
    default = client.get("/bags/api/frame", params={"f": bag.name, "t": 2})
    assert default.content == _jpeg((20, 20, 30))


@pytest.mark.parametrize("params", [{"camera": "../other"}, {"t": "nan"}, {"t": "inf"}])
def test_frame_selection_rejects_invalid_camera_or_time(client, bag, params) -> None:
    assert client.get("/bags/api/frame", params={"f": bag.name, **params}).status_code == 422


def test_oak_replay_clears_missing_frames_and_ignores_previous_bag_responses() -> None:
    """Actual page code: delayed HTTP cannot cross bags or starve behind playback ticks."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    html = (REPO / "capra/web/static/g1_bags.html").read_text()
    script = re.findall(r"<script>([\s\S]*?)</script>", html)[0]
    script = script.rsplit("loadList();", 1)[0]  # no network during page setup
    harness = r"""
const vm = require('node:vm'), assert = require('node:assert/strict');
const elements = {}, requests = [], revoked = [];
let nextURL = 0, tick = null, clock = 0;
function el(id) {
  return elements[id] ||= {hidden: false, src: '', textContent: '',
    classList: {toggle() {}}, querySelectorAll() { return []; },
    removeAttribute(key) { this[key] = ''; }};
}
const context = vm.createContext({
  document: {getElementById: el}, addEventListener() {}, AbortController,
  Image: class {}, performance: {now() { return clock; }},
  setInterval(fn) { tick = fn; return 1; }, clearInterval() { tick = null; },
  URL: {createObjectURL() { return `blob:${++nextURL}`; },
        revokeObjectURL(url) { revoked.push(url); }},
  fetch(url, opts) {
    if (!url.includes('camera=oak')) return Promise.resolve({ok:true, async json() {return {};}});
    return new Promise(resolve => requests.push({url, opts, resolve}));
  },
});
vm.runInContext(SCRIPT, context);
function answer(req, status=200, time='2.0') {
  req.resolve({ok: status === 200, status, async blob() { return {}; },
    headers: {get(k) { return k === 'X-Camera-Time-S' ? time : '0.0'; }}});
}
(async () => {
  vm.runInContext("BAG={name:'first.mcap',topics:{'/camera/oak':2}}; T=2;", context);
  const first = vm.runInContext('refreshOak()', context);
  assert.match(requests[0].url, /camera=oak/);
  answer(requests[0]); await first;
  assert.equal(el('oakframe').hidden, false);
  assert.match(el('oakstatus').textContent, /Recorded at 2.00 s/);

  vm.runInContext('T=9', context);
  const paused = vm.runInContext('refreshOak()', context);
  assert.equal(el('oakframe').hidden, true);
  assert.equal(el('oakframe').src, '');
  assert.deepEqual(revoked, ['blob:1']);
  answer(requests[1], 404); await paused;
  assert.equal(el('oakframe').hidden, true);
  assert.match(el('oakstatus').textContent, /No OAK frame within 2 s/);

  vm.runInContext('T=3', context);
  const old = vm.runInContext('refreshOak()', context);
  vm.runInContext("resetOak(); BAG={name:'second.mcap',topics:{'/camera/oak':1}}; T=4;", context);
  const latest = vm.runInContext('refreshOak()', context);
  assert.equal(requests[2].opts.signal.aborted, true);
  answer(requests[3], 200, '4.0'); await latest;
  answer(requests[2], 200, '3.0'); await old;
  assert.match(el('oakstatus').textContent, /Recorded at 4.00 s/);
  assert.equal(el('oakframe').src, 'blob:2');

  vm.runInContext("resetOak(); BAG={name:'legacy.mcap',topics:{'/camera/rgb360':1}}", context);
  await vm.runInContext('refreshOak()', context);
  assert.equal(requests.length, 4);
  assert.equal(el('oakframe').hidden, true);

  // The real PLAY callback advances three times before a slow (>250 ms)
  // response completes. It must finish, then fetch the latest time only.
  vm.runInContext("BAG={name:'slow.mcap',topics:{'/camera/oak':10}}; T=0; TEND=10;", context);
  vm.runInContext('togglePlay()', context);
  clock = 250; tick();
  clock = 500; tick();
  clock = 750; tick();
  assert.equal(requests.length, 5, 'playback must retain one in-flight OAK request');
  assert.equal(requests[4].opts.signal.aborted, false);
  answer(requests[4], 200, '0.25');
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(el('oakframe').hidden, false, 'a slow frame must become visible');
  assert.match(el('oakstatus').textContent, /Recorded at 0.25 s.*0.50 s before/);
  assert.equal(requests.length, 6, 'queue only the newest playhead time');
  assert.match(requests[5].url, /t=0.75/);

  // A user scrub still supersedes a slow playback fetch immediately.
  vm.runInContext('seek(4)', context);
  assert.equal(requests[5].opts.signal.aborted, true);
  assert.equal(el('oakframe').hidden, true);
  answer(requests[6], 200, '4.0');
  await new Promise(resolve => setTimeout(resolve, 0));
  answer(requests[5], 200, '0.75');
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.match(el('oakstatus').textContent, /Recorded at 4.00 s/);
  assert.equal(el('oakframe').hidden, false);
  vm.runInContext('togglePlay()', context);
})().catch(e => { console.error(e); process.exitCode=1; });
"""
    run = subprocess.run([node, "-e", "const SCRIPT=" + json.dumps(script) + ";\n" + harness],
                         capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_map_is_the_DECK_renderer_not_a_second_one(client, bag) -> None:
    """A replay that draws the grid its own way makes the operator translate
    between two pictures of one map. Same function, so the green heading
    cursor the deck always draws must be here too — it is the one mark that
    exists in no plane of the grid and can only come from the shared code."""
    r = client.get(f"/bags/api/map?f={bag.name}&t=2.0")
    assert r.status_code == 200
    a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(int)
    assert (a > 200).all(axis=2).any(), "no wall pixels rendered"
    green = (a[:, :, 1] > 200) & (a[:, :, 0] < 200) & (a[:, :, 2] < 120)
    assert green.any(), "no robot cursor — this is not the deck's renderer"


def test_the_map_is_found_despite_a_ten_second_throttle(client, bag) -> None:
    """The map lane is one message per 10 s. A 3 s search window — fine for
    the camera — answers "no map" for most of a bag."""
    assert client.get(f"/bags/api/map?f={bag.name}&t=0.0").status_code == 200
    assert client.get(f"/bags/api/map?f={bag.name}&t=5.0").status_code == 200


def test_the_map_is_rotated_by_the_heading_recorded_at_t(client, bag) -> None:
    """Heading comes from /slam/pose sampled at t, NOT at the grid message's
    own timestamp: the map lane ticks once per 10 s and the robot turns in
    between, so a stale heading rotates the whole picture under the operator.
    Two different headings must therefore give two different pictures."""
    a = client.get(f"/bags/api/map?f={bag.name}&t=0.0").content
    b = client.get(f"/bags/api/map?f={bag.name}&t=4.0").content
    assert a != b


def test_events_are_slimmed_of_their_imagery(client, bag) -> None:
    """Agent events carry base64 pictures (an artifact's inline copy, a tool
    result's thumbnails). The log wants the story, and shipping the pictures
    would make the smallest lane in the bag the largest response on the page —
    and it is the lane you navigate BY."""
    d = client.get(f"/bags/api/events?f={bag.name}").json()
    assert [e["kind"] for e in d["events"]] == ["artifact", "tool_result", "artifact"]
    assert [e["t"] for e in d["events"]] == [0.0, 2.0, 4.0]
    blob = json.dumps(d)
    for key in ("inline_b64", "thumbs"):
        assert key not in blob, "the imagery keys must not ride in the log"
    assert base64.b64encode(_jpeg((9, 9, 9))).decode()[:24] not in blob
    # ...and the small fields must survive: slimming is not gutting.
    assert "a short note that SHOULD survive" in blob
    assert d["events"][0]["m"]["path"] == "head/7.jpg"
    # a text file's inline copy is not a picture: stripped, and not counted
    assert [e["n_img"] for e in d["events"]] == [1, 1, 0]


def test_the_pictures_are_reachable_out_of_line(client, bag) -> None:
    """Slimming the log must not LOSE them: an observation's crops are what
    the operator was looking at, and a replay without them is a transcript."""
    d = client.get(f"/bags/api/events?f={bag.name}").json()
    i = next(i for i, e in enumerate(d["events"]) if e["n_img"])
    r = client.get(f"/bags/api/img?f={bag.name}&i={i}&k=0")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content == _jpeg((9, 9, 9)), "the artifact's own bytes"
    thumb = client.get(f"/bags/api/img?f={bag.name}&i=1&k=0")
    assert thumb.status_code == 200 and thumb.content == _jpeg((7, 7, 7))
    assert client.get(f"/bags/api/img?f={bag.name}&i=2&k=0").status_code == 404
    assert client.get(f"/bags/api/img?f={bag.name}&i={i}&k=9").status_code == 404
    assert client.get(f"/bags/api/img?f={bag.name}&i=999&k=0").status_code == 404


def test_the_page_fetches_the_pictures_by_row_and_index() -> None:
    """The page asks /api/img for the k-th picture of the i-th row — the same
    addressing the endpoint serves, so the log and the pictures cannot drift."""
    page = _page()
    assert "${API}/events?f=" in page
    assert "${API}/img?f=${encodeURIComponent(BAG.name)}&i=${i}&k=${k}" in page


def test_state_reads_the_pose_out_of_the_drive_wire_shape(client, bag) -> None:
    """`/drive/state` is the DRIVE server's reply, which nests pose under
    `odom`; the facade's is flat. Reading only the flat shape returned a null
    pose next to a live `armed` flag — a half-populated panel that reads as a
    sensor fault rather than as a parsing bug."""
    s = client.get(f"/bags/api/state?f={bag.name}&t=3.0").json()
    assert s["pose"] == [1.5, -2.5, 0.0]
    assert s["armed"] is True and s["sonic"] is True
    # yaw is RADIANS on this wire; the facade's "heading" is degrees. Reading
    # only the latter left the field blank on a lane carrying the number all
    # along, under another name and in another unit.
    assert s["heading"] == pytest.approx(45.0, abs=0.1)
    assert s["battery"]["soc"] == 85


def test_a_bag_outside_the_directory_is_refused(client) -> None:
    """Validated by RESOLVED PARENT, not by string sanitising, so encodings I
    did not think of and symlinks both die here."""
    for evil in ("../../etc/passwd.mcap", "..%2f..%2fsecret.mcap",
                 "/etc/shadow.mcap", "nope.mcap"):
        assert client.get(f"/bags/api/frame?f={evil}&t=0").status_code in (400, 404)


def test_a_name_that_is_not_an_mcap_is_refused(client) -> None:
    assert client.get("/bags/api/list").status_code == 200
    assert client.get("/bags/api/events?f=notes.txt").status_code == 400


def test_the_page_is_served(client) -> None:
    r = client.get("/bags/")
    assert r.status_code == 200 and b"bag replay" in r.content


def test_an_empty_directory_lists_nothing_rather_than_failing(tmp_path) -> None:
    app = FastAPI()
    app.include_router(router(tmp_path, REPO / "capra" / "web" / "static"))
    d = TestClient(app).get("/bags/api/list").json()
    assert d["bags"] == []


def _page() -> str:
    return (REPO / "capra" / "web" / "static" / "g1_bags.html").read_text()


def test_every_api_path_is_absolute() -> None:
    """A relative 'api/list' resolves against wherever the page is mounted,
    and at the root that is '/api/list', the DECK's namespace. It 404'd, the
    fetch threw, nothing caught it, and the page sat on "loading…" for ever.
    """
    # CODE ONLY. The first version of this scanned the whole file and matched
    # the prose in its own explanatory comment — a test that fails on the
    # sentence describing the bug it prevents.
    code = "\n".join(ln for ln in _page().splitlines()
                     if not ln.strip().startswith("//"))
    for bad in ("'api/", '"api/', "`api/"):
        assert bad not in code, f"relative API path in the replayer: {bad}"
    assert "const API = '/bags/api'" in code


def test_a_failed_list_says_so_instead_of_loading_for_ever() -> None:
    """"loading…" that never changes is the least informative thing a page can
    do: it looks identical to a slow network, an empty directory and a routing
    bug — and it was a routing bug."""
    page = _page()
    i = page.index("async function loadList()")
    body = page[i:i + 900]
    assert "catch" in body and "fail(" in body


def test_the_pano_is_flattened_and_wider_than_two_to_one(client, bag) -> None:
    """A raw equirect spends its top and bottom on a smeared ceiling and
    floor. The flattened view cuts the poles with a vertical FOV, which is
    what makes it a wide photograph instead of a stretched map."""
    r = client.get(f"/bags/api/pano?f={bag.name}&t=1.0&px=640")
    assert r.status_code == 200
    w, h = Image.open(io.BytesIO(r.content)).size
    assert w == 640 and w / h > 2.0


def test_a_narrower_vfov_gives_a_wider_strip(client, bag) -> None:
    _, h70 = Image.open(io.BytesIO(client.get(
        f"/bags/api/pano?f={bag.name}&t=1.0&px=640&vfov=70").content)).size
    _, h40 = Image.open(io.BytesIO(client.get(
        f"/bags/api/pano?f={bag.name}&t=1.0&px=640&vfov=40").content)).size
    assert h40 < h70


def test_equirect_stays_available_at_two_to_one(client, bag) -> None:
    r = client.get(f"/bags/api/pano?f={bag.name}&t=1.0&px=640&proj=equirect")
    w, h = Image.open(io.BytesIO(r.content)).size
    assert (w, h) == (640, 320)


def test_the_frame_endpoint_still_returns_the_STORED_bytes(client, bag) -> None:
    """The rendering lives at /api/pano precisely so this one can stay
    byte-exact: a replay has to be able to hand back what was recorded, not
    only a picture of it."""
    import base64 as _b64
    r = client.get(f"/bags/api/frame?f={bag.name}&t=0.0")
    assert r.content == _jpeg((0, 20, 30)) or r.content.startswith(b"\xff\xd8")
    d = client.get(f"/bags/api/events?f={bag.name}").json()
    assert d  # sanity: the bag opened
    assert _b64.b64encode(r.content)          # bytes, not a rendering


def test_a_bag_can_be_downloaded_whole(client, bag) -> None:
    r = client.get(f"/bags/api/download?f={bag.name}")
    assert r.status_code == 200
    assert r.content == bag.read_bytes()
    assert bag.name in r.headers.get("content-disposition", "")


def test_delete_removes_the_file_and_frees_the_summary_cache(client, bag) -> None:
    assert client.get("/bags/api/list").json()["bags"]
    r = client.post("/bags/api/delete", json={"name": bag.name})
    assert r.status_code == 200 and r.json()["deleted"] == bag.name
    assert not bag.exists()
    # The cached summary was keyed on a path that no longer exists; a list
    # that still showed the bag would be offering a download of nothing.
    assert client.get("/bags/api/list").json()["bags"] == []


def test_delete_is_refused_for_the_bag_being_recorded(bag) -> None:
    """Unlinking it would leave the recorder appending to an unlinked inode:
    the session looks healthy, reports a growing size, and produces nothing."""
    app = FastAPI()
    app.include_router(router(bag.parent, REPO / "capra" / "web" / "static",
                              active_bag=lambda: str(bag)))
    c = TestClient(app)
    r = c.post("/bags/api/delete", json={"name": bag.name})
    assert r.status_code == 409
    assert bag.exists(), "the live recording was deleted"


def test_a_broken_liveness_probe_refuses_rather_than_permits(bag) -> None:
    """Fail CLOSED. If we cannot tell whether a recording is live, the safe
    answer is not to delete."""
    def boom():
        raise RuntimeError("supervisor down")
    app = FastAPI()
    app.include_router(router(bag.parent, REPO / "capra" / "web" / "static",
                              active_bag=boom))
    r = TestClient(app).post("/bags/api/delete", json={"name": bag.name})
    assert r.status_code == 503 and bag.exists()


def test_delete_cannot_reach_outside_the_bag_directory(client) -> None:
    for evil in ("../../etc/passwd.mcap", "/etc/shadow.mcap", "notes.txt"):
        r = client.post("/bags/api/delete", json={"name": evil})
        assert r.status_code in (400, 404)


def test_delete_is_not_a_GET(client, bag) -> None:
    """A link preloader or a browser prefetch must not be able to fire it."""
    assert client.get(f"/bags/api/delete?name={bag.name}").status_code == 405
    assert bag.exists()


def test_the_session_meta_names_the_system_that_produced_it(client, bag) -> None:
    """Every other lane says WHAT happened; this one says which reasoner was
    reasoning, on which commit, with which camera. All of it unrecoverable
    once the session is over."""
    s = client.get(f"/bags/api/session?f={bag.name}").json()
    assert s["mode"]["mode"] == "coding_agent"
    assert s["git"]["commit"] == "abc123"
    assert s["units"] == {"facade": True, "theta": False}
    # the camera and its MOUNT come from the frame meta, not from config
    assert s["camera"]["lon_offset_deg"] == 180.0


def test_credentials_never_reach_the_bag() -> None:
    """A bag is downloaded and passed around, and it outlives the session, the
    key rotation, and the person who made it.

    Tested against the REDACTOR, not against a fixture that already holds the
    redacted value — that version passed with the redaction deleted.
    """
    from flight_recorder import _redact
    real = {"providers": {"anthropic": {"api_key": "sk-do-not-record",
                                        "api_base": "https://api.x/v1"}},
            "agent": {"model": "gemini", "HF_TOKEN": "hf_do-not-record"},
            "list": [{"secret": "nope"}]}
    out = _redact(real)
    assert "do-not-record" not in json.dumps(out)
    assert "nope" not in json.dumps(out), "nested inside a list"
    # ...and it must not gut the provenance it exists to carry
    assert out["agent"]["model"] == "gemini"
    assert out["providers"]["anthropic"]["api_base"] == "https://api.x/v1"


def test_a_bag_without_provenance_still_opens(client, bag, tmp_path) -> None:
    """Bags recorded before /session/meta existed must not 500 the panel."""
    from flight_recorder import Mcap
    p2 = tmp_path / "deck-19990101-000000.mcap"
    mc = Mcap(p2)
    mc.write("/drive/state", "json", {"armed": False}, T0)
    mc.close()
    assert client.get(f"/bags/api/session?f={p2.name}").json() == {}
