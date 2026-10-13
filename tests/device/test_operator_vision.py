"""Operator vision: the raw images ride the tool replies.

The operator sees with its own eyes: a tool's picture is staged on the
call and delivered with the reply. These tests pin the delivery end to
end: staging, the MCP image content, the HTTP count, and the raw reads
(/raw/pano, /raw/grid) its own code computes on.
"""
from __future__ import annotations

import base64
import io
import os
import sys

import anyio
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from capra.device.tools import Toolbox  # noqa: E402


async def _noop():
    return ""


def call_and_take(box, coro_fn, *a, **k):
    """Run a tool and collect its images in ONE task — exactly how the
    serving surfaces do it (contextvar staging is per-call by design, so
    a test that runs the tool in one anyio.run and reads in another sees
    nothing, while production sees everything)."""
    async def _both():
        out = await coro_fn(*a, **k)
        return out, box.take_attachments()
    return anyio.run(_both)


def jpeg_b64(w=64, h=32):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 200, 30)).save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def make_box():
    main = FakeEndpoint({
        "pano": {"status": "ok", "jpeg_b64": jpeg_b64(128, 64),
                 "frame_id": 7, "age_s": 0.2, "w": 128, "h": 64},
    })
    probe = FakeEndpoint({"get_state": {"status": "ok", "soc": 70}})
    return Toolbox(probe, main, FakeEvents())


def test_take_attachments_pops_exactly_once():
    """Stale images from tool N must never ride tool N+1's reply."""
    box = make_box()
    _, first = call_and_take(box, box.pano)
    assert len(first) == 1
    _, second = call_and_take(box, lambda: _noop())
    assert second == [], "a later call must not inherit stale images"


def test_pano_attaches():
    box = make_box()
    out, a = call_and_take(box, box.pano)
    assert [i["label"] for i in a] == ["pano"]
    img = Image.open(io.BytesIO(a[0]["data"]))
    assert img.format == "JPEG" and img.width <= Toolbox.ATTACH_MAX_W
    assert out.startswith("pano 128x64 (frame 7")


def test_a_bad_image_never_breaks_the_tool():
    """A decode failure costs the picture, not the task."""
    box = make_box()

    def _stage():
        box._attach(b"not an image at all", "junk")
        return box.take_attachments()
    assert _stage() == []
    assert box.events.events[-1]["tool"] == "_attach" and box.events.events[-1]["ok"] is False


def test_mcp_delivers_image_content_blocks():
    """The end-to-end contract: a pano() call over the REAL mounted MCP
    surface returns text plus its image block."""
    pytest.importorskip("mcp")
    from starlette.testclient import TestClient

    from capra.device.config import DeviceConfig
    from capra.device.server import build_app, build_toolbox

    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    donor = make_box()
    box.main, box.probe = donor.main, donor.probe
    app = build_app(box)
    with TestClient(app) as c:
        def rpc(method, params, id=1):
            r = c.post("/mcp", json={"jsonrpc": "2.0", "id": id,
                                     "method": method, "params": params},
                       headers={"Accept":
                                "application/json, text/event-stream"},
                       follow_redirects=True)
            assert r.status_code in (200, 202), r.text[:200]
            return r

        rpc("initialize", {"protocolVersion": "2025-03-26",
                           "capabilities": {},
                           "clientInfo": {"name": "t", "version": "0"}})
        r = rpc("tools/call", {"name": "pano", "arguments": {}}, id=2)
        body = r.text
        assert '"type":"image"' in body.replace(" ", ""), \
            "the MCP reply must carry image content blocks"
        assert body.replace(" ", "").count('"type":"image"') == 1


def test_the_http_surface_ships_no_image_bytes():
    """An earlier version of this test asserted len(str(r)) < 5000,
    which a server shipping full base64 of every image would still pass
    on a small fixture. Pin the PROPERTY: no attachment's bytes appear in
    the HTTP body, whatever their size."""
    from fastapi.testclient import TestClient as FTC

    from capra.device.config import DeviceConfig
    from capra.device.server import build_app, build_toolbox
    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    donor = make_box()
    box.main, box.probe = donor.main, donor.probe
    c = FTC(build_app(box), client=("127.0.0.1", 4242))
    r = c.post("/tool/pano", json={"params": {}})
    body = r.text
    j = r.json()
    assert j["n_images"] == 1, "the count is reported"
    assert '"data"' not in body and "jpeg_b64" not in body
    # the decisive check: no base64 of any staged image is in the body
    import base64
    for i in box._attach_slot():
        assert base64.b64encode(i["data"]).decode()[:40] not in body, \
            "image bytes crossed the HTTP surface"


def test_raw_grid_roundtrips_planes_and_geometry(tmp_path):
    """The compute loop: a skill's numpy must get back
    exactly the planes the facade serves, with the geometry to register
    them. Drives the REAL path end to end: facade reply -> /raw/grid npz
    -> Robot.raw_grid arrays."""
    from fastapi.testclient import TestClient as FTC

    from capra.device.client import Robot
    from capra.device.config import DeviceConfig
    from capra.device.server import build_app, build_toolbox

    n = 8
    hits = np.arange(n * n, dtype=np.uint8).reshape(n, n)
    seen = np.full((n, n), 3, dtype=np.uint8)
    height = np.full((n, n), 12, dtype=np.uint8)
    base_ = np.zeros((n, n), dtype=np.uint8)
    planes = np.concatenate([x.ravel() for x in (hits, seen, height, base_)])
    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    box.probe = FakeEndpoint({"slam_grid_raw": {
        "status": "ok", "n": n, "res_m": 0.1, "half_m": 0.4, "age_s": 0.5,
        "planes_b64": base64.b64encode(planes.tobytes()).decode(),
        "plane_order": ["hits", "seen", "height_dm", "base_dm"],
        "map_pose": {"position": [1.5, -2.0], "heading_deg": 90.0}}})
    c = FTC(build_app(box), client=("127.0.0.1", 4242))
    resp = c.get("/raw/grid")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/octet-stream"

    # ...and through the CLIENT a skill would actually use
    r = Robot()

    class _Resp:
        def __init__(self, data):
            self._d = data

        def read(self):
            return self._d

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    import urllib.request as _ur
    orig = _ur.urlopen
    _ur.urlopen = lambda req, timeout=None: _Resp(resp.content)
    try:
        g = r.raw_grid()
    finally:
        _ur.urlopen = orig
    assert (g["hits"] == hits).all() and (g["seen"] == seen).all()
    assert g["height_dm"][0, 0] == 12 and float(g["res_m"]) == 0.1
    assert list(g["pose_xy"]) == [1.5, -2.0] and float(g["heading_deg"]) == 90.0
    # the point of it all: numpy computes on the planes
    occupied = (g["hits"] > 10) & (g["seen"] > 0)
    assert int(occupied.sum()) == (hits > 10).sum()


def test_raw_pano_serves_jpeg_bytes():
    from fastapi.testclient import TestClient as FTC

    from capra.device.config import DeviceConfig
    from capra.device.server import build_app, build_toolbox
    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    donor = make_box()
    box.main, box.probe = donor.main, donor.probe
    c = FTC(build_app(box), client=("127.0.0.1", 4242))
    r = c.get("/raw/pano")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(r.content)).format == "JPEG"
    assert c.get("/raw/lidarsoup").status_code == 404


def test_a_dead_slam_wire_is_a_structured_503_not_a_crash():
    from fastapi.testclient import TestClient as FTC

    from capra.device.config import DeviceConfig
    from capra.device.server import build_app, build_toolbox
    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    box.probe = FakeEndpoint({"slam_grid_raw": {
        "status": "error", "message": "no slam map on the wire yet"}})
    c = FTC(build_app(box), client=("127.0.0.1", 4242))
    r = c.get("/raw/grid")
    assert r.status_code == 503 and "no slam map" in r.json()["message"]


def test_every_attachment_declares_the_format_it_actually_is():
    """_attach re-encodes everything to JPEG but kept the
    CALLER's format string, so map_view's fmt='png' produced an
    image/png MCP block over JPEG bytes — which the API rejects, erroring
    the operator's whole turn every time it looked at the floor plan."""
    box = make_box()
    png = io.BytesIO()
    Image.new("RGB", (40, 30), (9, 9, 9)).save(png, "PNG")
    def _stage():
        box._attach(png.getvalue(), "map:8m", fmt="png")
        return box.take_attachments()[0]
    a = _stage()
    assert a["format"] == "jpeg", "the declared format must be what we encoded"
    assert a["data"][:3] == b"\xff\xd8\xff", "and the bytes must be JPEG"


def test_the_skill_path_publishes_thumbnails_and_keeps_the_bytes():
    """The agent's own code calls tools through the HTTP surface; a call
    there that popped and DROPPED the staged bytes with no panel event
    would deliver nothing on the only surface that code can reach."""
    from fastapi.testclient import TestClient as FTC

    from capra.device.config import DeviceConfig
    from capra.device.server import build_app, build_toolbox
    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    donor = make_box()
    box.main, box.probe = donor.main, donor.probe
    seen = []
    box.events = type("Cap", (), {
        "emit": lambda self, kind, **f: seen.append({"kind": kind, **f})})()
    c = FTC(build_app(box), client=("127.0.0.1", 4242))
    r = c.post("/tool/pano", json={"params": {}}).json()
    assert r["n_images"] == 1
    ev = [e for e in seen if e["kind"] == "tool_result"][-1]
    assert ev["tool"] == "pano" and len(ev["thumbs"]) == 1, \
        "the panel gets a thumbnail from the skill path too"


def test_a_zero_heading_is_published_as_zero_not_nan():
    """`mp.get('heading_deg') or nan` turned a legitimate 0.0 —
    the robot facing +x — into NaN, and a skill's arithmetic then produced
    NaN coordinates silently."""
    import math

    from fastapi.testclient import TestClient as FTC

    from capra.device.config import DeviceConfig
    from capra.device.server import build_app, build_toolbox
    n = 4
    planes = np.zeros(4 * n * n, dtype=np.uint8)
    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    box.probe = FakeEndpoint({"slam_grid_raw": {
        "status": "ok", "n": n, "res_m": 0.1, "half_m": 0.2, "age_s": 0.1,
        "planes_b64": base64.b64encode(planes.tobytes()).decode(),
        "plane_order": ["hits", "seen", "height_dm", "base_dm"],
        "map_pose": {"position": [0.0, 0.0], "heading_deg": 0.0}}})
    c = FTC(build_app(box), client=("127.0.0.1", 4242))
    r = c.get("/raw/grid")
    z = np.load(io.BytesIO(r.content))
    assert not math.isnan(float(z["heading_deg"])), \
        "a robot facing +x has a heading, not a NaN"
    assert float(z["heading_deg"]) == 0.0


def test_the_mcp_wrapper_publishes_thumbnails_and_honours_panel_only():
    """The wrapper's tool_result/thumbnails and the panel_only
    billing boundary had zero tests."""
    pytest.importorskip("mcp")
    from starlette.testclient import TestClient

    from capra.device.config import DeviceConfig
    from capra.device.server import build_app, build_toolbox
    cfg = DeviceConfig(events_pub="")
    box = build_toolbox(cfg)
    donor = make_box()
    box.main, box.probe = donor.main, donor.probe
    seen = []
    box.events = type("Cap", (), {
        "emit": lambda self, kind, **f: seen.append({"kind": kind, **f})})()
    with TestClient(build_app(box)) as c:
        def rpc(method, params, id=1):
            return c.post("/mcp", json={"jsonrpc": "2.0", "id": id,
                                        "method": method, "params": params},
                          headers={"Accept":
                                   "application/json, text/event-stream"},
                          follow_redirects=True)
        rpc("initialize", {"protocolVersion": "2025-03-26",
                           "capabilities": {},
                           "clientInfo": {"name": "t", "version": "0"}})
        r = rpc("tools/call", {"name": "pano", "arguments": {}}, id=2)
    assert r.status_code == 200
    ev = [e for e in seen if e["kind"] == "tool_result"][-1]
    assert ev["tool"] == "pano" and len(ev["thumbs"]) == 1, \
        "the panel gets a thumbnail from the MCP path"
    assert '"type":"image"' in r.text.replace(" ", "")


def test_a_panel_only_image_never_becomes_operator_content():
    """The billing boundary: the target-context box is for the human's
    panel; sending it to the operator would re-bill pixels it already
    has."""
    box = make_box()

    async def _stage_both():
        box._attach(jpeg_b64_bytes(), "closeup")
        box._attach_slot().append({"format": "jpeg", "label": "target:front",
                                   "data": jpeg_b64_bytes(),
                                   "panel_only": True})
        return box.take_attachments()
    imgs = anyio.run(_stage_both)
    operator = [i for i in imgs if not i.get("panel_only")]
    assert len(imgs) == 2 and len(operator) == 1
    assert operator[0]["label"] == "closeup"


def jpeg_b64_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (5, 5, 5)).save(buf, "JPEG")
    return buf.getvalue()


def _grid_box():
    from capra.device.config import DeviceConfig
    from capra.device.server import build_toolbox
    n = 4
    planes = np.concatenate([np.zeros(n * n, np.uint8)] * 4)
    box = build_toolbox(DeviceConfig(events_pub=""))
    box.probe = FakeEndpoint({"slam_grid_raw": {
        "status": "ok", "n": n, "res_m": 0.1, "half_m": 0.2, "age_s": 0.1,
        "planes_b64": base64.b64encode(planes.tobytes()).decode(),
        "plane_order": ["hits", "seen", "height_dm", "base_dm"],
        "map_pose": {"position": [0.0, 0.0], "heading_deg": 0.0}}})
    return box


def test_raw_is_open_on_loopback_so_the_skill_lane_still_works(monkeypatch):
    """A jailed skill has NO home directory to read a token from, and
    :5580 is its only permitted egress. A blanket token requirement on
    /raw would have killed the compute loop this endpoint exists for."""
    from fastapi.testclient import TestClient as FTC

    from capra.device import server as srv
    monkeypatch.setattr(srv, "_phase_token", lambda: "s3cret")
    c = FTC(srv.build_app(_grid_box()), client=("127.0.0.1", 4242))
    assert c.get("/raw/grid").status_code == 200, \
        "loopback must not need a token, or no skill can compute"


def test_raw_is_token_gated_from_the_network(monkeypatch):
    """uvicorn binds 0.0.0.0, so this served a live office panorama to
    anything that could route to the Thor."""
    from fastapi.testclient import TestClient as FTC

    from capra.device import server as srv
    monkeypatch.setattr(srv, "_phase_token", lambda: "s3cret")
    c = FTC(srv.build_app(_grid_box()), client=("10.0.0.9", 4242))
    r = c.get("/raw/grid")
    assert r.status_code == 403, "a LAN caller with no token must be refused"
    assert c.get("/raw/grid", headers={"X-Capra-Token": "wrong"}
                 ).status_code == 403
    assert c.get("/raw/grid", headers={"X-Capra-Token": "s3cret"}
                 ).status_code == 200, "the operator holds the token"
    assert c.get("/raw/grid?token=s3cret").status_code == 200


def test_the_request_annotation_resolves_or_every_raw_call_is_a_422():
    """`from __future__ import annotations` + a Request imported INSIDE
    build_app = FastAPI reads it as a query parameter and answers 422.
    The identical trap is already documented above for ToolCall; this
    pins the second instance so it cannot come back a third time."""
    from capra.device import server as srv
    assert srv.Request is not None, \
        "Request must be resolvable from server.py MODULE globals"
