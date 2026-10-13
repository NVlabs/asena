"""Replay a flight-recorder bag in the browser.

The recorder writes every lane of a session to one MCAP: the 360
camera, the head camera, the lidar, SLAM pose and grid, the nav plan, the
drive state and — the reason the file exists — the agent's own lane,
/operator/events (its words, tool calls, results, artifacts and the task's
verdict). A bag on disk is not an artifact until someone can WATCH it;
without this page, reading one takes a python prompt.

Mounted into the deck's own FastAPI app under `/bags/` rather than run as a
second process: the deployment target is one port on one host.

READ-ONLY toward the ROBOT by construction — nothing here commands motion
or touches live state. One deliberate exception to pure-file-serving:
/api/evaluate spawns the bag_eval subprocess (scripts/eval/bag_eval.py) over
these same files, so the report can be produced from the page; it computes, it
never commands.
"""

from __future__ import annotations

import base64
import io
import math
import zlib
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from capra.nav.geometry import pano as pano_geom
from capra.nav.offline import flightbag
from capra.web import minimap

_HDRS = {"Cache-Control": "no-store"}
#: A bag is immutable once finalized, so its renders can be cached hard. This
#: is what makes scrubbing feel like scrubbing rather than like waiting.
_FROZEN = {"Cache-Control": "public, max-age=86400"}

CAMERA = "/camera/rgb360"
OAK_CAMERA = flightbag.OAK_TOPIC
OAK_FRAME_WINDOW_NS = 2_000_000_000
SLAM_MAP = "/slam/map"
POSE = "/slam/pose"
#: the agent's lane: the device server's event PUB (:5581), as the recorder
#: writes it — one JSON event per message, the same events the deck's
#: timeline shows live
OPERATOR = "/operator/events"
DRIVE = "/drive/state"
PLAN = "/nav/plan"
META = "/session/meta"


def _bag(bags_dir: Path, name: str) -> Path:
    """Resolve a bag name to a path INSIDE bags_dir, or refuse.

    Validated by resolved parent, not by string sanitising: `..%2f` games and
    symlinks both die here, and the check does not depend on guessing every
    encoding a client might try.
    """
    if not name or not name.endswith(".mcap"):
        raise HTTPException(400, "not a .mcap name")
    p = (bags_dir / name).resolve()
    if p.parent != bags_dir.resolve() or not p.is_file():
        raise HTTPException(404, f"no such bag: {name}")
    return p


#: {path: (mtime, payload)} — bags are immutable, so the only invalidation
#: that matters is a file being replaced under the same name.
_CACHE: dict = {}


def _cached(p: Path, key: str, build):
    st = p.stat().st_mtime
    hit = _CACHE.get((p, key))
    if hit and hit[0] == st:
        return hit[1]
    val = build()
    _CACHE[(p, key)] = (st, val)
    return val


def _summary(p: Path) -> dict:
    def build() -> dict:
        try:
            counts = flightbag.topics(p)
            t0, t1 = flightbag.span(p)
        except Exception as e:  # noqa: BLE001 — a truncated bag must still list
            return {"error": f"{type(e).__name__}: {e}", "topics": {},
                    "t0": 0, "t1": 0}
        return {"topics": counts, "t0": t0, "t1": t1}
    return _cached(p, "summary", build)


def _imgs_of(m: dict) -> list[tuple[str, str]]:
    """[(b64, media_type)] carried by one agent event, in display order: an
    artifact's inline picture (an image the agent wrote or read) and a tool
    result's thumbnails (what the device's tool showed it)."""
    out = []
    mime = str(m.get("mime") or "")
    if m.get("inline_b64") and mime.startswith("image/"):
        out.append((m["inline_b64"], mime))
    for th in (m.get("thumbs") or []):
        if isinstance(th, dict) and th.get("b64"):
            out.append((th["b64"], th.get("media_type") or "image/jpeg"))
    return out


def _scan_operator(p: Path) -> tuple[list, list]:
    """One pass over the agent's lane: (rows, per-row image payloads).

    Both halves come from the same walk because the alternative is scanning
    the lane twice and having the two indexes disagree the moment either
    filter changes — and the image endpoint addresses rows BY INDEX.
    """
    t0 = flightbag.span(p)[0]
    rows, imgs = [], []
    for t, m in flightbag.iter_channel(p, OPERATOR):
        pics = _imgs_of(m)
        # the row keeps the story, not the bytes: an artifact's inline copy
        # (any file the agent touched, up to the agent harness's inline cap)
        # and a result's thumbnails ride /api/img instead
        slim = {k: v for k, v in m.items() if k not in ("inline_b64", "thumbs")}
        rows.append({"t": round((t - t0) / 1e9, 2),
                     "kind": m.get("kind") or "?",
                     "n_img": len(pics), "m": slim})
        imgs.append(pics)
    return rows, imgs


def _planes(msg: dict) -> tuple[dict, bytes]:
    """(meta, raw planes) out of a recorded slam_map message."""
    meta = msg.get("meta") or {}
    raw = base64.b64decode(msg.get("data") or "")
    if msg.get("encoding") == "zlib":
        raw = zlib.decompress(raw)
    if not int(meta.get("n") or 0) or not raw:
        raise HTTPException(404, "grid unreadable")
    return meta, raw


def _yaw_at(p: Path, t_ns: int) -> float | None:
    """Heading from the recorded pose lane — the thing that makes the map
    heading-UP rather than north-up, and the difference between a replay that
    looks like the session and one that merely contains it."""
    got = flightbag.nearest(p, POSE, t_ns, 2_000_000_000)
    if not got:
        return None
    q = got[1].get("quat_xyzw")
    if not q:
        return None
    from capra.nav.slam_frame import yaw_from_quat
    return float(yaw_from_quat(*q))


class Delete(BaseModel):
    name: str = ""


def router(bags_dir: Path, static_dir: Path,
           active_bag=None) -> APIRouter:
    """Every replay route, under /bags.

    ``active_bag`` is called with no arguments and returns the path of the
    recording currently being written, or None. Deleting that file would
    leave the recorder writing to an unlinked inode — the session would look
    healthy, report a growing size, and produce nothing.
    """
    r = APIRouter(prefix="/bags")
    bags_dir = Path(bags_dir)

    @r.get("")
    @r.get("/")
    async def page() -> FileResponse:
        return FileResponse(static_dir / "g1_bags.html",
                            headers={"Cache-Control": "no-cache"})

    @r.get("/api/list")
    async def bag_list() -> JSONResponse:
        out = []
        for p in sorted(bags_dir.glob("*.mcap"), reverse=True):
            s = _summary(p)
            t0, t1 = s.get("t0") or 0, s.get("t1") or 0
            out.append({
                "name": p.name,
                "size_mb": round(p.stat().st_size / 1e6, 1),
                "mtime": p.stat().st_mtime,
                "span_s": round((t1 - t0) / 1e9, 1) if t1 > t0 else 0.0,
                "t0": t0, "t1": t1,
                "topics": s.get("topics") or {},
                "error": s.get("error"),
            })
        return JSONResponse({"bags": out, "dir": str(bags_dir)}, headers=_HDRS)

    @r.get("/api/img")
    async def event_img(f: str, i: int, k: int = 0) -> Response:
        """The k-th picture carried by the i-th agent event.

        Out of line, not inlined in /api/events: an artifact can carry a whole
        image the agent wrote and a tool result its thumbnails, so a log that
        shipped its imagery would make the smallest lane in the bag the
        largest response on the page — and it is the lane you navigate BY.
        """
        p = _bag(bags_dir, f)
        rows = _cached(p, "operator_imgs", lambda: _scan_operator(p)[1])
        if not (0 <= i < len(rows)) or not (0 <= k < len(rows[i])):
            raise HTTPException(404, "no such image")
        b64, media = rows[i][k]
        return Response(base64.b64decode(b64), media_type=media,
                        headers=_FROZEN)

    @r.get("/api/session")
    async def session(f: str) -> JSONResponse:
        """Which SYSTEM produced this session: the mode, commit, the units that
        were up, the camera and its mount, the lidar extrinsic.

        Every other lane says what happened. None of them says which reasoner
        was reasoning — and that is unrecoverable once the session is over.
        """
        p = _bag(bags_dir, f)

        def build() -> dict:
            out: dict = {}
            for _t, m in flightbag.iter_channel(p, META):
                out = m
                break
            cam = flightbag.nearest(p, CAMERA, flightbag.span(p)[0],
                                    30_000_000_000)
            if cam:
                out["camera"] = cam[1].get("meta") or {}
            return out
        return JSONResponse(_cached(p, "session", build), headers=_HDRS)

    # ---- per-bag evaluation: the report ON the bag page -----------------
    _EVAL_PROCS: dict = {}

    @r.get("/api/eval")
    async def eval_report(f: str) -> JSONResponse:
        """The bag's eval JSON if it exists — the page renders incidents as
        CLICK-TO-SEEK rows, which the CLI report cannot do."""
        p = _bag(bags_dir, f)
        j = p.parent / (p.stem + ".eval.json")
        if not j.exists():
            running = (_EVAL_PROCS.get(f) is not None
                       and _EVAL_PROCS[f].poll() is None)
            return JSONResponse({"present": False, "running": running})
        import json as _json
        try:
            return JSONResponse({"present": True,
                                 **_json.loads(j.read_text())})
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"present": False, "error": str(e)})

    @r.post("/api/evaluate")
    async def evaluate(f: str) -> JSONResponse:
        """Run bag_eval for this bag, as a subprocess (single-flight per
        bag): the evaluator streams gigabytes and must not block the deck's
        event loop. The page polls /api/eval until present."""
        p = _bag(bags_dir, f)
        prev = _EVAL_PROCS.get(f)
        if prev is not None and prev.poll() is None:
            return JSONResponse({"status": "running"})
        import subprocess
        import sys as _sys
        cli = (Path(__file__).resolve().parents[2]
               / "scripts/eval/bag_eval.py")
        if not cli.exists():
            return JSONResponse({"status": "error",
                                 "message": "bag_eval.py not deployed"},
                                status_code=500)
        _EVAL_PROCS[f] = subprocess.Popen(
            [_sys.executable, str(cli), str(p), "--frames"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return JSONResponse({"status": "started"})

    @r.get("/api/download")
    async def download(f: str) -> FileResponse:
        """The bag itself, for Foxglove or `capra.nav.offline.flightbag`."""
        p = _bag(bags_dir, f)
        return FileResponse(p, media_type="application/octet-stream",
                            filename=p.name, headers=_HDRS)

    @r.post("/api/delete")
    async def delete(cmd: Delete) -> JSONResponse:
        """Remove a bag. THE ONE ROUTE HERE THAT IS NOT READ-ONLY.

        Everything else opens files and returns bytes; this one destroys an
        artifact that cannot be re-made, because the session it recorded is
        over. So it is deliberately awkward: a POST, never a GET (a link
        preloader or a browser prefetch must not be able to fire it), the same
        resolved-parent check as every read, and a refusal if the recorder is
        writing to that file right now — deleting it would leave the recorder
        appending to an unlinked inode, reporting a growing size and producing
        nothing.
        """
        p = _bag(bags_dir, cmd.name)
        try:
            live = active_bag() if callable(active_bag) else None
        except Exception:  # noqa: BLE001 — a broken probe must not permit a delete
            raise HTTPException(503, "cannot tell if a recording is live") from None
        if live and Path(live).resolve() == p:
            raise HTTPException(409, "that bag is being recorded right now — "
                                     "stop the recording first")
        size = p.stat().st_size
        p.unlink()
        _CACHE.clear()          # every cached summary keyed on this path is now a lie
        return JSONResponse({"status": "ok", "deleted": p.name,
                             "freed_mb": round(size / 1e6, 1)}, headers=_HDRS)

    @r.get("/api/events")
    async def events(f: str) -> JSONResponse:
        """The agent's narrative (/operator/events): one row per event, with
        its offset into the bag. Scanned whole and cached — it is the smallest
        lane and the one you navigate BY."""
        p = _bag(bags_dir, f)
        s = _summary(p)
        t0 = s.get("t0") or 0

        rows = _cached(p, "operator_rows", lambda: _scan_operator(p)[0])
        return JSONResponse({"t0": t0, "events": rows}, headers=_HDRS)

    @r.get("/api/frame")
    async def frame(f: str, t: float = 0.0,
                    camera: Literal["rgb360", "oak"] = "rgb360") -> Response:
        """The selected camera's wire JPEG nearest t seconds into the bag.

        The default remains the panorama. Head-camera frames are returned
        without projection or re-encoding; the time headers let the replay
        show the recorded instant instead of presenting a nearby frame as
        exactly synchronous. A stopped OAK must not leave a frozen picture.
        """
        if not math.isfinite(t):
            raise HTTPException(422, "t must be finite")
        p = _bag(bags_dir, f)
        s = _summary(p)
        t0 = s.get("t0") or 0
        t_ns = int(t0 + t * 1e9)
        topic = OAK_CAMERA if camera == "oak" else CAMERA
        if not s.get("topics", {}).get(topic):
            raise HTTPException(404, f"no {camera} frames recorded in this bag")
        window_ns = OAK_FRAME_WINDOW_NS if camera == "oak" else 3_000_000_000
        got = flightbag.nearest(p, topic, t_ns, window_ns=window_ns)
        if got is None:
            raise HTTPException(404, f"no {camera} frame within "
                                f"{window_ns / 1e9:g} s of that time")
        return Response(base64.b64decode(got[1].get("data") or ""),
                        media_type="image/jpeg", headers={
                            **_FROZEN,
                            "X-Camera-Time-S": f"{(got[0] - t0) / 1e9:.6f}",
                            "X-Camera-Offset-S": f"{(got[0] - t_ns) / 1e9:.6f}",
                        })

    @r.get("/api/map")
    async def slam_map(f: str, t: float = 0.0, range_m: float = 0.0) -> Response:
        """The minimap AS THE OPERATOR SAW IT — the deck's own renderer, fed
        from the bag: grid, heading, walked track.

        Wide search window on the grid: the recorder can throttle that lane
        (--map-period, e.g. one message per 10 s), and 3 s of tolerance would
        then answer 'no map' for most of a bag. Heading is sampled at t, not at
        the grid's timestamp — the robot turns between map frames and a stale
        heading rotates the whole picture."""
        p = _bag(bags_dir, f)
        t_ns = int((_summary(p).get("t0") or 0) + t * 1e9)
        got = flightbag.nearest(p, SLAM_MAP, t_ns, window_ns=30_000_000_000)
        if got is None:
            raise HTTPException(404, "no map near that time")
        meta, raw = _planes(got[1])
        png = minimap.render(meta, raw, yaw=_yaw_at(p, t_ns), range_m=range_m)
        if png is None:
            raise HTTPException(404, "grid unreadable")
        return Response(png, media_type="image/png", headers=_FROZEN)

    @r.get("/api/pano")
    async def pano(f: str, t: float = 0.0, px: int = 1400,
                   vfov: float = 0.0, proj: str = "cyl") -> Response:
        """The panorama FLATTENED.

        A raw equirect is honest storage and a poor picture: latitude is
        linear in y, so the ceiling and floor smear across the full width
        while the band an operator reads is squeezed into the middle. The
        cylindrical projection matches the vertical scale to the horizontal
        one at the horizon and cuts the poles off with a vertical FOV, which
        is what makes it read as a wide photograph.

        `/api/frame` still returns the STORED BYTES verbatim; this one is a
        rendering and says so.
        """
        import numpy as np
        from PIL import Image

        p = _bag(bags_dir, f)
        t_ns = int((_summary(p).get("t0") or 0) + t * 1e9)
        got = flightbag.nearest(p, CAMERA, t_ns)
        if got is None:
            raise HTTPException(404, "no camera frame near that time")
        eq = np.asarray(Image.open(io.BytesIO(
            base64.b64decode(got[1].get("data") or ""))).convert("RGB"))
        W = max(320, min(int(px), 4096))
        v = float(vfov) if 10.0 <= float(vfov) <= 150.0 else pano_geom.CYL_VFOV_DEG
        if proj == "equirect":
            im = Image.fromarray(eq).resize((W, W // 2), Image.BILINEAR)
        else:
            im = Image.fromarray(pano_geom.to_cylindrical(eq, v, W))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=86)
        return Response(buf.getvalue(), media_type="image/jpeg",
                        headers=_FROZEN)

    @r.get("/api/state")
    async def state(f: str, t: float = 0.0) -> JSONResponse:
        """Everything small that has a value at t: pose, plan verdict."""
        p = _bag(bags_dir, f)
        s = _summary(p)
        t_ns = int((s.get("t0") or 0) + t * 1e9)
        out: dict = {"t": t}
        d = flightbag.nearest(p, DRIVE, t_ns, 4_000_000_000)
        if d:
            st = d[1]
            # THE DRIVE NESTS ITS POSE, THE FACADE DOES NOT. `/drive/state` is
            # polled straight from the drive server (:5562), whose reply puts
            # pose under `odom`; the facade's (:5569) is flat. Reading only the
            # flat shape gives a replay with a null pose beside a live `armed`
            # flag — the half-populated panel that looks like a sensor fault.
            odom = st.get("odom") if isinstance(st.get("odom"), dict) else {}
            out["pose"] = odom.get("position", st.get("position"))
            # The drive reports YAW IN RADIANS; the facade reports HEADING in
            # degrees. Reading only "heading" leaves the field blank on a lane
            # that carries the number all along, under another name and in
            # another unit — the quietest way to lose a signal.
            if odom.get("yaw") is not None:
                out["heading"] = round(math.degrees(float(odom["yaw"])), 1)
            elif st.get("heading") is not None:
                out["heading"] = round(float(st["heading"]), 1)
            out["armed"] = st.get("armed")
            out["job_active"] = st.get("job_active")
            out["sonic"] = st.get("sonic_started")
            bms = odom.get("bms") if isinstance(odom.get("bms"), dict) else None
            if bms:
                out["battery"] = {"soc": bms.get("soc"),
                                  "current_a": bms.get("current_a"),
                                  "temp_c": bms.get("temp_c")}
        pl = flightbag.nearest(p, PLAN, t_ns, 4_000_000_000)
        if pl:
            m = pl[1].get("meta") or pl[1]
            out["plan"] = {k: m.get(k) for k in
                           ("kind", "decision", "reason", "n_waypoints")
                           if m.get(k) is not None}
        return JSONResponse(out, headers=_HDRS)

    return r
