"""The device server process: one Toolbox, two surfaces.

    uv run python -m asena.device.server --port 5580

Surfaces:
  POST /tool/{name} {params}  — asena.device.client.Robot (the agent's skills)
  /mcp                        — streamable-HTTP MCP for the coding agent
                                (mounted only when the `mcp` extra is
                                installed; HTTP works without it)
  PUB /operator/events        — the recorder's lane (events.py)

Runs on the Thor beside the facade. It holds NO gate token: proposals are
its only motion verbs, halt/say are always-open, and the escalation verbs
are refused at the facade regardless of what any caller of THIS server asks
for — the authority story does not depend on this process being honest.
"""

from __future__ import annotations

import argparse
import inspect
import logging
import math
import threading
import time

# MODULE SCOPE, not inside build_app, and the reason is not style. This
# module is `from __future__ import annotations`, so FastAPI resolves a
# route's type hints against the MODULE globals — a Request imported
# inside build_app is invisible there, and FastAPI silently reinterprets
# `request: Request` as a query parameter, answering every /raw call with
# 422. Kept optional so importing this module without fastapi installed
# still works (build_app raises on its own import in that case).
try:
    from fastapi import Request
except ImportError:  # pragma: no cover — fastapi is a hard dep in practice
    Request = None  # type: ignore[assignment,misc]

from asena.device.config import DeviceConfig
from asena.device.events import EventPublisher
from asena.device.tools import (
    GRASP_TOOLS,
    GRIP_TOOLS,
    HEAD_TOOLS,
    LANE_TOOLS,
    TWIN_TOOLS,
    Toolbox,
    _head_depth_arrays,
)
from asena.device.wire import Endpoint

log = logging.getLogger("asena.device")


def build_toolbox(cfg: DeviceConfig) -> Toolbox:
    # one toolset: a stale or mistyped label fails loudly here, before any socket is bound
    if cfg.toolset != "raw":
        raise ValueError(f"unknown toolset {cfg.toolset!r}: the device server serves 'raw' only")
    box = Toolbox(
        probe=Endpoint(cfg.facade_probe, default_rcv_ms=8000),
        main=Endpoint(cfg.facade_main, default_rcv_ms=15000),
        events=EventPublisher(cfg.events_pub),
    )
    # the lanes (LANE_TOOLS) this server serves. The head tools ride
    # only where an OAK wire is configured: listed while the camera unit is off (they refuse
    # then), absent where no camera can ever answer. The gripper the same way, on either
    # gripper's telemetry wire: listed while its service is down (it refuses then), absent
    # where no gripper can ever answer
    wires = dict(cfg.gripper_wires or {})
    any_grip = wires.get("right") or wires.get("left")  # either side serves the tool
    box.lanes = (
        LANE_TOOLS
        - TWIN_TOOLS
        - (frozenset() if cfg.oak_wire else HEAD_TOOLS)
        - (frozenset() if any_grip else GRIP_TOOLS)
        # the grasp lane needs the camera for the look and a gripper for the close
        - (frozenset() if (cfg.oak_wire and any_grip) else GRASP_TOOLS)
    )
    # the head camera's calibration and the frames the agent looked at, shared by head_look,
    # point_to_3d and /raw/oak?seq=
    from asena.device.head_view import PinStore

    box.head_calib_path = cfg.head_calib_path
    box.head_pins = PinStore()
    if cfg.twin_drive and cfg.twin_socket:
        # the twin lane: an experiment room next to the real robot; its tools reach
        # the twin drive and the sim loop only
        from asena.device.twin import TwinLane

        box.twin = TwinLane(cfg.twin_drive, cfg.twin_socket, cfg.twin_body_wire)
        box.lanes = box.lanes | TWIN_TOOLS
    box.agent_scratch_root = cfg.agent_scratch_root
    box.robot_model = cfg.robot_model
    box.motion_dirs = tuple(cfg.motion_dirs)
    box.toolset_name = "raw+twin" if getattr(box, "twin", None) is not None else "raw"
    return box


def tool_names(box: Toolbox) -> list[str]:
    """Every public async method IS a tool — one registry, two surfaces.

    A lane tool (LANE_TOOLS) is served only where its lane is configured (box.lanes); this is
    the single source, so a tool not served is absent everywhere at once: not in /tools, not
    mounted on MCP, and a 404 on /tool/{name} identical to a name that never existed."""
    lanes = getattr(box, "lanes", frozenset())
    return sorted(
        n
        for n, m in inspect.getmembers(box, inspect.ismethod)
        if not n.startswith("_")
        and inspect.iscoroutinefunction(m)
        and (n not in LANE_TOOLS or n in lanes)
    )


try:
    # module level ON PURPOSE: this file uses `from __future__ import
    # annotations`, so endpoint annotations are strings and FastAPI resolves
    # them from module globals — a function-local model silently degrades to
    # a query parameter (tests/device/test_server.py catches it).
    from pydantic import BaseModel

    class ToolCall(BaseModel):
        params: dict = {}
except ImportError:  # pydantic always present; belt only
    ToolCall = None  # type: ignore[assignment]


#: a wire frame older than this is not served as "current" (the agent gets a
#: 503 with the age instead of a stale frame dressed up as fresh)
RAW_STALE_S = 2.0
RAW_PANO_STALE_S = 3.0  # the camera publishes ~6 Hz; older than this and the facade copy is used


def _npz_response(**arrays):
    import io as _io

    import numpy as _np
    from fastapi.responses import Response

    buf = _io.BytesIO()
    _np.savez_compressed(buf, **arrays)
    return Response(buf.getvalue(), media_type="application/octet-stream")


def _raw_from_tap(what: str, request, tap):
    """/raw/scan|pose|body from the WireTap (no /raw/imu: the SLAM lane relays no lidar IMU, so
    the endpoint could never be served on the default stack). Frames:
    scan (default) — the latest lidar window in the BODY frame, FLU (x fwd,
    y left, z up) as float32 (N,4) x,y,z,intensity; `?frame=map` — the SLAM
    registered scan converted to the agent's map frame (x, -y_raw, -z_raw:
    x/y as goto() takes them, z up with zero at the lidar's start height).
    pose — the SLAM pose in the same map frame: the numbers get_state's
    map_pose reports, plus z_up. body — the 29-joint state."""
    import numpy as _np
    from fastapi.responses import JSONResponse

    if tap is None:
        return JSONResponse(
            {"status": "error", "message": "no wire tap configured on this device server"},
            status_code=503,
        )
    now = time.time()

    def stale(topic):
        got = tap.latest(topic)
        if got is None:
            return JSONResponse(
                {"status": "error", "message": f"no {topic} frame received yet"}, status_code=503
            )
        age = now - got[2]
        if age > RAW_STALE_S:
            return JSONResponse(
                {
                    "status": "error",
                    "message": f"{topic} frame is {age:.1f} s old (stale)",
                    "age_s": round(age, 2),
                },
                status_code=503,
            )
        return None

    if what == "scan":
        frame = (request.query_params.get("frame") or "body").lower()
        if frame in ("map", "flu"):
            err = stale("slam_scan")
            if err:
                return err
            meta, payload, t_rx = tap.latest("slam_scan")
            pts = _np.frombuffer(payload, dtype="<f4").reshape(-1, 3).copy()
            if frame == "flu":
                # right-handed, z up — for geometry. NOT what goto() takes: y_map = -y_flu.
                pts[:, 1] *= -1.0
                pts[:, 2] *= -1.0
                return _npz_response(
                    pts=pts,
                    t=float(meta.get("t", 0.0)),
                    age_s=now - t_rx,
                    frame="map_flu",
                    note="right-handed, z up, zero at the lidar's start height; a goto goal from "
                    "these numbers is (x, -y) — see refs/frames.md",
                )
            # the AGENT frame: the raw SLAM map exactly as goto() and state() speak it —
            # x forward at boot, y to the RIGHT, z DOWN (a flipped copy served under this name
            # would mirror every goal computed from it)
            return _npz_response(
                pts=pts,
                t=float(meta.get("t", 0.0)),
                age_s=now - t_rx,
                frame="map",
                note="x, y exactly as goto() and state() use them; z is DOWN in this frame "
                "(zero at the lidar's start height). ?frame=flu for right-handed geometry",
            )
        err = stale("lidar")
        if err:
            return err
        meta, payload, t_rx = tap.latest("lidar")
        pts = _np.frombuffer(payload, dtype="<f4").reshape(-1, 4)
        return _npz_response(
            pts=pts,
            t=float(meta.get("t", 0.0)),
            window_s=float(meta.get("window_s", 0.1)),
            age_s=now - t_rx,
            frame="body_flu",
            note="x forward, y left, z up; the lidar is 1.23 m above the floor",
        )
    if what == "pose":
        err = stale("slam_pose")
        if err:
            return err
        meta, _payload, t_rx = tap.latest("slam_pose")
        from asena.nav.slam_frame import flu_pose, yaw_from_quat

        pos = meta.get("position") or [0, 0, 0]
        q = meta.get("quat_xyzw") or [0, 0, 0, 1]
        fx, fy, fz, fyaw = flu_pose(pos, q)
        # x, y, heading in the AGENT frame = the facade's map_pose (raw SLAM map); the flu block
        # is the same pose right-handed and z up (fy = -y, fyaw = -heading)
        return JSONResponse(
            {
                "status": "ok",
                "x": round(float(pos[0]), 4),
                "y": round(float(pos[1]), 4),
                "heading_deg": round(math.degrees(yaw_from_quat(*q)), 2),
                "t": meta.get("t"),
                "age_s": round(now - t_rx, 3),
                "frame": "map",
                "source": "slam",
                "flu": {
                    "x": round(fx, 4),
                    "y": round(fy, 4),
                    "z_up": round(fz, 4),
                    "heading_deg": round(math.degrees(fyaw), 2),
                },
                "note": "x, y, heading exactly as goto() and state() use them (the map frame: y to "
                "the right, heading positive clockwise seen from above). `flu` is the same "
                "pose right-handed (y = -y, heading = -heading) for geometry; its z_up is "
                "relative to the lidar's start height, not the floor",
            }
        )
    err = stale("state")
    if err:
        return err
    meta, _payload, t_rx = tap.latest("state")
    keys = (
        "t",
        "mode_machine",
        "q",
        "dq",
        "quat_wxyz",
        "rpy",
        "gyro",
        "odom_position",
        "odom_yaw",
        "order",
    )
    out = {k: meta.get(k) for k in keys}
    out.update(
        {
            "status": "ok",
            "age_s": round(now - t_rx, 3),
            "note": "29 joints in Unitree motor order == MuJoCo hinge order (refs/robot/)",
        }
    )
    return JSONResponse(out)


def _ask(verb: str) -> str:
    """A head-camera refusal's last words. Both units run on demand: the person starts, restarts
    or checks one on the deck; the agent cannot."""
    return f"ask the person to {verb} (the deck's STACK panel)"


_OAK_DEPTH_NOTE = (
    "depth_mm is millimetres along the camera's optical axis (z), 0 = no depth. Its pixels are "
    "not the colour frame's: map a colour pixel to its ray with the colour frame's K and dist, "
    "then into this image with THIS K and dist (asena.sensors.oak_geometry.to_depth_pixel). "
    "geometry 'unknown' (K and dist NaN): this image's lens is not known, so no pixel maps into it"
)


def _raw_oak(what: str, request, box):
    """/raw/oak, /raw/oak_depth and /raw/oak_calib: the head OAK for agent-written code. Runs in a
    worker thread: a depth npz is 2 MB, and the calibration's first load checks the lens (~30 ms).

      oak        the colour frame's JPEG exactly as the unit sent it: the RAW (distorted) 1280x800
                 CAM_A image the calibration was solved in. Headers X-Oak-Seq, -Run, -T-Cap,
                 -Age-S (by CAPTURE time), -Width, -Height, -Device, -Pinned and -Meta (JSON: K,
                 dist, geometry, model, depth = this server holds the frame's depth, calibration
                 = "ok" or why the calibration does not apply to this frame, calib_id)
      oak_depth  the depth frame as an npz of plain arrays (the client loads with
                 allow_pickle=False): depth_mm uint16 h x w, seq, run, t_cap, age_s, K, dist,
                 geometry, baseline_m, fx_mono, aligned_to, pinned, note
      oak_calib  the installed calibration file's JSON, or 503 {error: not_calibrated, message:
                 the loader's reason}

    Without ?seq= the newest frame, served only while it is at most OAK_STALE_S old by its
    capture time, however recently it arrived. ?seq=N[&run=R] names one frame: one a look pinned
    (box.head_pins, head_view.PinStore) or one still in the tap's ring. With run, exactly that
    frame. Without it, seq names a frame only while every frame held under it, pinned or in the
    ring, is of one camera run (PinStore.lookup, the rule the head tools' frame=N follows): two
    runs are 409 with the runs listed, never the newer one served in silence; one run is that
    frame, but a pin of a run before the camera's current one is from before a restart (404). A
    named frame is served however old; its age is in the reply.
    No frame: 503 naming the unit; stale: 503 with age_s; a frame not held: 404."""
    import io as _io
    import json as _json

    import numpy as _np
    from fastapi.responses import JSONResponse, Response

    from asena.device import head_view as hv
    from asena.device.tap import HISTORY
    from asena.sensors.head_oak_calib import load_head_calib

    def refuse(code: int, message: str, **extra):
        return JSONResponse({"status": "error", "message": message, **extra}, status_code=code)

    # the calibration's path is the Toolbox's (build_toolbox copies --head-calib); a box built
    # any other way reads the default, and an empty path is "not installed", never a guess
    calib_path = getattr(box, "head_calib_path", DeviceConfig.head_calib_path)
    if what == "oak_calib":
        calib, why = load_head_calib(calib_path)
        if calib is None:
            return refuse(503, why, error="not_calibrated")
        return JSONResponse(calib.doc, headers={"X-Oak-Calib-Id": calib.calib_id})

    tap = getattr(box, "tap", None)
    if tap is None:
        return refuse(503, "no wire tap configured on this device server")
    depth = what == "oak_depth"
    topic, unit = ("oak_depth", "oak_stereo") if depth else ("oak_rgb", "oak")
    kind = "head-camera depth" if depth else "head-camera"
    sender = "the oak_stereo unit" if depth else "the camera unit (oak or oak_stereo)"
    now = time.time()
    newest = tap.latest("oak_rgb")
    q = request.query_params
    named = q.get("run") or None  # the caller's run: that frame exactly
    current = newest[0].get("run") if newest else None
    run = named or current  # the run a frame of the ring must be of
    pin = None
    if not q.get("seq"):
        frame = tap.latest(topic)
        if frame is None:
            if not getattr(tap, "oak_depth_wire" if depth else "oak_wire", None):
                return refuse(
                    503,
                    f"this device server was started without the {kind} wire, so it has no "
                    f"{kind} frames",
                    unit=unit,
                )
            why = (
                "no head-camera depth frame has arrived: depth comes from the oak_stereo unit "
                "only (the oak unit sends colour alone)"
                if depth
                else "no head-camera frame has arrived: the camera unit (oak, or oak_stereo for "
                "colour with depth) is not running"
            )
            return refuse(503, f"{why}; {_ask('start it')}", unit=unit)
        age = hv.capture_age_s(frame[0], now)
        if age is None:
            return refuse(
                503,
                f"the newest {kind} frame carries no capture time, so its age is unknown; "
                + _ask(f"restart {sender}"),
                unit=unit,
            )
        if age > hv.OAK_STALE_S:
            return refuse(
                503,
                f"the newest {kind} frame was captured {age:.1f} s ago (stale beyond "
                f"{hv.OAK_STALE_S:g} s by capture time): {sender} has stopped sending; "
                + _ask("check it"),
                unit=unit,
                age_s=round(age, 2),
            )
        if age < -hv.OAK_STALE_S:  # a capture time ahead of this clock is no age at all
            return refuse(
                503,
                f"the newest {kind} frame's capture time is {-age:.1f} s ahead of this "
                f"computer's clock; " + _ask(f"restart {sender}"),
                unit=unit,
                age_s=round(age, 2),
            )
    else:
        try:
            seq = int(q.get("seq"))
        except ValueError:
            return refuse(400, f"?seq= takes a frame number, not {q.get('seq')[:24]!r}")
        pins = getattr(box, "head_pins", None)
        if pins is None:  # no looks: the ring alone can still hold one seq of two runs
            pins = hv.PinStore()
        # without run=, the ring's frames of this seq (of the topic served) count too: a look
        # pinned (old run, 2) and the ring holds (new run, 2) is two pictures under one number,
        # as two pins are
        ring = [] if named else tap.recent(topic)
        held = [f[0].get("run") for f in ring if f[0].get("seq") == seq]
        pin, fate, why = pins.lookup(seq, named, now, current=current, held=held)
        if fate == "ambiguous":
            runs = pins.runs_of(seq, held, now)
            return refuse(
                409,
                f"frame {seq} is held from {len(runs)} camera runs ({', '.join(runs)}): the "
                "camera restarted between them, so seq alone does not name one picture; add run= "
                "for the one you mean (each look and each reply here reports its frame's run)",
                seq=seq,
                runs=runs,
            )
        never = fate == "never"
        if pin is not None:
            frame = pin.depth if depth else pin.rgb
            if frame is None:  # pinned before its depth arrived: the ring may hold it since
                frame = tap.by_seq(topic, seq, run=pin.run)
        else:
            frame = tap.by_seq(topic, seq, run=run)
        if frame is None:
            if depth and (pin is not None or tap.by_seq("oak_rgb", seq, run=run) is not None):
                why = (
                    f"frame {seq} has no depth frame: the oak_stereo unit sends depth with every "
                    "second frame, and the oak unit none"
                )
            elif never:
                # never pinned: the pin store's "look, then..." is for the look tool's callers
                why = (
                    f"frame {seq} is not held: only the camera's newest {HISTORY[topic]} frames "
                    f"are kept, and the frames a look pinned (for {hv.PIN_TTL_S / 60.0:g} min)"
                )
            return refuse(404, why, seq=seq, run=run)

    meta, payload, _t_rx = frame
    fseq, frun = meta.get("seq"), meta.get("run")
    t_cap = hv.capture_time(meta)
    age = None if t_cap is None else now - t_cap
    if depth:
        # the arrays a look's depth.npz holds, by the same code: an unknown lens is 'unknown'
        # with NaN K and dist there and here, never guessed raw or pinhole
        arrays = _head_depth_arrays(meta, payload)
        if arrays is None:
            w, h = meta.get("w"), meta.get("h")
            return refuse(
                503,
                f"depth frame {fseq} is malformed ({len(payload)} bytes for {w}x{h} u16); "
                + _ask("restart the oak_stereo unit"),
                unit=unit,
            )
        arrays.update(
            age_s=_np.float64(_np.nan if age is None else age),
            pinned=pin is not None,
            note=_OAK_DEPTH_NOTE,
        )
        # uncompressed: 7 ms against savez_compressed's 132 ms for a 1280x800 frame (measured on
        # a Mac), and the jailed agent reads over loopback
        buf = _io.BytesIO()
        _np.savez(buf, **arrays)
        return Response(buf.getvalue(), media_type="application/octet-stream")

    if pin is not None and pin.depth is not None:
        has_depth = True
    else:
        has_depth = tap.by_seq("oak_depth", fseq, run=frun) is not None
    calib, why = hv.load_calib_for(meta, calib_path)
    info = {
        "K": meta.get("K"),
        "dist": meta.get("dist"),
        "geometry": meta.get("geometry"),
        "model": meta.get("model"),
        "depth": has_depth,
        "calibration": "ok" if calib is not None else why,
        "calib_id": calib.calib_id if calib is not None else None,
    }
    return Response(
        payload,
        media_type="image/jpeg",
        headers={
            "X-Oak-Seq": str(fseq),
            "X-Oak-Run": str(frun or ""),
            "X-Oak-T-Cap": "" if t_cap is None else f"{t_cap:.6f}",
            "X-Oak-Age-S": "" if age is None else f"{age:.3f}",
            "X-Oak-Width": str(meta.get("w", "")),
            "X-Oak-Height": str(meta.get("h", "")),
            "X-Oak-Device": str(meta.get("device_id") or ""),
            "X-Oak-Pinned": "true" if pin is not None else "false",
            # ASCII JSON (json.dumps escapes the rest), so the header stays latin-1
            "X-Oak-Meta": _json.dumps(info, separators=(",", ":")),
        },
    )


def build_app(box: Toolbox):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    app = FastAPI(title="asena-device")
    names = set(tool_names(box))

    @app.get("/tools")
    async def tools() -> JSONResponse:
        return JSONResponse(
            {
                "tools": sorted(names),
                "toolset": box.toolset_name,
                "now": time.time(),  # the device clock
                "phase": getattr(box, "phase", "idle"),
            }
        )

    @app.post("/tool/{name}")
    async def call_tool(name: str, c: ToolCall) -> JSONResponse:
        if name not in names:
            return JSONResponse(
                {"status": "error", "message": f"unknown tool '{name}' — see GET /tools"},
                status_code=404,
            )
        try:
            out = await getattr(box, name)(**(c.params or {}))
        except TypeError as exc:  # bad params: say which
            return JSONResponse({"status": "error", "message": f"{name}: {exc}"}, status_code=400)
        except Exception as exc:  # noqa: BLE001 — a tool bug is a reply, not a crash
            log.exception("tool %s failed", name)
            return JSONResponse({"status": "error", "message": f"{name}: {exc}"}, status_code=500)
        # the SKILL path: a skill's calls come through HERE. The staged images are not popped
        # and dropped: they stay staged (the HTTP reply carries their count, not their bytes),
        # and the panel gets its thumbnails from the same choke point the MCP path uses.
        _publish_result(name, out, box, pop=False)
        return JSONResponse({"status": "ok", "text": out, "n_images": len(box._attach_slot())})

    @app.get("/raw/{what}")
    async def raw(what: str, request: Request):
        """RAW SENSOR DATA FOR AGENT-WRITTEN CODE. The skill
        jail's only egress is this server, so this is where a skill's
        numpy gets its arrays: an LLM cannot read a million points, but
        code it writes can compute over them. Read-only sensor state; no
        motion authority lives here.

          /raw/grid  the SLAM occupancy grid: npz with hits/seen/
                     height_dm/base_dm planes + res_m/half_m/pose
          /raw/pano  the current equirect as JPEG bytes
          /raw/oak, /raw/oak_depth, /raw/oak_calib
                     the head OAK's raw frame, its depth, its calibration
                     (_raw_oak)

        LOOPBACK IS OPEN, THE LAN IS NOT. uvicorn binds 0.0.0.0, so
        without the gate this would serve a live panorama to anything
        that can route to the Thor. A blanket token requirement is the
        wrong fix: a jailed skill has no home directory to read a token
        from, and :5580 is its ONLY permitted egress — gating loopback
        would kill the skill lane outright, which is the whole
        reason this endpoint exists. So the split follows the threat:
        127.0.0.1 is already inside the jail's blast radius and stays
        open, while a remote caller (the operator on the Mac, who does
        hold the token) must present it.
        """
        from fastapi.responses import Response

        host = (request.client.host if request.client else "") or ""
        if host not in ("127.0.0.1", "::1", "localhost"):
            want = _phase_token()
            got = request.headers.get("x-asena-token") or request.query_params.get("token") or ""
            if want and got.strip() != want:
                return JSONResponse(
                    {
                        "status": "error",
                        "error": "auth",
                        "message": "/raw is loopback-open and token-gated "
                        "from the network; pass ?token= or the "
                        "X-Asena-Token header",
                    },
                    status_code=403,
                )
        if what == "grid":
            r = await box.probe.acall("slam_grid_raw", {}, rcv_ms=8000)
            if r.get("status") != "ok":
                return JSONResponse(
                    {"status": "error", "message": r.get("message")}, status_code=503
                )
            import base64 as _b64
            import io as _io

            import numpy as _np

            n = int(r["n"])
            a = _np.frombuffer(_b64.b64decode(r["planes_b64"]), _np.uint8)
            planes = {}
            for i, name in enumerate(r.get("plane_order") or []):
                if a.size >= (i + 1) * n * n:
                    planes[name] = a[i * n * n : (i + 1) * n * n].reshape(n, n)
            mp = r.get("map_pose") or {}
            buf = _io.BytesIO()
            _np.savez_compressed(
                buf,
                res_m=r["res_m"],
                half_m=r["half_m"],
                age_s=r.get("age_s", -1.0),
                pose_xy=_np.asarray(mp.get("position") or [_np.nan] * 2, dtype=_np.float32)[:2],
                # not `or`: it would publish a legitimate heading of 0.0
                # as NaN, and a skill's arithmetic would silently produce
                # NaN coordinates whenever the robot faced +x
                heading_deg=float(
                    mp["heading_deg"] if mp.get("heading_deg") is not None else _np.nan
                ),
                **planes,
            )
            return Response(buf.getvalue(), media_type="application/octet-stream")
        if what == "pano":
            # The WIRE frame, untouched (2880x1440 when the X5 is up). The facade path below caps
            # at 1600 px — fine for the pano TOOL the model looks at, wrong for an agent that
            # measures (it would receive 1600x800).
            tap = getattr(box, "tap", None)
            got = tap.latest("rgb360") if tap is not None else None
            if got is not None and got[1] and (time.time() - got[2]) <= RAW_PANO_STALE_S:
                meta, payload, t_rx = got
                return Response(
                    payload,
                    media_type="image/jpeg",
                    headers={
                        "X-Pano-Width": str(meta.get("w", "")),
                        "X-Pano-Height": str(meta.get("h", "")),
                        "X-Pano-Seq": str(meta.get("seq", "")),
                        "X-Pano-Age-S": f"{time.time() - t_rx:.2f}",
                        "X-Pano-Source": "wire",
                    },
                )
            r = await box.main.acall("pano", {"max_w": 2048}, rcv_ms=20000)
            if r.get("status") != "ok":
                return JSONResponse(
                    {"status": "error", "message": r.get("message")}, status_code=503
                )
            import base64 as _b64

            return Response(_b64.b64decode(r["jpeg_b64"]), media_type="image/jpeg")
        if what in ("scan", "pose", "body"):
            return _raw_from_tap(what, request, getattr(box, "tap", None))
        if what in ("oak", "oak_depth", "oak_calib"):
            import asyncio

            return await asyncio.to_thread(_raw_oak, what, request, box)
        return JSONResponse(
            {
                "status": "error",
                "message": f"unknown raw kind {what!r} — grid, pano, scan, pose, body, oak, "
                "oak_depth or oak_calib",
            },
            status_code=404,
        )

    #: coding-agent harness annotations: accepted tokenless from
    #: loopback. They carry NO authority — an artifact record, a task
    #: boundary the agent declared, its own claim of completion. The
    #: human's verdict is NOT here: it comes from the deck with the token.
    HARNESS_KINDS = (
        "artifact",
        "task_start",
        "task_declared_done",
        "tool_call",
        "reflection",
        "agent_text",
    )

    def _off_robot(request) -> bool:
        """True for a caller that is not on this computer (and for every caller when no token is
        configured: a dev/test run, no robot). The harness kinds ride tokenless only from
        loopback."""
        if not _phase_token():
            return True
        host = getattr(getattr(request, "client", None), "host", "") or ""
        return not (host.startswith("127.") or host in ("::1", "localhost"))

    @app.post("/operator/note")
    async def operator_note(c: ToolCall, request: Request) -> JSONResponse:
        """The human-fact lane: the deck's verdicts and notes (task_verdict, human_note)
        and the coding-agent harness's annotations land on /operator/events so they
        ride the bag beside everything else. NOT a tool — a human's facts are token-gated, and
        an agent that could emit them could forge its own custody record; the harness kinds ride
        tokenless from loopback only."""
        want = _phase_token()
        p = dict(c.params or {})
        given = str(p.pop("token", ""))
        kind = str(p.pop("kind", "note"))
        if want and given != want:
            harness_ok = kind in HARNESS_KINDS and not _off_robot(request)
            if not harness_ok:
                return JSONResponse({"status": "error", "error": "auth"}, status_code=403)
        if kind == "task_start":
            box._reset_image_budget()  # a new task gets a fresh image budget
        # the kind passes THROUGH, stamped with who sent it: prefixing it
        # would mean the bag carries `operator_llm_usage` while every
        # extractor keys on `llm_usage`, i.e. a lane that records
        # everything and matches nothing
        box._emit(kind, src="watchdog", **p)
        return JSONResponse({"status": "ok", "kind": kind})

    @app.post("/phase")
    async def set_phase(c: ToolCall) -> JSONResponse:
        """Phase control, idle | reflection — an ENDPOINT, deliberately not a
        tool: the agent must not be able to lift its own reflection
        motion gate.

        TOKEN-GATED, because "not a tool" is not enough: agent code CAN
        reach :5580, so it could POST phase=idle to lift the gate
        mid-reflection. The token is the same gate token the
        facade uses — readable by the operator, unreadable by the jailed agent.
        """
        want = _phase_token()
        if want and str((c.params or {}).get("token", "")) != want:
            return JSONResponse(
                {
                    "status": "error",
                    "error": "auth",
                    "message": "phase control requires the gate token",
                },
                status_code=403,
            )
        phase = str((c.params or {}).get("phase", ""))
        # Both phases are least-privileged, so a caller on the robot holding the token may set
        # either: `idle` grants no motion of its own, and `just groot-mode` sets it to clear a
        # stale reflection gate; `reflection` CLOSES motion — the Codex runner
        # (scripts/coding_agent/run_agent_codex.py) runs on the Thor and has no client-side gate
        # of its own, so a refused POST here would leave its reflection running with motion live.
        # The token check above still stands: the jailed agent holds none.
        if phase not in ("idle", "reflection"):
            return JSONResponse(
                {"status": "error", "message": f"unknown phase {phase!r}"}, status_code=400
            )
        box.phase = phase
        box._emit("phase", phase=phase)
        return JSONResponse({"status": "ok", "phase": phase})

    _mount_mcp(app, box, names)
    return app


def _publish_result(name, out, box, pop=True):
    """The panel line + thumbnails, from ONE choke point both serving
    surfaces hit (if only the MCP wrapper published, a skill's images
    would reach neither the operator nor the deck)."""
    try:
        imgs = box.take_attachments() if pop else list(box._attach_slot())
        thumbs = []
        if imgs:
            import base64 as _b64
            import io as _io

            from PIL import Image as _Im

            for i in imgs[:4]:
                try:
                    im = _Im.open(_io.BytesIO(i["data"]))
                    im.thumbnail((120, 120))
                    b = _io.BytesIO()
                    im.convert("RGB").save(b, "JPEG", quality=55)
                    thumbs.append(
                        {"label": i.get("label", ""), "b64": _b64.b64encode(b.getvalue()).decode()}
                    )
                except Exception:  # noqa: BLE001
                    continue
        # 1500, not 220: a reader of this lane (the bag replay's result
        # rows) shows the full text — an event cap below the display cap
        # shows a silent cut
        box._emit("tool_result", tool=name, result=str(out)[:1500], thumbs=thumbs)
        return imgs
    except Exception:  # noqa: BLE001
        return []


def _phase_token() -> str:
    """The gate token, or '' when there is none (sim/dev). Read per call
    so a token created after startup takes effect."""
    from pathlib import Path as _P

    try:
        return _P("~/.asena/gate_token").expanduser().read_text().strip()
    except OSError:
        return ""


def _mount_mcp(app, box: Toolbox, names: set) -> None:
    """MCP surface, optional: without the `mcp` extra the HTTP surface still
    works.

    TWO THINGS THE OBVIOUS MOUNT GETS WRONG (either one still logs
    "mounted" while every request 404s or crashes):
      * FastMCP's streamable app serves at its own INTERNAL "/mcp" path,
        so app.mount("/mcp", ...) puts the endpoint at /mcp/mcp and a 404
        at /mcp. streamable_http_path="/" lands it at the mount point.
      * The session manager is started by the sub-app's LIFESPAN, which
        Starlette does not run for mounted apps — every request would raise
        "Task group is not initialized". The parent app's lifespan enters
        it explicitly (composed with any existing lifespan).
    """
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        log.info("mcp extra not installed — HTTP surface only")
        return
    # Host-header checking OFF: MCP's DNS-rebinding guard defaults to
    # localhost-only, and this server is also reached at the Thor's LAN
    # address (a client on the Mac) — the guard would 421 such a client (it
    # exists for browser-context servers; this is a LAN service reached by
    # SDK, and everything dangerous is token-gated at the facade regardless).
    try:
        from mcp.server.transport_security import TransportSecuritySettings

        sec = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    except ImportError:
        sec = None
    srv = FastMCP(
        "asena-device", stateless_http=True, streamable_http_path="/", transport_security=sec
    )
    from mcp.server.fastmcp import Image as McpImage

    def _with_images(fn, n):
        # the RAW EYES delivery: a tool that staged images returns
        # [text, *images] so the agent sees the pixels the device saw,
        # not a prose relay of them
        import functools

        @functools.wraps(fn)
        async def wrapped(*a, **k):
            out = await fn(*a, **k)
            # the RESULT line on the event lane — the conversation is
            # what makes the feed readable, not the counters. One choke
            # point for every tool.
            imgs = _publish_result(n, out, box, pop=True)
            operator_imgs = [i for i in imgs if not i.get("panel_only")]
            if not operator_imgs:
                return out
            return [out] + [McpImage(data=i["data"], format=i["format"]) for i in operator_imgs]

        return wrapped

    for n in sorted(names):
        fn = getattr(box, n)
        # FastMCP reads the signature/docstring for the tool schema; bound
        # methods carry both — functools.wraps preserves them through the
        # image wrapper.
        # structured_output=False: the tools are annotated `-> str`, and
        # FastMCP otherwise builds an output SCHEMA from that — a
        # [text, *images] return then fails pydantic validation ("Error
        # executing tool") instead of becoming image content blocks.
        # The in-process MCP test covers it (annotation surgery on the
        # wrapper does not help: inspect.signature follows __wrapped__
        # back to the original).
        srv.tool(name=n, structured_output=False)(_with_images(fn, n))
    sub = srv.streamable_http_app()
    app.mount("/mcp", sub)

    import contextlib

    prev_lifespan = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def _with_mcp(a):
        try:
            async with prev_lifespan(a):
                async with srv.session_manager.run():
                    yield

        finally:
            pass

    app.router.lifespan_context = _with_mcp
    log.info("MCP surface mounted at /mcp (%d tools)", len(names))


def start_lane_beacon(box: Toolbox, lane: str, period_s: float = 30.0) -> threading.Thread:
    """Tell the facade which lane runs, and keep telling it: the facade puts the agent's
    arm and jaw cards up only while this lane is fresh. The assertion expires on the facade if
    this process dies."""

    def loop() -> None:
        while True:
            try:
                box.probe.call("set_lane", {"lane": lane})
            except Exception as exc:  # noqa: BLE001 — the facade may not be up yet
                log.warning("lane beacon: %s", exc)
            time.sleep(period_s)

    th = threading.Thread(target=loop, daemon=True, name="lane-beacon")
    th.start()
    return th


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=5580)
    ap.add_argument("--facade-probe", default="tcp://127.0.0.1:5566")
    ap.add_argument("--facade-main", default="ipc:///tmp/asena-g1-nav.sock")
    ap.add_argument("--events-pub", default="tcp://0.0.0.0:5581")
    ap.add_argument(
        "--lidar-wire",
        default=DeviceConfig.lidar_wire,
        help="lidar/SLAM PUB wire to tap for /raw/scan|pose (empty disables)",
    )
    ap.add_argument(
        "--body-wire",
        default=DeviceConfig.body_wire,
        help="body PUB wire to tap for /raw/body (empty disables)",
    )
    ap.add_argument(
        "--camera-wire",
        default=DeviceConfig.camera_wire,
        help="360 camera PUB wire: /raw/pano serves its frame untouched (empty disables)",
    )
    ap.add_argument(
        "--oak-wire",
        default=DeviceConfig.oak_wire,
        help="the head OAK's colour PUB wire: /raw/oak serves its frame untouched; "
        "empty disables it and the head tools",
    )
    ap.add_argument(
        "--oak-depth-wire",
        default=DeviceConfig.oak_depth_wire,
        help="the head OAK's depth PUB wire (the oak_stereo unit): /raw/oak_depth (empty disables)",
    )
    ap.add_argument(
        "--head-calib",
        default=DeviceConfig.head_calib_path,
        help="the installed head-camera calibration (asena.head_oak_calib/1): /raw/oak_calib "
        "serves it; missing or untrustworthy, pointing refuses and the image still works",
    )
    ap.add_argument(
        "--twin-drive",
        default=DeviceConfig.twin_drive,
        help="the twin drive's REP (e.g. tcp://127.0.0.1:5662); with --twin-socket "
        "this serves the twin_* tools (the agent's experiment room)",
    )
    ap.add_argument(
        "--twin-socket",
        default=DeviceConfig.twin_socket,
        help="the twin sim loop's control socket (e.g. ipc:///tmp/asena-simloop.sock)",
    )
    ap.add_argument(
        "--twin-body-wire",
        default=DeviceConfig.twin_body_wire,
        help="the twin drive's body PUB (e.g. tcp://127.0.0.1:5673) for rehearsal landings",
    )
    ap.add_argument(
        "--toolset",
        default="raw",
        choices=("raw",),
        help="raw serves the coding agent the raw-sensor toolset, the only one",
    )
    a = ap.parse_args()
    cfg = DeviceConfig(
        facade_probe=a.facade_probe,
        facade_main=a.facade_main,
        events_pub=a.events_pub,
        http_port=a.port,
        toolset=a.toolset,
        lidar_wire=a.lidar_wire,
        body_wire=a.body_wire,
        camera_wire=a.camera_wire,
        oak_wire=a.oak_wire,
        oak_depth_wire=a.oak_depth_wire,
        head_calib_path=a.head_calib,
        twin_drive=a.twin_drive,
        twin_socket=a.twin_socket,
        twin_body_wire=a.twin_body_wire,
    )
    box = build_toolbox(cfg)
    wires = (cfg.lidar_wire, cfg.body_wire, cfg.camera_wire, cfg.oak_wire, cfg.oak_depth_wire)
    if any(wires) or "gripper" in getattr(box, "lanes", ()):
        from asena.device.tap import WireTap

        # the gripper telemetry rides the same tap, keyed "gripper:<side>": the jaw width
        # head_look draws, and the reading gripper() checks before its card and reads after it.
        # A device that SERVES gripper starts the tap even with no sensor wire, or every call
        # would refuse 'taps no sensor wires' behind a listed tool. The served lane decides, not
        # the configured pair: the CLI sets no gripper wire, so the config's pair rides every
        # unit, and gating on the pair would start a tap unconditionally
        box.tap = WireTap(*wires, gripper_wires=dict(cfg.gripper_wires)).start()
    start_lane_beacon(box, "coding_agent")
    logging.basicConfig(level=logging.INFO)
    log.info("toolset=%s", box.toolset_name)
    app = build_app(box)
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="info")


if __name__ == "__main__":
    main()
