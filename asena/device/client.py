"""`from asena.device.client import Robot` — what a cached skill imports.

A workspace skill is ordinary Python that drives the robot through THIS
client and nothing else: it holds no gate token, knows no ZMQ endpoint, and
reaches only the device server's HTTP surface. Everything a skill can do, the
operator can do by hand — the test path IS the production path.

Sync on purpose: skills are scripts, not event loops.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request


class DeviceError(RuntimeError):
    """The server refused or failed a call. Skills may catch it; the message
    carries the backend's verbatim refusal prose."""


class Robot:
    def __init__(self, base: str = "http://127.0.0.1:5580", timeout_s: float = 330.0) -> None:
        self.base = base.rstrip("/")
        self.timeout_s = timeout_s

    def _raw_headers(self) -> dict:
        """/raw is open on loopback and token-gated from the network. A
        SKILL is always loopback and has no home directory to read a
        token from, so this returns {} there and costs it nothing; the
        operator on the Mac reaches the Thor over the LAN and does hold
        the token."""
        import pathlib

        try:
            tok = pathlib.Path("~/.asena/gate_token").expanduser().read_text().strip()
        except OSError:
            return {}
        return {"X-Asena-Token": tok} if tok else {}

    def raw_grid(self) -> dict:
        """The SLAM occupancy grid as numpy arrays — the compute loop's
        input. Returns {hits, seen, height_dm, base_dm (n x n uint8),
        res_m, half_m, pose_xy, heading_deg, age_s}.

        FRAME, derived from the accumulator and pinned by a test
        (tests/coding_agent/test_grid_frame_contract.py): global_map.add_scan
        indexes i by x and j by y_raw, and the map frame negates y
        (y_map = -y_raw):

            row i, column j  ->  x = -half_m + (i + 0.5)*res_m
                                 y = +half_m - (j + 0.5)*res_m

        i.e. ROWS run +x DOWN the array (row 0 is the most negative x)
        and COLUMNS run -y (col 0 is the largest y). Rendering tip: for a
        conventional top-down map (x right, y up, row 0 displayed at the
        top as PIL/imshow do) plain arr.T is already correct, with no
        flip (the pin test covers this tip too). pose_xy is map-frame;
        height_dm/base_dm are decimetres of structure top and
        underside."""
        import io

        import numpy as np

        req = urllib.request.Request(f"{self.base}/raw/grid", headers=self._raw_headers())
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            data = r.read()
        z = np.load(io.BytesIO(data))
        return {k: z[k] for k in z.files}

    def raw_pano(self) -> bytes:
        """The current equirectangular frame, JPEG bytes (open with PIL) — the WIRE frame,
        untouched (2880x1440 when the X5 is up; the `pano` tool shows a reduced copy instead).

        ALIGNMENT CAVEAT (refs/frames.md): the 360 camera's yaw against
        the body/lidar is a nominal mount constant, not a calibrated
        extrinsic — bearings computed from pano pixels are decide-where-
        to-look quality (a few degrees at best), never measurement
        quality. The grid is the geometric truth; at 10 m, 5° of yaw
        error is ~0.9 m sideways."""
        req = urllib.request.Request(f"{self.base}/raw/pano", headers=self._raw_headers())
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return r.read()

    # ---- coding-agent raw reads: sensor data, no authority, no tool names
    def _raw_npz(self, path: str) -> dict:
        import io

        import numpy as np

        req = urllib.request.Request(f"{self.base}{path}", headers=self._raw_headers())
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            data = r.read()
        z = np.load(io.BytesIO(data), allow_pickle=False)
        return {k: z[k] for k in z.files}

    def _raw_json(self, path: str) -> dict:
        import json as _json

        req = urllib.request.Request(f"{self.base}{path}", headers=self._raw_headers())
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return _json.loads(r.read())

    def raw_scan(self, frame: str = "body") -> dict:
        """The newest lidar window. frame="body": float32 (N,4) x,y,z,intensity
        in YOUR frame (x forward, y left, z up; the lidar sits 1.23 m above the
        floor, refs/sensors.md). frame="map": the SLAM-registered scan (N,3) in
        the MAP frame — x, y exactly as goto() and state() use them, z DOWN
        (the map is the raw SLAM frame, refs/frames.md). frame="flu": the same
        scan right-handed, z up, for geometry — a goto goal from it is (x, -y).
        Keys: pts, t, age_s, frame (+ window_s)."""
        kind = frame if frame in ("map", "flu") else "body"
        return self._raw_npz(f"/raw/scan?frame={kind}")

    def raw_pose(self) -> dict:
        """{x, y, heading_deg, t, age_s, flu: {x, y, z_up, heading_deg}} — the SLAM
        pose in the map frame, the same numbers state() reports (y right, heading
        clockwise-positive); `flu` is the right-handed copy for geometry. Trust
        x, y, heading; not z or tilt."""
        return self._raw_json("/raw/pose")

    def raw_body(self) -> dict:
        """{q[29], dq[29], quat_wxyz, rpy, gyro, odom_position, odom_yaw,
        mode_machine, t, age_s} — joint order == the MuJoCo model's (refs/robot/)."""
        return self._raw_json("/raw/body")

    # ---- the head camera: the raw frame, its depth, its calibration
    def _raw_get(self, path: str):
        """(body, headers) of one /raw read. A refusal (no frame, a stale one, a frame not held,
        no calibration) raises DeviceError with the server's own words."""
        req = urllib.request.Request(f"{self.base}{path}", headers=self._raw_headers())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as exc:
            body = exc.read()
            try:
                msg = json.loads(body).get("message")
            except (ValueError, AttributeError):
                msg = body.decode(errors="replace")[:300]
            raise DeviceError(f"{path}: {msg}") from exc

    @staticmethod
    def _frame_query(seq, run) -> str:
        from urllib.parse import urlencode

        params = {k: v for k, v in (("seq", seq), ("run", run)) if v not in (None, "")}
        return f"?{urlencode(params)}" if params else ""

    def raw_oak(self, seq: int | None = None, run: str | None = None) -> dict:
        """One frame of the head camera (the OAK in your head, looking down at your hands),
        exactly as the camera sent it.

        Returns {jpeg (bytes; open with PIL), seq, run, t_cap, age_s, w, h, device_id, pinned,
        K (3x3), dist, geometry, model, depth, calibration, calib_id}. The image is the RAW,
        distorted 1280x800 CAM_A frame; K and dist (all 14 of OpenCV's coefficients) describe
        it, pixel centres at integers. asena.sensors.oak_geometry maps pixels to rays and back
        with that model (numpy only). (run, seq) names the frame: seq restarts when the camera
        unit does, run never repeats. t_cap is when the camera saw it (this computer's clock),
        age_s how long ago that was.

        seq=None: the newest frame, refused once it is more than 2 s old by t_cap. seq=N: that
        frame however old, while the server holds it: the camera's newest few frames, and the
        frames a look pinned (pinned=True). Without run, seq=N must name one frame: when the
        server holds that seq from two camera runs (the unit restarted), it is refused and you
        pass run= (the run your frame came with). depth says whether raw_oak_depth(seq, run) will
        serve this frame's depth now. calibration is "ok" when the installed calibration
        (raw_oak_calib) was solved in this image, else why not; without it, a pixel is not a
        direction in your torso frame.

        Raises DeviceError when the camera unit is not running (the person starts it), the frame
        is gone, or seq without run names frames of two camera runs."""
        import numpy as np

        data, h = self._raw_get(f"/raw/oak{self._frame_query(seq, run)}")
        info = json.loads(h.get("X-Oak-Meta") or "{}")

        def num(key, cast=float):
            v = h.get(key)
            return cast(v) if v not in (None, "") else None

        return {
            "jpeg": data,
            "seq": num("X-Oak-Seq", int),
            "run": h.get("X-Oak-Run") or None,
            "t_cap": num("X-Oak-T-Cap"),
            "age_s": num("X-Oak-Age-S"),
            "w": num("X-Oak-Width", int),
            "h": num("X-Oak-Height", int),
            "device_id": h.get("X-Oak-Device") or None,
            "pinned": h.get("X-Oak-Pinned") == "true",
            "K": None if info.get("K") is None else np.asarray(info["K"], np.float64),
            "dist": None if info.get("dist") is None else np.asarray(info["dist"], np.float64),
            "geometry": info.get("geometry"),
            "model": info.get("model"),
            "depth": bool(info.get("depth")),
            "calibration": info.get("calibration"),
            "calib_id": info.get("calib_id"),
        }

    def raw_oak_depth(self, seq: int | None = None, run: str | None = None) -> dict:
        """The head camera's stereo depth (the oak_stereo unit only), for the frame of the same
        (run, seq) as raw_oak's: {depth_mm (uint16 h x w, millimetres along the camera's z,
        0 = none), seq, run, t_cap, age_s, K, dist, geometry, baseline_m, fx_mono, aligned_to,
        pinned, note}.

        Its pixels are NOT the colour frame's: map a colour pixel to its ray with the colour
        frame's K and dist, then into this image with THIS K and dist
        (asena.sensors.oak_geometry.to_depth_pixel). geometry "unknown" (K and dist NaN) means
        this image's lens is not known: do not map pixels into it. Depth comes with every second
        colour frame; for a pair, read the newest depth, then raw_oak(seq=its seq, run=its run).
        seq=None: the newest depth frame, refused once more than 2 s old. seq=N follows
        raw_oak's rule: without run it must name one frame. Raises DeviceError when there is
        none, or when seq without run names frames of two camera runs."""
        import io

        import numpy as np

        data, _h = self._raw_get(f"/raw/oak_depth{self._frame_query(seq, run)}")
        z = np.load(io.BytesIO(data), allow_pickle=False)
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}

    def raw_oak_calib(self) -> dict:
        """The head camera's installed calibration (schema asena.head_oak_calib/1): its pose in
        your torso frame (T_torso_cam_optical, 4x4, p_torso = T @ [p_cam; 1], OpenCV optical
        axes: x right, y down, z forward), the camera it was solved for (device_id, width,
        height, K, dist), its quality (1-sigma position and rotation per torso axis) and its
        provenance. asena.sensors.head_oak_calib loads it from a file (load_head_calib) and maps
        pixels to rays in the torso frame (HeadCalib.ray_torso). Raises DeviceError ("not
        calibrated: ...") when none is installed or the installed one is not trustworthy."""
        data, _h = self._raw_get("/raw/oak_calib")
        return json.loads(data)

    def call(self, tool: str, **params) -> str:
        body = json.dumps({"params": params}).encode()
        req = urllib.request.Request(
            f"{self.base}/tool/{tool}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            raise DeviceError(f"{tool}: {exc.read().decode()[:300]}") from exc
        except Exception as exc:  # noqa: BLE001
            raise DeviceError(f"{tool}: {exc}") from exc
        if out.get("status") != "ok":
            raise DeviceError(f"{tool}: {out.get('message')}")
        return out.get("text", "")

    def __getattr__(self, name: str):
        """Any unknown attribute is a TOOL NAME — `r.pano(max_w=1024)` is
        `r.call("pano", max_w=1024)`.

        Two jobs. (1) A skill that calls a tool as a method works wherever
        the tool is served, instead of dying on an AttributeError that
        reads as a platform fault. (2) When the tool is NOT served — a
        lane this server does not serve, a name that never existed — the
        failure is the SAME DeviceError a wrong tool name gives, because
        this client must not be an oracle for which tools exist (which is
        also why it carries no named tool wrappers).
        """
        if name.startswith("_"):
            raise AttributeError(name)

        def _tool(**params):
            return self.call(name, **params)

        _tool.__name__ = name
        return _tool

    # NO NAMED TOOL WRAPPERS beyond the core above: an agent can dir() this
    # class, and a method named for a tool the server does not serve would
    # make the client an answer key of tool names. call(tool, **params) is
    # the whole contract; GET /tools on the device is the live capability
    # list. A capability the platform does not serve is one the agent
    # INVENTS, and its name must be the agent's own.
