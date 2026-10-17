"""The twin lane — the agent's experiment room.

Reaches two things and nothing else: the twin DRIVE (the same drive_server code as the real one,
`--profile twin --iface lo`, its own ports) and the twin's SIM LOOP (the scene protocol). A
rehearsal here moves only the simulated robot: the twin drive publishes on loopback, and refuses
to arm or move when a real-interface SONIC sits on its planner port (twin_guard.py). No path from
this module leads to the real drive.

The measured joints of the simulated robot come from the twin drive's body wire, tapped the same
way the real body wire is — so the landing report of a rehearsal is computed by the same code as
a real play's.
"""

from __future__ import annotations

import asyncio
import math
import time

from asena.device.wire import Endpoint

#: how often a rehearsal samples the twin's body wire: the device lane's rate
SAMPLE_PERIOD_S = 0.05


class TwinError(RuntimeError):
    """The twin refused or is not ready; the message is what the agent should read."""


def quat_tilt_deg(q) -> float:
    """Angle between a body's z axis and world up, from a w-x-y-z quaternion."""
    w, x, y, z = (float(v) for v in q)
    zz = 1 - 2 * (x * x + y * y)
    return round(math.degrees(math.acos(max(-1.0, min(1.0, zz)))), 1)


def scene_text(scene: dict) -> str:
    """The twin's scene for the agent: every object in the ROBOT's body frame, then the robot."""
    lines = []
    for o in scene.get("objects", []):
        c = o.get("center_body") or o.get("center_world") or [0, 0, 0]
        sz = o.get("size") or [0, 0, 0]
        kind = "fixed" if o.get("fixed") else f"free, {o.get('mass_kg', 0):.2g} kg"
        lines.append(
            f"- {o['name']}: {kind}, {sz[0]:.2f}×{sz[1]:.2f}×{sz[2]:.2f} m at body "
            f"({c[0]:+.2f}, {c[1]:+.2f}, z {c[2]:.2f}) yaw {o.get('yaw_deg_body', 0):+.0f}°"
        )
    if not lines:
        lines.append("- (empty)")
    r = scene.get("robot") or {}
    pf = scene.get("pool_free") or {}
    pos = r.get("position") or [0, 0, 0]
    lines.append(
        f"robot (sim world): ({pos[0]:.2f}, {pos[1]:.2f}), yaw {r.get('yaw_deg', 0):+.0f}°, "
        f"pelvis z {pos[2]:.2f} · slots free: {pf.get('static', '?')} fixed, "
        f"{pf.get('free', '?')} movable"
    )
    return "\n".join(lines)


def scene_delta_text(before: dict, after: dict) -> str:
    """What moved between two scene readbacks (free objects only)."""
    b = {o["name"]: o for o in before.get("objects", [])}
    out = []
    for o in after.get("objects", []):
        if o.get("fixed") or o["name"] not in b:
            continue
        p0, p1 = b[o["name"]]["center_world"], o["center_world"]
        dz = p1[2] - p0[2]
        dxy = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        tilt = quat_tilt_deg(o.get("quat") or [1, 0, 0, 0])
        verb = "rose" if dz > 0.02 else "dropped" if dz < -0.02 else "stayed level"
        out.append(
            f"{o['name']}: {verb} {abs(dz) * 100:.1f} cm, slid {dxy * 100:.1f} cm, tilt {tilt}°"
        )
    return "; ".join(out) if out else "no free object moved"


def to_validator_scene(scene: dict) -> list[dict]:
    """The twin's objects as the arm validator's scene: fixed ones must not be entered, free ones
    are the things a motion means to meet (touch=True)."""
    out = []
    for o in scene.get("objects", []):
        out.append(
            {
                "name": o["name"],
                "center": list(o.get("center_body") or o["center_world"]),
                "size": list(o["size"]),
                "yaw_deg": float(o.get("yaw_deg_body", 0.0)),
                "touch": not bool(o.get("fixed")),
            }
        )
    return out


class TwinLane:
    def __init__(
        self,
        drive_addr: str,
        sim_addr: str,
        body_wire: str = "",
        token_file: str = "~/.asena/gate_token",
    ) -> None:
        self.drive_addr, self.sim_addr, self.body_wire = drive_addr, sim_addr, body_wire
        self.drive = Endpoint(drive_addr, default_rcv_ms=8000)
        self.sim = Endpoint(sim_addr, default_rcv_ms=5000)
        self.tap = None
        # the twin drive gates motion behind the same token as the real one; the lane holds it
        # because a rehearsal is not a person's act — the person armed the twin drive
        self._token = None
        try:
            import pathlib

            tok = pathlib.Path(token_file).expanduser().read_text().strip()
            self._token = tok or None
        except OSError:
            self._token = None
        if body_wire:
            from asena.device.tap import WireTap

            self.tap = WireTap(None, body_wire).start()

    # --- the scene protocol -------------------------------------------------------------------
    async def _sim(self, action: str, **params) -> dict:
        r = await self.sim.acall(action, params)
        if r.get("status") != "ok":
            raise TwinError(f"twin sim: {r.get('message', 'no reply')} — is the sim loop up?")
        return r

    async def scene_set(self, objects: list[dict], replace: bool = True) -> dict:
        return await self._sim("scene_set", objects=objects, replace=replace)

    async def scene_get(self) -> dict:
        return await self._sim("scene_get")

    async def scene_move(self, name: str, center=None, yaw_deg=None, frame: str = "body") -> dict:
        return await self._sim("scene_move", name=name, center=center, yaw_deg=yaw_deg, frame=frame)

    async def scene_remove(self, name: str) -> dict:
        return await self._sim("scene_remove", name=name)

    async def scene_reset(self) -> dict:
        return await self._sim("scene_reset")

    async def body(self, name: str) -> dict:
        return await self._sim("get_body", name=name)

    async def sim_state(self) -> dict:
        return await self._sim("get_state")

    async def render(self, view: str = "third", width: int = 640, height: int = 480) -> bytes:
        """One PNG frame of the twin from a preset camera (the sim loop renders offscreen)."""
        import base64

        r = await self.sim.acall(
            "render", {"view": view, "width": int(width), "height": int(height)}, rcv_ms=15000
        )
        if r.get("status") != "ok":
            raise TwinError(f"twin render: {r.get('message', 'no reply')}")
        return base64.b64decode(r["png_b64"])

    # --- the twin drive -------------------------------------------------------------------------
    async def drive_status(self) -> dict:
        r = await self.drive.acall("get_state", {})
        if r.get("status") != "ok":
            raise TwinError(f"twin drive: {r.get('message', 'no reply')} — is drive_twin up?")
        return r

    async def ready(self, settle_s: float = 6.0) -> str | None:
        """None when a rehearsal can run; otherwise what the PERSON has to do first. Waits up
        to settle_s for the simulated robot to stand still after a step — the drive refuses
        upper-body motion while the base moves."""
        try:
            st = await self.sim_state()
        except TwinError as exc:
            return str(exc)
        if not st.get("dropped") or float(st.get("pelvis_z", 0.0)) < 0.6:
            return (
                "the simulated robot is not standing (still on the band, or fallen) — the person "
                "starts SONIC in sim mode, arms the twin drive and drops the band "
                "(just groot-twin-arm; just groot-twin-ctl drop)"
            )
        try:
            d = await self.drive_status()
        except TwinError as exc:
            return str(exc)
        if not d.get("armed") or not d.get("sonic_started"):
            return (
                "the twin drive is not armed/started — a person's act: just groot-twin-arm "
                f"(armed={d.get('armed')}, sonic_started={d.get('sonic_started')})"
            )
        if d.get("job"):
            return "the twin is still moving (a job is active) — wait, then retry"
        t0 = time.monotonic()
        while True:
            v = (d.get("odom") or {}).get("velocity")
            speed = math.hypot(float(v[0]), float(v[1])) if v and len(v) >= 2 else 0.0
            if speed <= 0.08:
                return None
            if time.monotonic() - t0 > settle_s:
                return f"the simulated robot is still moving ({speed:.2f} m/s) — wait, then retry"
            await asyncio.sleep(0.25)
            try:
                d = await self.drive_status()
            except TwinError as exc:
                return str(exc)

    def _motion_params(self, **params) -> dict:
        """Motion params for the twin drive, with the gate token when the lane has one."""
        tok = getattr(self, "_token", None)
        return {**params, "token": tok} if tok else dict(params)

    async def _wait_job(self, timeout_s: float, sampler=None) -> dict:
        """Poll the twin drive until its job ends; return the final status."""
        t0 = time.monotonic()
        seen_job = False
        last = {}
        while time.monotonic() - t0 < timeout_s:
            if sampler is not None:
                sampler()
            last = await self.drive.acall("get_state", {}, rcv_ms=2000)
            job = last.get("job") if last.get("status") == "ok" else None
            if job:
                seen_job = True
            elif seen_job or time.monotonic() - t0 > 1.0:
                return last
            await asyncio.sleep(0.1)
        raise TwinError(f"twin drive: the job did not end within {timeout_s:.0f} s")

    async def rehearse_upper_body(self, rows: list, hold: bool, duration_s: float) -> dict:
        from asena.device import upper_body as _ub

        before = await self.scene_get()
        samples: list = []
        stamps: list = []

        def sample() -> None:
            # only a NEW body sample, stamped with its capture time: one read twice would pass for
            # an arm standing still in the settled landing
            if self.tap is None:
                return
            got = _ub.measured_frame(self.tap, 0.5, after_t=stamps[-1] if stamps else None)
            if got is not None:
                samples.append(got[0])
                stamps.append(got[1])

        async def sample_loop() -> None:
            # its own 20 Hz task, as the device lane samples (tools.py): folded into the job poll
            # it would run under 10 Hz (0.1 s plus the status RPC), and a 0.3 s settled window
            # would hold 2-3 samples — "too few" on every rehearsal
            while True:
                sample()
                await asyncio.sleep(SAMPLE_PERIOD_S)

        sampler = asyncio.create_task(sample_loop())
        try:
            # the arm's pose BEFORE the motion, sampled first: the landing's start is read from
            # these, never from the first samples after the submit, which may already move. Up
            # to a second for them; without them the landing says so.
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.0:
                recent = [s for s in stamps if s >= time.time() - _ub.REST_WINDOW_S]
                if len(recent) >= _ub.REST_MIN_SAMPLES:
                    break
                await asyncio.sleep(SAMPLE_PERIOD_S)
            t_go = time.time()  # the body wire's clock: both are this computer's
            r = await self.drive.acall(
                "upper_body_traj",
                self._motion_params(rows=rows, hold=bool(hold), tag="twin_rehearsal"),
            )
            if r.get("status") != "ok":
                raise TwinError(f"twin drive refused: {r.get('message')}")
            final = await self._wait_job(duration_s + 8.0)
            await asyncio.sleep(0.5)  # the drive's tail and the arm's lag are still worth reading
        finally:
            sampler.cancel()
        after = await self.scene_get()
        return {
            "result": final.get("last_result"),
            "samples": samples,
            "stamps": stamps,
            "t_go": t_go,
            "scene_before": before,
            "scene_after": after,
        }

    async def rehearse_nudge(self, turn_deg: float, forward_m: float) -> dict:
        before = await self.scene_get()
        st0 = await self.drive_status()
        r = await self.drive.acall(
            "move_delta",
            self._motion_params(dx=float(forward_m), dy=0.0, dtheta_deg=float(turn_deg)),
        )
        if r.get("status") != "ok":
            raise TwinError(f"twin drive refused: {r.get('message')}")
        final = await self._wait_job(30.0)
        await asyncio.sleep(0.5)
        st1 = await self.drive_status()
        after = await self.scene_get()
        o0, o1 = st0.get("odom") or {}, st1.get("odom") or {}
        p0, p1 = o0.get("position") or [0, 0, 0], o1.get("position") or [0, 0, 0]
        return {
            "result": final.get("last_result"),
            "moved_m": round(math.hypot(p1[0] - p0[0], p1[1] - p0[1]), 3),
            "turned_deg": round(
                math.degrees(float(o1.get("yaw", 0.0)) - float(o0.get("yaw", 0.0))), 1
            ),
            "scene_before": before,
            "scene_after": after,
        }
