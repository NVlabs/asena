"""Headless GEAR-SONIC sim loop with remote drop control — the
physics twin's world.

Upstream's `run_sim_loop.py` is interactive: the robot hangs from a virtual
elastic band until a human presses '9' in the MuJoCo viewer to drop it onto the
floor (after starting the SONIC policy). Headless there is no viewer and no
stdin, so the robot stays suspended forever and every walk command stalls.

This runner reuses upstream's own pieces (SimWrapper + SimulatorFactory from
gear_sonic, started as a THREAD) and adds a minimal ZMQ REP so the drop/lift
protocol — and, for the twin, the scene's free bodies — are scriptable:

    {"action": "drop"}      -> handle_keyboard_button("9")  (toggle band; robot falls)
    {"action": "key", "key": "9"|"backspace"|...}           (raw passthrough)
    {"action": "ping"}      -> {"pong": true}
    {"action": "get_state"} -> {"dropped": bool, "sim_time": s, "pelvis_z": m}
    {"action": "list_bodies"}                    -> {"bodies": [...]}
    {"action": "get_body", "name": "carton"}     -> {"pos", "quat", "yaw_deg", "sim_time"}
    {"action": "reset_body", "name": "carton", "pos": [x,y,z], "quat": [w,x,y,z]}
                                                 -> re-places a free body (twin retries)
    the agent-editable scene (twin_scene.py — a pool compiled into the world file):
    {"action": "scene_set", "objects": [{"name","center","size","yaw_deg","fixed","mass_kg",
                                         "friction","frame": "body"|"world"}], "replace": true}
    {"action": "scene_get"} · {"action": "scene_move", "name", "center"?, "yaw_deg"?, "frame"?}
    {"action": "scene_remove", "name"} · {"action": "scene_clear"} · {"action": "scene_reset"}
    {"action": "render", "view": "third"|"front"|"side"|"top"|"head", "width", "height"}
                                                 -> {"png_b64"}: one frame (EGL offscreen)

LOOPBACK ONLY, BY CONSTRUCTION. The twin shares the
robot's own computer with the real DDS network: this process always binds the
loopback interface, whatever the upstream yaml says. Both worlds may be live at
once (the real SONIC on the wire, the sim SONIC on loopback); what is refused is
a SONIC on a NON-loopback interface subscribed to the TWIN's planner port — the
real controller wired to the twin (twin_guard.py).

Run from the GR00T repo root in .venv_sim (see the Thor's `sim_loop` unit in
stack_supervisor.py; `just groot-twin-up` starts it):
    .venv_sim/bin/python <this file> [--socket ipc:///tmp/capra-simloop.sock]
        [--robot-scene <xml>] [--domain-id N]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # twin_scene.py lives here

from twin_guard import LOOPBACK, wrong_world_sonic  # noqa: E402  (sys.path above)

# --- the twin's rendered view: offscreen MuJoCo, no viewer, PNG bytes ---------------------------
VIEWS = {
    # free cameras orbit the pelvis: (azimuth, elevation, distance). MuJoCo's azimuth is the
    # direction the camera LOOKS (0 = along +x, the robot's heading), so a chase view from
    # behind-left looks forward-right (-45) and "front" looks back at the robot (180).
    "third": (-45.0, -20.0, 3.0),  # behind-left, the operator's chase view
    "front": (180.0, -15.0, 2.6),  # in front of the robot, facing it
    "side": (-90.0, -10.0, 2.8),  # from the robot's left
    "top": (90.0, -89.0, 4.0),  # straight down
    "head": None,  # the model's own head_camera (looks 45° down: teleop's view)
    "ego": "ego",  # a forward-looking camera at the head, along the robot's heading
}
_renderers: dict = {}


def png_bytes(rgb) -> bytes:
    """A minimal PNG encoder (8-bit RGB), dependency-free."""
    import struct
    import zlib

    h, w = rgb.shape[0], rgb.shape[1]
    raw = b"".join(b"\x00" + bytes(rgb[y].tobytes()) for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def render_view(env, view: str = "third", width: int = 640, height: int = 480) -> bytes:
    """One frame of the twin from a preset camera, as PNG. The renderer is created on first
    use per size (EGL context on this thread; MUJOCO_GL=egl in the unit's env)."""
    import mujoco

    if view not in VIEWS:
        raise KeyError(f"view must be one of {sorted(VIEWS)}")
    # the offscreen framebuffer is sized by the model (<visual><global offwidth/offheight>,
    # 640x480 unless the world says otherwise): a larger request is a hard error, so clamp
    max_w, max_h = int(env.mj_model.vis.global_.offwidth), int(env.mj_model.vis.global_.offheight)
    width, height = max(64, min(max_w, int(width))), max(64, min(max_h, int(height)))
    key = (width, height)
    r = _renderers.get(key)
    if r is None:
        r = _renderers[key] = mujoco.Renderer(env.mj_model, height, width)
    cam = mujoco.MjvCamera()
    if VIEWS[view] == "ego":
        # a free camera whose position works out to the head: lookat 2 m ahead along the
        # heading, distance 2 m, azimuth = heading, a slight downward elevation
        head = env.mj_data.xpos[env.mj_model.body("torso_link").id].copy()
        head[2] += 0.45
        q = env.mj_data.xquat[env.mj_model.body("pelvis").id]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]))
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [head[0] + 2 * math.cos(yaw), head[1] + 2 * math.sin(yaw), head[2] - 0.35]
        cam.distance, cam.azimuth, cam.elevation = 2.0, math.degrees(yaw), -10.0
    elif VIEWS[view] is None:
        cid = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
        if cid < 0:
            raise KeyError("the model has no head_camera")
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = cid
    else:
        az, el, dist = VIEWS[view]
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = env.mj_data.xpos[env.mj_model.body("pelvis").id]
        cam.lookat[2] = max(0.5, float(cam.lookat[2]) - 0.2)
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
    r.update_scene(env.mj_data, camera=cam)
    return png_bytes(r.render())


def _body_pose(env, name: str) -> dict:
    import mujoco

    bid = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise KeyError(f"no body named {name!r}")
    d = env.mj_data
    pos = [float(v) for v in d.xpos[bid]]
    w, x, y, z = (float(v) for v in d.xquat[bid])
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return {
        "pos": pos,
        "quat": [w, x, y, z],
        "yaw_deg": math.degrees(yaw),
        "sim_time": float(d.time),
    }


def _reset_body(env, name: str, pos, quat) -> dict:
    """Re-place a FREE body (its freejoint's qpos) and zero its velocity.

    Written from the control thread while the main thread steps physics: a
    13-float write, racing one mj_step at most — acceptable for re-setting a
    carton between tries, and why this never touches the robot's joints.
    """
    import mujoco

    m, d = env.mj_model, env.mj_data
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise KeyError(f"no body named {name!r}")
    if m.body_jntnum[bid] < 1 or m.jnt_type[m.body_jntadr[bid]] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"body {name!r} has no freejoint — only free bodies can be re-placed")
    j = m.body_jntadr[bid]
    q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    pos = [float(x) for x in (pos or d.xpos[bid])]
    quat = [float(x) for x in (quat or [1.0, 0.0, 0.0, 0.0])]
    if len(pos) != 3 or len(quat) != 4:
        raise ValueError("pos needs 3 numbers, quat needs 4 (w x y z)")
    d.qpos[q : q + 3] = pos
    d.qpos[q + 3 : q + 7] = quat
    d.qvel[v : v + 6] = 0.0
    return {"pos": pos, "quat": quat}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--socket", default="ipc:///tmp/capra-simloop.sock")
    ap.add_argument(
        "--env-name", default=None, help="override SimLoopConfig.env_name (default: upstream's)"
    )
    ap.add_argument(
        "--robot-scene",
        default=None,
        help="override wbc ROBOT_SCENE with a merged scene xml "
        "(from scripts/scene/make_sonic_scene_xml.py or "
        "scripts/g1/twin_box_scene.py); "
        "absolute paths pass through untouched",
    )
    ap.add_argument(
        "--twin-sonic-port",
        type=int,
        default=5656,
        help="the twin drive's planner PUB port; a non-loopback SONIC on it is refused",
    )
    ap.add_argument(
        "--domain-id",
        type=int,
        default=None,
        help="DDS domain for the twin (default: upstream yaml's)",
    )
    args = ap.parse_args()

    busy = wrong_world_sonic(args.twin_sonic_port)
    if busy:
        print(
            f"[sim-loop] REFUSED: a SONIC deploy process on a NON-loopback interface is subscribed "
            f"to the twin's planner port {args.twin_sonic_port} (pid/iface: {busy}) — that is the "
            "REAL robot's controller wired to the twin. Relaunch it in sim mode.",
            flush=True,
        )
        sys.exit(2)

    # upstream imports — resolvable when run from the GR00T repo root in.venv_sim
    import zmq
    from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model
    from gear_sonic.scripts.run_sim_loop import ArgsConfig, SimWrapper
    from gear_sonic.utils.mujoco_sim.simulator_factory import SimulatorFactory

    cfg = ArgsConfig(enable_onscreen=False)
    if args.env_name:
        cfg.env_name = args.env_name
    wbc = cfg.load_wbc_yaml()
    wbc["ENV_NAME"] = cfg.env_name
    wbc["ENABLE_ONSCREEN"] = False
    # loopback, always — see the module docstring
    if wbc.get("INTERFACE") not in LOOPBACK:
        print(f"[sim-loop] yaml INTERFACE={wbc.get('INTERFACE')!r} overridden to 'lo'", flush=True)
    wbc["INTERFACE"] = "lo"
    if args.domain_id is not None:
        wbc["DOMAIN_ID"] = int(args.domain_id)
    if args.robot_scene:
        # BaseSimulator does Path(GEAR_SONIC_ROOT)/ROBOT_SCENE — an absolute
        # path passes through, so merged scene xmls can live anywhere reachable
        wbc["ROBOT_SCENE"] = args.robot_scene
        print(f"[sim-loop] ROBOT_SCENE override: {args.robot_scene}", flush=True)
    print(f"[sim-loop] DDS domain {wbc.get('DOMAIN_ID')} on {wbc['INTERFACE']}", flush=True)

    sim_wrapper = SimWrapper(
        robot_model=instantiate_g1_robot_model(),
        env_name=cfg.env_name,
        config=wbc,
        onscreen=False,
        offscreen=wbc.get("ENABLE_OFFSCREEN", False),
        enable_image_publish=False,
    )
    sim = sim_wrapper.sim
    env = sim.sim_env  # upstream's env: mj_model / mj_data / handle_keyboard_button

    # the agent-editable scene: the pool compiled into the world file, seeded from
    # its.meta.json (table, carton) so scene_reset returns to the fixture
    import json as _json

    from twin_scene import TwinScene

    meta = None
    meta_path = str(wbc.get("ROBOT_SCENE") or "") + ".meta.json"
    if os.path.isfile(meta_path):
        meta = _json.load(open(meta_path))
    scene = TwinScene(env.mj_model, env.mj_data, meta)
    print(
        f"[sim-loop] scene pool: {len(scene.static_slots)} static, {len(scene.free_slots)} free; "
        f"objects: {sorted(scene.objects) or 'none'}",
        flush=True,
    )

    def control() -> None:
        rep = zmq.Context.instance().socket(zmq.REP)
        rep.bind(args.socket)
        print(
            f"[sim-loop] control REP on {args.socket} "
            "(drop = toggle elastic band; get_body/reset_body for scene bodies)",
            flush=True,
        )
        dropped = False  # robot starts suspended on the band
        while True:
            req = rep.recv_json()
            # fields at the top level (twin_ctl) or under "params" (the device server's Endpoint)
            req = {**req, **(req.get("params") or {})} if isinstance(req, dict) else {}
            action = str(req.get("action", ""))
            try:
                if action == "ping":
                    out = {"status": "ok", "pong": True}
                elif action == "get_state":
                    out = {
                        "status": "ok",
                        "dropped": dropped,
                        "sim_time": float(env.mj_data.time),
                        "pelvis_z": float(env.mj_data.qpos[2]),
                    }
                elif action == "drop":
                    sim.handle_keyboard_button("9")
                    dropped = not dropped
                    out = {"status": "ok", "dropped": dropped}
                elif action == "key":
                    key = str(req.get("key", ""))
                    sim.handle_keyboard_button(key)
                    if key == "9":
                        dropped = not dropped
                    out = {"status": "ok"}
                elif action == "list_bodies":
                    import mujoco

                    names = [
                        mujoco.mj_id2name(env.mj_model, mujoco.mjtObj.mjOBJ_BODY, i)
                        for i in range(env.mj_model.nbody)
                    ]
                    out = {"status": "ok", "bodies": [n for n in names if n]}
                elif action == "get_body":
                    name = scene.body_name(str(req.get("name", "")))
                    out = {"status": "ok", **_body_pose(env, name)}
                elif action == "reset_body":
                    name = scene.body_name(str(req.get("name", "")))
                    out = {
                        "status": "ok",
                        **_reset_body(env, name, req.get("pos"), req.get("quat")),
                    }
                elif action == "scene_set":
                    placed = scene.set(
                        list(req.get("objects") or []), replace=bool(req.get("replace", True))
                    )
                    out = {"status": "ok", "placed": placed, "scene": scene.get()}
                elif action == "scene_get":
                    out = {"status": "ok", **scene.get()}
                elif action == "scene_move":
                    out = {
                        "status": "ok",
                        "object": scene.move(
                            str(req.get("name", "")),
                            req.get("center"),
                            req.get("yaw_deg"),
                            str(req.get("frame", "body")),
                        ),
                    }
                elif action == "scene_remove":
                    out = {"status": "ok", **scene.remove(str(req.get("name", "")))}
                elif action == "scene_clear":
                    out = {"status": "ok", "removed": scene.clear()}
                elif action == "scene_reset":
                    out = {"status": "ok", "placed": scene.reset(), "scene": scene.get()}
                elif action == "render":
                    import base64

                    png = render_view(
                        env,
                        str(req.get("view", "third")),
                        int(req.get("width", 640)),
                        int(req.get("height", 480)),
                    )
                    out = {
                        "status": "ok",
                        "view": str(req.get("view", "third")),
                        "png_b64": base64.b64encode(png).decode(),
                        "sim_time": float(env.mj_data.time),
                    }
                else:
                    out = {"status": "error", "message": f"unknown action '{action}'"}
            except Exception as e:  # noqa: BLE001 — never leave REP un-replied
                out = {"status": "error", "message": f"{type(e).__name__}: {e}"}
            rep.send_json(out)

    threading.Thread(target=control, daemon=True).start()
    # blocks: runs upstream's main sim loop in this (main) thread
    SimulatorFactory.start_simulator(sim, as_thread=False)


if __name__ == "__main__":
    main()
