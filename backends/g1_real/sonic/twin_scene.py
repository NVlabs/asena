"""twin_scene.py — the agent-editable scene of the physics twin.

The world file (scripts/g1/twin_box_scene.py) compiles a POOL of parked objects:

    static_<k>   mocap bodies — tables, walls, a closed door. Moved by mocap_pos/quat, never by
                 physics; collisions OFF while parked.
    free_<k>     free-joint bodies — cartons, anything that may move. Moved by qpos, then physics.
                 Parked far away, resting on the floor.

Edits touch mjModel/mjData in place — geom_size, geom_friction, geom_contype/conaffinity,
body_mass/body_inertia (+ mj_setConst), mocap_pos/quat, qpos/qvel — so a change takes
milliseconds and the robot keeps standing under SONIC. MuJoCo cannot add bodies at run time; what
the pool cannot express (meshes, a hinged door) is a new world file and a sim-loop restart.

Names: the agent's names map to slots; the world's `.meta.json` seeds the map (table, carton).
Frames: "world" (the sim world) or "body" — the sim ROBOT's base frame (x forward, y left, z up
from the floor), converted with the robot's root free joint pose. The robot's free joint must be
the model's FIRST joint (upstream's own scene guarantees it; asserted here).

Thread-safety: edits are written from the control thread while the main thread steps physics — a
handful of floats racing one mj_step. Meant for between motions, like every scene change.
"""

from __future__ import annotations

import math

import mujoco

STATIC_COLL = (
    2,
    1,
)  # contype, conaffinity — collide with the robot and free bodies, not each other
FREE_COLL = (1, 1)
PARK_X = 30.0  # parked objects live out here, 2 m apart
DEFAULT_MASS_KG = 1.0
DEFAULT_FRICTION = (0.8, 0.005, 0.0001)


def yaw_quat(yaw_rad: float) -> list[float]:
    return [math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2)]


def quat_yaw(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def box_inertia(mass: float, size) -> list[float]:
    """Diagonal inertia of a solid box of FULL sizes (sx, sy, sz) about its centre."""
    sx, sy, sz = (float(v) for v in size)
    k = mass / 12.0
    return [k * (sy * sy + sz * sz), k * (sx * sx + sz * sz), k * (sx * sx + sy * sy)]


class TwinScene:
    def __init__(self, model, data, meta: dict | None = None) -> None:
        self.m, self.d = model, data
        assert self.m.njnt > 0 and self.m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE, (
            "the robot's free joint must be the model's first joint"
        )
        self.static_slots = self._slots("static_", mocap=True)
        self.free_slots = self._slots("free_", mocap=False)
        self.objects: dict[str, dict] = {}
        self.initial: list[dict] = []
        if meta and meta.get("objects"):
            self.initial = [dict(o) for o in meta["objects"]]
            for o in self.initial:  # the world file already placed them; only seed the map
                slot = o.get("slot")
                if slot in self.static_slots or slot in self.free_slots:
                    self.objects[o["name"]] = {
                        "slot": slot,
                        "size": [float(v) for v in o["size"]],
                        "fixed": bool(o.get("fixed", slot.startswith("static_"))),
                        "mass_kg": float(o.get("mass_kg", 0.0)),
                        "friction": [float(v) for v in o.get("friction", DEFAULT_FRICTION)],
                    }

    # --- pool ------------------------------------------------------------------------------
    def _slots(self, prefix: str, mocap: bool) -> list[str]:
        out = []
        for b in range(self.m.nbody):
            name = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b)
            if not (name and name.startswith(prefix)):
                continue
            if mocap and self.m.body_mocapid[b] < 0:
                continue
            if not mocap and (
                self.m.body_jntnum[b] < 1
                or self.m.jnt_type[self.m.body_jntadr[b]] != mujoco.mjtJoint.mjJNT_FREE
            ):
                continue
            out.append(name)
        return sorted(out, key=lambda n: int(n.rsplit("_", 1)[1]))

    def _bid(self, slot: str) -> int:
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, slot)

    def _gid(self, slot: str) -> int:
        b = self._bid(slot)
        assert self.m.body_geomnum[b] >= 1, f"{slot} has no geom"
        return int(self.m.body_geomadr[b])

    def _free_slot(self, fixed: bool) -> str:
        used = {o["slot"] for o in self.objects.values()}
        for s in self.static_slots if fixed else self.free_slots:
            if s not in used:
                return s
        kind = "static" if fixed else "free"
        raise ValueError(
            f"no {kind} slot left (pool of {len(self.static_slots if fixed else self.free_slots)})"
        )

    # --- frames ----------------------------------------------------------------------------
    def robot_pose(self) -> tuple[list[float], float]:
        q = self.d.qpos
        return [float(q[0]), float(q[1]), float(q[2])], quat_yaw(q[3:7])

    def to_world(self, center, yaw_deg: float, frame: str) -> tuple[list[float], float]:
        cx, cy, cz = (float(v) for v in center)
        if frame == "world":
            return [cx, cy, cz], math.radians(yaw_deg)
        if frame != "body":
            raise ValueError(f"frame must be 'world' or 'body', not {frame!r}")
        (rx, ry, _rz), ryaw = self.robot_pose()
        c, s = math.cos(ryaw), math.sin(ryaw)
        return [rx + c * cx - s * cy, ry + s * cx + c * cy, cz], ryaw + math.radians(yaw_deg)

    def to_body(self, pos_w, yaw_w: float) -> tuple[list[float], float]:
        (rx, ry, _rz), ryaw = self.robot_pose()
        dx, dy = float(pos_w[0]) - rx, float(pos_w[1]) - ry
        c, s = math.cos(-ryaw), math.sin(-ryaw)
        return [c * dx - s * dy, s * dx + c * dy, float(pos_w[2])], yaw_w - ryaw

    # --- placement -------------------------------------------------------------------------
    def _place(self, slot: str, pos_w, yaw_w: float) -> None:
        b = self._bid(slot)
        quat = yaw_quat(yaw_w)
        if slot.startswith("static_"):
            # a mocap body's pose lives in DATA (mocap_pos/quat), but a loop that resets data from
            # the MODEL each step (mj_resetData copies body_pos into mocap_pos) would put it back —
            # write both, so the placement holds whoever owns the step
            mid = self.m.body_mocapid[b]
            self.d.mocap_pos[mid] = pos_w
            self.d.mocap_quat[mid] = quat
            self.m.body_pos[b] = pos_w
            self.m.body_quat[b] = quat
        else:
            j = self.m.body_jntadr[b]
            q, v = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
            self.d.qpos[q : q + 3] = pos_w
            self.d.qpos[q + 3 : q + 7] = quat
            self.d.qvel[v : v + 6] = 0.0

    def _park(self, slot: str) -> None:
        k = int(slot.rsplit("_", 1)[1])
        g = self._gid(slot)
        if slot.startswith("static_"):
            self.m.geom_contype[g], self.m.geom_conaffinity[g] = 0, 0
            self._place(slot, [PARK_X + 2 * k, 20.0, -1.0], 0.0)
        else:
            self.m.geom_size[g] = [0.05, 0.05, 0.05]
            self._place(slot, [PARK_X + 2 * k, -20.0, 0.06], 0.0)

    def set(self, objects: list[dict], replace: bool = True) -> list[dict]:
        if replace:
            self.clear()
        placed = []
        for o in objects:
            name = str(o.get("name") or "")
            if not name:
                raise ValueError("every object needs a name")
            fixed = bool(o.get("fixed", False))
            size = [float(v) for v in o["size"]]
            if len(size) != 3 or min(size) <= 0:
                raise ValueError(f"{name}: size must be three positive numbers (full extents, m)")
            existing = self.objects.get(name)
            if existing and existing["fixed"] != fixed:
                self.remove(name)
                existing = None
            slot = existing["slot"] if existing else self._free_slot(fixed)
            pos_w, yaw_w = self.to_world(
                o["center"], float(o.get("yaw_deg", 0.0)), o.get("frame", "body")
            )
            g, b = self._gid(slot), self._bid(slot)
            self.m.geom_size[g] = [v / 2 for v in size]
            friction = [float(v) for v in o.get("friction", DEFAULT_FRICTION)]
            self.m.geom_friction[g] = friction
            mass = 0.0
            if fixed:
                self.m.geom_contype[g], self.m.geom_conaffinity[g] = STATIC_COLL
            else:
                self.m.geom_contype[g], self.m.geom_conaffinity[g] = FREE_COLL
                mass = float(o.get("mass_kg", DEFAULT_MASS_KG))
                if mass <= 0:
                    raise ValueError(f"{name}: mass_kg must be positive")
                self.m.body_mass[b] = mass
                self.m.body_inertia[b] = box_inertia(mass, size)
            self._place(slot, pos_w, yaw_w)
            self.objects[name] = {
                "slot": slot,
                "size": size,
                "fixed": fixed,
                "mass_kg": mass,
                "friction": friction,
            }
            placed.append(
                {
                    "name": name,
                    "slot": slot,
                    "center_world": [round(v, 4) for v in pos_w],
                    "yaw_deg_world": round(math.degrees(yaw_w), 2),
                    "fixed": fixed,
                    "mass_kg": mass,
                }
            )
        # mj_setConst derives the mass-dependent model constants — but it also RESETS the data it
        # is given to qpos0 (verified): run it on scratch data, never on the live world,
        # or the standing robot snaps back to its spawn pose
        mujoco.mj_setConst(self.m, mujoco.MjData(self.m))
        return placed

    def move(
        self, name: str, center=None, yaw_deg: float | None = None, frame: str = "body"
    ) -> dict:
        o = self._need(name)
        cur = self.get_one(name)
        if center is None and yaw_deg is None:
            raise ValueError("move needs center and/or yaw_deg")
        if center is None:
            pos_w, _ = cur["center_world"], None
            yaw_w = self.to_world([0, 0, 0], yaw_deg, frame)[1]
        else:
            pos_w, yaw_w = self.to_world(center, yaw_deg if yaw_deg is not None else 0.0, frame)
            if yaw_deg is None:
                yaw_w = math.radians(cur["yaw_deg_world"])
        self._place(o["slot"], pos_w, yaw_w)
        return self.get_one(name)

    def remove(self, name: str) -> dict:
        o = self._need(name)
        self._park(o["slot"])
        del self.objects[name]
        return {"removed": name, "slot": o["slot"]}

    def clear(self) -> int:
        n = len(self.objects)
        for name in list(self.objects):
            self.remove(name)
        return n

    def reset(self) -> list[dict]:
        return self.set(
            [{**o, "frame": o.get("frame", "world")} for o in self.initial], replace=True
        )

    # --- readback --------------------------------------------------------------------------
    def _need(self, name: str) -> dict:
        if name not in self.objects:
            raise KeyError(f"no object named {name!r} (have: {sorted(self.objects) or 'none'})")
        return self.objects[name]

    def body_name(self, name: str) -> str:
        """An agent name -> the pool slot's body name; anything else passes through."""
        return self.objects[name]["slot"] if name in self.objects else name

    def _pose_of(self, slot: str) -> tuple[list[float], list[float]]:
        """The COMMANDED pose — what we set and what the next step uses — not the last
        forward pass's xpos, which lags an edit until the main thread steps."""
        b = self._bid(slot)
        if slot.startswith("static_"):
            mid = self.m.body_mocapid[b]
            return [float(v) for v in self.d.mocap_pos[mid]], [
                float(v) for v in self.d.mocap_quat[mid]
            ]
        j = self.m.body_jntadr[b]
        q = self.m.jnt_qposadr[j]
        return [float(v) for v in self.d.qpos[q : q + 3]], [
            float(v) for v in self.d.qpos[q + 3 : q + 7]
        ]

    def get_one(self, name: str) -> dict:
        o = self._need(name)
        pos_w, quat = self._pose_of(o["slot"])
        yaw_w = quat_yaw(quat)
        pos_b, yaw_b = self.to_body(pos_w, yaw_w)
        return {
            "name": name,
            "slot": o["slot"],
            "fixed": o["fixed"],
            "size": o["size"],
            "mass_kg": o["mass_kg"],
            "friction": o["friction"],
            "center_world": [round(v, 4) for v in pos_w],
            "yaw_deg_world": round(math.degrees(yaw_w), 2),
            "center_body": [round(v, 4) for v in pos_b],
            "yaw_deg_body": round(math.degrees(yaw_b), 2),
            "quat": quat,
        }

    def get(self) -> dict:
        (rx, ry, rz), ryaw = self.robot_pose()
        return {
            "objects": [self.get_one(n) for n in self.objects],
            "robot": {
                "position": [round(rx, 4), round(ry, 4), round(rz, 4)],
                "yaw_deg": round(math.degrees(ryaw), 2),
            },
            "pool_free": {
                "static": len(self.static_slots) - sum(o["fixed"] for o in self.objects.values()),
                "free": len(self.free_slots) - sum(not o["fixed"] for o in self.objects.values()),
            },
            "sim_time": float(self.d.time),
        }
