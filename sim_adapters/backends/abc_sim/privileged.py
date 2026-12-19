"""The shared read-only privileged tools (sim_adapters/privileged_spec.py) for ABC-Sim episodes.

Entities are all task objects discovered on the live MuJoCo model (free bodies such as plates/mugs/bottles
and fixture bodies such as dish_rack/table/bin). Because ABC-Sim randomizers can reload the MJCF XML on
every reset (varying object counts, mesh variants, and scales), ``AbcSimScene`` checks
``env.model_generation`` and refreshes its body/geom/finger maps whenever the model changes.
Every call runs on the env's owner thread and never steps physics.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from sim_adapters.privileged import PrivilegedTools, SceneProvider, mat_to_wxyz, register

FRAME = "world (ABC-Sim tabletop frame: z up, metres)"


class AbcSimScene(SceneProvider):
    frame_convention = FRAME

    def __init__(self, env: Any, mj: Any = None) -> None:
        if mj is None:
            import mujoco as mj
        self.env = env
        self.mj = mj
        self._gen = -1
        self.bodies: dict[str, int] = {}
        self.geoms: dict[str, list[int]] = {}
        self.geom_name: dict[int, str] = {}
        self.free: set[str] = set()
        self.robot_bodies: set[int] = set()
        self.fingers: dict[str, set[int]] = {"left": set(), "right": set()}
        self._ensure_synced()

    def _ensure_synced(self) -> None:
        gen = getattr(self.env, "model_generation", 0)
        if self._gen == gen and self.bodies:
            return
        self._gen = gen
        m = self.env.model
        mj = self.mj
        self.bodies = {name: int(bid) for name, bid in self.env.object_body.items()}
        # Include child bodies of each named entity (excluding robot bodies and other claimed bodies)
        claimed = set(self.bodies.values()) | set(self.env.robot_bodies)
        self.geoms = {}
        for name, bid in self.bodies.items():
            members = {bid}
            for b in range(1, m.nbody):
                if b in claimed and b != bid:
                    continue
                cur = b
                while cur != 0 and cur != bid:
                    cur = int(m.body_parentid[cur])
                if cur == bid:
                    members.add(b)
            self.geoms[name] = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in members]
        self.geom_name = {g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)}
        self.free = {
            name
            for name, bid in self.bodies.items()
            if any(
                int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE)
                for j in range(m.njnt)
                if int(m.jnt_bodyid[j]) == bid
            )
        }
        self.robot_bodies = set(self.env.robot_bodies)
        self.fingers = {
            "left": set(self.env.finger_geoms[0]),
            "right": set(self.env.finger_geoms[1]),
        }

    # ------------------------------------------------------------------ geometry
    def _geom_points(self, g: int) -> np.ndarray:
        """Points spanning geom g, in world coordinates."""
        m, d = self.env.model, self.env.data
        R = np.asarray(d.geom_xmat[g], dtype=np.float64).reshape(3, 3)
        p = np.asarray(d.geom_xpos[g], dtype=np.float64)
        kind = int(m.geom_type[g])
        size = np.asarray(m.geom_size[g], dtype=np.float64)
        if kind == int(self.mj.mjtGeom.mjGEOM_MESH):
            mesh = int(m.geom_dataid[g])
            start, count = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
            local = np.asarray(m.mesh_vert[start : start + count], dtype=np.float64)
        else:
            if kind == int(self.mj.mjtGeom.mjGEOM_BOX):
                half = size
            elif kind == int(self.mj.mjtGeom.mjGEOM_SPHERE):
                half = np.full(3, size[0])
            elif kind in (int(self.mj.mjtGeom.mjGEOM_CAPSULE), int(self.mj.mjtGeom.mjGEOM_CYLINDER)):
                half = np.array(
                    [size[0], size[0], size[1] + (size[0] if kind == int(self.mj.mjtGeom.mjGEOM_CAPSULE) else 0.0)]
                )
            else:
                half = size
            local = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
        return p + local @ R.T

    def _box_over(self, geoms: list[int], q_wxyz: np.ndarray):
        from sim_adapters.privileged import box_of_points

        if not geoms:
            return None
        return box_of_points(np.concatenate([self._geom_points(g) for g in geoms]), q_wxyz)

    # ------------------------------------------------------------------ entities
    def names(self) -> list[str]:
        self._ensure_synced()
        return list(self.bodies)

    def movable(self, name: str) -> bool:
        self._ensure_synced()
        return name in self.free

    def pose(self, name: str):
        self._ensure_synced()
        b = self.bodies[name]
        return (
            np.asarray(self.env.data.xpos[b], dtype=np.float64).copy(),
            np.asarray(self.env.data.xquat[b], dtype=np.float64).copy(),
        )

    def box(self, name: str):
        self._ensure_synced()
        return self._box_over(self.geoms[name], self.pose(name)[1])

    def features(self, name: str) -> list[str]:
        self._ensure_synced()
        return [self.geom_name[g] for g in self.geoms[name] if self.geom_name[g]]

    def feature_box(self, name: str, feature: str):
        self._ensure_synced()
        g = next(g for g in self.geoms[name] if self.geom_name[g] == feature)
        R = np.asarray(self.env.data.geom_xmat[g], dtype=np.float64).reshape(3, 3)
        return self._box_over([g], mat_to_wxyz(R))

    # ------------------------------------------------------------------ dynamics and contacts
    def velocity(self, name: str):
        self._ensure_synced()
        res = np.zeros(6)
        self.mj.mj_objectVelocity(
            self.env.model, self.env.data, self.mj.mjtObj.mjOBJ_BODY, self.bodies[name], res, 0
        )
        return res[3:6].copy(), res[0:3].copy()

    def _contacts(self) -> set[tuple[int, int]]:
        d = self.env.data
        return {(int(d.contact[i].geom1), int(d.contact[i].geom2)) for i in range(int(d.ncon))}

    def _geoms_of(self, who: str) -> set[int]:
        self._ensure_synced()
        m = self.env.model
        if who == "robot":
            return {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.robot_bodies}
        return set(self.geoms[who])

    def touching(self, a: str, b: str | None) -> bool:
        ga = self._geoms_of(a)
        gb = self._geoms_of(b) if b else None
        for g1, g2 in self._contacts():
            for x, y in ((g1, g2), (g2, g1)):
                if x in ga and y not in ga and (gb is None or y in gb):
                    return True
        return False

    def arms(self) -> list[str]:
        return ["left", "right"]

    def holding(self, name: str, arm: str = "") -> dict[str, bool]:
        self._ensure_synced()
        target = set(self.geoms[name])
        touching = {x for g1, g2 in self._contacts() for x, y in ((g1, g2), (g2, g1)) if y in target}
        # Two-finger hold: at least two distinct finger bodies (or >= 2 finger geoms) touching the object
        out: dict[str, bool] = {}
        for idx, side in enumerate(("left", "right")):
            f_bodies = self.env.finger_bodies[idx]
            touched_bodies = {int(self.env.model.geom_bodyid[g]) for g in (self.fingers[side] & touching)}
            if len(f_bodies) >= 2:
                out[side] = len(touched_bodies) >= 2
            else:
                out[side] = bool(touched_bodies)
        return out

    # ------------------------------------------------------------------ the task
    def success(self) -> bool:
        return bool(self.env.task_completed())

    def step(self) -> int:
        return int(self.env._sim_step_count)

    def success_detail(self) -> dict[str, Any]:
        return dict(self.env.success_detail())


def install(connector: Any, env: Any) -> PrivilegedTools:
    """Register the shared privileged tools on an ABC-Sim connector (after the episode's reset)."""
    scene = env.bus.call(AbcSimScene, env)
    tools = PrivilegedTools(scene)

    def wrap(fn):
        def call(*args, **kwargs):
            return env.bus.call(fn, *args, **kwargs)

        return call

    register(connector.tool_registry, tools, wrap=wrap)
    env.bus.call(tools.remember_start)
    connector._privileged_tools = tools
    return tools
