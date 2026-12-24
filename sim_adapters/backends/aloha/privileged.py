"""The shared privileged tools (sim_adapters/privileged_spec.py) for ALOHA sim episodes (the ACT repository's MuJoCo
scene). ALOHA interpreter.

Entities are the task's free bodies (insertion: `peg`, `socket`) and the `table`; frame = the MuJoCo world (the
table frame, z up). A box is the axis-aligned box, in the entity's body frame, of the corners of its box geoms (the
table: its mesh vertices); features are the entity's named geoms (`red_peg`; `socket-1` .. `socket-4`, `pin`).
A grasp is both finger geoms of one arm touching the entity. Every call runs on the env's owner thread and steps
nothing.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from sim_adapters.privileged import PrivilegedTools, SceneProvider, mat_to_wxyz, register

FRAME = "world (ALOHA table frame: z up, metres; table top at z = 0)"
ROBOT_PREFIX = "vx300s_"


class AlohaScene(SceneProvider):
    frame_convention = FRAME

    def __init__(self, env: Any) -> None:
        import mujoco

        self.env = env
        self.mj = mujoco
        m = env.model
        self.bodies = {name: int(bid) for name, bid in env.object_body.items()}
        table = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "table"))
        if table >= 0:
            self.bodies["table"] = table
        self.geoms = {name: [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid]
                      for name, bid in self.bodies.items()}
        self.geom_name = {g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)}
        self.free = {name for name, bid in self.bodies.items()
                     if any(int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
                            for j in range(m.njnt) if int(m.jnt_bodyid[j]) == bid)}
        self.robot_bodies = {b for b in range(m.nbody)
                             if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(ROBOT_PREFIX)}
        self.fingers = {arm: {g for g in range(m.ngeom) if self.geom_name[g] in
                              (f"vx300s_{arm}/10_left_gripper_finger", f"vx300s_{arm}/10_right_gripper_finger")}
                        for arm in ("left", "right")}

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
            local = np.asarray(m.mesh_vert[start:start + count], dtype=np.float64)
        else:
            if kind == int(self.mj.mjtGeom.mjGEOM_BOX):
                half = size
            elif kind == int(self.mj.mjtGeom.mjGEOM_SPHERE):
                half = np.full(3, size[0])
            elif kind in (int(self.mj.mjtGeom.mjGEOM_CAPSULE), int(self.mj.mjtGeom.mjGEOM_CYLINDER)):
                half = np.array([size[0], size[0], size[1] + (size[0] if kind == int(self.mj.mjtGeom.mjGEOM_CAPSULE) else 0)])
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
        return list(self.bodies)

    def movable(self, name: str) -> bool:
        return name in self.free

    def pose(self, name: str):
        b = self.bodies[name]
        return (np.asarray(self.env.data.xpos[b], dtype=np.float64).copy(),
                np.asarray(self.env.data.xquat[b], dtype=np.float64).copy())

    def box(self, name: str):
        return self._box_over(self.geoms[name], self.pose(name)[1])

    def features(self, name: str) -> list[str]:
        return [self.geom_name[g] for g in self.geoms[name] if self.geom_name[g]]

    def feature_box(self, name: str, feature: str):
        g = next(g for g in self.geoms[name] if self.geom_name[g] == feature)
        R = np.asarray(self.env.data.geom_xmat[g], dtype=np.float64).reshape(3, 3)
        return self._box_over([g], mat_to_wxyz(R))

    # ------------------------------------------------------------------ dynamics and contacts
    def velocity(self, name: str):
        res = np.zeros(6)
        self.mj.mj_objectVelocity(self.env.model, self.env.data, self.mj.mjtObj.mjOBJ_BODY, self.bodies[name], res, 0)
        return res[3:6].copy(), res[0:3].copy()

    def _contacts(self) -> set[tuple[int, int]]:
        d = self.env.data
        return {(int(d.contact[i].geom1), int(d.contact[i].geom2)) for i in range(int(d.ncon))}

    def _geoms_of(self, who: str) -> set[int]:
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
        target = set(self.geoms[name])
        touching = {x for g1, g2 in self._contacts() for x, y in ((g1, g2), (g2, g1)) if y in target}
        return {a: len(fingers) == 2 and fingers <= touching for a, fingers in self.fingers.items()}

    # ------------------------------------------------------------------ the task
    def success(self) -> bool:
        return bool(self.env.task_completed())

    def step(self) -> int:
        return int(self.env._sim_step_count)

    def success_detail(self) -> dict[str, Any]:
        return dict(self.env.success_detail())


def install(connector: Any, env: Any, scene_type: type = AlohaScene) -> PrivilegedTools:
    """Register the shared privileged tools on an ALOHA connector (after the episode's reset)."""
    scene = env.bus.call(scene_type, env)
    tools = PrivilegedTools(scene)

    def wrap(fn):
        def call(*args, **kwargs):
            return env.bus.call(fn, *args, **kwargs)
        return call

    register(connector.tool_registry, tools, wrap=wrap)
    env.bus.call(tools.remember_start)
    connector._privileged_tools = tools
    return tools
