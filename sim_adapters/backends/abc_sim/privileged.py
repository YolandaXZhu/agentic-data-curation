"""The shared read-only privileged tools for ABC-Sim episodes: ALOHA sim's MuJoCo scene (backends/aloha/privileged.py)
with ABC-Sim's bodies. An entity's geoms include those of its child bodies."""
from __future__ import annotations

from typing import Any

from benchmarks.abc_sim.common import body_subtree
from sim_adapters.backends.aloha.privileged import AlohaScene
from sim_adapters.backends.aloha.privileged import install as install_scene
from sim_adapters.privileged import PrivilegedTools


class AbcSimScene(AlohaScene):
    frame_convention = "world (ABC-Sim tabletop frame: z up, metres)"

    def __init__(self, env: Any) -> None:
        import mujoco

        self.env, self.mj = env, mujoco
        m = env.model
        self.bodies = dict(env.object_body)
        self.robot_bodies = set(env.robot_bodies)
        self.geom_name = {g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)}
        self.geoms = {}
        for name, bid in self.bodies.items():
            members = body_subtree(m, bid) - (set(self.bodies.values()) - {bid})
            self.geoms[name] = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in members]
        free = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        self.free = {name for name, bid in self.bodies.items() if bid in free}

    def holding(self, name: str, arm: str = "") -> dict[str, bool]:
        """Held: at least two of the arm's finger bodies touch the object."""
        target, body = set(self.geoms[name]), self.env.model.geom_bodyid
        touching = {int(body[x]) for g1, g2 in self._contacts() for x, y in ((g1, g2), (g2, g1)) if y in target}
        return {side: len(touching & self.env.finger_bodies[i]) >= 2 for i, side in enumerate(self.arms())}


def install(connector: Any, env: Any) -> PrivilegedTools:
    return install_scene(connector, env, AbcSimScene)
