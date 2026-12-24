"""ABC-Sim scenes for the failure analysis and the visibility reports: the randomizer rebuilds an episode's model from its
``randomization_json``; ``states`` are [time, qpos, qvel]. The arm followed is the right one, which holds the brush;
contacts count the fingers of both hands."""
from __future__ import annotations

import h5py
import mujoco
import numpy as np

from benchmarks.abc_sim.common import arm_layout, body_subtree, make_env, recorded_scene, reset_scene

from .scene_base import BODY, GEOM, SITE, SceneBase


class Scene(SceneBase):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        self.env, self._where = None, {}

    def _find(self, kind: str, seed: int) -> dict:
        """The recorded episode's attributes."""
        if not any(k == kind for k, _ in self._where):
            files = [self.sources["demos"]] if kind == "demo" else [f for fs in self.sources["runs"].values() for f in fs]
            for file in files:
                with h5py.File(file, "r") as f:
                    for g in f.get("data", f).values():
                        self._where.setdefault((kind, int(g.attrs["seed"])), (file, g.name))
        file, name = self._where[kind, seed]
        with h5py.File(file, "r") as f:
            return dict(f[name].attrs)

    def _open(self, kind: str, seed: int) -> None:
        scene = recorded_scene(self._find(kind, seed))
        self.env = self.env or make_env()
        reset_scene(self.env, scene["seed"], scene)
        m = self.model = self.env.model
        self.data = mujoco.MjData(m)
        self.arms = dict(zip(("left", "right"), arm_layout(self.env)))
        arm = self.arms["right"]
        self.arm_qpos, self.finger_qpos = arm["qadr"], [arm["grip_qadr"]]
        self.joint_lower, self.joint_upper = np.array(arm["limits"]).T
        self.left_finger_geoms, self.right_finger_geoms = (
            {g for a in self.arms.values() for b in a["finger_roots"] if side in self.name(BODY, b)
             for g in self._geoms(body_subtree(m, b))}
            for side in ("left_finger", "right_finger"))

    def _geoms(self, bodies: set[int]) -> list[int]:
        return [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) in bodies]

    def name(self, obj, i: int) -> str:
        """Unnamed geoms are called after their top-level body."""
        name = super().name(obj, i)
        if obj == GEOM and not name:
            name = f"{super().name(BODY, self.model.body_rootid[self.model.geom_bodyid[i]])}_g{i}"
        return name

    def set_state(self, state) -> None:
        nq = self.model.nq
        self.data.time, self.data.qpos[:], self.data.qvel[:] = state[0], state[1:1 + nq], state[1 + nq:]
        mujoco.mj_forward(self.model, self.data)

    def grip_site(self) -> int:
        return mujoco.mj_name2id(self.model, SITE, "right_grasp_site")

    def gripper_opening_mm(self) -> float:
        return abs(float(self.data.qpos[self.finger_qpos[0]])) * 2000.0   # each finger slides by this much

    def robot_parts(self) -> dict[int, str]:
        m, out = self.model, {}
        for side, arm in self.arms.items():
            hand = body_subtree(m, arm["hand"])
            for g in self._geoms(body_subtree(m, arm["base"])):
                body = int(m.geom_bodyid[g])
                out[g] = ("fingers" if body in arm["fingers"] else "hand" if body in hand
                          else f"arm ({side} {self.name(BODY, body) or 'link'})")
        return out
