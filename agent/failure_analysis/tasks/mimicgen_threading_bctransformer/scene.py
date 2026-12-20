"""Threading scene: every recorded episode carries its MuJoCo model (`model_file`); states are [time, qpos, qvel]."""
from __future__ import annotations

import h5py
import mujoco
import numpy as np

from .scene_base import GEOM, JOINT, SceneBase

PANDA_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
PANDA_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


class Scene(SceneBase):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        self.joint_lower, self.joint_upper = PANDA_LOWER, PANDA_UPPER
        self._where = {}          # (kind, seed) -> (file, group path)
        self._models = {}         # model xml -> model (demos and runs may use differently written files)

    def _index(self, kind):
        files = [self.sources["demos"]] if kind == "demo" else [f for fs in self.sources["runs"].values() for f in fs]
        for fn in files:
            with h5py.File(fn, "r") as f:
                grp = f["data"] if "data" in f else f
                for k in grp:
                    self._where.setdefault((kind, int(grp[k].attrs["seed"])), (fn, grp[k].name))

    def _open(self, kind, seed):
        if not any(k[0] == kind for k in self._where):
            self._index(kind)
        fn, path = self._where[(kind, seed)]
        with h5py.File(fn, "r") as f:
            xml = f[path].attrs["model_file"]
        if xml not in self._models:
            self._models[xml] = mujoco.MjModel.from_xml_string(xml)
        m = self._models[xml]
        if getattr(self, "model", None) is not m:
            self.model, self.data = m, mujoco.MjData(m)
            jid = lambda n: m.joint(n).id
            self.arm_qpos = [int(m.jnt_qposadr[jid(f"robot0_joint{i}")]) for i in range(1, 8)]
            self.finger_qpos = [int(m.jnt_qposadr[jid(f"gripper0_finger_joint{i}")]) for i in (1, 2)]
            names = self.names(GEOM, m.ngeom)
            self.left_finger_geoms = {i for i, g in enumerate(names) if g.startswith("gripper0_finger1")}
            self.right_finger_geoms = {i for i, g in enumerate(names) if g.startswith("gripper0_finger2")}

    def set_state(self, state):
        m, d = self.model, self.data
        d.time = state[0]
        d.qpos[:] = state[1:1 + m.nq]
        d.qvel[:] = state[1 + m.nq:1 + m.nq + m.nv]
        mujoco.mj_forward(m, d)
