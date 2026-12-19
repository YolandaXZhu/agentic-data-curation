"""ABC-Sim Sweep scene loader for failure analysis and visibility reports (amazon-far/abc, MuJoCo 3.8).

Rebuild the model from ``randomization_json`` and apply ``states`` = [time, qpos, qvel].
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import mujoco
import numpy as np

from benchmarks.abc_sim.common import ensure_abc_repo
from .scene_base import BODY, GEOM, SceneBase

PRIMARY = "right"


def _body_subtree(m: mujoco.MjModel, root: int) -> set[int]:
    out = {root}
    for b in range(1, m.nbody):
        cur = b
        while cur != 0:
            if cur == root:
                out.add(b)
                break
            cur = int(m.body_parentid[cur])
    return out


class Scene(SceneBase):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        self._where: dict[tuple[str, int], tuple[Path, str]] = {}
        self._env = None
        self._current_key: tuple[str, int] | None = None
        self.arm_qpos: list[int] = []
        self.finger_qpos: list[int] = []
        self.left_finger_geoms: set[int] = set()
        self.right_finger_geoms: set[int] = set()
        self._grip_site_id: int = -1
        self._arm_roots: dict[str, int] = {}
        self._hand_roots: dict[str, int] = {}
        self._finger_bodies: dict[str, set[int]] = {"left": set(), "right": set()}

    def _index(self, kind: str) -> None:
        files = [self.sources["demos"]] if kind == "demo" else [f for fs in self.sources["runs"].values() for f in fs]
        for fn in files:
            with h5py.File(fn, "r") as f:
                grp = f["data"] if "data" in f else f
                for k in grp:
                    self._where.setdefault((kind, int(grp[k].attrs["seed"])), (fn, grp[k].name))

    def _get_env(self):
        if self._env is None:
            ensure_abc_repo()
            import abc_sim

            self._env = abc_sim.make_env(
                task="sweep_away_paper_scraps_from_table",
                render_cameras=False,
                camera_backend="mujoco",
            )
        return self._env

    def _open(self, kind: str, seed: int) -> None:
        if not any(k[0] == kind for k in self._where):
            self._index(kind)
        key = (kind, int(seed))
        if self._current_key == key and getattr(self, "model", None) is not None:
            return
        fn, path = self._where[key]
        with h5py.File(fn, "r") as f:
            attrs = f[path].attrs
            rand_raw = attrs.get("randomization_json", "{}")
            rand_dict = json.loads(rand_raw.decode() if isinstance(rand_raw, bytes) else str(rand_raw))

        env = self._get_env()
        env.forget_arm_state()
        if not rand_dict:
            raise ValueError(f"missing randomization for {kind} seed {seed}")
        _, info = env.reset(seed=int(rand_dict["seed"]), options={"randomization": rand_dict}, randomize=True)
        actual = info["randomization"]
        if (actual.to_dict() if hasattr(actual, "to_dict") else actual) != rand_dict:
            raise ValueError(f"scene mismatch for {kind} seed {seed}")
        m, d = env.model, mujoco.MjData(env.model)
        self.model, self.data = m, d
        self._current_key = key

        qpos_indices = [int(i) for i in env._qpos_indices]
        qadr_to_jnt = {int(m.jnt_qposadr[j]): j for j in range(m.njnt)}
        self._arm_roots, self._hand_roots = {}, {}
        self._finger_bodies = {"left": set(), "right": set()}
        self.left_finger_geoms = set()
        self.right_finger_geoms = set()
        for arm_i, side in enumerate(("left", "right")):
            qadrs = qpos_indices[arm_i * 7 : arm_i * 7 + 6]
            jids = [qadr_to_jnt[q] for q in qadrs]
            root = int(m.body_parentid[int(m.jnt_bodyid[jids[0]])]) or int(m.jnt_bodyid[jids[0]])
            hand = int(m.jnt_bodyid[jids[-1]])
            f_roots = [
                b for b in range(1, m.nbody)
                if int(m.body_parentid[b]) == hand and "camera" not in (self.name(BODY, b) or "").lower()
            ]
            fingers: set[int] = set()
            for fb in f_roots:
                sub = _body_subtree(m, fb)
                fingers |= sub
                bname = (self.name(BODY, fb) or "").lower()
                gset = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub}
                if "left_finger" in bname:
                    self.left_finger_geoms |= gset
                elif "right_finger" in bname:
                    self.right_finger_geoms |= gset
            self._arm_roots[side] = root
            self._hand_roots[side] = hand
            self._finger_bodies[side] = fingers
            if side == PRIMARY:
                self.arm_qpos = list(qadrs)
                self.finger_qpos = [qpos_indices[arm_i * 7 + 6]]
                lo = [float(m.jnt_range[j, 0]) if m.jnt_limited[j] else -np.pi for j in jids]
                hi = [float(m.jnt_range[j, 1]) if m.jnt_limited[j] else np.pi for j in jids]
                self.joint_lower = np.array(lo, dtype=np.float64)
                self.joint_upper = np.array(hi, dtype=np.float64)
                self._grip_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_grasp_site")
                if self._grip_site_id < 0:
                    for s in range(m.nsite):
                        if int(m.site_bodyid[s]) == hand:
                            self._grip_site_id = s
                            break

        self._geom_names: list[str] = []
        for g in range(m.ngeom):
            gn = mujoco.mj_id2name(m, GEOM, g) or ""
            if not gn:
                b = int(m.geom_bodyid[g])
                while b > 0 and int(m.body_parentid[b]) != 0:
                    b = int(m.body_parentid[b])
                bn = mujoco.mj_id2name(m, BODY, b) or f"body{b}"
                gn = f"{bn}_g{g}"
            self._geom_names.append(gn)

    def name(self, obj, i: int) -> str:
        if obj == GEOM and hasattr(self, "_geom_names") and 0 <= i < len(self._geom_names):
            return self._geom_names[i]
        return super().name(obj, i)

    def set_state(self, state) -> None:
        m, d = self.model, self.data
        arr = np.asarray(state, dtype=np.float64)
        d.time = arr[0]
        d.qpos[:] = arr[1 : 1 + m.nq]
        d.qvel[:] = arr[1 + m.nq : 1 + m.nq + m.nv]
        mujoco.mj_forward(m, d)

    def grip_site(self) -> int:
        return self._grip_site_id

    def gripper_opening_mm(self, side: str = PRIMARY) -> float:
        if not self.finger_qpos:
            return 0.0
        val = float(self.data.qpos[self.finger_qpos[0]])
        return float(abs(val) * 2000.0)

    def robot_parts(self) -> dict[int, str]:
        m = self.model
        out: dict[int, str] = {}
        for side in ("left", "right"):
            root = self._arm_roots.get(side, -1)
            hand = self._hand_roots.get(side, -1)
            fingers = self._finger_bodies.get(side, set())
            if root < 0:
                continue
            arm_sub = _body_subtree(m, root)
            hand_sub = _body_subtree(m, hand) if hand >= 0 else set()
            for g in range(m.ngeom):
                b = int(m.geom_bodyid[g])
                if b not in arm_sub:
                    continue
                if b in fingers:
                    out[g] = "fingers"
                elif b in hand_sub:
                    out[g] = "hand"
                else:
                    out[g] = f"arm ({side} {(self.name(BODY, b) or 'link').split('/')[-1]})"
        return out
