"""ABC-Sim (amazon-far/abc: two I2RT YAM arms, CPU MuJoCo 3.8) as the env GaP's Connector drives.

The two-arm facade (held targets, blocking moves, trajectories, observations, owner thread) is ALOHA sim's; this
module supplies the simulator behind it. An action is ``[q_left(6), grip_left, q_right(6), grip_right]`` (joint
targets in radians; grip 0 closed .. 1 open). The task's randomizer rebuilds the MuJoCo model on every reset, so the
connector and the privileged tools are built after ``reset``.
"""
from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from benchmarks.abc_sim.common import (CAMERAS, HORIZON, RENDER_HW, arm_layout, body_subtree, make_env,
                                       reset_scene)

from ..aloha_sim.env import AlohaGapEnv, EpisodeOver, HorizonExhausted, SuccessReached, _wxyz_from_mat

#: named bodies that are scene objects although they cannot move
FIXTURES = ("rack", "table", "bin", "tray", "stand", "holder", "drawer", "dustpan", "brush")


class AbcSimGapEnv(AlohaGapEnv):
    video_camera = "top"

    def __init__(self, task: str, *, max_steps: int | None = None, cameras: tuple[str, ...] = CAMERAS,
                 render: bool = True, image_hw: tuple[int, int] = RENDER_HW) -> None:
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        super().__init__(task, max_steps=max_steps or HORIZON, cameras=cameras, render=render, image_hw=image_hw)

    # ------------------------------------------------------------------ build and reset
    def _build(self) -> None:
        self.abc = make_env()   # cameras are rendered on demand, with depth
        self.control_hz = round(1.0 / (float(self.abc.model.opt.timestep) * int(self.abc._control_decimation)), 2)
        q = np.asarray(self.abc.get_init_q(), dtype=np.float64)
        self.home_q = (q[0:6].copy(), q[7:13].copy())
        self._read_model()

    def _read_model(self) -> None:
        """Look up joints, bodies, geoms and cameras in the current scene's model."""
        m = self.model = self.abc.model
        self.data = self.abc.data
        name = lambda kind, i: mujoco.mj_id2name(m, kind, i) or ""  # noqa: E731
        body, geom, joint, camera = (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_JOINT,
                                     mujoco.mjtObj.mjOBJ_CAMERA)
        arms = arm_layout(self.abc)
        self.arm_qadr = [np.array(a["qadr"]) for a in arms]
        self.arm_dofadr = [np.array([int(m.jnt_dofadr[j]) for j in a["joints"]]) for a in arms]
        self.arm_limits = [np.array(a["limits"], dtype=np.float64) for a in arms]
        self.arm_joint_names = tuple(tuple(name(joint, j) for j in a["joints"]) for a in arms)
        self.base_body = [a["base"] for a in arms]
        self.gripper_body = [a["hand"] for a in arms]
        self.finger_bodies = [a["fingers"] for a in arms]
        self.robot_bodies = set().union(*(body_subtree(m, a["base"]) for a in arms))
        mujoco.mj_kinematics(m, self.data)
        self.tcp_offsets = [self._pad_midpoint(a["hand"], a["fingers"]) for a in arms]
        self.cam_id = {name(camera, c): c for c in range(m.ncam)}
        self.geom_names = {g: name(geom, g) or f"geom{g}" for g in range(m.ngeom)}
        free = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        solid = {int(b) for b in m.geom_bodyid}
        self.object_body = {name(body, b): b for b in range(1, m.nbody) if b not in self.robot_bodies and name(body, b)
                            and (b in free or (b in solid and any(f in name(body, b).lower() for f in FIXTURES)))}
        self._close_renderers()

    def _pad_midpoint(self, hand: int, fingers: set[int]) -> np.ndarray:
        """The TCP in the hand's frame: midway between the rubber fingertip pads, which sit 4.4 cm off the model's own
        grasp site because the fingers bend away from the wrist camera."""
        m, d = self.model, self.data
        tips = {b for b in fingers if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").endswith(("_lf_down", "_rf_down"))}
        R = d.xmat[hand].reshape(3, 3)
        pads = [R.T @ (d.geom_xpos[g] - d.xpos[hand]) for g in range(m.ngeom)
                if int(m.geom_bodyid[g]) in tips and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        mid = np.mean(pads, axis=0)
        mid[0] = 0.0   # the jaws close symmetrically along x
        return mid

    def _reset(self, seed: int) -> dict[str, Any]:
        self.seed = seed
        obs, self.randomization = reset_scene(self.abc, seed)
        self._read_model()
        q = np.asarray(obs["state"], dtype=np.float64)
        self._held = {0: q[0:6].copy(), 1: q[7:13].copy()}
        self._gripper = {0: float(q[6]), 1: float(q[13])}
        self._sim_step_count = 0
        self._current_done = False
        self.best_reward = self.last_reward = 0.0
        self.actions, self.executed = [], []
        self.last_eval = self.evaluate()
        layout = {name: np.concatenate([self.data.xpos[b], self.data.xquat[b]]).round(5).tolist()
                  for name, b in self.object_body.items()}
        return {"task": self.task_name, "seed": seed, "layout": layout, "randomization": self.randomization}

    # ------------------------------------------------------------------ stepping and scoring
    def _advance(self) -> None:
        if self.end_on_success and self._current_done:
            raise SuccessReached("the task succeeded; the episode is over")
        if self._sim_step_count >= self.max_steps:
            raise HorizonExhausted(f"benchmark horizon exhausted after {self.max_steps} control steps")
        action = self.command()
        executed = action if self.action_filter is None else np.asarray(self.action_filter(self, action), np.float32)
        self.abc.step(executed, render_obs=False)
        self.actions.append(action)
        self.executed.append(executed)
        self._sim_step_count += 1
        self.last_eval = self.evaluate()
        self.last_reward = float(self.last_eval["reward"])
        self.best_reward = max(self.best_reward, self.last_reward)
        self._current_done = bool(self.last_eval["ever_success"])
        for observer in tuple(self._step_observers):
            observer(self, action)

    def evaluate(self) -> dict[str, Any]:
        """The benchmark's own evaluator. Owner thread."""
        return dict(self.abc.evaluate_task().to_info(squeeze=True))

    def success_detail(self) -> dict[str, Any]:
        plain = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in self.last_eval.items()}
        return {"max_reward_so_far": self.best_reward, "last_reward": self.last_reward, "steps": self._sim_step_count,
                **{k: v for k, v in plain.items() if isinstance(v, (bool, int, float, str, list, tuple))}}

    # ------------------------------------------------------------------ reading
    def _proprio(self) -> dict[str, Any]:
        state = np.asarray(self.abc.get_state(), dtype=np.float64)
        out: dict[str, Any] = {}
        for arm in (0, 1):
            seg = state[arm * 7:(arm + 1) * 7].copy()
            p, R = self.tcp_pose(arm)
            out[f"robot_joint_pos_{arm}"] = seg
            out[f"robot_cartesian_pos_{arm}"] = np.concatenate([p, _wxyz_from_mat(R), seg[6:]])
        return out

    def _renderer(self, height: int, width: int) -> mujoco.Renderer:
        if (height, width) not in self._renderers:
            size = self.model.vis.global_
            size.offheight, size.offwidth = max(int(size.offheight), height), max(int(size.offwidth), width)
            self._renderers[height, width] = mujoco.Renderer(self.model, height=height, width=width)
        return self._renderers[height, width]

    def _close_renderers(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    def render_rgb(self, cam: str, height: int, width: int) -> np.ndarray:
        r = self._renderer(height, width)
        r.update_scene(self.data, camera=cam)
        return r.render().copy()

    def render_camera(self, cam: str, *, depth: bool = True) -> dict[str, Any]:
        block: dict[str, Any] = {"images": {"rgb": self.render_rgb(cam, *self.image_hw)}}
        if depth:
            r = self._renderer(*self.image_hw)
            r.enable_depth_rendering()
            r.update_scene(self.data, camera=cam)
            block["images"]["depth"] = np.asarray(r.render(), dtype=np.float32).copy()
            r.disable_depth_rendering()
        T = self.camera_pose_cv(cam)
        block.update(depth_data=block["images"].get("depth"), intrinsics=self.intrinsics(cam), pose_mat=T,
                     pose=np.concatenate([T[:3, 3], _wxyz_from_mat(T[:3, :3])]))
        return block

    def close(self) -> None:
        try:
            self.bus.call(self._close_renderers)
            self.bus.call(self.abc.close)
        finally:
            self.bus.close()


__all__ = ["AbcSimGapEnv", "EpisodeOver"]
