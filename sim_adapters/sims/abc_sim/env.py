"""ABC-Sim (amazon-far/abc, two I2RT YAM 6-DoF arms in CPU MuJoCo 3.8) as the duck-typed env GaP's Connector drives.

Wraps ``abc_sim.make_env(task=..., camera_backend='mujoco')`` with CPU MuJoCo physics and EGL rendering:
every control step applies a 14-D absolute action ``[q_left(6), grip_left, q_right(6), grip_right]``
(arm joint targets in radians; grip normalized 0 closed .. 1 open, scaled internally by abc_sim's actuator max).

Critical ABC-Sim invariants enforced here:
- ``forget_arm_state()`` is called before every ``reset(seed=...)`` so every seeded scene starts from the
  same ``init_q`` regardless of prior episodes.
- Task randomizers (e.g. SweepRandomizer) may reload the MuJoCo XML on every reset (changing body counts,
  scales, and joint/body/geom IDs). ``_sync_model()`` re-introspects the live ``MjModel`` after every reset
  and increments ``model_generation`` so kinematics and privileged tools rebind cleanly.
- Every MuJoCo / EGL call runs on one dedicated ``OwnerThread`` (GaP may execute nodes on worker threads).
"""
from __future__ import annotations

import os
import queue
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

CONTROL_HZ = 30
ARM_DOF = 6
ARMS = ("left", "right")
CAMERAS = ("top", "left", "right")
IMAGE_HW = (168, 224)
MAX_STEPS_DEFAULT = 3540  # official ABC-Sim sweep horizon (236 * 15 = 3540 control steps at 30 Hz)
DEFAULT_TCP_OFFSET = np.array([0.0, 0.0, 0.135], dtype=np.float64)


class EpisodeOver(RuntimeError):
    """The episode has ended (success reached, or the horizon); no further control step is taken."""


class HorizonExhausted(EpisodeOver):
    pass


class SuccessReached(EpisodeOver):
    pass


class OwnerThread:
    """Runs callables on one dedicated thread; re-entrant calls from that thread run inline."""

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="abc-sim", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, args, kwargs, box, done = item
            try:
                box["value"] = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
                box["error"] = exc
            done.set()

    def call(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        if threading.current_thread() is self._thread:
            return fn(*args, **kwargs)
        box: dict = {}
        done = threading.Event()
        self._q.put((fn, args, kwargs, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def close(self) -> None:
        self._q.put(None)


def _wxyz_from_mat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    return q


def _ensure_abc_importable() -> None:
    cands = []
    if os.environ.get("ABC_ROOT"):
        cands.append(Path(os.environ["ABC_ROOT"]).expanduser())
    cands += [
        Path(__file__).resolve().parents[3] / "third_party" / "abc",
        Path(sys.prefix).resolve().parents[1] / "third_party" / "abc",
        Path(sys.executable).absolute().parents[2] / "third_party" / "abc",
        Path.cwd() / "third_party" / "abc",
    ]
    for c in cands:
        if c.is_dir():
            s = str(c.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return


def _body_subtree(model: mujoco.MjModel, root_body: int) -> set[int]:
    out = {root_body}
    for b in range(1, model.nbody):
        cur = b
        while cur != 0:
            if cur == root_body:
                out.add(b)
                break
            cur = int(model.body_parentid[cur])
    return out


class AbcSimGapEnv:
    """One ABC-Sim task environment as GaP's Connector sees it."""

    def __init__(
        self,
        task: str = "sweep_away_paper_scraps_from_table",
        *,
        prompt: str | None = None,
        max_steps: int | None = None,
        cameras: tuple[str, ...] = CAMERAS,
        render: bool = True,
        segmentation: bool = False,
        image_hw: tuple[int, int] = IMAGE_HW,
        end_on_success: bool = True,
    ) -> None:
        self.task_name = str(task)
        self.prompt = prompt
        self.max_steps = int(max_steps or MAX_STEPS_DEFAULT)
        self.cameras = tuple(cameras)
        self.render_enabled = bool(render)
        self.segmentation = bool(segmentation)
        self.image_hw = tuple(image_hw)
        self.end_on_success = bool(end_on_success)
        self.model_generation = 0
        self._renderer: Any = None
        self._renderer_model: Any = None
        self._step_observers: list[Callable[["AbcSimGapEnv", np.ndarray], None]] = []
        #: data collection only (benchmarks/abc_sim/collect.py --action-noise / --perturb): command -> executed action
        self.action_filter: Callable[["AbcSimGapEnv", np.ndarray], np.ndarray] | None = None
        self._obs_cache: tuple[int, dict] | None = None
        self.seed: int | None = None
        self._sim_step_count = 0
        self._current_done = False
        self.best_reward = 0.0
        self.last_reward = 0.0
        self.last_eval_info: dict[str, Any] = {}
        self.randomization_state: Any = None
        self.bus = OwnerThread()
        self.bus.call(self._build)

    # ------------------------------------------------------------------ build & model sync
    def _build(self) -> None:
        _ensure_abc_importable()
        import abc_sim

        spec = abc_sim.get_task_spec(self.task_name)
        self.task_spec = spec
        resolved_prompt = self.prompt or ("sim " + spec.prompt)
        self.prompt = resolved_prompt
        self.abc = abc_sim.make_env(
            task=spec.name,
            prompt=resolved_prompt,
            render_cameras=False,  # we render on demand with our own mujoco.Renderer (RGB + metric depth)
            camera_backend="mujoco",
            camera_height=int(self.image_hw[0]),
            camera_width=int(self.image_hw[1]),
        )
        self.control_hz = float(
            round(1.0 / (float(self.abc.model.opt.timestep) * int(self.abc._control_decimation)), 2)
        )
        self.home_q = [
            np.asarray(self.abc.get_init_q()[0:6], dtype=np.float64),
            np.asarray(self.abc.get_init_q()[7:13], dtype=np.float64),
        ]
        self._sync_model()

    def _sync_model(self) -> None:
        """Re-introspect MuJoCo joint/body/geom/camera indices after build or XML reload."""
        m = self.abc.model
        d = self.abc.data
        self.model = m
        self.data = d
        self.model_generation += 1

        qpos_indices = [int(i) for i in self.abc._qpos_indices]
        qadr_to_jnt = {int(m.jnt_qposadr[j]): j for j in range(m.njnt)}

        self.arm_jnt_ids: list[np.ndarray] = []
        self.arm_qadr: list[np.ndarray] = []
        self.arm_dofadr: list[np.ndarray] = []
        self.arm_limits: list[np.ndarray] = []
        self.arm_joint_names: list[tuple[str, ...]] = []
        self.gripper_body: list[int] = []
        self.base_body: list[int] = []
        self.finger_bodies: list[set[int]] = []
        self.finger_geoms: list[set[int]] = []
        self.tcp_offsets: list[np.ndarray] = []
        self.robot_bodies: set[int] = set()

        for arm in (0, 1):
            qadrs = qpos_indices[arm * 7 : arm * 7 + ARM_DOF]
            jids = [qadr_to_jnt[q] for q in qadrs]
            self.arm_jnt_ids.append(np.array(jids, dtype=np.int32))
            self.arm_qadr.append(np.array(qadrs, dtype=np.int32))
            self.arm_dofadr.append(np.array([int(m.jnt_dofadr[j]) for j in jids], dtype=np.int32))
            lims = []
            for j in jids:
                if int(m.jnt_limited[j]):
                    lo, hi = float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])
                else:
                    lo, hi = -np.pi, np.pi
                lims.append([lo, hi])
            self.arm_limits.append(np.array(lims, dtype=np.float64))
            self.arm_joint_names.append(
                tuple(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{k}" for k, j in enumerate(jids))
            )
            base_b = int(m.body_parentid[int(m.jnt_bodyid[jids[0]])])
            if base_b == 0:
                base_b = int(m.jnt_bodyid[jids[0]])
            self.base_body.append(base_b)
            grip_b = int(m.jnt_bodyid[jids[-1]])
            self.gripper_body.append(grip_b)

            arm_sub = _body_subtree(m, base_b)
            self.robot_bodies |= arm_sub

            # Fingers are child bodies of gripper_body (and their subtrees, e.g. *_lf_rot / *_lf_down),
            # excluding wrist camera bodies attached to link_6.
            f_roots = [
                b
                for b in range(1, m.nbody)
                if int(m.body_parentid[b]) == grip_b
                and "camera" not in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
            ]
            f_bodies: set[int] = set()
            for fb in f_roots:
                f_bodies |= _body_subtree(m, fb)
            if not f_bodies:
                grip_qadr = qpos_indices[arm * 7 + ARM_DOF]
                if grip_qadr in qadr_to_jnt:
                    f_bodies |= _body_subtree(m, int(m.jnt_bodyid[qadr_to_jnt[grip_qadr]]))
            self.finger_bodies.append(f_bodies)
            f_geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in f_bodies}
            self.finger_geoms.append(f_geoms)
            self.tcp_offsets.append(self._compute_tcp_offset(m, d, grip_b, f_bodies))

        self.cam_id = {}
        for c in range(m.ncam):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, c)
            if name:
                self.cam_id[name] = c
        self.geom_names = {
            g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}" for g in range(m.ngeom)
        }

        # Discover task objects: all free-jointed non-robot bodies + named non-robot fixture bodies
        self.object_body: dict[str, int] = {}
        free_bodies = {
            int(m.jnt_bodyid[j])
            for j in range(m.njnt)
            if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        }
        for b in range(1, m.nbody):
            if b in self.robot_bodies:
                continue
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if not bname:
                continue
            has_geoms = any(int(m.geom_bodyid[g]) == b for g in range(m.ngeom))
            is_fixture = any(
                tok in bname.lower()
                for tok in ("rack", "table", "bin", "tray", "stand", "holder", "drawer", "dustpan", "brush", "plate", "mug", "bottle")
            )
            if b in free_bodies or (has_geoms and is_fixture):
                self.object_body[bname] = b

        self._close_renderer()

    def _compute_tcp_offset(
        self, m: mujoco.MjModel, d: mujoco.MjData, grip_body: int, finger_bodies: set[int]
    ) -> np.ndarray:
        """Compute exact pinch midpoint in grip_body local frame.

        On I2RT YAM grippers, the rubber fingertip pads on ``*_lf_down`` / ``*_rf_down`` sit offset
        by ~4.4 cm along ``-y`` from ``left_grasp_site`` (because the gripper bends downward away
        from the wrist D405 camera). Prefer the fingertip pad contact-sphere midpoint when present,
        else fall back to a named grasp/pinch/tcp site or finger geom centroid.
        """
        mujoco.mj_kinematics(m, d)
        R_g = np.asarray(d.xmat[grip_body], dtype=np.float64).reshape(3, 3)
        p_g = np.asarray(d.xpos[grip_body], dtype=np.float64)
        down_bodies = {
            b for b in finger_bodies if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").endswith(("_lf_down", "_rf_down"))
        }
        if down_bodies:
            pad_pts = [
                R_g.T @ (np.asarray(d.geom_xpos[g], dtype=np.float64) - p_g)
                for g in range(m.ngeom)
                if int(m.geom_bodyid[g]) in down_bodies and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_SPHERE)
            ]
            if pad_pts:
                mid = np.mean(np.stack(pad_pts, axis=0), axis=0)
                mid[0] = 0.0  # symmetric jaw midpoint along closing axis X
                return mid

        sites = [
            (s, (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s) or "").lower())
            for s in range(m.nsite)
            if int(m.site_bodyid[s]) == grip_body
        ]
        for keys in (("grasp", "pinch", "grip"), ("tcp", "ee")):
            for s, sname in sites:
                if any(k in sname for k in keys):
                    pos = np.asarray(m.site_pos[s], dtype=np.float64).copy()
                    if float(np.linalg.norm(pos)) > 1e-4 or keys == ("tcp", "ee"):
                        return pos
        pts = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) in finger_bodies:
                pts.append(R_g.T @ (np.asarray(d.geom_xpos[g], dtype=np.float64) - p_g))
        if pts:
            return np.mean(np.stack(pts, axis=0), axis=0)
        return DEFAULT_TCP_OFFSET.copy()

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:  # noqa: BLE001
                pass
            self._renderer = None
            self._renderer_model = None

    def _get_renderer(self) -> mujoco.Renderer:
        if self._renderer is None or self._renderer_model is not self.model:
            self._close_renderer()
            h, w = self.image_hw
            self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), h)
            self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), w)
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
            self._renderer_model = self.model
        return self._renderer

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int, options: dict[str, Any] | None = None) -> dict[str, Any]:
        info = self.bus.call(self._reset, int(seed), options)
        self._obs_cache = None
        return info

    def _reset(self, seed: int, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self.seed = seed
        # CRITICAL: abc_sim carries arm state across episodes unless explicitly cleared!
        self.abc.forget_arm_state()
        obs, info = self.abc.reset(seed=seed, options=options, randomize=True)
        self._sync_model()
        self.randomization_state = info.get("randomization")

        state = np.asarray(obs["state"], dtype=np.float64)
        self._held = {0: state[0:6].copy(), 1: state[7:13].copy()}
        self._gripper = {0: float(state[6]), 1: float(state[13])}
        self._sim_step_count = 0
        self._current_done = False
        self.best_reward = 0.0
        self.last_reward = 0.0
        self.last_eval_info = self._eval_task_info()
        self.actions: list[np.ndarray] = []
        self.executed: list[np.ndarray] = []
        layout = {
            name: np.concatenate([self.data.xpos[b], self.data.xquat[b]]).round(5).tolist()
            for name, b in self.object_body.items()
        }
        return {
            "task": self.task_name,
            "seed": seed,
            "layout": layout,
            "randomization": self.randomization_dict(),
        }

    def randomization_dict(self) -> dict[str, Any] | None:
        r = self.randomization_state
        if r is None:
            return None
        if hasattr(r, "to_dict"):
            return r.to_dict()
        if isinstance(r, dict):
            return dict(r)
        return None

    def _eval_task_info(self) -> dict[str, Any]:
        res = self.abc.evaluate_task()
        if res is None:
            return {"reward": 0.0, "success": False, "ever_success": False}
        return dict(res.to_info(squeeze=True))

    # --------------------------------------------------------------- stepping
    def command(self) -> np.ndarray:
        """The 14-D action the next control step executes (float32)."""
        a = np.concatenate([self._held[0], [self._gripper[0]], self._held[1], [self._gripper[1]]])
        return a.astype(np.float32)

    def _advance(self) -> None:
        """One control step with the current held targets. Owner thread."""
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
        info = self._eval_task_info()
        self.last_eval_info = info
        self.last_reward = float(info.get("reward", 0.0))
        self.best_reward = max(self.best_reward, self.last_reward)
        self._current_done = bool(info.get("ever_success", False))
        for observer in tuple(self._step_observers):
            observer(self, action)

    def add_step_observer(self, observer: Callable[["AbcSimGapEnv", np.ndarray], None]) -> None:
        self._step_observers.append(observer)

    def _step_once(self) -> None:
        self.bus.call(self._advance)

    def _set_arm(self, arm_id: int, joints) -> None:
        values = np.asarray(joints, dtype=np.float64).reshape(-1)[:ARM_DOF]
        if values.shape != (ARM_DOF,) or not np.all(np.isfinite(values)):
            raise ValueError(f"arm {arm_id}: expected {ARM_DOF} finite joint targets, got {joints!r}")
        lo, hi = self.arm_limits[int(arm_id)].T
        self._held[int(arm_id)] = np.clip(values, lo, hi)

    def apply_joint_action(self, joints, arm_id: int = 0) -> None:
        self._set_arm(arm_id, joints)
        self.bus.call(self._advance)

    def apply_policy_action(self, action) -> None:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (14,) or not np.all(np.isfinite(a)):
            raise ValueError(f"action must be 14 finite values [q_L(6), g_L, q_R(6), g_R], got shape {a.shape}")
        for arm in (0, 1):
            self._set_arm(arm, a[arm * 7 : arm * 7 + 6])
            self._gripper[arm] = float(np.clip(a[arm * 7 + 6], 0.0, 1.0))
        self.bus.call(self._advance)

    def move_to_joints_blocking(
        self, target, *, tolerance: float = 0.01, max_steps: int = 120, arm_id: int = 0
    ) -> int:
        goal = np.asarray(target, dtype=np.float64).reshape(-1)[:ARM_DOF]
        if max_steps == 0:
            self.apply_joint_action(goal, arm_id)
            return 1
        steps = 0
        for steps in range(1, int(max_steps) + 1):
            self.apply_joint_action(goal, arm_id)
            if self._joint_error(arm_id, goal) < tolerance:
                break
        return steps

    def stream_joint_trajectory(
        self, waypoints, *, settle_tolerance: float = 0.01, settle_max_steps: int = 0, arm_id: int = 0
    ) -> None:
        for positions in waypoints:
            self.apply_joint_action(np.asarray(positions, dtype=np.float64), arm_id)
        if waypoints and settle_max_steps > 0:
            self.move_to_joints_blocking(
                np.asarray(waypoints[-1], dtype=np.float64),
                tolerance=settle_tolerance,
                max_steps=settle_max_steps,
                arm_id=arm_id,
            )

    def stream_bimanual(self, left, right, grip_left=None, grip_right=None) -> int:
        left, right = list(left or []), list(right or [])
        gl, gr = list(grip_left or []), list(grip_right or [])
        n = max(len(left), len(right), len(gl), len(gr))
        for k in range(n):
            if k < len(left):
                self._set_arm(0, left[k])
            if k < len(right):
                self._set_arm(1, right[k])
            if k < len(gl):
                self._gripper[0] = float(np.clip(gl[k], 0.0, 1.0))
            if k < len(gr):
                self._gripper[1] = float(np.clip(gr[k], 0.0, 1.0))
            self.bus.call(self._advance)
        return n

    def _joint_error(self, arm_id: int, goal: np.ndarray) -> float:
        return float(np.max(np.abs(self.measured_joints(arm_id) - goal[:ARM_DOF])))

    def _set_gripper(self, fraction: float, arm_id: int = 0) -> None:
        self._gripper[int(arm_id)] = float(np.clip(fraction, 0.0, 1.0))

    @property
    def _gripper_fraction(self) -> float:
        return float(self._gripper.get(0, 1.0))

    # --------------------------------------------------------------- reading
    def measured_joints(self, arm_id: int) -> np.ndarray:
        return self.bus.call(lambda: self.data.qpos[self.arm_qadr[int(arm_id)]].copy())

    def policy_state(self) -> np.ndarray:
        """Current 14-D policy-space state [q_L(6), g_L, q_R(6), g_R]."""
        return self.bus.call(lambda: np.asarray(self.abc.get_state(), dtype=np.float64).copy())

    def gripper_opening(self, arm_id: int) -> float:
        return float(self.get_proprioception()[f"robot_joint_pos_{int(arm_id)}"][ARM_DOF])

    def tcp_pose(self, arm_id: int) -> tuple[np.ndarray, np.ndarray]:
        arm = int(arm_id)
        b = self.gripper_body[arm]
        R = self.data.xmat[b].reshape(3, 3)
        return self.data.xpos[b] + R @ self.tcp_offsets[arm], R.copy()

    def get_proprioception(self) -> dict[str, Any]:
        return self.bus.call(self._proprio)

    def _proprio(self) -> dict[str, Any]:
        state = np.asarray(self.abc.get_state(), dtype=np.float64)
        out: dict[str, Any] = {}
        for arm in (0, 1):
            seg = state[arm * 7 : (arm + 1) * 7].copy()
            out[f"robot_joint_pos_{arm}"] = seg
            p, R = self.tcp_pose(arm)
            out[f"robot_cartesian_pos_{arm}"] = np.concatenate([p, _wxyz_from_mat(R), [seg[ARM_DOF]]])
        return out

    def get_observation(self) -> dict[str, Any]:
        step = self._sim_step_count
        if self._obs_cache is not None and self._obs_cache[0] == step:
            return dict(self._obs_cache[1])
        obs = self.bus.call(self._observation)
        self._obs_cache = (step, obs)
        return dict(obs)

    def _observation(self) -> dict[str, Any]:
        out = self._proprio()
        if self.render_enabled:
            for cam in self.cameras:
                if cam in self.cam_id:
                    out[cam] = self.render_camera(cam)
        return out

    def intrinsics(self, cam: str) -> np.ndarray:
        h, w = self.image_hw
        f = 0.5 * h / np.tan(np.radians(self.model.cam_fovy[self.cam_id[cam]]) / 2)
        return np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])

    def camera_pose_cv(self, cam: str) -> np.ndarray:
        """T_world_cam with OpenCV axes (x right, y down, z forward)."""
        cid = self.cam_id[cam]
        T = np.eye(4)
        T[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.data.cam_xpos[cid]
        return T

    def render_camera(self, cam: str, *, depth: bool = True) -> dict[str, Any]:
        """Owner thread. RGB and metric depth (m) of one camera."""
        r = self._get_renderer()
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        r.update_scene(self.data, camera=cam)
        rgb = r.render().copy()
        block: dict[str, Any] = {"images": {"rgb": rgb}}
        if depth:
            r.enable_depth_rendering()
            r.update_scene(self.data, camera=cam)
            block["images"]["depth"] = np.asarray(r.render(), dtype=np.float32).copy()
            r.disable_depth_rendering()
        if self.segmentation:
            r.enable_segmentation_rendering()
            r.update_scene(self.data, camera=cam)
            seg = r.render()
            ids = seg[..., 0].astype(np.int32)
            ids[seg[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
            block["segmentation"] = ids
            r.disable_segmentation_rendering()
        block["depth_data"] = block["images"].get("depth")
        block["intrinsics"] = self.intrinsics(cam)
        T = self.camera_pose_cv(cam)
        block["pose"] = np.concatenate([T[:3, 3], _wxyz_from_mat(T[:3, :3])])
        block["pose_mat"] = T
        return block

    def render_rgb(self, cam: str, height: int | None = None, width: int | None = None) -> np.ndarray:
        """Render an RGB image (H, W, 3) uint8 on the owner thread."""
        def _do():
            if height is None and width is None:
                r = self._get_renderer()
                r.disable_depth_rendering()
                r.disable_segmentation_rendering()
                r.update_scene(self.data, camera=cam)
                return r.render().copy()
            h = int(height or self.image_hw[0])
            w = int(width or self.image_hw[1])
            self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), h)
            self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), w)
            rr = mujoco.Renderer(self.model, height=h, width=w)
            try:
                rr.update_scene(self.data, camera=cam)
                return rr.render().copy()
            finally:
                rr.close()

        return self.bus.call(_do)

    def object_poses(self) -> dict[str, list[float]]:
        return self.bus.call(
            lambda: {n: np.concatenate([self.data.xpos[b], self.data.xquat[b]]).tolist() for n, b in self.object_body.items()}
        )

    def get_state(self) -> np.ndarray:
        """[time, qpos, qvel] of the current MuJoCo scene."""
        return self.bus.call(lambda: np.concatenate([[self.data.time], self.data.qpos, self.data.qvel]).copy())

    # --------------------------------------------------------------- scoring
    def compute_reward(self) -> float:
        return float(self.last_reward)

    def task_completed(self) -> bool:
        return bool(self._current_done)

    def success_detail(self) -> dict[str, Any]:
        out = {
            "max_reward_so_far": self.best_reward,
            "last_reward": self.last_reward,
            "ever_success": bool(self._current_done),
            "steps": self._sim_step_count,
        }
        for k, v in (self.last_eval_info or {}).items():
            if isinstance(v, (bool, int, float, str)):
                out[k] = v
            elif isinstance(v, (list, tuple, np.ndarray)):
                arr = np.asarray(v)
                if arr.ndim <= 1 and arr.dtype.kind in ("U", "S", "O"):
                    out[k] = [str(x) for x in np.atleast_1d(arr).tolist()]
        return out

    def get_latency_info(self) -> dict[str, Any]:
        return {"control_steps": self._sim_step_count, "control_freq": float(self.control_hz)}

    def close(self) -> None:
        try:
            self.bus.call(self._close_renderer)
            self.bus.call(self.abc.close)
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.bus.close()
