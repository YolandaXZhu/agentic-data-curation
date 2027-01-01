"""ALOHA sim (the ACT repository's own sim_env, tonyzhaozh/act @742c753) as the duck-typed env GaP's Connector drives.

The simulator is the ACT repo's ``make_sim_env('sim_insertion_human')`` (dm_control, joint-position control, the env
ACT's ``eval_bc`` evaluates in; mujoco 2.3.7 + dm_control 1.0.14 per its README); every control step is its
``step(action)`` with the 14-D absolute action ``[q_left(6), grip_left, q_right(6), grip_right]`` (joint targets in
radians; grip = the normalized gripper position, 0 closed .. 1 open). The scene of seed s is
``np.random.seed(s); BOX_POSE[0] = concat(sample_insertion_pose())`` (the repo's sampler). Nothing about the
physics, the reset or the reward is changed. The repo path comes from $ALOHA_ACT_REPO.

Commands are float32 (the dtype of the ACT data's ``/action`` and of what ACT's eval loop passes to ``env.step``), so
a recorded episode replays bit-identically in the benchmark env.

On top of that this module keeps the GaP facade (cf. the YAM twin's env): per-arm held joint targets (an arm re-issues
its last commanded target while the other moves), a gripper target per arm, blocking moves that converge on a joint
tolerance, dense trajectories streamed one waypoint per control step (optionally both arms at once), and camera
observations (RGB, metric depth, pinhole intrinsics, OpenCV-axis pose) from the same MuJoCo model. (Simulator
segmentation is ground truth: it is off by default and never enabled for a graph.)

Episode end: the env stops accepting commands after the first step whose reward is the task's maximum (4) -- the ACT eval
counts success there -- or after ``max_steps`` control steps; both raise ``EpisodeOver``.

Threading: every touch of the physics goes through one owner thread (GaP may run nodes on worker threads).
"""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

ACT_TASKS = {"insertion": "sim_insertion_human", "transfer_cube": "sim_transfer_cube_human"}
MAX_STEPS = {"insertion": 500, "transfer_cube": 400}      # ACT SIM_TASK_CONFIGS episode_len (human data)
DEFAULT_ACT_REPO = "act"   # the ACT checkout (tonyzhaozh/act); set ALOHA_ACT_ROOT
CONTROL_HZ = 50
ARM_DOF = 6
ARMS = ("left", "right")
CAMERAS = ("top", "angle", "front_close", "left_pillar", "right_pillar", "left_wrist", "right_wrist")
IMAGE_HW = (480, 640)
#: Public TCP in the gripper_link frame: on the approach axis (+x), between the finger pads (the pads span
#: x = 0.064 .. 0.154 m; the fingertips end at 0.154).
TCP_OFFSET = np.array([0.13, 0.0, 0.0])
FINGERTIP_X = 0.154
HOME_Q = np.array([0.0, -0.96, 1.16, 0.0, -0.3, 0.0])     # gym-aloha START_ARM_POSE (per arm)
JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
OBJECTS = {"insertion": ("peg", "socket"), "transfer_cube": ("box",)}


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
        self._thread = threading.Thread(target=self._loop, name="aloha-sim", daemon=True)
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


class AlohaGapEnv:
    """One ALOHA sim (ACT sim_env) episode as GaP's Connector sees it."""

    # what another two-arm simulator on this facade replaces (sims/abc_sim)
    EpisodeOver = EpisodeOver
    control_hz = CONTROL_HZ
    home_q = (HOME_Q, HOME_Q)
    tcp_offsets = (TCP_OFFSET, TCP_OFFSET)
    arm_joint_names = (JOINTS, JOINTS)
    video_camera = "angle"

    def __init__(self, task: str = "insertion", *, max_steps: int | None = None,
                 cameras: tuple[str, ...] = CAMERAS, render: bool = True, segmentation: bool = False,
                 image_hw: tuple[int, int] = IMAGE_HW, end_on_success: bool = True) -> None:
        self.task_name = task
        self.max_steps = int(max_steps or MAX_STEPS[task])
        self.cameras = tuple(cameras)
        self.render_enabled = bool(render)
        self.segmentation = bool(segmentation)
        self.image_hw = tuple(image_hw)
        self.end_on_success = bool(end_on_success)
        self.bus = OwnerThread()
        self.bus.call(self._build)
        self._step_observers: list[Callable[["AlohaGapEnv", np.ndarray], None]] = []
        #: data collection only (benchmarks/aloha/collect.py --action-noise / --perturb): command -> executed action
        self.action_filter: Callable[["AlohaGapEnv", np.ndarray], np.ndarray] | None = None
        self._obs_cache: tuple[int, dict] | None = None
        self.seed: int | None = None
        self._sim_step_count = 0
        self._current_done = False
        self.best_reward = 0.0
        self.last_reward = 0.0

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        import os
        import sys
        repo = os.environ.get("ALOHA_ACT_ROOT") or os.environ.get("ALOHA_ACT_REPO", DEFAULT_ACT_REPO)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import sim_env
        import utils as act_utils

        self.sim_env, self.act_utils = sim_env, act_utils
        self.act = sim_env.make_sim_env(ACT_TASKS[self.task_name])
        self.physics = self.act.physics
        self.model = self.physics.model.ptr
        self.data = self.physics.data.ptr
        m = self.model
        self.max_reward = float(self.act.task.max_reward)
        body = lambda n: int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n))  # noqa: E731
        joint = lambda n: int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n))  # noqa: E731
        names = JOINTS
        self.gripper_body = [body(f"vx300s_{s}/gripper_link") for s in ARMS]
        self.base_body = [body(f"vx300s_{s}") for s in ARMS]
        self.arm_qadr = [np.array([m.jnt_qposadr[joint(f"vx300s_{s}/{n}")] for n in names]) for s in ARMS]
        self.arm_dofadr = [np.array([m.jnt_dofadr[joint(f"vx300s_{s}/{n}")] for n in names]) for s in ARMS]
        self.arm_limits = [np.array([m.jnt_range[joint(f"vx300s_{s}/{n}")] for n in names]) for s in ARMS]
        self.cam_id = {c: int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c)) for c in CAMERAS}
        self.object_body = {o: body(o) for o in OBJECTS[self.task_name]}
        self.geom_names = {g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}" for g in range(m.ngeom)}

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int) -> dict:
        info = self.bus.call(self._reset, int(seed))
        self._obs_cache = None
        return info

    def _reset(self, seed: int) -> dict:
        self.seed = seed
        np.random.seed(seed)
        if self.task_name == "insertion":
            self.sim_env.BOX_POSE[0] = np.concatenate(self.act_utils.sample_insertion_pose())
        else:
            self.sim_env.BOX_POSE[0] = self.act_utils.sample_box_pose()
        self.ts = self.act.reset()
        q = np.asarray(self.ts.observation["qpos"], dtype=np.float64)
        self._held = {0: q[0:6].copy(), 1: q[7:13].copy()}
        self._gripper = {0: float(q[6]), 1: float(q[13])}
        self._sim_step_count = 0
        self._current_done = False
        self.best_reward = 0.0
        self.last_reward = 0.0
        self.actions: list[np.ndarray] = []      # the commands (what a demonstration records)
        self.executed: list[np.ndarray] = []     # what was applied (differs only under an action_filter)
        layout = {name: np.concatenate([self.data.xpos[b], self.data.xquat[b]]).round(5).tolist()
                  for name, b in self.object_body.items()}
        return {"task": self.task_name, "seed": seed, "layout": layout}

    # --------------------------------------------------------------- stepping
    def command(self) -> np.ndarray:
        """The 14-D action the next control step executes (float32 values)."""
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
        self.ts = self.act.step(executed)
        self.actions.append(action)
        self.executed.append(executed)
        self._sim_step_count += 1
        self.last_reward = float(self.ts.reward or 0.0)
        self.best_reward = max(self.best_reward, self.last_reward)
        self._current_done = self.best_reward >= self.max_reward
        for observer in tuple(self._step_observers):
            observer(self, action)

    def add_step_observer(self, observer: Callable[["AlohaGapEnv", np.ndarray], None]) -> None:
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
        """Command one arm's joint targets for one step, the other arm holding its own."""
        self._set_arm(arm_id, joints)
        self.bus.call(self._advance)

    def apply_policy_action(self, action) -> None:
        """One control step with a full 14-D action [q_left(6), grip_left, q_right(6), grip_right]."""
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (14,) or not np.all(np.isfinite(a)):
            raise ValueError(f"action must be 14 finite values [q_L(6), g_L, q_R(6), g_R], got shape {a.shape}")
        for arm in (0, 1):
            self._set_arm(arm, a[arm * 7:arm * 7 + 6])
            self._gripper[arm] = float(np.clip(a[arm * 7 + 6], 0.0, 1.0))
        self.bus.call(self._advance)

    def move_to_joints_blocking(self, target, *, tolerance: float = 0.01, max_steps: int = 120,
                                arm_id: int = 0) -> int:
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

    def stream_joint_trajectory(self, waypoints, *, settle_tolerance: float = 0.01, settle_max_steps: int = 0,
                                arm_id: int = 0) -> None:
        for positions in waypoints:
            self.apply_joint_action(np.asarray(positions, dtype=np.float64), arm_id)
        if waypoints and settle_max_steps > 0:
            self.move_to_joints_blocking(np.asarray(waypoints[-1], dtype=np.float64), tolerance=settle_tolerance,
                                         max_steps=settle_max_steps, arm_id=arm_id)

    def stream_bimanual(self, left, right, grip_left=None, grip_right=None) -> int:
        """Both arms at once: waypoint k of each list (and optional per-step grip targets) at control step k; the
        shorter list holds its last waypoint."""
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

    def gripper_opening(self, arm_id: int) -> float:
        """Measured normalized gripper position (the observation's qpos: 0 closed .. 1 open)."""
        return float(self.get_proprioception()[f"robot_joint_pos_{int(arm_id)}"][ARM_DOF])

    def tcp_pose(self, arm_id: int) -> tuple[np.ndarray, np.ndarray]:
        b = self.gripper_body[int(arm_id)]
        R = self.data.xmat[b].reshape(3, 3)
        return self.data.xpos[b] + R @ self.tcp_offsets[int(arm_id)], R.copy()

    def get_proprioception(self) -> dict[str, Any]:
        return self.bus.call(self._proprio)

    def _proprio(self) -> dict[str, Any]:
        qpos = self.act.task.get_qpos(self.physics)           # the observation's qpos layout
        out: dict[str, Any] = {}
        for arm in (0, 1):
            seg = np.asarray(qpos[arm * 7:(arm + 1) * 7], dtype=np.float64)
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
        """Owner thread. RGB and metric depth (m) of one camera at 480x640 (+ geom ids only if segmentation=True)."""
        h, w = self.image_hw
        rgb = self.physics.render(height=h, width=w, camera_id=cam)
        block: dict[str, Any] = {"images": {"rgb": rgb}}
        if depth:
            block["images"]["depth"] = np.asarray(self.physics.render(height=h, width=w, camera_id=cam, depth=True),
                                                  dtype=np.float32)
        if self.segmentation:
            seg = self.physics.render(height=h, width=w, camera_id=cam, segmentation=True)
            ids = seg[..., 0].astype(np.int32)
            ids[seg[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
            block["segmentation"] = ids
        block["depth_data"] = block["images"].get("depth")
        block["intrinsics"] = self.intrinsics(cam)
        T = self.camera_pose_cv(cam)
        block["pose"] = np.concatenate([T[:3, 3], _wxyz_from_mat(T[:3, :3])])
        block["pose_mat"] = T
        return block

    def render_rgb(self, cam: str, height: int, width: int) -> np.ndarray:
        """Owner thread. One RGB image at the given size."""
        return self.physics.render(height=height, width=width, camera_id=cam)

    def object_poses(self) -> dict[str, list[float]]:
        """Privileged: the task objects' world poses (evaluator/evidence only)."""
        return self.bus.call(lambda: {n: np.concatenate([self.data.xpos[b], self.data.xquat[b]]).tolist()
                                      for n, b in self.object_body.items()})

    def get_state(self) -> np.ndarray:
        """[time, qpos, qvel] (the benchmarks' state convention)."""
        return self.bus.call(lambda: np.concatenate([[self.data.time], self.data.qpos, self.data.qvel]).copy())

    # --------------------------------------------------------------- scoring
    def compute_reward(self) -> float:
        return float(self.last_reward)

    def task_completed(self) -> bool:
        """Official ALOHA success: the maximum reward (4) reached at any step so far."""
        return bool(self._current_done)

    def success_detail(self) -> dict:
        return {"max_reward_so_far": self.best_reward, "last_reward": self.last_reward,
                "max_reward": self.max_reward, "steps": self._sim_step_count}

    def get_latency_info(self) -> dict[str, Any]:
        return {"control_steps": self._sim_step_count, "control_freq": float(self.control_hz)}

    def close(self) -> None:
        try:
            self.bus.call(self.physics.free)     # GL contexts are freed on the thread that made them current
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.bus.close()
