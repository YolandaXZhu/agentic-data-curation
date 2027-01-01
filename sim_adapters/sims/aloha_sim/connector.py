"""GaP connector for ALOHA sim (gym-aloha, two ViperX 300s arms, absolute joint-position control at 50 Hz).

``gap.connector.core.Connector`` provides the generic ``robot.*`` surface; this subclass

* reads proprioception (joints, TCP pose, gripper) without rendering cameras;
* answers IK with :class:`aloha_sim.kin.ArmKinematics` (damped least squares on the env's own MuJoCo model);
* takes ``arm_id`` on every motion tool (arm 0 = left, arm 1 = right);
* adds ``motion.plan_linear`` / ``motion.plan_joint`` (dense joint trajectories, one waypoint per control step),
  ``robot.execute_bimanual`` (both arms in the same control steps) and ``robot.step_joint_targets`` (one 14-D step);

No privileged ``sim.*`` scene query is registered here; under the privileged and hybrid profiles the runtime adds the
shared read-only tools (sim_adapters/backends/aloha/privileged.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gap.connector.core import Connector, _as_positions
from gap_core.errors import ToolError

from .env import ARM_DOF, CAMERAS, CONTROL_HZ, FINGERTIP_X, HOME_Q, JOINTS, TCP_OFFSET, EpisodeOver
from .kin import ArmKinematics, pose_to_pr, pr_to_pose


@dataclass
class AlohaConfig:
    arm_dof: int = ARM_DOF
    num_arms: int = 2
    action_mode: str = "absolute_joints"
    control_freq: float = float(CONTROL_HZ)
    home_joints: list[float] = field(default_factory=lambda: [float(v) for v in HOME_Q])
    tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)   # poses are already the public TCP
    tcp_rotation_z: float | None = None
    arm_bases: tuple | None = None                               # everything is in the world frame
    robot_urdf_path: str | None = None
    default_cameras: tuple[str, ...] = CAMERAS
    is_real: bool = False
    joint_names: tuple[str, ...] = JOINTS


class _IK:
    """The IK surface Connector.go_to_pose / go_to_pose_cartesian call."""

    trajectory_needs_joint_reverse = False

    def __init__(self, kin: ArmKinematics):
        self.kin = kin

    def solve_ik(self, pose, arm_id: int = 0, seed_joints=None, tcp_offset=None):
        p, R = pose_to_pr(pose)
        sol = self.kin.solve(int(arm_id), p, R, seed=seed_joints)
        return [float(v) for v in sol["q"]] if sol["ok"] else None

    def plan_linear(self, start_pose, goal_pose, arm_id: int = 0, tcp_offset=None, seed_joints=None):
        p, R = pose_to_pr(goal_pose)
        plan = self.kin.plan_linear(int(arm_id), seed_joints, p, R)
        return plan if plan["ok"] else None


class AlohaConnector(Connector):
    def __init__(self, env: Any, *, cameras: tuple[str, ...] = CAMERAS) -> None:
        self.kin = ArmKinematics(env)
        super().__init__(env, self._config(env, cameras), camera_names=list(cameras), ik=_IK(self.kin))
        self.facade = env

    def _config(self, env: Any, cameras: tuple[str, ...]) -> AlohaConfig:
        cfg = AlohaConfig(default_cameras=tuple(cameras))
        cfg.joint_limits = env.arm_limits[0].tolist()  # type: ignore[attr-defined]
        from gap.envs.registry import GripperSpec
        # the hand's axes in the TCP frame (= gripper_link frame): approach +x, jaws close along y (robot.grasp_frame)
        cfg.gripper = GripperSpec(name="viperx300s_gripper", span_m=0.114, min_grasp_width_m=0.042,  # type: ignore[attr-defined]
                                  close_axis=(0.0, 1.0, 0.0), approach_axis=(1.0, 0.0, 0.0),
                                  finger_reach_m=round(FINGERTIP_X - TCP_OFFSET[0], 3), width_at_closed_m=0.042)
        return cfg

    # --- proprioception without rendering ------------------------------------------
    def _proprio(self) -> dict:
        return self.env.get_proprioception()

    def get_ee_pose(self, arm_id: int = 0):
        p, R = self.env.bus.call(self.env.tcp_pose, int(arm_id))
        return pr_to_pose(p, R)

    def _current_joints(self, arm_id: int):
        return [float(v) for v in self.env.measured_joints(int(arm_id))]

    def get_gripper_fraction(self, arm_id: int = 0) -> float:
        return float(self._proprio()[f"robot_joint_pos_{int(arm_id)}"][ARM_DOF])

    def get_joint_state(self, arm_id: int = 0, near_limit_threshold: float = 0.05) -> dict:
        self._joint_limits = np.asarray(self.env.arm_limits[int(arm_id)])
        return super().get_joint_state(arm_id=arm_id, near_limit_threshold=near_limit_threshold)

    def _build_camera_frame(self, cam_data: dict):
        frame = super()._build_camera_frame(cam_data)
        if "pose_mat" in cam_data:
            frame["pose_mat"] = cam_data["pose_mat"]
        return frame

    # --- moves: no fixed settle after a converged move ----------------------------------
    def move_to_joints(self, target_joints, tolerance: float = 0.01, max_steps: int = 120, arm_id: int = 0,
                       settle_steps: int | None = None) -> None:
        target = np.array(list(target_joints)[:ARM_DOF], dtype=np.float64)
        self.env.move_to_joints_blocking(target, tolerance=tolerance, max_steps=max_steps, arm_id=int(arm_id))
        if settle_steps:
            self._settle(int(settle_steps))

    def set_gripper(self, fraction: float, arm_id: int = 0) -> None:
        self._gripper_fraction = float(np.clip(fraction, 0.0, 1.0))
        self.env._set_gripper(self._gripper_fraction, arm_id=int(arm_id))

    def open_gripper(self, settle_steps: int = 15, arm_id: int = 0) -> dict:
        self.set_gripper(1.0, arm_id=arm_id)
        self._settle(max(0, int(settle_steps)))
        return {"position": self.get_gripper_fraction(arm_id=arm_id)}

    def close_gripper(self, settle_steps: int = 15, arm_id: int = 0) -> dict:
        self.set_gripper(0.0, arm_id=arm_id)
        self._settle(max(0, int(settle_steps)))
        return {"position": self.get_gripper_fraction(arm_id=arm_id)}

    def set_grip(self, fraction: float, settle_steps: int = 0, arm_id: int = 0) -> dict:
        self.set_gripper(fraction, arm_id=arm_id)
        if settle_steps > 0:
            self._settle(int(settle_steps))
        return {"position": self.get_gripper_fraction(arm_id=arm_id)}

    def go_home(self) -> None:
        left = self.kin.plan_joint(0, self._current_joints(0), self.env.home_q[0])["waypoints"]
        right = self.kin.plan_joint(1, self._current_joints(1), self.env.home_q[1])["waypoints"]
        self.env.stream_bimanual([w["positions"] for w in left], [w["positions"] for w in right])

    # --- tools -----------------------------------------------------------------------
    def _register_extra_tools(self, reg) -> None:
        rc = reg.register_callable
        reg._tools.pop("robot.go_to_pose_cartesian", None)
        reg.python_adapter._callables.pop("robot.go_to_pose_cartesian", None)
        rc("robot.go_to_pose_cartesian", self._tool_go_to_pose_cartesian,
           summary="Move one arm's TCP along a straight line to a world pose (IK per control step, eased, "
                   "speed_mps default 0.2). BLOCKING. Returns the final position error.", tags=("sim_step",))
        rc("motion.plan_linear", self._tool_plan_linear,
           summary="Plan a straight TCP line from the arm's current (or given start_joints) configuration to a "
                   f"world pose: a dense joint trajectory, one waypoint per {self.env.control_hz:g} Hz control step, at speed_mps. "
                   "orientation='full' (default) or 'free' (position only). Reports ok and errors; nothing moves.",
           tags=("planning",))
        rc("motion.plan_joint", self._tool_plan_joint,
           summary="Plan a joint-space move to a world pose (via IK) or to joint_config, one waypoint per "
                   "control step at max_joint_speed rad/s. Nothing moves.", tags=("planning",))
        rc("robot.execute_bimanual", self._tool_execute_bimanual,
           summary="Execute a left (arm 0) and a right (arm 1) trajectory in the same control steps (waypoint k "
                   "of each at step k; the shorter holds its last waypoint), with optional per-step gripper "
                   "targets grip_left / grip_right. BLOCKING.", tags=("sim_step",))
        rc("robot.step_joint_targets", self._tool_step_joint_targets,
           summary="One control step with a full 14-D target [q_left(6), grip_left, q_right(6), grip_right] "
                   "(joints in rad, grips 0 closed .. 1 open).", tags=("sim_step",))

    def _arm_q(self, arm_id: int, start_joints=None) -> np.ndarray:
        if start_joints is not None:
            return np.asarray(_as_positions(start_joints), dtype=np.float64)[:ARM_DOF]
        return np.asarray(self._current_joints(int(arm_id)), dtype=np.float64)

    def _tool_plan_linear(self, target_pose, arm_id: int = 0, speed_mps: float = 0.2, orientation: str = "full",
                          start_joints=None, min_steps: int = 1) -> dict:
        p, R = pose_to_pr(target_pose)
        if orientation == "free":
            R = None
        elif R is None:
            raise ToolError("motion.plan_linear", "target_pose needs a rotation unless orientation='free'")
        plan = self.kin.plan_linear(int(arm_id), self._arm_q(arm_id, start_joints), p, R,
                                    speed_mps=float(speed_mps), min_steps=int(min_steps))
        return plan

    def _tool_plan_joint(self, target_pose=None, joint_config=None, arm_id: int = 0, max_joint_speed: float = 1.5,
                         orientation: str = "full", start_joints=None, min_steps: int = 1) -> dict:
        q0 = self._arm_q(arm_id, start_joints)
        info: dict[str, Any] = {}
        if joint_config is not None:
            goal = np.asarray(_as_positions(joint_config), dtype=np.float64)[:ARM_DOF]
        elif target_pose is not None:
            p, R = pose_to_pr(target_pose)
            sol = self.kin.solve(int(arm_id), p, None if orientation == "free" else R, seed=q0)
            goal = sol["q"]
            info = {"ok": sol["ok"], "position_error_m": sol["position_error_m"],
                    "rotation_error_rad": sol["rotation_error_rad"]}
        else:
            raise ToolError("motion.plan_joint", "give target_pose or joint_config")
        plan = self.kin.plan_joint(int(arm_id), q0, goal, max_joint_speed=float(max_joint_speed),
                                   min_steps=int(min_steps))
        plan.update(info or {"ok": True})
        plan["joint_config"] = {"positions": [float(v) for v in goal]}
        return plan

    def _tool_go_to_pose_cartesian(self, pose, arm_id: int = 0, speed_mps: float = 0.2, orientation: str = "full"):
        plan = self._tool_plan_linear(pose, arm_id=arm_id, speed_mps=speed_mps, orientation=orientation)
        self.env.stream_joint_trajectory([w["positions"] for w in plan["waypoints"]], arm_id=int(arm_id))
        p_goal, _ = pose_to_pr(pose)
        p, _ = self.env.bus.call(self.env.tcp_pose, int(arm_id))
        return {"steps": plan["steps"], "ok": plan["ok"], "final_position_error_m": float(np.linalg.norm(p - p_goal))}

    def _tool_execute_trajectory(self, trajectory, subsample: int = 0, tolerance: float = 0.0,
                                 max_steps_per_waypoint: int = 0, arm_id: int = 0, settle_steps: int = 0) -> dict:
        if not trajectory or not trajectory.get("waypoints"):
            raise ToolError("robot.execute_trajectory", "trajectory required")
        arm = int(trajectory.get("arm_id", arm_id)) if "arm_id" in trajectory and arm_id == 0 else int(arm_id)
        wps = [_as_positions(w) for w in trajectory["waypoints"]]
        self.env.stream_joint_trajectory(wps, settle_tolerance=tolerance if tolerance > 0 else 0.01,
                                         settle_max_steps=int(settle_steps), arm_id=arm)
        live = np.asarray(self._current_joints(arm))
        return {"status": "ok", "arm_id": arm, "steps": len(wps),
                "final_tracking_error_rad": round(float(np.max(np.abs(np.asarray(wps[-1]) - live))), 4)}

    def _tool_move_to_joints(self, joint_config, tolerance: float = 0.0, max_steps: int = 0, arm_id: int = 0) -> dict:
        positions = _as_positions(joint_config) if joint_config is not None else []
        if not positions:
            raise ToolError("robot.move_to_joints", "joint_config required")
        self.move_to_joints(positions, tolerance=tolerance if tolerance > 0 else 0.01,
                            max_steps=max_steps if max_steps > 0 else 120, arm_id=int(arm_id))
        return {"status": "ok"}

    def _tool_execute_bimanual(self, left=None, right=None, grip_left=None, grip_right=None) -> dict:
        def wps(t):
            if t is None:
                return []
            if isinstance(t, dict):
                t = t.get("waypoints") or []
            return [_as_positions(w) for w in t]
        n = self.env.stream_bimanual(wps(left), wps(right), grip_left, grip_right)
        return {"status": "ok", "steps": n}

    def _tool_step_joint_targets(self, action) -> dict:
        if action is None:
            raise ToolError("robot.step_joint_targets", "'action' is required")
        try:
            self.env.apply_policy_action(np.asarray(action, dtype=np.float64))
        except ValueError as exc:
            raise ToolError("robot.step_joint_targets", str(exc)) from exc
        return {"steps": 1}

    def describe_gripper(self, arm_id: int = 0) -> dict:
        return {"name": "ViperX 300s parallel gripper (ALOHA sim)", "arm_id": int(arm_id), "type": "parallel_jaw",
                "approach_axis_tcp_frame": "+x of the TCP frame (the TCP frame is the gripper_link frame)",
                "close_axis_tcp_frame": "y (the two fingers slide along +-y)",
                "tcp": f"{TCP_OFFSET[0]:.3f} m along +x from the gripper_link origin, between the finger pads",
                "finger_pads_span_tcp_x_m": [0.064 - TCP_OFFSET[0], FINGERTIP_X - TCP_OFFSET[0]],
                "fingertip_reach_past_tcp_m": round(FINGERTIP_X - TCP_OFFSET[0], 3),
                "fraction": ("gym-aloha normalized gripper position: command 1 = open, 0 = closed; the fingers "
                             "travel 0.021-0.057 m each from the centre, so the measured value spans ~0.07-0.98"),
                "gap_between_fingers_m": "about 2 * finger position (0.042 closed .. 0.114 open)"}

    def describe_arm(self, arm_id: int = 0) -> dict:
        b = self.env.base_body[int(arm_id)]
        lo, hi = self.env.arm_limits[int(arm_id)].T
        return {"arm_id": int(arm_id), "name": ("left" if int(arm_id) == 0 else "right") + " ViperX 300s",
                "dof": ARM_DOF, "num_arms": 2, "joint_names": list(self.config.joint_names),
                "joint_limits": {"lower": lo.tolist(), "upper": hi.tolist()},
                "home_joints": [float(v) for v in HOME_Q],
                "base_position": self.env.data.xpos[b].round(4).tolist(),
                "base_quat_wxyz": self.env.data.xquat[b].round(4).tolist(),
                "control_freq": float(CONTROL_HZ), "action": "absolute joint-position targets",
                "solver": {"name": "damped least squares on the sim's MuJoCo model", "honours_roll": True,
                           "blocking": True}, "rot_key": "rotation"}

    def describe_workspace(self, arm_id: int = 0) -> dict:
        return {"frame": "world: table centre at (0, 0.6, 0), z up; the left arm's base at (-0.469, 0.5, 0), "
                         "the right arm's at (0.469, 0.5, 0) facing it", "surface_z": 0.0,
                "transport_z": 0.25, "arm_id": int(arm_id), "source": "model"}


def build(env: Any, *, cameras: tuple[str, ...] = CAMERAS) -> AlohaConnector:
    return AlohaConnector(env, cameras=cameras)


__all__ = ["AlohaConnector", "build", "EpisodeOver"]
