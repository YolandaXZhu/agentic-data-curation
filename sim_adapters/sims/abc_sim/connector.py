"""GaP connector for ABC-Sim: ALOHA sim's two-arm tools (sims/aloha_sim/connector.py) on the I2RT YAM arms, plus
``robot.get_command``."""
from __future__ import annotations

from typing import Any

from ..aloha_sim.connector import AlohaConfig, AlohaConnector
from .env import CAMERAS


class AbcSimConnector(AlohaConnector):
    def _config(self, env: Any, cameras: tuple[str, ...]) -> AlohaConfig:
        from gap.envs.registry import GripperSpec

        cfg = AlohaConfig(control_freq=float(env.control_hz), home_joints=env.home_q[0].tolist(),
                          default_cameras=tuple(cameras), joint_names=env.arm_joint_names[0])
        cfg.joint_limits = env.arm_limits[0].tolist()  # type: ignore[attr-defined]
        cfg.gripper = GripperSpec(name="yam_parallel_gripper", span_m=0.095, min_grasp_width_m=0.0,  # type: ignore[attr-defined]
                                  close_axis=(1.0, 0.0, 0.0), approach_axis=(0.0, 0.0, 1.0), finger_reach_m=0.05,
                                  width_at_closed_m=0.0)
        return cfg

    def _register_extra_tools(self, reg) -> None:
        super()._register_extra_tools(reg)
        reg.register_callable("robot.get_command", self._tool_get_command, tags=("proprioception",),
                              summary="Read the current 14-D joint command, per-arm home joint configurations, step "
                                      "count, and horizon.")

    def _tool_get_command(self) -> dict:
        return {"command": self.env.command().tolist(), "home_q": [q.tolist() for q in self.env.home_q],
                "steps": len(self.env.actions), "max_steps": int(self.env.max_steps)}

    def describe_gripper(self, arm_id: int = 0) -> dict:
        return {"name": "I2RT YAM parallel gripper (ABC-Sim)", "arm_id": int(arm_id), "type": "parallel_jaw",
                "approach_axis_tcp_frame": "+z", "close_axis_tcp_frame": "x",
                "tcp_offset_in_wrist_link_m": self.env.tcp_offsets[int(arm_id)].round(4).tolist(),
                "fraction": "normalized gripper command: 0 = closed, 1 = open (0.0475 m of travel per jaw)"}

    def describe_arm(self, arm_id: int = 0) -> dict:
        arm = int(arm_id)
        return {**super().describe_arm(arm), "name": ("left" if arm == 0 else "right") + " I2RT YAM",
                "joint_names": list(self.env.arm_joint_names[arm]), "home_joints": self.env.home_q[arm].tolist(),
                "control_freq": float(self.env.control_hz)}

    def describe_workspace(self, arm_id: int = 0) -> dict:
        return {"frame": "world (ABC-Sim tabletop frame, z up, metres)", "arm_id": int(arm_id), "source": "model",
                "objects": sorted(self.env.object_body), "cameras": list(self.env.cameras)}


def build(env: Any, *, cameras: tuple[str, ...] = CAMERAS) -> AbcSimConnector:
    return AbcSimConnector(env, cameras=cameras)
