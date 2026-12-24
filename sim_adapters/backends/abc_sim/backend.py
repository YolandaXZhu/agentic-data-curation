"""ABC-Sim (amazon-far/abc: two I2RT YAM arms, CPU MuJoCo 3.8), out of process.

Running episodes is ALOHA sim's (backends/aloha/backend.py) with this folder's ``runtime.py`` as the child process;
this module supplies the interpreter, the repository path and what the agent is told about the simulator.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

from sim_adapters import site
from sim_adapters.backends.aloha.backend import AlohaBackend

RUNTIME_FACTS = (
    "World frame: ABC-Sim tabletop frame (z up, metres). Arm 0 is the LEFT I2RT YAM arm, arm 1 is the RIGHT "
    "I2RT YAM arm. Every robot.* / motion.* tool takes `arm_id` (0 or 1); `robot.execute_bimanual` moves both "
    "arms in the same control steps.",
    "Poses from GaP tools are world-frame `{position: {x,y,z}, rotation: {w,x,y,z}}` of the public TCP. Camera "
    "`pose` is [x,y,z,qw,qx,qy,qz] and `pose_mat` is T_world_cam with OpenCV axes (x right, y down, z forward); "
    "`intrinsics` is the 3x3 pinhole matrix; `depth` is metric (m).",
    "Gripper command: 1 = open, 0 = closed.",
    "Control: absolute joint-position targets at ~30 Hz (17 physics substeps of 2 ms); position actuators with "
    "finite gains.",
    "IK (`robot.solve_ik`, `robot.go_to_pose`, `motion.plan_*`) is damped least squares on the simulator's MuJoCo "
    "model. Plans are dense joint trajectories, one waypoint per control step.",
    "Each episode varies the number of scraps and the poses and scales of all objects: query the current episode's "
    "objects (`sim.list_objects()`, or the cameras under vision) rather than hardcoding names or counts.",
)


class AbcSimBackend(AlohaBackend):
    name = "abc_sim"
    video_camera = "top"
    cli = Path(__file__).resolve().parent / "runtime.py"

    def _paths(self) -> tuple[Path, dict[str, str]]:
        return (site.path("backends.abc_sim.python", site.python()),
                {"ABC_ROOT": str(site.path("backends.abc_sim.abc_repo"))})

    def environ(self, device: int) -> dict[str, str]:
        env = super().environ(device)
        if not sys.platform.startswith("linux"):
            del env["MUJOCO_GL"]
        return env

    def state_schema(self) -> dict[str, Any]:
        return {"read_only": True, "benchmark": "ABC-Sim (amazon-far/abc)", "frame": "world (ABC-Sim tabletop frame)",
                "arms": {"0": "left I2RT YAM", "1": "right I2RT YAM"},
                "cameras": list(self.probe().get("cameras") or {}), "observation_tool": "robot.get_observation"}

    def briefing(self) -> dict[str, Any]:
        probe = self.probe()
        horizon = self.task["evaluation"]["splits"]["development"]["horizon"]
        determinism = probe.get("determinism") or {}
        reset = {"num_seeds": len(probe.get("layouts") or []),
                 "note": "Each episode randomizes the number of scraps and the objects' poses and scales."}
        if self.profile != "vision":
            reset["layouts"] = probe.get("layouts")
        return {
            "task": self.task["id"], "environment": self.task["environment"]["env_name"],
            "control": {"controller": f"absolute joint-position targets for both arms at {probe.get('control_hz')} Hz",
                        "law": (f"An episode is at most {horizon} control steps and ends at the first step the benchmark's "
                                f"evaluator reports success. An idle step took {probe.get('seconds_per_idle_step')} s and an "
                                f"all-camera observation {probe.get('seconds_per_observation')} s of wall clock.")},
            "success": {"source": "ABC-Sim's evaluator", "predicate": self.task["goal"],
                        "note": "Success = the evaluator's ever_success at any control step."},
            "graph_runtime": {"pose_contract": list(RUNTIME_FACTS), "tools": self.allowed_tools(),
                              "checkpoints": ["Skill bundles register their own tools when the graph starts; the "
                                              "same profile rule applies to them."]},
            "embodiment": {"note": "Two I2RT YAM 6-DoF arms with parallel grippers.", "facts": probe.get("facts")},
            "cameras": probe.get("cameras"),
            "reset_distribution": reset,
            "determinism": {**determinism, "seeds": [determinism.get("seed")],
                            "implication": "Same seed and same commands give the same episode."},
        }

    def runtime_notes(self, mode: str) -> str:
        return ("This task runs ABC-Sim (CPU MuJoCo 3.8) out of process, under its own interpreter. Each trial's "
                "`final.metrics.success_detail` gives the evaluator's reward and progress.")

    def action_spec(self) -> Mapping[str, Any]:
        return {**super().action_spec(), "control_mode": "absolute joint-position targets, ~30 Hz"}

    def workers_note(self) -> str:
        return f"- `--workers N` runs N episode processes in parallel (default {self.default_workers()}).\n"
