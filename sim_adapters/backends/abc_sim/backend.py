"""ABC-Sim (amazon-far/abc: bimanual I2RT YAM arms, CPU MuJoCo 3.8 + EGL), out of process.

Every simulator touch runs as a subprocess of ``backends.abc_sim.python`` (default: ``site.python()``)
executing ``sim_adapters/backends/abc_sim/runtime.py`` (probe / preflight / show / run).
The ABC repository path comes from ``backends.abc_sim.abc_repo`` (env ``ABC_ROOT``, default ``third_party/abc``).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

from sim_adapters import profiles, site
from sim_adapters.backends.base import Record, SubprocessBackend
from sim_adapters.episodes import Job, audit_trace, run_jobs, runtime_trial

RUNTIME_FACTS = (
    "World frame: ABC-Sim tabletop frame (z up, metres). Arm 0 is the LEFT I2RT YAM arm, arm 1 is the RIGHT "
    "I2RT YAM arm. Every robot.* / motion.* tool takes `arm_id` (0 or 1); `robot.execute_bimanual` moves both "
    "arms in the same control steps.",
    "Poses from GaP tools are world-frame `{position: {x,y,z}, rotation: {w,x,y,z}}` of the public TCP. Camera "
    "`pose` is [x,y,z,qw,qx,qy,qz] and `pose_mat` is T_world_cam with OpenCV axes (x right, y down, z forward); "
    "`intrinsics` is the 3x3 pinhole matrix; `depth` is metric (m).",
    "Gripper command: 1 = open, 0 = closed (normalized policy space, scaled internally to the YAM parallel "
    "gripper stroke 0.0475 m per jaw).",
    "Control: absolute joint-position targets at ~30 Hz (17 physics substeps of 2 ms = 34 ms per step); "
    "position actuators with finite gains.",
    "IK (`robot.solve_ik`, `robot.go_to_pose`, `motion.plan_*`) is damped least squares on the live MuJoCo "
    "model (automatically rebound when a task randomizer reloads the XML on reset). Plans are dense joint "
    "trajectories, one waypoint per control step.",
    "Scene randomization: each episode may vary object positions, orientations, scales, and counts; always "
    "query the current episode's objects (`sim.list_objects()` under hybrid/privileged, or cameras under vision) "
    "rather than hardcoding fixed object names or counts.",
)


class AbcSimBackend(SubprocessBackend):
    def __init__(self, task: Mapping[str, Any]):
        super().__init__(task)
        self.python = site.path("backends.abc_sim.python", site.python())
        self.abc_repo = str(site.path("backends.abc_sim.abc_repo"))
        self.cli = Path(__file__).resolve().parent / "runtime.py"
        self.devices = site.gpus()
        self.slots = int(site.get("backends.abc_sim.slots_per_gpu", 4))
        self.cache = site.runs_root().parent / "probe_cache" / "abc_sim"
        self._probe: dict[str, Any] | None = None

    def environ(self, device: int) -> dict[str, str]:
        import sys

        env = dict(os.environ)
        for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            ABC_ROOT=self.abc_repo,
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )
        if sys.platform.startswith("linux"):
            env.update(CUDA_VISIBLE_DEVICES=str(device), MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID="0")
        elif env.get("MUJOCO_GL") == "egl":
            env.pop("MUJOCO_GL", None)
        return env

    def _runtime(self, *arguments: str, timeout: float = 1800) -> Any:
        done = subprocess.run(
            [str(self.python), str(self.cli), *arguments],
            cwd=site.REPO_ROOT,
            env=self.environ(self.devices[0]),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        if done.returncode != 0 or not lines:
            tail = "\n".join((done.stderr or done.stdout).splitlines()[-25:])
            raise RuntimeError(f"abc_sim runtime {arguments[0]} failed ({done.returncode}):\n{tail}")
        return json.loads(lines[-1])

    def _task_file(self) -> Path:
        path = self.cache / f"{self.task['id']}__{self.profile}__task.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.task, default=str))
        return path

    def _skills(self) -> str:
        return ",".join(str(path) for path in profiles.skill_paths(self.task))

    # --- what the agent is told ----------------------------------------------
    def probe(self, *, refresh: bool = False, count: int = 4) -> dict[str, Any]:
        if self._probe is not None and not refresh:
            return self._probe
        path = self.cache / f"{self.task['id']}__{self.profile}.json"
        if path.is_file() and not refresh:
            self._probe = json.loads(path.read_text())
            return self._probe
        development = self.task["evaluation"]["splits"]["development"]
        seeds = range(
            development["seed_start"], development["seed_start"] + max(1, min(count, development["num_trials"]))
        )
        self._probe = self._runtime(
            "probe", "--task", str(self._task_file()), "--seeds", ",".join(map(str, seeds)), "--profile", self.profile
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._probe, indent=2) + "\n")
        return self._probe

    def inspect(self, *, briefing_seeds: int, determinism_seeds: int):
        self.probe(refresh=True, count=max(1, min(int(briefing_seeds) or 1, 4)))
        return self.state_schema(), (self.briefing() if briefing_seeds > 0 else None)

    def allowed_tools(self) -> dict[str, str]:
        tools = self.probe()["tools"]
        allowed = self.tool_allowed()
        return {name: text for name, text in tools.items() if allowed is None or allowed(name)}

    def state_schema(self) -> dict[str, Any]:
        return {
            "read_only": True,
            "benchmark": "ABC-Sim (amazon-far/abc)",
            "frame": "world (ABC-Sim tabletop frame)",
            "arms": {"0": "left I2RT YAM", "1": "right I2RT YAM"},
            "cameras": list(self.probe().get("cameras") or {}),
            "observation_tool": "robot.get_observation",
        }

    def vision_state_schema(self) -> dict[str, Any]:
        probe = self.probe()
        return {
            "read_only": True,
            "profile": "vision",
            "frame": "world (ABC-Sim tabletop frame)",
            "observation_tool": "robot.get_observation",
            "cameras": {
                name: {
                    "images.rgb": f"uint8 {shape['rgb']}",
                    "images.depth": f"float32 metres {shape['depth']}",
                    "intrinsics": "float64 [3,3] pinhole matrix",
                    "pose": "[x,y,z,qw,qx,qy,qz], OpenCV axes",
                    "pose_mat": "float64 [4,4] T_world_cam, OpenCV axes",
                }
                for name, shape in (probe.get("cameras") or {}).items()
                if name in profiles.cameras(self.task)
            },
            "robot": {
                "robot_joint_pos_0": "left YAM arm joints (6) plus measured gripper (0 closed .. 1 open)",
                "robot_cartesian_pos_0": "left TCP [x,y,z,qw,qx,qy,qz] plus gripper",
                "robot_joint_pos_1": "right YAM arm joints (6) plus gripper",
                "robot_cartesian_pos_1": "right TCP [x,y,z,qw,qx,qy,qz] plus gripper",
            },
            "runtime_rule": "Every object pose must come from camera data. No sim.* tool is registered.",
        }

    def briefing(self) -> dict[str, Any]:
        probe = self.probe()
        horizon = self.task["evaluation"]["splits"]["development"]["horizon"]
        reset = {
            "num_seeds": len(probe.get("layouts") or []),
            "note": (
                "Each episode resets from a clean arm pose (forget_arm_state) and randomizes task object poses, "
                "scales, and/or counts via ABC-Sim's task randomizer."
            ),
        }
        if self.profile != "vision":
            reset["layouts"] = probe.get("layouts")
        return {
            "task": self.task["id"],
            "environment": self.task["environment"]["env_name"],
            "control": {
                "controller": f"absolute joint-position targets for both YAM arms at {probe.get('control_hz', 30)} Hz",
                "law": (
                    f"An episode is at most {horizon} control steps. It ends at the first step where the native "
                    f"evaluator reports ever_success=True. An idle step took {probe.get('seconds_per_idle_step')} s "
                    f"and an all-camera observation {probe.get('seconds_per_observation')} s of wall clock."
                ),
            },
            "success": {
                "source": f"abc_sim evaluator for {self.task['environment']['env_name']}",
                "predicate": self.task.get("goal", "native ever_success == True"),
                "note": "Success = native ever_success at any control step.",
            },
            "graph_runtime": {
                "pose_contract": list(RUNTIME_FACTS),
                "tools": self.allowed_tools(),
                "checkpoints": ["Skill bundles register their own tools when the graph starts; the same profile rule applies."],
            },
            "embodiment": {"note": "Two I2RT YAM 6-DoF arms with parallel grippers (ABC-Sim).", "facts": probe.get("facts")},
            "cameras": probe.get("cameras"),
            "reset_distribution": reset,
            "determinism": {
                **(probe.get("determinism") or {}),
                "seeds": [(probe.get("determinism") or {}).get("seed")],
                "implication": "Same seed and same commands give the same episode in CPU MuJoCo.",
            },
        }

    def runtime_notes(self, mode: str) -> str:
        return (
            "This task runs amazon-far/abc's ABC-Sim (CPU MuJoCo 3.8 + EGL) out of process under its own "
            "interpreter. Each trial's `final.metrics.success_detail` reports the evaluator's reward and progress."
        )

    def action_spec(self) -> Mapping[str, Any]:
        return {
            "type": "joint_position",
            "control_mode": "absolute joint-position targets, ~30 Hz",
            "shape": [14],
            "components": ["q_left(6)", "grip_left", "q_right(6)", "grip_right"],
            "note": "grip 1 = open, 0 = closed.",
        }

    def default_workers(self) -> int:
        return max(1, len(self.devices) * self.slots)

    def default_dev_workers(self) -> int:
        return self.default_workers()

    def workers_note(self) -> str:
        return (
            f"- `--workers N` runs N episode processes in parallel (default {self.default_workers()}). "
            "`./rollout_dev.sh` passes extra flags through, e.g. `./rollout_dev.sh 20 --workers 8`.\n"
        )

    def helper_scripts(self, workspace: Path) -> dict[str, str]:
        return {
            "show_graph.sh": f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd {site.REPO_ROOT}
exec {self.python} {self.cli} show --graph "$ROOT/workflow"
""",
            "check_tools.sh": f"""#!/usr/bin/env bash
set -euo pipefail
exec {self.python.parent / "gap"} check
""",
        }

    def graph_preflight(self, graph: Path) -> dict[str, Any]:
        return self._runtime(
            "preflight", "--graph", str(Path(graph).resolve()), "--profile", self.profile, "--skills", self._skills(), timeout=600
        )

    # --- episodes ------------------------------------------------------------
    def run_episodes(
        self, kind: str, artifact: Path, seeds: list[int], config: Mapping[str, Any], record: Record
    ) -> list[dict[str, Any]]:
        if kind != "graph":
            raise RuntimeError("the ABC-Sim backend runs graphs only")
        artifact = Path(artifact).resolve()
        graph = artifact if artifact.is_dir() else artifact.parent
        root = Path(config["trace_dir"]).resolve() / "_abc_sim"
        task_file = self._task_file()
        video: list[str] = []
        if config.get("video_dir"):
            video = [
                "--video-dir",
                str(config["video_dir"]),
                "--video-camera",
                str(config.get("camera") or "top"),
                "--video-stride",
                str(config.get("video_stride") or 2),
                "--video-size",
                f"{config.get('width') or 224}x{config.get('height') or 168}",
            ]
        index_of = {seed: index for index, seed in enumerate(seeds)}
        stamp = f"{str(config.get('run_key', ''))[:10]}_{time.strftime('%Y%m%d-%H%M%S')}"
        workers = max(1, min(int(config.get("workers") or 1), len(seeds)))
        devices = [d for d in self.devices for _ in range(self.slots)][:workers] or self.devices

        def make_jobs(pending: list[int], attempt: int) -> list[Job]:
            jobs = []
            for index in range(workers):
                group = pending[index::workers]
                if not group:
                    continue
                name = f"{stamp}_a{attempt}_j{index}"
                command = [
                    str(self.python),
                    str(self.cli),
                    "run",
                    "--task",
                    str(task_file),
                    "--graph",
                    str(graph),
                    "--seeds",
                    ",".join(map(str, group)),
                    "--indices",
                    ",".join(str(index_of[seed]) for seed in group),
                    "--out",
                    str(root / name),
                    "--horizon",
                    str(int(config["horizon"])),
                    "--profile",
                    self.profile,
                    "--skills",
                    self._skills(),
                    *video,
                ]

                def seed_of(row: Mapping[str, Any], last: bool = attempt > 0) -> int | None:
                    if row.get("close_kind") == "runner_error" and not last:
                        return None
                    return int(row.get("seed", -1))

                jobs.append(
                    Job(
                        seeds=group,
                        command=command,
                        cwd=site.REPO_ROOT,
                        results=root / name / "episode_results.jsonl",
                        log=root / f"{name}.log",
                        seed_of=seed_of,
                    )
                )
            return jobs

        allowed = self.tool_allowed()

        def to_trial(seed: int, row: Mapping[str, Any], job: Job) -> dict[str, Any]:
            episode = f"{int(row['episode_id']):04d}"
            trace = job.results.parent / "traces" / episode
            video_path = Path(config["video_dir"]) / f"seed_{seed}.mp4" if config.get("video_dir") else None
            return runtime_trial(
                seed,
                row,
                kind=kind,
                trace=trace,
                evidence=job.results.parent / "evidence" / episode,
                config=config,
                violations=audit_trace(trace, allowed),
                final_extra={"metrics": row.get("metrics") or {}},
                runner_row=job.results,
                video=video_path,
            )

        return run_jobs(
            make_jobs, list(seeds), devices=devices, environ=self.environ, to_trial=to_trial, record=record, kind=kind
        )
