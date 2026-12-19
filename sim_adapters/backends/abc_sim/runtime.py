"""The ABC-Sim backend's child process, executed by the interpreter that has amazon-far/abc (abc_sim + mujoco 3.8) and GaP.

    probe      build the env, reset a few development seeds, measure what the briefing needs
    preflight  validate a workflow with this runtime's GaP and hold its tool names to the profile
    show       render a workflow as text
    run        run graph episodes; one row per seed in <out>/episode_results.jsonl, GaP traces in <out>/traces/NNNN,
               step and script-log evidence in <out>/evidence/NNNN, videos in --video-dir
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
elif os.environ.get("MUJOCO_GL") == "egl":
    os.environ.pop("MUJOCO_GL", None)
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from sim_adapters.evidence import LOGS_FILE, STEPS_FILE, ScriptLogs, StepLog, joint_margins  # noqa: E402
from sim_adapters.profiles import install_call_guard, profile_tool_allowed, surface_violations  # noqa: E402

sys.path.append(str(REPO_ROOT / "sim_adapters" / "sims"))


def _profile_rule(profile: str):
    return profile_tool_allowed(profile)


def install_guard(profile: str) -> None:
    install_call_guard(profile, _profile_rule(profile), marker="_abc_sim_guard")


def _load_task(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _cameras_safe(task: Mapping[str, Any]) -> tuple[str, ...]:
    profile = task.get("graph_profile") or {}
    values = (profile.get("cameras") if isinstance(profile, Mapping) else None) or (
        task.get("environment") or {}
    ).get("cameras")
    from sim_adapters.sims.abc_sim.env import CAMERAS

    return tuple(values or CAMERAS)


def _task_name(task: Mapping[str, Any]) -> str:
    env_cfg = task.get("environment") or {}
    return str(env_cfg.get("abc_task") or env_cfg.get("env_name") or "sweep_away_paper_scraps_from_table")


def _task_prompt(task: Mapping[str, Any]) -> str | None:
    return (task.get("environment") or {}).get("prompt")


def build_episode(task: Mapping[str, Any], seed: int, horizon: int, render: bool = True):
    from sim_adapters.sims.abc_sim.connector import build
    from sim_adapters.sims.abc_sim.env import AbcSimGapEnv

    cams = _cameras_safe(task)
    env_cfg = task.get("environment") or {}
    hw = (int(env_cfg.get("camera_height", 168)), int(env_cfg.get("camera_width", 224)))
    env = AbcSimGapEnv(
        _task_name(task),
        prompt=_task_prompt(task),
        max_steps=horizon,
        cameras=cams,
        render=render,
        image_hw=hw,
    )
    info = env.reset(seed)
    connector = build(env, cameras=cams)
    from sim_adapters.profiles import profile_name

    if profile_name(task) != "vision":
        from sim_adapters.backends.abc_sim.privileged import install

        install(connector, env)
    return env, connector, info


def _filter_tools(connector: Any, profile: str) -> list[str]:
    from sim_adapters.profiles import filter_connector_tools

    return filter_connector_tools(connector, _profile_rule(profile))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _plain(v)
            for k, v in value.items()
            if k not in {"rgb", "depth", "images", "depth_data", "segmentation"}
        }
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        listed = value.tolist()
        return listed if not isinstance(listed, list) or len(listed) <= 64 else f"array{list(value.shape)}"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def probe(task: Mapping[str, Any], seeds: list[int], profile: str) -> dict[str, Any]:
    import mujoco

    t0 = time.time()
    env, connector, info = build_episode(task, seeds[0], horizon=10_000)
    build_s = time.time() - t0
    removed = _filter_tools(connector, profile)
    registry = connector.tool_registry
    tools = {name: (getattr(spec, "summary", "") or "") for name, spec in sorted(registry._tools.items())}
    facts: dict[str, Any] = {}
    for key, name, kwargs in (
        ("robot.describe_arm(arm_id=0)", "robot.describe_arm", {"arm_id": 0}),
        ("robot.describe_arm(arm_id=1)", "robot.describe_arm", {"arm_id": 1}),
        ("robot.describe_gripper", "robot.describe_gripper", {}),
        ("robot.describe_workspace", "robot.describe_workspace", {}),
    ):
        try:
            facts[key] = _plain(registry.invoke(name, None, **kwargs))
        except Exception as exc:  # noqa: BLE001
            facts[key] = {"error": f"{type(exc).__name__}: {exc}"}
    t = time.time()
    for _ in range(20):
        env._step_once()
    idle = (time.time() - t) / 20
    t = time.time()
    obs = env.get_observation()
    obs_s = time.time() - t
    cams = {
        c: {
            "rgb": list(obs[c]["images"]["rgb"].shape),
            "depth": list(obs[c]["images"]["depth"].shape),
            "intrinsics": np.round(obs[c]["intrinsics"], 3).tolist(),
            "pose_at_reset": np.round(obs[c]["pose"], 4).tolist(),
        }
        for c in _cameras_safe(task)
        if c in obs
    }
    states = []
    for _ in range(2):
        env.reset(seeds[0])
        for _ in range(30):
            env._step_once()
        states.append(env.get_state())
    max_diff = float(np.max(np.abs(states[0] - states[1]))) if states[0].shape == states[1].shape else float("inf")
    layouts = [env.reset(s)["layout"] for s in seeds]
    control_hz = float(env.control_hz)
    env.close()
    return {
        "task": task["id"],
        "mujoco": mujoco.__version__,
        "control_hz": control_hz,
        "build_seconds": round(build_s, 2),
        "seconds_per_idle_step": round(idle, 4),
        "seconds_per_observation": round(obs_s, 3),
        "cameras": cams,
        "tools": tools,
        "removed_tools": removed,
        "facts": facts,
        "determinism": {
            "seed": seeds[0],
            "idle_steps": 30,
            "max_state_difference": max_diff,
            "deterministic": bool(max_diff == 0.0),
        },
        "layouts": layouts,
    }


def preflight(graph: Path, profile: str, skills: list[str]) -> dict[str, Any]:
    from gap.runtime.validate import validate_workflow
    from gap.runtime.workflow import load_workflow

    graph = graph.resolve()
    root = graph if graph.is_dir() else graph.parent
    rows: list[dict[str, Any]] = []
    registry = None
    try:
        workflow = load_workflow(root / "workflow.json")
        try:
            from gap.skills import load_registry_set, resolve_registries

            registry = load_registry_set(resolve_registries([Path(p) for p in skills] or None))
        except Exception:
            registry = None
        rows += [
            {"severity": i.severity, "location": i.node_id, "message": i.message}
            for i in validate_workflow(workflow, skill_registry=registry)
        ]
    except Exception as error:  # noqa: BLE001
        return {
            "errors": [{"severity": "error", "location": "workflow", "message": f"{type(error).__name__}: {error}"}],
            "warnings": [],
        }
    rows += [
        {"severity": "error", "location": f"{profile}_surface", "message": m}
        for m in surface_violations(root, _profile_rule(profile), profile, registry)
    ]
    unique = list({json.dumps(r, sort_keys=True): r for r in rows}.values())
    return {
        "errors": [r for r in unique if r["severity"] == "error"],
        "warnings": [r for r in unique if r["severity"] != "error"],
    }


def show(graph: Path) -> str:
    from gap.viz import to_text

    return to_text(str(graph))


class Recorder:
    """Per-step evidence (and optionally a video) as a step observer of the env."""

    def __init__(self, env: Any, evidence: Path, video: Mapping[str, Any] | None):
        self.env = env
        self.log = StepLog(evidence / STEPS_FILE)
        self.video = dict(video or {})
        self.frames: list[Any] = []
        env.add_step_observer(self)

    def __call__(self, env: Any, action: Any = None) -> None:
        try:
            d = env.data
            positions, limits = {}, {}
            for arm, side in enumerate(("left", "right")):
                for i, jn in enumerate(env.arm_joint_names[arm]):
                    key = f"{side}_{jn}"
                    positions[key] = float(d.qpos[env.arm_qadr[arm][i]])
                    limits[key] = env.arm_limits[arm][i]
            summary = {n: [*d.xpos[b], *d.xquat[b]] for n, b in env.object_body.items()}
            summary["reward"] = env.last_reward
            summary["native_success"] = bool(env.task_completed())
            self.log.add(
                env._sim_step_count,
                [] if action is None else [float(v) for v in action],
                joint_margins(positions, limits),
                summary,
            )
            if self.video and env._sim_step_count % int(self.video["stride"]) == 0:
                cam = self.video["camera"] if self.video["camera"] in env.cam_id else "top"
                self.frames.append(env.render_rgb(cam, height=int(self.video["height"]), width=int(self.video["width"])))
        except Exception as error:  # evidence must never end an episode
            self.log.add(env._sim_step_count, [], {}, {"recorder_error": f"{type(error).__name__}: {error}"})

    def close(self, seed: int) -> None:
        self.log.close()
        if self.video and self.frames:
            import imageio.v2 as imageio

            path = Path(self.video["dir"]) / f"seed_{seed}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(path, self.frames, fps=max(1, 30 // int(self.video["stride"])), macro_block_size=1)


def run(
    task: Mapping[str, Any],
    graph: Path,
    seeds: list[int],
    indices: list[int],
    out: Path,
    horizon: int,
    profile: str,
    skills: list[str],
    video: Mapping[str, Any],
) -> None:
    import gap
    from sim_adapters.sims.abc_sim.env import EpisodeOver

    install_guard(profile)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "episode_results.jsonl"
    for seed, index in zip(seeds, indices):
        t0 = time.time()
        row: dict[str, Any] = {"episode_id": index, "seed": seed}
        env = recorder = None
        try:
            env, connector, info = build_episode(task, seed, horizon)
            removed = _filter_tools(connector, profile)
            recorder = Recorder(env, out / "evidence" / f"{index:04d}", video)
            env.bus.call(recorder, env)
            row["layout"] = info["layout"]
            trace = out / "traces" / f"{index:04d}"
            graph_error, close = None, "graph finished"
            logs = ScriptLogs([graph, trace], out / "evidence" / f"{index:04d}" / LOGS_FILE).install()
            try:
                result = gap.execute(str(graph), connector, skills=skills or None, trace_dir=trace, checkpoints="warn")
                if getattr(result, "error", None) is not None:
                    graph_error = f"{type(result.error).__name__}: {result.error}"
                row["graph_exit_status"] = getattr(result, "exit_status", None)
            except EpisodeOver as exc:
                graph_error = None if env.task_completed() else f"{type(exc).__name__}: {exc}"
            except Exception as exc:  # noqa: BLE001
                graph_error = f"{type(exc).__name__}: {exc}"
            finally:
                logs.remove()
            if env.task_completed():
                graph_error, close = None, "success"
            elif graph_error and "horizon exhausted" in graph_error:
                close = "horizon"
            steps_graph = env._sim_step_count
            # Hold briefly (up to 30 steps = 1s) if the graph finished cleanly before evaluator settled
            hold_until = min(env.max_steps, steps_graph + 30)
            while not env.task_completed() and env._sim_step_count < hold_until:
                env._step_once()
            if env.task_completed() and close != "success":
                close = "success_while_holding"
            row.update(
                success=env.task_completed(),
                episode_length=env._sim_step_count,
                graph_steps=steps_graph,
                reward=env.best_reward,
                graph_error=graph_error,
                termination_reason=close,
                close_kind=close,
                removed_tools=removed,
                metrics={"success_detail": env.success_detail(), "layout": info["layout"]},
            )
        except Exception as exc:  # noqa: BLE001
            row.update(
                success=False,
                episode_length=0,
                reward=0.0,
                termination_reason="runner_error",
                close_kind="runner_error",
                graph_error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc()[-2000:],
            )
        finally:
            if recorder is not None:
                recorder.close(seed)
            if env is not None:
                env.close()
        row["wall_s"] = round(time.time() - t0, 2)
        with rows_path.open("a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--task", required=True)
    pr.add_argument("--seeds", required=True)
    pr.add_argument("--profile", default="hybrid")
    pf = sub.add_parser("preflight")
    pf.add_argument("--graph", required=True, type=Path)
    pf.add_argument("--profile", default="hybrid")
    pf.add_argument("--skills", default="")
    sh = sub.add_parser("show")
    sh.add_argument("--graph", required=True, type=Path)
    rn = sub.add_parser("run")
    rn.add_argument("--task", required=True)
    rn.add_argument("--graph", type=Path, required=True)
    rn.add_argument("--seeds", required=True)
    rn.add_argument("--indices", required=True)
    rn.add_argument("--out", required=True, type=Path)
    rn.add_argument("--horizon", type=int, required=True)
    rn.add_argument("--profile", default="hybrid")
    rn.add_argument("--skills", default="")
    rn.add_argument("--video-dir", default="")
    rn.add_argument("--video-camera", default="top")
    rn.add_argument("--video-stride", type=int, default=2)
    rn.add_argument("--video-size", default="224x168", help="WIDTHxHEIGHT")
    a = p.parse_args()
    ints = lambda s: [int(v) for v in s.split(",") if v.strip()]  # noqa: E731
    paths = lambda s: [v for v in s.split(",") if v.strip()]  # noqa: E731
    if a.command == "show":
        print(show(a.graph))
    elif a.command == "run":
        video: dict[str, Any] = {}
        if a.video_dir:
            width, height = (int(v) for v in a.video_size.split("x"))
            video = {
                "dir": a.video_dir,
                "camera": a.video_camera,
                "stride": a.video_stride,
                "width": width,
                "height": height,
            }
        run(
            _load_task(a.task),
            a.graph,
            ints(a.seeds),
            ints(a.indices),
            a.out,
            a.horizon,
            a.profile,
            paths(a.skills),
            video,
        )
    else:
        result = (
            probe(_load_task(a.task), ints(a.seeds), a.profile)
            if a.command == "probe"
            else preflight(a.graph, a.profile, paths(a.skills))
        )
        print("\n" + json.dumps(result, default=str))


if __name__ == "__main__":
    main()
