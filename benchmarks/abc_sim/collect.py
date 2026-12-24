#!/usr/bin/env python
"""Collect demonstrations from GaP graph privileged code on ABC-Sim.

    collect.py TASK CODE_DIR N OUT.hdf5 [--seed-start S] [--workers W] [--horizon H] [--action-noise SIGMA]
               [--perturb SPEC ...] [--perturb-share P] [--check [--seeds A,B,..] [--record K --record-out FILE]]

CODE_DIR holds ``workflow/`` (a GaP graph). Per control step a demonstration stores ``actions`` (the privileged code's
command), ``executed_actions`` (the command plus noise and pushes), ``states`` ([time, qpos, qvel]) and ``obs/state``
before the step, ``step_index`` (into attr ``step_names``: the graph node running) and ``perturbed``; attr
``randomization_json`` rebuilds the scene. ``prepare_abc.py`` replays them to render the camera images.

A demonstration is kept only if the task is done as intended (``quality_problems``): the benchmark's success flag is
set as soon as each scrap has been inside the bin once, however it got there.

--action-noise is in radians on the 12 arm joints. --perturb takes hand pushes and object moves
(robosuite_common/perturb.py); an object move shifts the first scrap.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.abc_sim.common import HORIZON, PROMPT, TASK, configure_mujoco_gl  # noqa: E402
from benchmarks.robosuite_common import perturb as shared  # noqa: E402

SETTLE_STEPS = 18   # steps run after success before the result is checked
SETTLE = "hold (settle)"
OBJECT = "trash_1"


class Perturber:
    """Action noise, hand pushes and object moves, applied between the graph's command and the simulator."""

    def __init__(self, specs: list, active: bool, rng: np.random.Generator, noise: float):
        self.specs, self.rng, self.noise = list(specs) if active else [], rng, noise
        self.pushes: list[dict] = []
        self.events: list[dict] = []   # object moves, repeated when a demonstration is replayed
        self.log: list[dict] = []
        self.acting = False

    def node_started(self, env, node: str) -> None:
        for spec in [s for s in self.specs if s.matches(node, (node.split(".")[0],))]:
            self.specs.remove(spec)
            dx, t = shared.direction(spec.dir, self.rng) * spec.mm / 1000.0, env._sim_step_count
            if spec.kind == "object":
                move = {"t": t, "body": OBJECT, "dx": dx.tolist()}
                env.bus.call(move_object, env.model, env.data, move)
                self.events.append(move)
            else:
                self.pushes.append({"arm": 0 if spec.kind == "hand_left" else 1, "dx": dx, "t": t,
                                    "weights": shared._weights(spec.steps)})
            self.log.append({"step_name": spec.step, "kind": spec.kind, "node": node, "t": t, "vector_m": dx.tolist()})

    def __call__(self, env, action: np.ndarray) -> np.ndarray:
        a, t = np.asarray(action, np.float64).copy(), env._sim_step_count
        self.acting = any(e["t"] == t for e in self.events)
        for p in self.pushes:
            if 0 <= t - p["t"] < len(p["weights"]):
                a[p["arm"] * 7:p["arm"] * 7 + 6] += hand_push(env, p["arm"], p["dx"] * p["weights"][t - p["t"]])
                self.acting = True
        for arm in (0, 1):
            q = slice(arm * 7, arm * 7 + 6)
            if self.noise:
                a[q] += self.rng.normal(0.0, self.noise, 6)
            a[q] = np.clip(a[q], *env.arm_limits[arm].T)
        return a.astype(np.float32)


def move_object(model, data, move: dict) -> None:
    import mujoco

    joint = int(model.body_jntadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, move["body"])])
    start = int(model.jnt_qposadr[joint])
    data.qpos[start:start + 3] += move["dx"]
    mujoco.mj_forward(model, data)


def hand_push(env, arm: int, dx: np.ndarray) -> np.ndarray:
    """The joint offsets that move the hand by dx (damped least squares)."""
    import mujoco

    J = np.zeros((3, env.model.nv))
    mujoco.mj_jac(env.model, env.data, J, None, env.tcp_pose(arm)[0], env.gripper_body[arm])
    J = J[:, env.arm_dofadr[arm]]
    return J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), dx)


class Recorder:
    """What a demonstration stores per step, and the extremes the quality check needs."""

    def __init__(self, env, perturber: Perturber):
        self.env, self.perturber = env, perturber
        self.node, self.names = "(no node)", []
        self.states, self.obs, self.steps, self.perturbed = [], [], [], []
        self.lowest_bin_up, self.highest = 1.0, {"brush": 0.0, "dustpan": 0.0}
        self.advance, env._advance = env._advance, self._advance

    def _advance(self) -> None:
        """One control step, with the state before it."""
        env = self.env
        state = np.concatenate([[env.data.time], env.data.qpos, env.data.qvel])
        obs = np.asarray(env.abc.get_state(), np.float32).copy()
        self.advance()
        self.states.append(state)
        self.obs.append(obs)
        if self.node not in self.names:
            self.names.append(self.node)
        self.steps.append(self.names.index(self.node))
        self.perturbed.append(self.perturber.acting)
        self.lowest_bin_up = min(self.lowest_bin_up, bin_up(env))
        for tool in self.highest:
            self.highest[tool] = max(self.highest[tool], float(env.data.body(tool).xpos[2]))


def bin_up(env) -> float:
    """1 = the bin stands upright (its axis is the body's y)."""
    return float(env.data.body("bin_container").xmat.reshape(3, 3)[2, 1])


def quality_problems(env, rec: Recorder) -> list[str]:
    """Why a successful episode is not a good demonstration: the bin tipped, a scrap ended outside it, or the brush or
    dustpan was never lifted. Owner thread."""
    info, can = env.evaluate(), env.data.body("bin_container")
    problems = []
    if rec.lowest_bin_up < 0.94 or bin_up(env) < 0.985:
        problems.append("bin tilted")
    for scrap in info["active_scraps"]:
        x, y, z = can.xmat.reshape(3, 3).T @ (env.data.body(scrap).xpos - can.xpos)
        if np.hypot(x, z) > info["bin_radius"] - 0.002 or not -0.005 <= y - info["bin_bottom_y"] or y > info["bin_top_y"] - 0.005:
            problems.append(f"{scrap} outside the bin")
    if not info["success"]:
        problems.append("scraps not settled")
    if rec.highest["brush"] < 0.90 or rec.highest["dustpan"] < 0.95:
        problems.append("tools not used")
    return problems


def track_nodes(on_start) -> None:
    """Call on_start(node id) whenever the graph starts a node."""
    from gap.runtime.executor import WorkflowExecutor

    original = getattr(WorkflowExecutor._dispatch_node, "original", WorkflowExecutor._dispatch_node)

    def dispatch(self, node, *args, **kwargs):
        scope = args[2] if len(args) > 2 else None
        on_start(f"{scope}.{node}" if scope and scope != "root" else str(node))
        return original(self, node, *args, **kwargs)

    dispatch.original = original
    WorkflowExecutor._dispatch_node = dispatch


def run_episode(job: dict) -> dict:
    """One episode of a scene: its attributes and, under `data`, its arrays (missing if the scene could not be built)."""
    configure_mujoco_gl(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0])
    import gap
    from sim_adapters.backends.abc_sim import runtime
    from sim_adapters.profiles import skill_paths
    from sim_adapters.sims.abc_sim.env import EpisodeOver

    seed, profile = job["seed"], {"graph_profile": job["profile"]}
    row = {"seed": seed, "task": TASK, "success": False, "reward": 0.0, "graph_steps": 0, "num_samples": 0,
           "error": None, "drawn": False, "acted": False}
    runtime.install_guard(job["profile"])
    try:
        env, connector, info = runtime.build_episode(profile, seed, job["horizon"])
    except Exception as exc:  # noqa: BLE001 (the randomizer cannot place the objects of a few seeds)
        return {**row, "error": f"{type(exc).__name__}: {exc}"}
    runtime._filter_tools(connector, job["profile"])
    rng = np.random.default_rng(seed * 2654435761 % 2**32)
    specs = [shared.Spec.parse(s) for s in job["perturb"]]
    row["drawn"] = bool(specs) and bool(rng.random() < job["perturb_share"])
    env.action_filter = perturber = Perturber(specs, row["drawn"], rng, job["noise"])
    rec = Recorder(env, perturber)

    def on_start(node: str) -> None:
        rec.node = node
        perturber.node_started(env, node)

    track_nodes(on_start)

    def hold(steps: int, until_success: bool) -> None:
        rec.node, end = SETTLE, min(env.max_steps, env._sim_step_count + steps)
        while env._sim_step_count < end and not (until_success and env.task_completed()):
            env._step_once()

    # GaP writes beside the graph it runs, so every episode gets its own copy
    with tempfile.TemporaryDirectory() as tmp:
        program = Path(shutil.copytree(job["code_dir"], Path(tmp) / "code", ignore=shutil.ignore_patterns("node_data")))
        skills = ([str(program / "skills")] if (program / "skills").is_dir() else []) + [str(p) for p in skill_paths(profile)]
        try:
            result = gap.execute(str(program / "workflow"), connector, skills=skills or None, checkpoints="warn")
            row["error"] = result.error and str(result.error)
        except EpisodeOver as exc:
            row["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
    row["graph_steps"] = env._sim_step_count
    hold(runtime.HOLD_STEPS, until_success=True)
    row["success"] = env.task_completed()
    if row["success"]:
        env.end_on_success = False
        hold(SETTLE_STEPS, until_success=False)
        problems = env.bus.call(quality_problems, env, rec)
        row.update(success=not problems, error="; ".join(problems) or None)
    row.update(
        reward=env.best_reward, num_samples=len(env.actions), acted=bool(perturber.log), step_names=json.dumps(rec.names),
        perturbations=json.dumps(perturber.log), events=json.dumps(perturber.events),
        randomization_json=json.dumps(info["randomization"]),
        data={"actions": np.asarray(env.actions), "executed_actions": np.asarray(env.executed),
              "states": np.asarray(rec.states), "obs/state": np.asarray(rec.obs),
              "step_index": np.asarray(rec.steps, np.int32), "perturbed": np.asarray(rec.perturbed, np.uint8)})
    env.close()
    return row


def write_episode(group, row: dict) -> None:
    for name, values in row["data"].items():
        group.create_dataset(name, data=values, compression="gzip", compression_opts=4)
    group.attrs.update({k: v for k, v in row.items() if k not in ("data", "drawn", "acted", "error")})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=[TASK])
    p.add_argument("code_dir", type=Path)
    p.add_argument("n", type=int, help="demonstrations to keep (with --check: scenes to run)")
    p.add_argument("out", type=Path)
    p.add_argument("--seed-start", type=int, default=3_000_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--horizon", type=int, default=HORIZON, help="longest demonstration kept, in control steps")
    p.add_argument("--max-attempts", type=int, default=0, help="default: 10 per demonstration")
    p.add_argument("--check", action="store_true", help="only measure the success rate")
    shared.add_args(p)
    shared.add_check_args(p)
    a = p.parse_args()

    if not 1 <= a.horizon <= HORIZON:
        p.error(f"--horizon must be 1..{HORIZON}")
    if a.n < 1 or (a.seeds and not a.check):
        p.error("N must be positive, and --seeds needs --check")
    if not (a.code_dir / "workflow" / "workflow.json").is_file():
        p.error(f"{a.code_dir} has no workflow/workflow.json")
    shared.parse_specs(a)
    if a.seeds:
        seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    else:
        seeds = [a.seed_start + i for i in range(a.n if a.check else a.max_attempts or max(a.n * 10, a.n + 100))]
    if any(1_000_000 <= s < 3_000_000 for s in seeds):
        p.error("seeds 1,000,000-2,999,999 are reserved for evaluation")

    import h5py

    jobs = [{"seed": s, "code_dir": str(a.code_dir.resolve()), "horizon": a.horizon, "noise": a.action_noise,
             "perturb": a.perturb, "perturb_share": a.perturb_share,
             "profile": os.environ.get("GAP_GRAPH_PROFILE", "hybrid")} for s in seeds]
    path = Path(a.record_out or a.out) if a.record else (None if a.check else a.out)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    kept = frames = failures = 0
    # one process per episode; results come back in seed order, so the demonstrations kept do not depend on --workers
    with mp.get_context("spawn").Pool(max(1, min(a.workers, len(jobs)))) as pool, \
            h5py.File(path or "unused", "w", **({} if path else {"driver": "core", "backing_store": False})) as f:
        demos = f.create_group("data")
        demos.attrs.update(task=TASK, prompt=PROMPT, env_args=json.dumps({"benchmark": "abc_sim", "task": TASK}))
        for row in pool.imap(run_episode, jobs):
            data = row.get("data")
            if a.check:
                failures += not row["success"]
                if path and data and (len(rows) < a.record or (not row["success"] and failures <= 50)):
                    write_episode(demos.create_group(f"ep_{row['seed']}"), row)
            elif row["success"]:
                write_episode(demos.create_group(f"demo_{kept}"), row)
                frames += row["num_samples"]
            row.pop("data", None)
            rows.append(row)
            kept += row["success"]
            print(f"[{kept}/{len(rows)}] seed={row['seed']} success={row['success']} steps={row['num_samples']}"
                  + (f" ({row['error']})" if row["error"] and not row["success"] else ""), flush=True)
            if not a.check and kept == a.n:
                break
        pool.terminate()

    acted = [r for r in rows if r["acted"]]
    line = shared.episodes_line(sum(r["success"] for r in acted), len(acted), sum(r["drawn"] for r in rows) - len(acted))
    if a.check:
        print(f"{kept}/{len(rows)} succeeded; {line}", flush=True)
        return 0
    stats = {"attempts": len(rows), "successes": kept, "success_rate": kept / len(rows), "num_demos": kept,
             "num_frames": frames, "horizon": a.horizon, "seed_start": a.seed_start}
    a.out.with_name(f"{a.out.stem}_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"attempts {len(rows)} kept {kept}; {line}", flush=True)
    return 0 if kept >= a.n else 1


if __name__ == "__main__":
    sys.exit(main())
