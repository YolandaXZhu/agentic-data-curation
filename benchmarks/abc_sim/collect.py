#!/usr/bin/env python
"""Collect demonstrations from GaP graph privileged code on ABC-Sim (amazon-far/abc).

    collect.py TASK CODE_DIR N OUT.hdf5 --seed-start S [--workers W] [--action-noise SIGMA]
               [--perturb SPEC ...] [--perturb-share P] [--check [--seeds A,B,..] [--record K --record-out FILE]]
               [--max-attempts M] [--horizon H]

CODE_DIR holds ``workflow/`` (a GaP graph; ``skills/`` beside it is searched first).
Runs through ``sim_adapters/sims/abc_sim`` (CPU MuJoCo 3.8 + EGL) with ``forget_arm_state()`` before every reset.

Per control step:
  - ``actions``: float32 (T, 14) the privileged code's commands (what demonstrations record)
  - ``executed_actions``: float32 (T, 14) what ran (command + action noise / hand pushes)
  - ``states``: float64 (T, 1 + nq + nv) simulator state [time, qpos, qvel] before each step
  - ``obs/state``: float32 (T, 14) policy-space state before each step
  - ``step_index``: int32 (T,) index into attr ``step_names`` (GaP node ids)
  - ``perturbed``: uint8 (T,) whether a hand/object perturbation acted on step t
Attrs per episode: ``seed``, ``task``, ``success``, ``graph_steps``, ``num_samples``, ``step_names``,
``perturbations``, ``events``, ``randomization_json``.

--action-noise SIGMA: adds N(0, SIGMA) rad to the 12 arm joints (grippers unnoised).
--perturb STEP:hand|hand_left|hand_right|object|<body_name>:MM[:DIR[:STEPS]]:
  - hand_left / hand_right (hand = hand_right): Cartesian push via MuJoCo position Jacobian DLS over STEPS
  - object / <body_name>: instant displacement of the named free body (or first free object) when STEP starts
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.abc_sim.common import configure_mujoco_gl, ensure_abc_repo, resolve_task  # noqa: E402

NO_NODE = "(no node)"
DIRS = {"side": None, "up": (0, 0, 1), "down": (0, 0, -1), "any": None}


class Spec:
    def __init__(self, text: str):
        parts = text.split(":")
        if len(parts) < 3:
            raise SystemExit(f"--perturb {text!r}: STEP:hand|hand_left|hand_right|object|<body_name>:MM[:DIR[:STEPS]]")
        self.text, self.step, self.what, self.mm = text, parts[0], parts[1], float(parts[2])
        if self.what == "hand":
            self.what = "hand_right"
        self.dir = parts[3] if len(parts) > 3 and parts[3] else "side"
        self.steps = int(parts[4]) if len(parts) > 4 and parts[4] else 10
        if self.dir not in DIRS:
            raise SystemExit(f"--perturb {text!r}: unknown direction {self.dir!r} (side|up|down|any)")
        self.is_hand = self.what in ("hand_left", "hand_right")
        if not 0 < self.mm <= 100 or not 3 <= self.steps <= 200 or (not self.is_hand and len(parts) > 4):
            raise SystemExit(
                f"--perturb {text!r}: 0 < MM <= 100, 3 <= STEPS <= 200, no STEPS for object perturbations"
            )

    def matches(self, node: str) -> bool:
        parts = node.split(".")
        return self.step in (node, parts[-1], parts[0])


def _shared():
    import importlib.util

    if "shared_perturb" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "shared_perturb", Path(__file__).resolve().parents[1] / "robosuite_common" / "perturb.py"
        )
        m = importlib.util.module_from_spec(spec)
        sys.modules["shared_perturb"] = m
        spec.loader.exec_module(m)
    return sys.modules["shared_perturb"]


def _direction(rng, d: str) -> np.ndarray:
    return _shared().direction(d, rng)


def _find_free_joint(env: Any, target: str) -> tuple[str, int] | None:
    """Resolve 'object' or a body/joint name to (joint_name, qpos_adr) of a free joint on env.model."""
    import mujoco

    m = env.model
    free_joints: list[tuple[str, str, int]] = []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        b = int(m.jnt_bodyid[j])
        if b in env.robot_bodies:
            continue
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        free_joints.append((jname, bname, int(m.jnt_qposadr[j])))
    if not free_joints:
        return None
    if target == "object":
        return free_joints[0][0], free_joints[0][2]
    low = target.lower()
    for jname, bname, qadr in free_joints:
        if target in (jname, bname) or low in jname.lower() or low in bname.lower():
            return jname, qadr
    return free_joints[0][0], free_joints[0][2]


def _move_object(env: Any, qpos_adr: int, dx: np.ndarray) -> None:
    import mujoco

    env.data.qpos[qpos_adr : qpos_adr + 3] += dx
    mujoco.mj_forward(env.model, env.data)


def _hand_dq(env: Any, arm: int, dx: np.ndarray) -> np.ndarray:
    """Damped-least-squares joint delta for a Cartesian hand displacement dx (metres)."""
    import mujoco

    m, d = env.model, env.data
    b = env.gripper_body[arm]
    p, _ = env.tcp_pose(arm)
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, jacr, p, b)
    J = jacp[:, env.arm_dofadr[arm]]
    return J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), dx)


class Perturber:
    """Action noise + Cartesian hand pushes / object shifts applied between command and physics."""

    def __init__(self, specs: list[Spec], active: bool, rng: np.random.Generator, noise: float):
        self.specs, self.active, self.rng, self.noise = specs, active, rng, float(noise)
        self.fired: set[int] = set()
        self.pushes: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.log: list[dict[str, Any]] = []
        self.perturbed_now = False

    def node_started(self, env: Any, node: str) -> None:
        if not self.active:
            return
        for i, s in enumerate(self.specs):
            if i in self.fired or not s.matches(node):
                continue
            self.fired.add(i)
            dx = _direction(self.rng, s.dir) * s.mm / 1000.0
            t = env._sim_step_count
            if not s.is_hand:
                found = env.bus.call(_find_free_joint, env, s.what)
                if found is not None:
                    jname, qadr = found
                    env.bus.call(_move_object, env, qadr, dx)
                    self.events.append({"t": t, "joint": jname, "dx": dx.tolist()})
            else:
                self.pushes.append({"arm": 0 if s.what == "hand_left" else 1, "dx": dx, "t0": t, "steps": s.steps})
            self.log.append({"spec": s.text, "node": node, "t": t, "dx_m": np.round(dx, 5).tolist()})

    def __call__(self, env: Any, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, np.float64).copy()
        t = env._sim_step_count
        pushed = False
        for p in self.pushes:
            k = t - p["t0"]
            if 0 <= k < p["steps"]:
                w = float(min(1.0, (k + 1) / 3.0, (p["steps"] - k) / 3.0))
                dq = _hand_dq(env, p["arm"], p["dx"] * w)
                arm = p["arm"]
                lo, hi = env.arm_limits[arm].T
                sl = slice(arm * 7, arm * 7 + 6)
                a[sl] = np.clip(a[sl] + dq, lo, hi)
                pushed = True
        if self.noise > 0:
            for arm in (0, 1):
                lo, hi = env.arm_limits[arm].T
                sl = slice(arm * 7, arm * 7 + 6)
                a[sl] = np.clip(a[sl] + self.rng.normal(0.0, self.noise, 6), lo, hi)
        self.perturbed_now = pushed or any(e["t"] == t for e in self.events)
        return a.astype(np.float32)


def _node_hook(recorder: dict[str, Any], perturber: Perturber, env: Any):
    """Wrap gap.runtime.executor.WorkflowExecutor._dispatch_node so every node start records its id."""
    import gap.runtime.executor as ex

    cls = getattr(ex, "WorkflowExecutor", None) or getattr(ex, "GraphExecutor")
    attr = "_dispatch_node" if hasattr(cls, "_dispatch_node") else "_run_node"
    orig = getattr(cls, attr)

    def wrapped(self, *args, **kwargs):
        if attr == "_dispatch_node" and args:
            nid = str(args[0])
            scope_name = str(args[3]) if len(args) > 3 and args[3] else ""
            if scope_name and scope_name != "root":
                nid = f"{scope_name}.{nid}"
        else:
            node = args[0] if args else kwargs.get("node")
            nid = str(getattr(node, "id", None) or getattr(node, "name", None) or NO_NODE)
        recorder["current"] = nid
        perturber.node_started(env, nid)
        return orig(self, *args, **kwargs)

    setattr(cls, attr, wrapped)
    return (cls, attr, orig)


def _restore_node_hook(saved) -> None:
    cls, attr, orig = saved
    setattr(cls, attr, orig)


def _run_one(
    task: str,
    code_dir: Path,
    seed: int,
    horizon: int,
    noise: float,
    specs: list[Spec],
    perturb_share: float,
    profile: str,
) -> dict[str, Any]:
    ensure_abc_repo()
    import gap
    from sim_adapters.backends.abc_sim.privileged import install as install_privileged
    from sim_adapters.backends.abc_sim.runtime import _filter_tools, install_guard
    from sim_adapters.profiles import skill_paths
    from sim_adapters.sims.abc_sim.connector import build as build_connector
    from sim_adapters.sims.abc_sim.env import AbcSimGapEnv, EpisodeOver

    install_guard(profile)
    meta = resolve_task(task)
    env = AbcSimGapEnv(meta["abc_task"], prompt=meta["prompt"], max_steps=horizon, render=True)
    try:
        try:
            env.reset(seed)
        except Exception as exc:  # noqa: BLE001 (e.g. RandomizationSamplingError for rare unplaceable seeds)
            return {
                "seed": int(seed),
                "task": meta["abc_task"],
                "success": False,
                "reward": 0.0,
                "graph_steps": 0,
                "num_samples": 0,
                "error": f"{type(exc).__name__}: {exc}",
                "drawn": False,
                "acted": False,
                "actions": np.zeros((0, 14), np.float32),
                "executed_actions": np.zeros((0, 14), np.float32),
                "states": np.zeros((0, 1), np.float64),
                "obs_state": np.zeros((0, 14), np.float32),
                "step_index": np.zeros((0,), np.int32),
                "step_names": [],
                "perturbed": np.zeros((0,), np.uint8),
                "perturbations": [],
                "events": [],
                "randomization": {},
            }
        connector = build_connector(env)
        if profile != "vision":
            install_privileged(connector, env)
        _filter_tools(connector, profile)

        rng = np.random.default_rng(seed * 2654435761 % (2**32))
        drawn = bool(specs) and (rng.random() < perturb_share)
        perturber = Perturber(specs, drawn, rng, noise)
        env.action_filter = perturber

        rec: dict[str, Any] = {
            "current": NO_NODE,
            "step_names": [],
            "step_map": {},
            "step_index": [],
            "states": [],
            "obs_states": [],
            "perturbed": [],
            "min_bin_up_z": 1.0,
            "max_brush_z": 0.0,
            "max_dustpan_z": 0.0,
        }

        def _pre_step_observer(_env, _action):
            node = rec["current"]
            idx = rec["step_map"].setdefault(node, len(rec["step_names"]))
            if idx == len(rec["step_names"]):
                rec["step_names"].append(node)
            rec["step_index"].append(idx)
            rec["perturbed"].append(1 if perturber.perturbed_now else 0)

        import mujoco

        _bin_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "bin_container")
        _br_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "brush")
        _dp_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "dustpan")

        # Capture pre-step state right before each advance via wrapping _advance;
        # append only after orig_advance() succeeds so EpisodeOver never leaves a duplicate entry.
        orig_advance = env._advance

        def _recording_advance():
            st = np.concatenate([[env.data.time], env.data.qpos, env.data.qvel]).copy()
            ob = np.asarray(env.abc.get_state(), dtype=np.float32).copy()
            orig_advance()
            rec["states"].append(st)
            rec["obs_states"].append(ob)
            if _bin_bid >= 0:
                rec["min_bin_up_z"] = min(rec["min_bin_up_z"], float(env.data.xmat[_bin_bid].reshape(3, 3)[2, 1]))
            if _br_bid >= 0:
                rec["max_brush_z"] = max(rec["max_brush_z"], float(env.data.xpos[_br_bid][2]))
            if _dp_bid >= 0:
                rec["max_dustpan_z"] = max(rec["max_dustpan_z"], float(env.data.xpos[_dp_bid][2]))

        env._advance = _recording_advance  # type: ignore[method-assign]
        env.add_step_observer(_pre_step_observer)

        graph_dir = code_dir / "workflow" if (code_dir / "workflow").is_dir() else code_dir
        skills = [str(code_dir / "skills")] if (code_dir / "skills").is_dir() else []
        skills += [str(p) for p in skill_paths({"graph_profile": profile})]

        orig_hook = _node_hook(rec, perturber, env)
        err = None
        try:
            res = gap.execute(str(graph_dir), connector, skills=skills or None, checkpoints="warn")
            if getattr(res, "error", None) is not None and not env.task_completed():
                err = f"{type(res.error).__name__}: {res.error}"
        except EpisodeOver as exc:
            if not env.task_completed():
                err = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        finally:
            _restore_node_hook(orig_hook)

        # Hold briefly (up to 30 steps) after graph finishes to let physics settle
        graph_steps = env._sim_step_count
        hold_until = min(env.max_steps, graph_steps + 30)
        rec["current"] = "hold (settle)"
        while not env.task_completed() and env._sim_step_count < hold_until:
            try:
                env._step_once()
            except EpisodeOver:
                break

        success = bool(env.task_completed())
        # For sweep_away_paper_scraps_from_table, let the final poured scrap settle cleanly into the
        # bottom of the bin and verify strict non-exploit quality (upright bin, all scraps truly inside
        # after settling, and genuine brush + dustpan tool use) before accepting a demo.
        if success and meta["abc_task"] == "sweep_away_paper_scraps_from_table":
            env.end_on_success = False
            settle_until = min(env.max_steps, env._sim_step_count + 18)
            rec["current"] = "hold (settle)"
            while env._sim_step_count < settle_until:
                try:
                    env._step_once()
                except EpisodeOver:
                    break
            final_info = env.bus.call(env._eval_task_info)
            b_pos = env.data.xpos[_bin_bid].copy()
            b_mat = env.data.xmat[_bin_bid].reshape(3, 3).copy()
            bin_up_z = float(b_mat[2, 1])
            r_bin = float(final_info.get("bin_radius", 0.087))
            y_lo = float(final_info.get("bin_bottom_y", -0.083))
            y_hi = float(final_info.get("bin_top_y", 0.118))
            active = list(final_info.get("active_scraps", []))
            outside = []
            for s in active:
                sid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, s)
                sp = env.data.xpos[sid]
                rel = b_mat.T @ (sp - b_pos)
                if not (
                    float(np.hypot(rel[0], rel[2])) <= r_bin - 0.002
                    and (y_lo - 0.005) <= float(rel[1]) <= (y_hi - 0.005)
                ):
                    outside.append(s)
            reasons = []
            if rec["min_bin_up_z"] < 0.94 or bin_up_z < 0.985:
                reasons.append(f"bin_tilted(min_up={rec['min_bin_up_z']:.3f},end_up={bin_up_z:.3f})")
            if not bool(final_info.get("success")) or outside:
                reasons.append(f"scraps_not_settled_in_bin({outside})")
            if rec["max_brush_z"] < 0.90 or rec["max_dustpan_z"] < 0.95:
                reasons.append(f"tools_not_used(br={rec['max_brush_z']:.2f},dp={rec['max_dustpan_z']:.2f})")
            if reasons:
                success = False
                err = "quality_gate: " + "; ".join(reasons)

        n_steps = len(env.actions)
        return {
            "seed": int(seed),
            "task": meta["abc_task"],
            "success": success,
            "reward": float(env.best_reward),
            "graph_steps": int(graph_steps),
            "num_samples": int(n_steps),
            "error": err,
            "drawn": bool(drawn),
            "acted": bool(perturber.log),
            "actions": np.asarray(env.actions, dtype=np.float32) if n_steps else np.zeros((0, 14), np.float32),
            "executed_actions": np.asarray(env.executed, dtype=np.float32) if n_steps else np.zeros((0, 14), np.float32),
            "states": np.asarray(rec["states"][:n_steps], dtype=np.float64) if n_steps else np.zeros((0, 1), np.float64),
            "obs_state": np.asarray(rec["obs_states"][:n_steps], dtype=np.float32) if n_steps else np.zeros((0, 14), np.float32),
            "step_index": np.asarray(rec["step_index"][:n_steps], dtype=np.int32),
            "step_names": list(rec["step_names"]),
            "perturbed": np.asarray(rec["perturbed"][:n_steps], dtype=np.uint8),
            "perturbations": list(perturber.log),
            "events": list(perturber.events),
            "randomization": env.randomization_dict(),
        }
    finally:
        env.close()


def _worker_star(args):
    task, code_dir, seed, horizon, noise, spec_texts, perturb_share, profile, scratch = args
    configure_mujoco_gl(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0])
    specs = [Spec(s) for s in spec_texts]
    # GaP writes workflow/node_data. Never share it across seeds or modify the source program.
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        copy = shutil.copytree(code_dir, Path(tmp) / "program", ignore=shutil.ignore_patterns("node_data", "__pycache__"))
        return _run_one(task, copy, seed, horizon, noise, specs, perturb_share, profile)


def _write_episode(grp, ep: dict[str, Any]) -> None:
    grp.create_dataset("actions", data=ep["actions"], compression="gzip", compression_opts=4)
    grp.create_dataset("executed_actions", data=ep["executed_actions"], compression="gzip", compression_opts=4)
    grp.create_dataset("states", data=ep["states"], compression="gzip", compression_opts=4)
    obs = grp.create_group("obs")
    obs.create_dataset("state", data=ep["obs_state"], compression="gzip", compression_opts=4)
    grp.create_dataset("step_index", data=ep["step_index"], compression="gzip", compression_opts=4)
    grp.create_dataset("perturbed", data=ep["perturbed"], compression="gzip", compression_opts=4)
    grp.attrs["seed"] = int(ep["seed"])
    grp.attrs["task"] = str(ep["task"])
    grp.attrs["success"] = bool(ep["success"])
    grp.attrs["reward"] = float(ep["reward"])
    grp.attrs["graph_steps"] = int(ep["graph_steps"])
    grp.attrs["num_samples"] = int(ep["num_samples"])
    grp.attrs["step_names"] = json.dumps(ep["step_names"])
    grp.attrs["perturbations"] = json.dumps(ep["perturbations"])
    grp.attrs["events"] = json.dumps(ep["events"])
    grp.attrs["randomization_json"] = json.dumps(ep["randomization"] or {})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", help="ABC-Sim task name (e.g. sweep_away_paper_scraps_from_table)")
    p.add_argument("code_dir", type=Path, help="privileged code folder containing workflow/")
    p.add_argument("n", type=int, help="number of successful demonstrations to collect (or scenes for --check)")
    p.add_argument("out", type=Path, help="output HDF5 path")
    p.add_argument("--seed-start", type=int, default=3_000_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--horizon", type=int, default=0, help="control step horizon (0 = task default)")
    p.add_argument("--action-noise", type=float, default=0.0)
    p.add_argument("--perturb", action="append", default=[], metavar="SPEC")
    p.add_argument("--perturb-share", type=float, default=1.0)
    p.add_argument("--check", action="store_true", help="check privileged code without writing demos")
    p.add_argument("--seeds", default="", help="comma-separated explicit seeds (with --check)")
    p.add_argument("--record", type=int, default=0, help="record first K + failed episodes (with --check)")
    p.add_argument("--record-out", type=Path, default=None)
    p.add_argument("--max-attempts", type=int, default=0)
    a = p.parse_args()

    meta = resolve_task(a.task)
    horizon = int(a.horizon or meta["horizon"])
    if not 1 <= horizon <= meta["horizon"]:
        p.error(f"teacher horizon must be 1..{meta['horizon']}")
    if a.n < 1 or a.max_attempts < 0 or (a.seeds and not a.check):
        p.error("expected positive n, nonnegative --max-attempts and --seeds only with --check")
    specs = [Spec(s) for s in a.perturb]  # validate early
    profile = os.environ.get("GAP_GRAPH_PROFILE", "hybrid")
    code_dir = a.code_dir.resolve()
    if not ((code_dir / "workflow" / "workflow.json").is_file() or (code_dir / "workflow.json").is_file()):
        raise SystemExit(f"privileged code {code_dir} has no workflow/workflow.json")

    import h5py

    explicit_seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    if a.check:
        seeds = explicit_seeds or [a.seed_start + i for i in range(a.n)]
        max_attempts = len(seeds)
    else:
        max_attempts = int(a.max_attempts or max(a.n * 10, a.n + 100))
        seeds = [a.seed_start + i for i in range(max_attempts)]
    if any(1_000_000 <= s < 3_000_000 for s in seeds):
        p.error("development and held-out evaluation seeds are reserved")

    workers = max(1, min(int(a.workers), len(seeds)))
    t0 = time.time()
    attempts = kept = frames = 0
    pert_drawn = pert_acted = pert_succ = 0
    recorded_fail = 0
    out_h5 = None

    rec_path = (a.record_out or a.out) if a.check and a.record > 0 else (None if a.check else a.out)
    if rec_path is not None:
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        out_h5 = h5py.File(rec_path, "w")
        data_grp = out_h5.create_group("data")
        data_grp.attrs["task"] = meta["abc_task"]
        data_grp.attrs["prompt"] = meta["prompt"]
        data_grp.attrs["env_args"] = json.dumps({"benchmark": "abc_sim", "task": meta["abc_task"]})

    scratch = tempfile.TemporaryDirectory(prefix="abc-collect-")
    jobs = (
        (meta["abc_task"], str(code_dir), s, horizon, a.action_noise, a.perturb, a.perturb_share, profile, scratch.name)
        for s in seeds
    )
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(workers) if workers > 1 else None
    try:
        # Select successes in seed order, independent of worker speed or episode duration.
        stream = (_worker_star(j) for j in jobs) if pool is None else pool.imap(_worker_star, jobs, chunksize=1)
        for ep in stream:
            attempts += 1
            if ep["drawn"]:
                pert_drawn += 1
            if ep["acted"]:
                pert_acted += 1
                if ep["success"]:
                    pert_succ += 1
            if a.check:
                if ep["success"]:
                    kept += 1
                should_rec = out_h5 is not None and (attempts <= a.record or (not ep["success"] and recorded_fail < 50))
                if should_rec:
                    if not ep["success"]:
                        recorded_fail += 1
                    _write_episode(data_grp.create_group(f"ep_{ep['seed']}"), ep)
                print(
                    f"seed={ep['seed']} success={ep['success']} reward={ep['reward']:.2f} "
                    f"steps={ep['num_samples']}" + (f" err={ep['error']}" if ep["error"] else ""),
                    flush=True,
                )
            else:
                if ep["success"] and kept < a.n:
                    _write_episode(data_grp.create_group(f"demo_{kept}"), ep)
                    kept += 1
                    frames += ep["num_samples"]
                print(
                    f"[{kept}/{a.n}] attempt={attempts} seed={ep['seed']} success={ep['success']} "
                    f"steps={ep['num_samples']} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
                if kept >= a.n:
                    break
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        scratch.cleanup()
        if out_h5 is not None:
            out_h5.close()

    if specs:
        print(_shared().episodes_line(pert_succ, pert_acted, pert_drawn), flush=True)
    if a.check:
        print(f"{kept}/{attempts} succeeded", flush=True)
    else:
        stats = dict(attempts=attempts, successes=kept, success_rate=kept / attempts,
                     num_demos=kept, num_frames=frames, horizon=horizon, seed_start=a.seed_start)
        if specs:
            stats.update(perturbed_attempts=pert_acted, perturbed_successes=pert_succ)
        a.out.with_name(f"{a.out.stem}_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(f"attempts {attempts} kept {kept}", flush=True)
    return 0 if (a.check or kept >= a.n) else 1


if __name__ == "__main__":
    sys.exit(main())
