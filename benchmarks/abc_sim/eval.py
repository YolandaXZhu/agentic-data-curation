#!/usr/bin/env python
"""Evaluate an ABC-DiT checkpoint on ABC-Sim.

    eval.py --task TASK --arch abc_dit --ckpt CKPT.pt --split heldout|dev --n N --out RESULT.json [--start 0]
            [--n-action-steps 15] [--workers W] [--scenes FILE] [--record K]
    eval.py --task TASK --split heldout --n N --export-scenes FILE.npz

Runs the benchmark's own rollout loop (``abc_minimal.eval_policy.rollout_worlds``) with its defaults, in CPU MuJoCo:
RTC with a 4-action prefix, 15 actions per predicted chunk, 3,540 control steps. Success = the benchmark's
``ever_success``. The held-out split replays the frozen scenes of ``evaluation/heldout_scenes``; a scene that does not
rebuild exactly is an error. The policy's noise is seeded, but repeated runs of a scene can still end differently.

Development runs also write ``rows_<w>.jsonl`` and ``rollouts/shard_<w>.hdf5`` (states and actions for the failure
analysis) beside RESULT.json, and videos of the first K episodes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks import scenes as scene_io  # noqa: E402
from benchmarks.abc_sim.common import (CAMERAS, CHUNK_LENGTH, EXECUTE_STEPS, HORIZON, PROMPT, RENDER_HW,  # noqa: E402
                                       RTC_PREFIX, SPLIT_BASE, SPLIT_SIZE, TASK, as_dict, configure_mujoco_gl,
                                       ensure_abc_repo, make_env, reset_scene, split_seeds, visible_gpu_ids)

SETTING = "abc_sim_sweep_dit"


class RecordedEnv:
    """The environment interface of abc_minimal's rollout loop, on recorded scenes, keeping states and actions."""

    def __init__(self, scenes: dict[int, dict]):
        self.env, self.scenes = make_env(render=True), scenes

    def reset(self, seed: int, options=None) -> dict:
        obs, self.randomization = reset_scene(self.env, seed, self.scenes.get(seed))
        self.states, self.obs_states, self.actions = [], [], []
        self.result = self.env.evaluate_task().to_info(squeeze=True)
        return self._policy_obs(obs)

    def forget_arm_state(self) -> None:
        self.env.forget_arm_state()

    def step_one(self, action: np.ndarray) -> None:
        d = self.env.data
        self.states.append(np.concatenate([[d.time], d.qpos, d.qvel]))
        self.obs_states.append(np.array(self.env.get_state(), dtype=np.float32))
        self.actions.append(np.array(action, dtype=np.float32))
        *_, info = self.env.step(self.actions[-1], render_obs=False)
        self.result = info["task_eval"]

    def evaluate(self) -> dict:
        return self.result

    def obs(self) -> dict:
        return self._policy_obs(self.env.get_obs())

    def render_cameras(self) -> dict:
        return self.obs()["images"]

    def close(self) -> None:
        """rollout_worlds closes its environment after every call; this one is used for the next episode."""

    @staticmethod
    def _policy_obs(obs: dict) -> dict:
        return {"state": np.asarray(obs["state"], dtype=np.float32), "prompt": obs["prompt"],
                "images": {c: obs["images"][c] for c in CAMERAS}}


def run_worker(job: dict) -> list[dict]:
    """Run episodes from the shared queue until it is empty."""
    if job["gpu"] is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = job["gpu"]
    configure_mujoco_gl(job["gpu"])
    ensure_abc_repo()
    import h5py
    import torch
    from abc_minimal.config import SimEvalConfig
    from abc_minimal.eval_policy import resolve_prefix_length, rollout_worlds
    from abc_minimal.policy import DiTInferencePolicy

    torch.set_num_threads(2)
    if torch.cuda.get_device_capability(0)[0] >= 10:   # cuDNN attention is broken on Blackwell GPUs
        torch.backends.cuda.enable_cudnn_sdp(False)
    k, out = job["n_action_steps"], Path(job["out"])
    config = SimEvalConfig(checkpoint=job["ckpt"], policy="dit", task=TASK, prompt=PROMPT, num_worlds=1, device="cuda",
                           num_chunks=HORIZON // k, execute_chunk_dim=k, camera_height=RENDER_HW[0],
                           camera_width=RENDER_HW[1], camera_backend="mujoco", rtc=True, rtc_prefix_length=RTC_PREFIX,
                           rtc_inference_lead_steps=RTC_PREFIX)
    policy = DiTInferencePolicy(Path(job["ckpt"]), config, "cuda", model_config=config.model)
    prefix = resolve_prefix_length(config, policy.trained_max_prefix, config.model)
    if config.rtc_prefix_length != RTC_PREFIX:
        raise ValueError(f"the checkpoint was not trained for a {RTC_PREFIX}-action prefix")
    env, rows, shard = RecordedEnv(job["scenes"]), [], None
    if job["dev"]:
        (out.parent / "rollouts").mkdir(parents=True, exist_ok=True)
        shard = h5py.File(out.parent / "rollouts" / f"shard_{job['worker']:02d}.hdf5", "w")
    while (item := job["queue"].get()) is not None:
        seed, record = item
        videos = out.with_name(f"{out.stem}_videos")
        if record:
            videos.mkdir(exist_ok=True)
        episode = replace(config, seed=seed, policy_seed=seed, save_video=record)
        world = rollout_worlds(episode, policy, env, prefix, None, videos, config.model)[0]
        if record:
            Path(world["video_path"]).rename(videos / f"seed_{seed}.mp4")
        row = {"seed": seed, "used_seed": world["world_seed"], "task": TASK, "wall_s": round(world["wall_s"], 2),
               **{key: world[key] for key in ("success", "final_success", "reward", "max_reward", "steps")}}
        if job["scenes"]:
            row["scene_match"] = env.randomization == job["scenes"][seed]
        rows.append(row)
        if shard:
            g = shard.create_group(f"ep_{seed}")
            for name, values in (("states", env.states), ("actions", env.actions), ("obs/state", env.obs_states)):
                g.create_dataset(name, data=np.asarray(values), compression="gzip", compression_opts=4)
            g.attrs.update({key: row[key] for key in ("seed", "task", "success", "reward", "max_reward")},
                           randomization_json=json.dumps(env.randomization))
            shard.flush()
            with (out.parent / f"rows_{job['worker']:02d}.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
    if shard:
        shard.close()
    env.env.close()
    return rows


def export_scenes(split: str, start: int, n: int, path: Path) -> None:
    """Write the split's scenes to a new .npz file. A seed whose objects cannot be placed is replaced by seed + 100,000."""
    if path.suffix != ".npz" or path.exists():
        raise SystemExit("--export-scenes needs a new .npz file")
    configure_mujoco_gl()
    env = make_env()
    import mujoco
    from abc_sim.randomization.core import RandomizationSamplingError

    seeds, scenes = [], []
    for seed in split_seeds(split, start, n):
        while True:
            try:
                scenes.append(json.dumps(reset_scene(env, seed)[1], sort_keys=True))
                seeds.append(seed)
                break
            except RandomizationSamplingError:
                seed += 100_000
    env.close()
    check_seeds(seeds, split)
    meta = {"benchmark": "abc_sim", "task": TASK, "prompt": PROMPT, "split": split, "seed_start": SPLIT_BASE[split] + start,
            "num_scenes": n, "mujoco_version": mujoco.__version__, "camera_backend": "mujoco", "camera_hw": list(RENDER_HW),
            "num_chunks": HORIZON // EXECUTE_STEPS, "execute_chunk_dim": EXECUTE_STEPS,
            "arrays": {"seeds": "int64 [N]", "randomizations": "str [N] JSON-serialized RandomizationState"}}
    scene_io.save(path, seeds, meta, randomizations=np.array(scenes, dtype=str))
    print(f"exported {n} scenes -> {path}", flush=True)


def check_seeds(seeds, split: str) -> None:
    if len(set(seeds)) != len(seeds) or not all(0 <= s - SPLIT_BASE[split] < SPLIT_SIZE for s in seeds):
        raise ValueError(f"the scene seeds must be unique and in the {split} split")


def load_scenes(path: Path, start: int, n: int, split: str) -> dict[int, dict]:
    """seed -> randomization of the file's scenes start .. start + n - 1."""
    data = scene_io.load(path)
    for key, value in (("benchmark", "abc_sim"), ("task", TASK), ("split", split)):
        if data["meta"].get(key) != value:
            raise ValueError(f"{path}: expected {key} {value!r}")
    check_seeds(data["seeds"].tolist(), split)
    scenes = {int(data["seeds"][i]): json.loads(str(data["randomizations"][i])) for i in scene_io.select(data, start, n)}
    if any(scene.get("seed") != seed for seed, scene in scenes.items()):
        raise ValueError(f"{path}: a scene does not belong to its seed")
    return scenes


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=[TASK], default=TASK)
    p.add_argument("--arch", choices=["abc_dit"], default="abc_dit")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--split", choices=["dev", "heldout"], default="heldout")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--n-action-steps", type=int, default=EXECUTE_STEPS, help="actions executed per predicted chunk")
    p.add_argument("--record", type=int, default=0, help="development: also save videos of the first K episodes")
    p.add_argument("--scenes", type=Path, help=f"scene file (held-out default: evaluation/heldout_scenes/{SETTING}.npz)")
    p.add_argument("--export-scenes", type=Path, help="write the split's scenes to this file and exit")
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    if a.export_scenes:
        export_scenes(a.split, a.start, a.n, a.export_scenes)
        return 0
    if not a.ckpt or not a.out:
        p.error("--ckpt and --out are required")
    if not a.ckpt.is_file():
        p.error(f"no checkpoint {a.ckpt}")
    if not RTC_PREFIX <= a.n_action_steps <= CHUNK_LENGTH - RTC_PREFIX:
        p.error(f"--n-action-steps must be {RTC_PREFIX}..{CHUNK_LENGTH - RTC_PREFIX}")
    dev = a.split == "dev"
    if not dev and a.scenes is None:
        a.scenes = scene_io.default_path(SETTING)
    scenes = load_scenes(a.scenes, a.start, a.n, a.split) if a.scenes else {}
    seeds = list(scenes) or split_seeds(a.split, a.start, a.n)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    t0, gpus, workers = time.time(), visible_gpu_ids() or [None], max(1, min(a.workers, len(seeds)))
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager, ctx.Pool(workers) as pool:
        queue = manager.Queue()
        for item in [(seed, dev and i < a.record) for i, seed in enumerate(seeds)] + [None] * workers:
            queue.put(item)
        jobs = [{"worker": w, "gpu": gpus[w % len(gpus)], "ckpt": str(a.ckpt.resolve()), "out": str(a.out.resolve()), "dev": dev,
                 "n_action_steps": a.n_action_steps, "scenes": scenes, "queue": queue} for w in range(workers)]
        rows = sorted((row for part in pool.map(run_worker, jobs, chunksize=1) for row in part), key=lambda r: seeds.index(r["seed"]))
    if [r["seed"] for r in rows] != seeds:
        raise RuntimeError("some episodes are missing")
    if scenes and not all(r["scene_match"] and r["used_seed"] == r["seed"] for r in rows):
        raise RuntimeError("the stored scenes were not replayed")
    successes = sum(r["success"] for r in rows)
    summary = {
        "benchmark": "abc_sim", "task": TASK, "arch": a.arch, "ckpt": str(a.ckpt.resolve()), "split": a.split, "prompt": PROMPT,
        "n_action_steps": a.n_action_steps, "rtc": True, "rtc_prefix_length": RTC_PREFIX,
        "max_steps": HORIZON // a.n_action_steps * a.n_action_steps,
        "scenes_sha256": hashlib.sha256(a.scenes.read_bytes()).hexdigest() if scenes else None,
        "scene_mismatches": 0 if scenes else None, "n": len(rows), "successes": successes,
        "success": round(successes / len(rows), 6), "mean_max_progress": round(float(np.mean([r["max_reward"] for r in rows])), 6),
        "seeds": seeds, "per_episode": rows, "wall_s": round(time.time() - t0, 2)}
    a.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"eval {TASK} ({a.split}): {successes}/{len(rows)} ({100 * successes / len(rows):.1f}%) -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
