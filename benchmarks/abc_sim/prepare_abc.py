#!/usr/bin/env python
"""Replay ABC-Sim demonstrations, render the policy's cameras and write amazon-far/abc's training layout.

    python -m benchmarks.abc_sim.prepare_abc DATA_DIR [--out DIR] [--workers W] [--val-frac 0.05]

Reads ``DATA_DIR/demo.hdf5`` and writes ``OUT/{train_sim,val_sim}/episode_<i>/`` (default OUT: ``DATA_DIR/abc``):
``states_actions.bin`` (float64 [T, 28]: state, action), ``combined_camera-images-rgb.mp4`` (the three cameras stacked,
224x224 each), ``episode_metadata.json`` and ``randomization.json``. The executed actions are replayed; the clean
commands are what the policy learns. A replay that does not reproduce the recorded states is an error.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.abc_sim.common import (CAMERAS, CONTROL_HZ, DATASET_TASK, PROMPT, RENDER_HW, TRAIN_HW,  # noqa: E402
                                       configure_mujoco_gl, make_env, recorded_scene, reset_scene, visible_gpu_ids)

# abc_minimal's loader computes frame positions instead of reading them, so the encoding must match its export_mcap.py
TIMESCALE = 15360
FFMPEG_ARGS = [
    "-vf", f"settb=expr=1/{TIMESCALE},setpts=N*{TIMESCALE // CONTROL_HZ}", "-vsync", "0",
    "-enc_time_base", f"1/{TIMESCALE}", "-video_track_timescale", str(TIMESCALE), "-bf", "0", "-pix_fmt", "yuv420p",
    "-movflags", "+faststart", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-x264-params",
    f"keyint={CONTROL_HZ}:min-keyint={CONTROL_HZ}:scenecut=0:fps={CONTROL_HZ}/1:timebase=1/{TIMESCALE}:force-cfr=1",
    "-threads", "1"]


def stack_cameras(images: dict[str, np.ndarray]) -> np.ndarray:
    """The three 168x224 images, each centred on a black 224x224 frame, on top of each other."""
    frame = np.zeros((len(CAMERAS), *TRAIN_HW, 3), dtype=np.uint8)
    top = (TRAIN_HW[0] - RENDER_HW[0]) // 2
    for i, camera in enumerate(CAMERAS):
        frame[i, top:top + RENDER_HW[0]] = np.asarray(images[camera]).transpose(1, 2, 0)
    return frame.reshape(-1, TRAIN_HW[1], 3)


def write_episode(out: Path, states: np.ndarray, actions: np.ndarray, *, seed: int, index: int, scene: dict | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.concatenate([states, actions], axis=1).astype(np.float64).tofile(out / "states_actions.bin")
    (out / "episode_metadata.json").write_text(json.dumps({
        "task_name": DATASET_TASK, "instruction": PROMPT, "cameras": list(CAMERAS),
        "camera_resolutions": {c: [TRAIN_HW[1], TRAIN_HW[0]] for c in CAMERAS},
        "alignment": "fixed_clock_30hz_causal", "num_steps": len(states), "seed": seed, "demo_index": index}, indent=2) + "\n")
    (out / "randomization.json").write_text(json.dumps(scene or {}, indent=2) + "\n")


def replay(env, demo, out: Path, index: int) -> int:
    from benchmarks.abc_sim.collect import move_object

    seed, scene = int(demo.attrs["seed"]), recorded_scene(demo.attrs)
    executed = demo["executed_actions"][()]
    moves = json.loads(demo.attrs["events"])
    obs, _ = reset_scene(env, seed, scene)
    states = np.zeros((len(executed), 14))
    out.mkdir(parents=True, exist_ok=True)
    size = f"{TRAIN_HW[1]}x{TRAIN_HW[0] * len(CAMERAS)}"
    ffmpeg = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size,
                               "-r", str(CONTROL_HZ), "-i", "-", *FFMPEG_ARGS, str(out / "combined_camera-images-rgb.mp4")],
                              stdin=subprocess.PIPE)
    for t, action in enumerate(executed):
        for move in (m for m in moves if m["t"] == t):
            move_object(env.model, env.data, move)
            obs = env.get_obs()
        states[t] = obs["state"]
        ffmpeg.stdin.write(stack_cameras(obs["images"]).tobytes())
        obs, *_ = env.step(action, render_obs=t + 1 < len(executed))
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError(f"ffmpeg failed on {out}")
    if not np.allclose(states, demo["obs/state"][()], atol=1e-6, rtol=0):
        raise ValueError(f"{demo.name}: the replay differs from the recorded demonstration")
    write_episode(out, states, demo["actions"][()], seed=seed, index=index, scene=scene)
    return len(states)


def _worker(job: dict) -> int:
    configure_mujoco_gl(job["gpu"])
    import h5py

    env = make_env(render=True)
    try:
        with h5py.File(job["path"], "r") as f:
            return sum(replay(env, f["data"][key], Path(out), i) for i, key, out in job["demos"])
    finally:
        env.close()


def split_train_val(n: int, val_frac: float = 0.05) -> set[int]:
    """The validation demonstrations, evenly spaced: at least one, and never all."""
    n_val = max(1, min(n - 1, round(n * val_frac)))
    return {int(i * (n / n_val)) for i in range(n_val)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data_dir", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-frac", type=float, default=0.05)
    a = p.parse_args()

    import h5py

    path, out = a.data_dir.resolve() / "demo.hdf5", (a.out or a.data_dir / "abc").resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"the output folder must be empty: {out}")
    with h5py.File(path, "r") as f:
        keys = sorted(f["data"], key=lambda k: int(k.split("_")[-1]))
        lengths = [len(f["data"][k]["actions"]) for k in keys]
    if len(keys) < 2:
        raise SystemExit("at least two demonstrations are needed (one is for validation)")
    val = split_train_val(len(keys), a.val_frac)
    gpus, workers = visible_gpu_ids() or [None], max(1, min(a.workers, len(keys)))
    jobs = [{"path": str(path), "gpu": gpus[w % len(gpus)], "demos": [], "frames": 0} for w in range(workers)]
    for i in sorted(range(len(keys)), key=lambda i: -lengths[i]):   # longest first, to the least loaded worker
        job = min(jobs, key=lambda j: j["frames"])
        job["demos"].append((i, keys[i], str(out / ("val_sim" if i in val else "train_sim") / f"episode_{i:06d}")))
        job["frames"] += lengths[i]
    with mp.get_context("spawn").Pool(workers) as pool:
        frames = sum(pool.map(_worker, jobs))
    print(f"prepared {len(keys)} episodes ({len(keys) - len(val)} train, {len(val)} val, {frames} frames) -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
