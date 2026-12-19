#!/usr/bin/env python
"""Replay ABC-Sim demo.hdf5 episodes in CPU MuJoCo and write the amazon-far/abc training layout.

    python -m benchmarks.abc_sim.prepare_abc DATA_DIR [--out DIR] [--workers W] [--val-frac 0.05]

Reads ``DATA_DIR/demo.hdf5`` and writes ``OUT/{train_sim,val_sim}/episode_<idx>/``:
  - ``states_actions.bin``: float64 (T, 28) = [state_14, action_14]
  - ``combined_camera-images-rgb.mp4``: 30 fps H.264 vertically stacked (top, left, right) 224x224
    letterbox-padded from 168x224, encoded with amazon-far/abc's exact strict CFR parameters
    (timescale 1/15360, pts = 512 * k, keyint = 30, -bf 0, +faststart) so torchcodec's synthesized
    frame map in ``abc_minimal/dataloader.py`` is exact.
  - ``episode_metadata.json``: task_name, instruction, cameras, camera_resolutions, num_steps, seed, demo_index
  - ``randomization.json``: recorded RandomizationState (when present)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.abc_sim.common import (  # noqa: E402
    CAMERAS,
    CONTROL_HZ,
    RENDER_HW,
    TRAIN_HW,
    configure_mujoco_gl,
    ensure_abc_repo,
    resolve_task,
    visible_gpu_ids,
)

# Exact strict x264 parameters from amazon-far/abc abc_minimal/export_mcap.py
FPS = CONTROL_HZ
TIMESCALE = 15360
TICKS_PER_FRAME = TIMESCALE // FPS  # 512 at 30 fps
X264_STRICT_PARAMS = (
    f"keyint={FPS}:min-keyint={FPS}:scenecut=0:fps={FPS}/1:timebase=1/{TIMESCALE}:force-cfr=1"
)
X264_STRICT_FFMPEG_ARGS = [
    "-vsync",
    "0",
    "-enc_time_base",
    f"1/{TIMESCALE}",
    "-video_track_timescale",
    str(TIMESCALE),
    "-bf",
    "0",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-crf",
    "18",
    "-x264-params",
    X264_STRICT_PARAMS,
    "-threads",
    "1",
]


def letterbox_pad_rgb(img: np.ndarray, out_h: int = TRAIN_HW[0], out_w: int = TRAIN_HW[1]) -> np.ndarray:
    """Aspect-preserving resize + symmetric black letterbox pad of an (H, W, 3) uint8 RGB image.

    Matches ``abc_minimal/export_mcap.py`` and ``abc_minimal/preprocess.py`` (168x224 -> 224x224 with
    28 px black bars top and bottom, zero aspect distortion).
    """
    h, w = img.shape[:2]
    if h == out_h and w == out_w:
        return np.ascontiguousarray(img, dtype=np.uint8)
    scale = min(out_w / w, out_h / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    if (new_h, new_w) != (h, w):
        try:
            import cv2

            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        except ImportError:
            from PIL import Image

            resized = np.asarray(Image.fromarray(img).resize((new_w, new_h), Image.BICUBIC), dtype=np.uint8)
    else:
        resized = img
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    top = (out_h - new_h) // 2
    left = (out_w - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def _stack_frame(views: list[np.ndarray]) -> np.ndarray:
    """Write all native views directly into one padded frame."""
    h, w = TRAIN_HW
    if all(v.shape == (*RENDER_HW, 3) for v in views):
        stack = np.zeros((len(views), h, w, 3), dtype=np.uint8)
        top = (h - RENDER_HW[0]) // 2
        for i, view in enumerate(views):
            stack[i, top:top + RENDER_HW[0]] = view
        return stack.reshape(-1, w, 3)
    return np.concatenate([letterbox_pad_rgb(v) for v in views])


def encode_stacked_mp4(frames: Iterable[np.ndarray], out_path: Path, fps: int = FPS) -> None:
    """Stream (N_cams * H, W, 3) uint8 RGB frames into a strict-CFR H.264 MP4."""
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("cannot encode empty frame sequence")
    h, w, c = first.shape
    if c != 3:
        raise ValueError(f"expected RGB frames (H, W, 3), got {frames[0].shape}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"settb=expr=1/{TIMESCALE},setpts=N*{TICKS_PER_FRAME}"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        vf,
        *X264_STRICT_FFMPEG_ARGS,
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in chain((first,), frames):
            proc.stdin.write(memoryview(np.ascontiguousarray(fr, dtype=np.uint8)).cast("B"))
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (exit {rc}) writing {out_path}:\n{stderr[-1000:]}")
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
        proc.wait()
        if proc.stderr:
            proc.stderr.close()


def write_abc_episode(
    ep_dir: Path,
    *,
    states: np.ndarray,
    actions: np.ndarray,
    frames_by_cam: dict[str, list[np.ndarray]] | None,
    task_name: str,
    instruction: str,
    cameras: tuple[str, ...] = CAMERAS,
    seed: int | None = None,
    demo_index: int | None = None,
    randomization: dict[str, Any] | None = None,
    skip_video: bool = False,
) -> Path:
    """Write one ABC training episode directory (states_actions.bin, mp4, episode_metadata.json)."""
    states = np.asarray(states, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    if states.ndim != 2 or actions.ndim != 2 or states.shape != actions.shape or states.shape[1] != 14:
        raise ValueError(f"expected (T, 14) states and actions, got {states.shape} and {actions.shape}")
    num_steps = int(states.shape[0])
    ep_dir.mkdir(parents=True, exist_ok=True)

    # states_actions.bin: float64 (T, 28) = [14 states, 14 actions]
    sa = np.concatenate([states, actions], axis=-1).astype(np.float64, copy=False)
    sa.tofile(ep_dir / "states_actions.bin")

    if not skip_video:
        if frames_by_cam is None:
            raise ValueError("frames_by_cam required unless skip_video=True")
        stacked = (_stack_frame([frames_by_cam[c][t] for c in cameras]) for t in range(num_steps))
        encode_stacked_mp4(stacked, ep_dir / "combined_camera-images-rgb.mp4")

    meta: dict[str, Any] = {
        "task_name": task_name,
        "instruction": instruction,
        "cameras": list(cameras),
        "camera_resolutions": {c: [TRAIN_HW[1], TRAIN_HW[0]] for c in cameras},
        "alignment": "fixed_clock_30hz_causal",
        "num_steps": num_steps,
    }
    if seed is not None:
        meta["seed"] = int(seed)
    if demo_index is not None:
        meta["demo_index"] = int(demo_index)
    (ep_dir / "episode_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    if randomization:
        (ep_dir / "randomization.json").write_text(json.dumps(randomization, indent=2) + "\n")
    return ep_dir


def split_train_val(indices: list[int], val_frac: float = 0.05) -> tuple[list[int], list[int]]:
    """Deterministic train/val split with at least 1 val episode whenever len(indices) >= 1."""
    if not indices:
        return [], []
    if len(indices) == 1:
        # Both train_sim and val_sim must be non-empty for abc_minimal/dataloader.py
        return list(indices), list(indices)
    n_val = max(1, min(len(indices) - 1, int(round(len(indices) * val_frac))))
    # Evenly stride val indices across the list for representative coverage
    stride = len(indices) / n_val
    val_pos = {int(i * stride) for i in range(n_val)}
    train = [idx for pos, idx in enumerate(indices) if pos not in val_pos]
    val = [idx for pos, idx in enumerate(indices) if pos in val_pos]
    return train, val


def _balance_jobs(items, lengths: list[int], workers: int):
    """Longest-first scheduling; split assignment and demo index stay unchanged."""
    buckets = [[] for _ in range(workers)]
    loads = [0] * workers
    for item in sorted(items, key=lambda it: -lengths[it[0]]):
        worker = min(range(workers), key=loads.__getitem__)
        buckets[worker].append(item)
        loads[worker] += lengths[item[0]]
    return buckets


def _replay_worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    configure_mujoco_gl(job.get("gpu_id"))
    ensure_abc_repo()
    import abc_sim
    import h5py
    import mujoco

    meta = resolve_task(job["task"])
    env = abc_sim.make_env(
        task=meta["abc_task"],
        prompt=meta["prompt"],
        render_cameras=True,
        camera_backend="mujoco",
        camera_height=RENDER_HW[0],
        camera_width=RENDER_HW[1],
    )
    out = []
    try:
        with h5py.File(job["h5_path"], "r") as f:
            data = f["data"]
            for demo_idx, demo_key, split_dir in job["items"]:
                g = data[demo_key]
                seed = int(g.attrs["seed"])
                actions = np.asarray(g["actions"], dtype=np.float64)
                executed = np.asarray(g["executed_actions"] if "executed_actions" in g else g["actions"], dtype=np.float32)
                events_raw = g.attrs.get("events", "[]")
                events = json.loads(events_raw.decode() if isinstance(events_raw, bytes) else str(events_raw))
                by_t: dict[int, list[dict[str, Any]]] = {}
                for ev in events:
                    by_t.setdefault(int(ev["t"]), []).append(ev)

                rand_raw = g.attrs.get("randomization_json", "{}")
                rand_dict = json.loads(rand_raw.decode() if isinstance(rand_raw, bytes) else str(rand_raw))
                options = {"randomization": rand_dict} if rand_dict else None

                env.forget_arm_state()
                obs, info = env.reset(seed=seed, options=options, randomize=True)
                actual_rand = info.get("randomization")
                if hasattr(actual_rand, "to_dict"):
                    actual_rand = actual_rand.to_dict()
                if not rand_dict or actual_rand != rand_dict:
                    raise ValueError(f"{demo_key}: scene randomization did not replay")

                T = len(actions)
                states_out = np.zeros((T, 14), dtype=np.float64)
                frames: dict[str, list[np.ndarray]] = {c: [] for c in CAMERAS}

                for t in range(T):
                    if t in by_t:
                        for ev in by_t[t]:
                            jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, str(ev["joint"]))
                            if jid < 0:
                                raise ValueError(f"{demo_key}: missing perturbation joint {ev['joint']}")
                            qadr = int(env.model.jnt_qposadr[jid])
                            env.data.qpos[qadr : qadr + 3] += np.asarray(ev["dx"], dtype=np.float64)
                        mujoco.mj_forward(env.model, env.data)
                        obs = env.get_obs()
                    states_out[t] = np.asarray(obs["state"], dtype=np.float64)
                    for c in CAMERAS:
                        # abc_sim obs["images"][c] is (3, H, W) uint8 -> transpose to (H, W, 3)
                        frames[c].append(np.asarray(obs["images"][c], dtype=np.uint8).transpose(1, 2, 0).copy())
                    obs, *_ = env.step(executed[t], render_obs=(t + 1 < T))

                if not np.allclose(states_out, g["obs/state"][()], atol=1e-6, rtol=0):
                    raise ValueError(f"{demo_key}: replayed observations do not match the recorded demonstration")
                ep_dir = Path(split_dir) / f"episode_{demo_idx:06d}"
                write_abc_episode(
                    ep_dir,
                    states=states_out,
                    actions=actions,
                    frames_by_cam=frames,
                    task_name=meta["dataset_task_name"],
                    instruction=meta["prompt"],
                    cameras=CAMERAS,
                    seed=seed,
                    demo_index=demo_idx,
                    randomization=actual_rand if isinstance(actual_rand, dict) else rand_dict,
                )
                out.append({"demo_idx": demo_idx, "seed": seed, "steps": T, "dir": str(ep_dir)})
    finally:
        env.close()
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data_dir", type=Path, help="data directory containing demo.hdf5")
    p.add_argument("--out", type=Path, default=None, help="output abc dir (default: DATA_DIR/abc)")
    p.add_argument("--task", default="", help="ABC-Sim task name (default: read from demo.hdf5 attr)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-frac", type=float, default=0.05)
    a = p.parse_args()

    import h5py

    data_dir = a.data_dir.resolve()
    h5_path = data_dir / "demo.hdf5"
    if not h5_path.is_file():
        raise SystemExit(f"missing {h5_path}")
    out_dir = (a.out or (data_dir / "abc")).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"ABC output must be empty: {out_dir}")
    train_dir = out_dir / "train_sim"
    val_dir = out_dir / "val_sim"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        data = f["data"]
        task = a.task or str(data.attrs.get("task", "sweep_away_paper_scraps_from_table"))
        keys = sorted(data.keys(), key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else k)
        if not keys:
            raise ValueError("no demonstrations to prepare")
        horizon = resolve_task(task)["horizon"]
        lengths = [len(data[key]["actions"]) for key in keys]
        for key, length in zip(keys, lengths):
            if not 0 < length <= horizon:
                raise ValueError(f"{key}: expected 1..{horizon} teacher steps")

    indices = list(range(len(keys)))
    train_idx, val_idx = split_train_val(indices, a.val_frac)
    val_set = set(val_idx)

    # Single-demo edge case: render once into train_sim and symlink into val_sim
    single_dup = len(keys) == 1
    items = [(i, keys[i], str(val_dir if (i in val_set and not single_dup) else train_dir)) for i in indices]

    gpus = visible_gpu_ids()
    workers = max(1, min(int(a.workers), len(items)))
    buckets = _balance_jobs(items, lengths, workers)
    jobs = [
        {
            "h5_path": str(h5_path),
            "task": task,
            "items": b,
            "gpu_id": gpus[idx % len(gpus)] if gpus else None,
        }
        for idx, b in enumerate(buckets)
        if b
    ]

    if workers == 1:
        rows = [r for j in jobs for r in _replay_worker(j)]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(jobs)) as pool:
            rows = [r for sub in pool.map(_replay_worker, jobs) for r in sub]

    if single_dup and rows:
        src = Path(rows[0]["dir"])
        dst = val_dir / src.name
        if not dst.exists():
            dst.symlink_to(src.resolve())

    manifest = {
        "task": resolve_task(task)["abc_task"],
        "num_episodes": len(rows),
        "train_episodes": len(train_idx),
        "val_episodes": len(val_idx),
        "total_frames": sum(r["steps"] for r in rows),
    }
    (out_dir / "abc_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"prepared {manifest['num_episodes']} episodes ({manifest['train_episodes']} train, "
        f"{manifest['val_episodes']} val, {manifest['total_frames']} frames) -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
