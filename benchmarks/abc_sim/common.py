"""Shared constants, task metadata, and helpers for the ABC-Sim benchmark adapter."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SPLIT_BASE = {"heldout": 2_000_000, "dev": 1_000_000}

CAMERAS = ("top", "left", "right")
RENDER_HW = (168, 224)  # official SimEvalConfig camera_height x camera_width (4:3)
TRAIN_HW = (224, 224)   # abc_minimal/export_mcap.py letterbox-padded video resolution
CONTROL_HZ = 30
DEFAULT_NUM_CHUNKS = 236
DEFAULT_EXECUTE_CHUNK_DIM = 15  # 236 * 15 = 3540 control steps (~118 s at 30 Hz)
DEFAULT_RTC_PREFIX = 4
CHUNK_LENGTH = 30
STATE_DIM = 14
ACTION_DIM = 14

# Canonical ABC-Sim tasks supported by this adapter.
# `dataset_task_name` is what abc_minimal/dataloader.py turns into the training prompt via task_name_to_prompt().
TASKS: dict[str, dict[str, Any]] = {
    "load_plates_into_dish_rack": {
        "abc_task": "load_plates_into_dish_rack",
        "dataset_task_name": "sim_load_the_plates_into_the_dish_rack",
        "prompt": "sim load the plates into the dish rack",
        "horizon": 1800,
    },
    "put_plastic_bottles_in_bin": {
        "abc_task": "put_plastic_bottles_in_bin",
        "dataset_task_name": "sim_put_the_plastic_bottles_in_the_bin",
        "prompt": "sim put the plastic bottles in the bin",
        "horizon": 1800,
    },
    "turn_mug_right_side_up": {
        "abc_task": "turn_mug_right_side_up",
        "dataset_task_name": "sim_turn_the_mug_right_side_up",
        "prompt": "sim turn the mug right side up",
        "horizon": 1200,
    },
    "hang_mug_on_mug_rack": {
        "abc_task": "hang_mug_on_mug_rack",
        "dataset_task_name": "sim_hang_the_mug_on_the_mug_rack",
        "prompt": "sim hang the mug on the mug rack",
        "horizon": 1200,
    },
    "sweep_away_paper_scraps_from_table": {
        "abc_task": "sweep_away_paper_scraps_from_table",
        "dataset_task_name": "sim_sweep_away_paper_scraps_from_the_table",
        "prompt": "sim sweep away paper scraps from the table",
        "horizon": DEFAULT_NUM_CHUNKS * DEFAULT_EXECUTE_CHUNK_DIM,
    },
}

ALIASES: dict[str, str] = {
    "dishrack": "load_plates_into_dish_rack",
    "load_plates": "load_plates_into_dish_rack",
    "bottles": "put_plastic_bottles_in_bin",
    "put_bottles": "put_plastic_bottles_in_bin",
    "mug_flip": "turn_mug_right_side_up",
    "mug_tree": "hang_mug_on_mug_rack",
    "sweep": "sweep_away_paper_scraps_from_table",
}


def resolve_task(task: str) -> dict[str, Any]:
    key = ALIASES.get(task, task)
    if key in TASKS:
        return dict(TASKS[key])
    # Allow arbitrary future abc_sim task names gracefully
    clean = str(task).strip()
    return {
        "abc_task": clean,
        "dataset_task_name": clean if clean.startswith("sim_") else f"sim_{clean}",
        "prompt": clean.replace("_", " ") if clean.startswith("sim ") else f"sim {clean.replace('_', ' ')}",
        "horizon": 1800,
    }


def abc_repo_path() -> Path:
    env = os.environ.get("ABC_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cands = [
        REPO / "third_party" / "abc",
        Path(sys.prefix).resolve().parents[1] / "third_party" / "abc",
        Path(sys.executable).absolute().parents[2] / "third_party" / "abc",
        Path.cwd() / "third_party" / "abc",
    ]
    for c in cands:
        if c.is_dir():
            return c.resolve()
    return cands[0].resolve()


def ensure_abc_repo() -> Path:
    repo = abc_repo_path()
    if repo.is_dir() and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def recorded_model(attrs):
    """Rebuild a complete ABC scene; mj_saveLastXML can capture just a component mesh."""
    ensure_abc_repo()
    import abc_sim

    rand = json.loads(attrs["randomization_json"])
    env = abc_sim.make_env(task=str(attrs["task"]), render_cameras=False, camera_backend="mujoco")
    try:
        env.forget_arm_state()
        _, info = env.reset(seed=int(rand["seed"]), options={"randomization": rand}, randomize=True)
        actual = info["randomization"]
        if (actual.to_dict() if hasattr(actual, "to_dict") else actual) != rand:
            raise ValueError("recorded scene randomization did not replay")
        return env.model
    finally:
        env.close()


def default_pretrained_ckpt() -> Path:
    env = os.environ.get("ABC_PRETRAINED_CKPT")
    if env:
        return Path(env).expanduser().resolve()
    cache_root = os.environ.get("ABC_CACHE")
    if cache_root:
        cand = Path(cache_root).expanduser().resolve() / "abc_dit_xl_200k_model.pt"
        if cand.exists():
            return cand
    return abc_repo_path() / "cache" / "abc_dit_xl_200k_model.pt"


def split_seeds(split: str, start: int, n: int) -> list[int]:
    if split not in SPLIT_BASE:
        raise ValueError(f"unknown split {split!r} (expected 'dev' or 'heldout')")
    if start < 0 or n < 1 or start + n > 1_000_000:
        raise ValueError(f"scene range outside the {split} split")
    base = SPLIT_BASE[split]
    return [base + int(start) + i for i in range(int(n))]


def configure_mujoco_gl(gpu_id: int | str | None = None) -> None:
    """Configure MuJoCo headless OpenGL: EGL on Linux (pinned to gpu_id when given), native CGL on macOS."""
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        if gpu_id is not None and str(gpu_id).isdigit():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    else:
        # macOS has no EGL; remove any Linux-inherited MUJOCO_GL=egl so MuJoCo uses native CGL/GLFW
        if os.environ.get("MUJOCO_GL") == "egl":
            os.environ.pop("MUJOCO_GL", None)


def visible_gpu_ids() -> list[str]:
    """List of visible CUDA GPU tokens from CUDA_VISIBLE_DEVICES (or ['0'] fallback)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        devs = [d.strip() for d in vis.split(",") if d.strip()]
        if devs:
            return devs
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return [str(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    return []
