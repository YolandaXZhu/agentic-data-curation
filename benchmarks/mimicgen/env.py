"""mimicgen adapter: make_env(task, obs="lowdim"|"image", cameras=None) -> Env.

Simulator: robosuite 1.4.1 + mimicgen 1.0.1.
Action space: OSC_POSE delta, 7-D per arm, in [-1, 1] (pos +-5 cm, rot +-0.5 rad, gripper +1 close),
20 Hz control. Env methods are in benchmarks/robosuite_common/rsenv.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.robosuite_common.rsenv import Env, load_task_meta  # noqa: E402

BENCH = "mimicgen"
HORIZONS = {"coffee_d1": 400, "kitchen_d1": 800, "three_piece_assembly_d1": 500,
            "threading_d1": 400}  # official rollout horizons
NEEDS_MIMICGEN = True


def make_env(task: str, obs: str = "lowdim", cameras=None, size: int = 84, render: bool = False) -> Env:
    return Env(task, load_task_meta(HERE, task), HORIZONS[task], obs=obs, cameras=cameras, size=size,
               render=render, needs_mimicgen=NEEDS_MIMICGEN)
