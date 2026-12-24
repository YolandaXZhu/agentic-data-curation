"""The ABC-Sim backend's child process: the commands of backends/aloha/runtime.py (probe, preflight, show, run) on
ABC-Sim episodes. When a graph returns before success, the arms hold their last command for up to 30 more steps."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.abc_sim.common import TASK, configure_mujoco_gl  # noqa: E402
from sim_adapters.backends.aloha.runtime import _filter_tools, install_guard, main  # noqa: E402, F401
from sim_adapters.profiles import profile_name  # noqa: E402

HOLD_STEPS = 30


def build_episode(task: Mapping[str, Any], seed: int, horizon: int, render: bool = True):
    from sim_adapters.backends.abc_sim.privileged import install
    from sim_adapters.sims.abc_sim.connector import build
    from sim_adapters.sims.abc_sim.env import AbcSimGapEnv

    env = AbcSimGapEnv(TASK, max_steps=horizon, render=render)
    info = env.reset(seed)
    connector = build(env)
    if profile_name(task) != "vision":
        install(connector, env)
    return env, connector, info


if __name__ == "__main__":
    configure_mujoco_gl()
    main(build_episode, HOLD_STEPS)
