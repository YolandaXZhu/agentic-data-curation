#!/usr/bin/env python
"""One training entry point for every policy.

    python -m policies.train --policy NAME --data PATH[,PATH] --out RUN_DIR --steps N --seed K [--opt key=value ...]

Each policy lives in its own module exposing ``run(args) -> int``; its fixed recipe is in policies/recipes/ (see
policies/recipes/README.md). ``--steps`` is the training length in the policy's own unit (gradient steps; epochs for
act_official and dp_robotwin). ``--opt`` sets one recipe key per item, where the policy allows it.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# policies/lerobot/ would shadow the real `lerobot` package when this file runs as a script
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

POLICIES = {
    "bcrnn": "policies.bcrnn.train",             # robomimic BC-RNN, low-dim (policies/recipes/bcrnn_robomimic.yaml)
    "bctransformer": "policies.bcrnn.train",     # robomimic BC-Transformer, low-dim (policies/recipes/bctransformer_mimicgen.yaml)
    "act": "policies.act.train",                 # LeRobot ACT model, image (policies/recipes/act_lerobot.yaml)
    "act_official": "policies.act_official.train",   # original ACT repo (policies/recipes/act_official_aloha.json); steps = epochs
    "dp": "policies.lerobot.train",              # LeRobot Diffusion Policy (policies/recipes/dp_lerobot.yaml)
    "smolvla": "policies.lerobot.train",         # LeRobot SmolVLA (policies/recipes/smolvla_libero.yaml)
    "dp_robotwin": "policies.dp_robotwin.train",  # RoboTwin 2.0 Diffusion Policy (policies/recipes/dp_robotwin.yaml); steps = epochs
    "pi05": "policies.openpi.train",             # openpi pi0.5 full fine-tune on RoboTwin (policies/recipes/pi05_robotwin_full.yaml)
    "abc_dit": "policies.abc.train",             # amazon-far/abc ABC-DiT finetune (policies/recipes/abc_dit_sim_task.yaml)
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True, choices=sorted(POLICIES))
    p.add_argument("--data", required=True, help="dataset path(s), comma separated")
    p.add_argument("--out", required=True, help="run directory")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--opt", nargs="*", default=[], action="extend", metavar="KEY=VALUE",
                   help="set a recipe key (repeatable)")
    args = p.parse_args(argv)
    args.arch = args.policy   # the policy modules read args.arch
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    module = importlib.import_module(POLICIES[args.policy])
    return int(module.run(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
