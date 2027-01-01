"""Train ABC-DiT with amazon-far/abc's own train.py and the fixed recipe policies/recipes/abc_dit_sim_task.yaml.

Called by ``policies/train.py --policy abc_dit --data DIR[,DIR2] --out RUN --steps S --seed K``. The prepared
episodes (``DIR/abc``) and the pretrained checkpoint are linked into ``RUN/_cache``; checkpoints are written to
``RUN/checkpoints/<step>.pt``. ``--opt swa_ckpts=A,B,C`` averages the weights of those steps into ``swa.pt``.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.abc_sim.common import DATASET_TASK, HORIZON, abc_repo_path, default_pretrained_ckpt  # noqa: E402

RECIPE = REPO / "policies" / "recipes" / "abc_dit_sim_task.yaml"
OPTIONS = {"_num_processes", "_save_freq", "num_workers", "val_batches", "compile", "fused_adam", "swa_ckpts", "pretrained_ckpt"}
#: recipe keys whose train.py flag has another name
FLAGS = {"learning_rate": "optim.learning-rate", "lr_warmup_steps": "optim.lr-warmup-steps", "weight_decay": "optim.weight-decay",
         "adam_beta1": "optim.adam-beta1", "adam_beta2": "optim.adam-beta2", "max_grad_norm": "optim.max-grad-norm",
         "max_action_prefix": "flow.max-action-prefix", "prefix_noise_scale": "flow.prefix-noise-scale"}


def load_recipe() -> dict:
    import yaml

    return yaml.safe_load(RECIPE.read_text())


def link_cache(data_dirs: list[Path], cache: Path, pretrained: Path, name: str) -> dict[str, int]:
    """Link the episodes of every data folder into one cache. Returns the number of episodes per split."""
    if cache.exists():
        raise ValueError(f"choose a new run folder: {cache} exists")
    counts = {}
    for split in ("train_sim", "val_sim"):
        (cache / split).mkdir(parents=True)
        for i, folder in enumerate(data_dirs):
            root = folder / "abc" if (folder / "abc").is_dir() else folder   # scripts/train.py passes DATA/abc
            for episode in sorted((root / split).glob("episode_*")):
                meta = json.loads((episode / "episode_metadata.json").read_text())
                if meta["task_name"] != DATASET_TASK or not 0 < meta["num_steps"] <= HORIZON:
                    raise ValueError(f"{episode}: expected {DATASET_TASK} with 1..{HORIZON} steps")
                if 1_000_000 <= meta["seed"] < 3_000_000:
                    raise ValueError(f"{episode}: seed {meta['seed']} is reserved for evaluation")
                (cache / split / f"s{i}_{episode.name}").symlink_to(episode.resolve())
        counts[split] = len(list((cache / split).iterdir()))
        if not counts[split]:
            raise ValueError(f"no {split} episodes in {', '.join(map(str, data_dirs))}")
    (cache / name).symlink_to(pretrained)
    return counts


def average_checkpoints(paths: list[Path], out: Path) -> None:
    """Save the mean of the checkpoints' weights (everything else is the last checkpoint's)."""
    import torch

    total = None
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        weights = {k: v.double() if v.is_floating_point() else v.clone() for k, v in ckpt["model"].items()}
        total = weights if total is None else {k: total[k] + v if v.is_floating_point() else v for k, v in weights.items()}
    result = {k: v for k, v in ckpt.items() if k not in ("model", "optimizer", "scheduler")}
    result["model"] = {k: (v / len(paths)).to(ckpt["model"][k].dtype) if v.is_floating_point() else v for k, v in total.items()}
    result["swa_sources"] = [str(p) for p in paths]
    torch.save(result, out)


def build_command(recipe: dict, opts: dict, cache: Path, out: Path, steps: int, seed: int) -> list[str]:
    if unknown := opts.keys() - OPTIONS:
        raise ValueError(f"unsupported ABC-DiT options: {sorted(unknown)}")
    r = {**recipe, **{k: opts[k] for k in ("num_workers", "val_batches", "compile") if k in opts}}
    procs = opts.get("_num_processes", "1")
    procs = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")) if procs == "auto" else int(procs)
    if r["global_batch_size"] % procs:
        raise ValueError(f"the batch of {r['global_batch_size']} does not split over {procs} processes")
    save_every = int(opts.get("_save_freq", r["ckpt_every"]))
    if steps % save_every:   # train.py saves only at multiples, and the last step must be saved
        save_every = math.gcd(steps, save_every) if math.gcd(steps, save_every) >= steps // 10 else steps
    r["lr_warmup_steps"] = max(1, round(r["lr_warmup_steps"] * min(1, steps / r["stock_steps"])))
    flags = {"policy": r["policy"], "cache-root": cache, "output-dir": out, "seed": seed, "batch-size": r["global_batch_size"] // procs,
             "num-workers": r["num_workers"], "train-steps": steps, "mixture-preset": r["mixture_preset"],
             "pretrained-ckpt-name": r["pretrained_ckpt_name"], **{flag: r[key] for key, flag in FLAGS.items()},
             "log-every": r["log_every"], "val-every": min(steps, r["val_every"]), "val-batches": r["val_batches"],
             "ckpt-every": save_every}
    launch = [sys.executable] if procs == 1 else [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                                  "--nproc-per-node", str(procs)]
    switches = ["--load-pretrained", "--inherit-ckpt-norm-stats", "--dino-bf16" if r["dino_bf16"] else "--no-dino-bf16",
                "--compile" if str(r["compile"]).lower() == "true" else "--no-compile"]
    return [*launch, str(Path(__file__).with_name("_launch_abc.py")),
            *(str(x) for flag, value in flags.items() for x in (f"--{flag}", value)), *switches]


def run(args) -> int:
    recipe, opts = load_recipe(), dict(item.split("=", 1) for item in args.opt or [])
    out, repo = Path(args.out).resolve(), abc_repo_path()
    pretrained = Path(opts["pretrained_ckpt"]).resolve() if "pretrained_ckpt" in opts else default_pretrained_ckpt()
    if not (repo / "train.py").is_file():
        raise FileNotFoundError(f"no amazon-far/abc checkout at {repo} (run setup/abc_sim.sh or set $ABC_ROOT)")
    if not pretrained.is_file():
        raise FileNotFoundError(f"no {recipe['pretrained_ckpt_name']} at {pretrained}; download it with\n"
                                f"  {sys.executable} {repo}/prepare.py --pretrained --cache {pretrained.parent}")
    checkpoints = out / "checkpoints"
    command = build_command(recipe, opts, out / "_cache", checkpoints, int(args.steps), int(args.seed))
    data = [Path(d).resolve() for d in args.data.split(",") if d]
    counts = link_cache(data, out / "_cache", pretrained, recipe["pretrained_ckpt_name"])
    checkpoints.mkdir(exist_ok=True)
    (out / "policy.json").write_text(json.dumps({"policy": "abc_dit", "steps": args.steps, "seed": args.seed, "data": list(map(str, data)),
                                                 "episodes": counts, "command": command}, indent=2) + "\n")
    env = {**os.environ, "ABC_REPO": str(repo), "PYTHONPATH": os.pathsep.join(filter(None, [str(repo), os.environ.get("PYTHONPATH")])),
           "ABC_FUSED_ADAM": str(int(opts.get("fused_adam") == "true"))}
    code = subprocess.call(command, cwd=repo, env=env)
    if code == 0 and "swa_ckpts" in opts:
        average_checkpoints([checkpoints / f"{step}.pt" for step in opts["swa_ckpts"].split(",")], checkpoints / "swa.pt")
    return code
