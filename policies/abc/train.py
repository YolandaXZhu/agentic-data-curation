"""Train ABC-DiT (amazon-far/abc) with ADC's fixed per-task sim finetuning recipe.

Invoked by ``policies/train.py --policy abc_dit --data DIR[,DIR2,...] --out RUN_DIR --steps S --seed K``.

Stages a zero-copy symlinked cache under ``RUN_DIR/_cache/{train_sim,val_sim}`` combining all input
``--data`` directories and symlinking the pretrained checkpoint ``abc_dit_xl_200k_model.pt``, then launches
``amazon-far/abc/train.py`` (single-GPU or ``torchrun --standalone --nproc-per-node N``).
Checkpoints are written to ``RUN_DIR/checkpoints/<step>.pt`` and ``RUN_DIR/checkpoints/last.pt``.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.abc_sim.common import TASKS, abc_repo_path, default_pretrained_ckpt  # noqa: E402

RECIPE_PATH = REPO / "policies" / "recipes" / "abc_dit_sim_task.yaml"


def load_recipe() -> dict[str, Any]:
    import yaml

    return yaml.safe_load(RECIPE_PATH.read_text())


def parse_opts(opt_list: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in opt_list or []:
        if "=" not in item:
            raise ValueError(f"--opt expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def resolve_num_processes(opt_val: str | None) -> int:
    if not opt_val or opt_val == "1":
        return 1
    if opt_val == "auto":
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        devs = [d for d in vis.split(",") if d.strip()]
        return max(1, len(devs))
    return int(opt_val)


def stage_cache(data_dirs: list[Path], cache_dir: Path, pretrained_ckpt: Path, ckpt_name: str) -> dict[str, int]:
    """Build a zero-copy symlinked ABC cache combining one or more prepared abc/ directories."""
    if cache_dir.exists() and any(cache_dir.iterdir()):
        raise ValueError(f"training cache is not empty; choose a new run directory: {cache_dir}")
    train_out = cache_dir / "train_sim"
    val_out = cache_dir / "val_sim"
    horizons = {task["dataset_task_name"]: task["horizon"] for task in TASKS.values()}
    datasets = set()
    splits = {train_out: {}, val_out: {}}
    seeds = {train_out: set(), val_out: set()}
    for src_i, d in enumerate(data_dirs):
        root = d / "abc" if (d / "abc" / "train_sim").is_dir() else d
        tr = root / "train_sim"
        va = root / "val_sim"
        if not tr.is_dir():
            raise FileNotFoundError(f"ABC dataset directory missing train_sim/: {root}")
        for source, dest in ((tr, train_out), (va, val_out)):
            if not source.is_dir():
                continue
            for ep in sorted(source.iterdir()):
                if not (ep / "states_actions.bin").is_file():
                    continue
                meta = json.loads((ep / "episode_metadata.json").read_text())
                datasets.add(meta["task_name"])
                if len(datasets) != 1:
                    raise ValueError("sim_task requires a single dataset task")
                horizon = horizons[meta["task_name"]]
                if not 0 < meta["num_steps"] <= horizon:
                    raise ValueError(f"{ep}: expected 1..{horizon} teacher steps")
                if 1_000_000 <= meta.get("seed", -1) < 3_000_000:
                    raise ValueError(f"{ep}: evaluation seeds are reserved")
                splits[dest][f"s{src_i}_{ep.name}"] = ep.resolve()
                if "seed" in meta:
                    seeds[dest].add(meta["seed"])

    n_train, n_val = len(splits[train_out]), len(splits[val_out])
    if n_train == 0:
        raise ValueError(f"no training episodes found in {data_dirs}")
    if n_val == 0:
        raise ValueError("missing validation episodes: prepare a separate val_sim split")
    shared = set(splits[train_out].values()).intersection(splits[val_out].values())
    # prepare_abc aliases the only demo in a one-episode smoke run.
    smoke = n_train == n_val == 1 and bool(shared)
    if not smoke and (shared or seeds[train_out] & seeds[val_out]):
        raise ValueError("training and validation splits share episodes or scene seeds")
    if n_train + n_val > 3000:
        raise ValueError("ABC-DiT training is limited to 3000 demonstrations")

    for dest, episodes in splits.items():
        dest.mkdir(parents=True, exist_ok=True)
        for name, path in episodes.items():
            (dest / name).symlink_to(path)
    if pretrained_ckpt.exists():
        (cache_dir / ckpt_name).symlink_to(pretrained_ckpt.resolve())
    return {"train_episodes": n_train, "val_episodes": n_val}


def choose_ckpt_every(steps: int, default_every: int) -> int:
    """Choose a checkpoint interval that divides `steps` so the final step is always saved.

    ``abc_minimal/train_loop.py`` only saves when ``global_step % ckpt_every == 0``.
    """
    steps = max(1, int(steps))
    default_every = max(1, int(default_every))
    if steps % default_every == 0:
        return default_every
    g = math.gcd(steps, default_every)
    if g >= max(1, steps // 10):
        return g
    return steps


def scaled_warmup(steps: int, stock_steps: int, stock_warmup: int) -> int:
    """Scale warmup down proportionally for short probe runs; keep stock_warmup at or above stock_steps."""
    if steps >= stock_steps:
        return int(stock_warmup)
    return max(1, min(steps, int(round(stock_warmup * (steps / max(1, stock_steps))))))


def average_checkpoints(paths: list[Path], out_path: Path) -> Path:
    """Average model weights across checkpoints from the same training run (SWA) and save out_path."""
    import numpy as np
    import torch

    if len(paths) < 2:
        raise ValueError("SWA requires at least two checkpoints")
    acc: dict[str, Any] = {}
    template: dict[str, Any] | None = None
    for i, path in enumerate(paths):
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        sd = ckpt["model"]
        if i == 0:
            template = {k: v for k, v in ckpt.items() if k not in ("model", "optimizer", "scheduler")}
            acc = {
                k: t.detach().to(torch.float64).clone() if t.is_floating_point() else t.detach().clone()
                for k, t in sd.items()
            }
        else:
            if "norm_stats" in template and "norm_stats" in ckpt:
                for nk, nv in template["norm_stats"].items():
                    cv = ckpt["norm_stats"][nk]
                    if isinstance(nv, dict):
                        for sk, sv in nv.items():
                            if not np.array_equal(np.asarray(sv), np.asarray(cv[sk])):
                                raise ValueError(f"norm_stats mismatch in {path}")
                    elif not np.array_equal(np.asarray(nv), np.asarray(cv)):
                        raise ValueError(f"norm_stats mismatch in {path}")
            for k, t in sd.items():
                if t.is_floating_point():
                    acc[k].add_(t.detach().to(torch.float64))
        del ckpt, sd
    ref_sd = torch.load(paths[-1], map_location="cpu", weights_only=False, mmap=True)["model"]
    assert template is not None
    template["model"] = {
        k: (t / len(paths)).to(ref_sd[k].dtype) if t.is_floating_point() else t
        for k, t in acc.items()
    }
    template["swa_sources"] = [str(p) for p in paths]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    torch.save(template, tmp)
    tmp.replace(out_path)
    return out_path


def build_command(
    *,
    abc_repo: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    steps: int,
    seed: int,
    nproc: int,
    recipe: dict[str, Any],
    opts: dict[str, str],
) -> list[str]:
    allowed = {"_num_processes", "_save_freq", "num_workers", "val_batches", "compile",
               "fused_adam", "swa_ckpts", "global_batch_size", "pretrained_ckpt"}
    if unknown := opts.keys() - allowed:
        raise ValueError(f"unsupported ABC-DiT options: {sorted(unknown)}")
    global_bs = int(recipe["global_batch_size"])
    if int(opts.get("global_batch_size", global_bs)) != global_bs:
        raise ValueError(f"global batch size is fixed at {global_bs}")
    if nproc < 1 or global_bs % nproc:
        raise ValueError(f"process count {nproc} must divide global batch size {global_bs} exactly")
    if not recipe["load_pretrained"] or not recipe["inherit_ckpt_norm_stats"]:
        raise ValueError("ABC-DiT requires pretrained weights and inherited normalization statistics")
    per_gpu_bs = global_bs // nproc
    stock_steps = int(recipe["stock_steps"])
    warmup = scaled_warmup(steps, stock_steps, int(recipe["lr_warmup_steps"]))
    ckpt_every = choose_ckpt_every(steps, int(opts.get("_save_freq", recipe["ckpt_every"])))
    val_every = min(steps, int(recipe["val_every"]))
    val_batches = int(opts.get("val_batches", recipe["val_batches"]))
    num_workers = int(opts.get("num_workers", recipe["num_workers"]))
    compile_flag = str(opts.get("compile", recipe["compile"])).lower() in ("1", "true", "yes")
    dino_bf16 = recipe["dino_bf16"]

    launcher = Path(__file__).resolve().parent / "_launch_abc.py"
    if nproc > 1:
        torchrun = Path(sys.executable).parent / "torchrun"
        prefix = [str(torchrun) if torchrun.exists() else "torchrun", "--standalone", "--nproc-per-node", str(nproc)]
    else:
        prefix = [sys.executable]

    cmd = [
        *prefix,
        str(launcher),
        "--policy",
        str(recipe["policy"]),
        "--cache-root",
        str(cache_dir),
        "--output-dir",
        str(ckpt_dir),
        "--seed",
        str(int(seed)),
        "--batch-size",
        str(per_gpu_bs),
        "--num-workers",
        str(num_workers),
        "--train-steps",
        str(int(steps)),
        "--mixture-preset",
        str(recipe["mixture_preset"]),
        "--pretrained-ckpt-name",
        str(recipe["pretrained_ckpt_name"]),
        "--optim.learning-rate",
        str(recipe["learning_rate"]),
        "--optim.lr-warmup-steps",
        str(warmup),
        "--optim.weight-decay",
        str(recipe["weight_decay"]),
        "--optim.adam-beta1",
        str(recipe["adam_beta1"]),
        "--optim.adam-beta2",
        str(recipe["adam_beta2"]),
        "--optim.max-grad-norm",
        str(recipe["max_grad_norm"]),
        "--flow.max-action-prefix",
        str(recipe["max_action_prefix"]),
        "--flow.prefix-noise-scale",
        str(recipe["prefix_noise_scale"]),
        "--log-every",
        str(int(recipe["log_every"])),
        "--val-every",
        str(val_every),
        "--val-batches",
        str(val_batches),
        "--ckpt-every",
        str(ckpt_every),
    ]
    cmd.extend(["--load-pretrained", "--inherit-ckpt-norm-stats"])
    cmd.append("--dino-bf16" if dino_bf16 else "--no-dino-bf16")
    cmd.append("--compile" if compile_flag else "--no-compile")
    return cmd


def run(args) -> int:
    recipe = load_recipe()
    opts = parse_opts(getattr(args, "opt", []))
    nproc = resolve_num_processes(opts.get("_num_processes"))
    out_dir = Path(args.out).resolve()
    ckpt_dir = out_dir / "checkpoints"
    cache_dir = out_dir / "_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    abc_repo = abc_repo_path()
    if not (abc_repo / "train.py").is_file():
        raise FileNotFoundError(f"amazon-far/abc train.py not found under {abc_repo} (set $ABC_ROOT or run setup/abc_sim.sh)")

    pretrained = Path(opts["pretrained_ckpt"]).expanduser().resolve() if opts.get("pretrained_ckpt") else default_pretrained_ckpt()
    if recipe["load_pretrained"] and not pretrained.is_file():
        raise FileNotFoundError(
            f"pretrained checkpoint {pretrained} not found; download it once with:\n"
            f"  {sys.executable} {abc_repo}/prepare.py --pretrained --cache {pretrained.parent}"
        )

    data_dirs = [Path(p).expanduser().resolve() for p in str(args.data).split(",") if p.strip()]
    cmd = build_command(
        abc_repo=abc_repo,
        cache_dir=cache_dir,
        ckpt_dir=ckpt_dir,
        steps=int(args.steps),
        seed=int(args.seed),
        nproc=nproc,
        recipe=recipe,
        opts=opts,
    )
    counts = stage_cache(data_dirs, cache_dir, pretrained, str(recipe["pretrained_ckpt_name"]))
    meta = {
        "policy": "abc_dit",
        "steps": int(args.steps),
        "seed": int(args.seed),
        "nproc": nproc,
        "data": [str(p) for p in data_dirs],
        "counts": counts,
        "pretrained_ckpt": str(pretrained),
        "command": cmd,
    }
    (out_dir / "policy.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[abc_dit] staged {counts['train_episodes']} train / {counts['val_episodes']} val episodes; "
        f"launching {nproc} proc(s) for {args.steps} steps",
        flush=True,
    )
    env = dict(os.environ)
    env["ABC_REPO"] = str(abc_repo)
    env["PYTHONPATH"] = f"{abc_repo}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(abc_repo)
    if str(opts.get("fused_adam", "")).lower() in ("1", "true", "yes"):
        env["ABC_FUSED_ADAM"] = "1"
    rc = int(subprocess.call(cmd, cwd=str(abc_repo), env=env))
    if rc == 0 and opts.get("swa_ckpts"):
        swa_steps = [int(s.strip()) for s in opts["swa_ckpts"].split(",") if s.strip()]
        swa_paths = [ckpt_dir / f"{s}.pt" for s in swa_steps]
        average_checkpoints(swa_paths, ckpt_dir / "swa.pt")
        print(f"[abc_dit] averaged {swa_steps} -> {ckpt_dir / 'swa.pt'}", flush=True)
    return rc
