#!/usr/bin/env python3
"""Evaluate a trained policy of a setting on its development scenes or its held-out evaluation scenes.

    python scripts/eval.py --setting ID --run RUN_DIR [--column COLUMN] [--checkpoint last|STEP] [--split dev|heldout]
                           [--n N] [--start 0] [--actions-per-chunk K] [--workers W] [--scenes FILE]
                           [--video DIR [--n-videos K]] --out RESULT.json

--checkpoint and --actions-per-chunk default to the choices of the table column (scripts/settings.py: the final run
for final_code, the official recipe's for benchmark_data / initial_code). --column defaults to the column named
in the --run path (downloads/<setting>/<column>/...), else final_code. --run may also be a checkpoint file or a
downloaded column folder. --video DIR saves mp4s of the first --n-videos episodes (robomimic, MimicGen,
DexMimicGen, Adroit and RoboCasa settings). --split heldout runs the held-out scene file evaluation/heldout_scenes/<setting>.npz when it exists
(--scenes FILE to choose another, --scenes none for the seeded scenes). Dispatches to benchmarks/<bench>/eval.py.
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.settings import COLUMNS, SETTINGS, for_column, policy_python  # noqa: E402

ROBOSUITE = ("robomimic", "mimicgen")
VIDEO = ROBOSUITE + ("dexmimicgen", "adroit", "robocasa", "robocasa_kitchen")   # evaluated by robosuite_common/evaluate.py
ARCH = {"dp_robotwin": "dp"}   # adapter --arch names that differ from the policy name


WEIGHTS = (".pth", ".pt", ".ckpt")


def released(run: Path):
    """A downloaded column folder (scripts/download.py layout): its single weights file or pretrained_model."""
    if not run.is_dir() or (run / "policy.json").exists():
        return None
    if (run / "pretrained_model" / "config.json").exists():
        return run / "pretrained_model"
    files = [f for f in run.iterdir() if f.suffix in WEIGHTS]
    return files[0] if len(files) == 1 else None


def checkpoint(policy: str, run: Path, step, seed: int) -> Path:
    """The checkpoint of a policies/train.py run directory at `step` ("last" or a training step / epoch)."""
    if released(run) is not None:
        return released(run)
    if policy == "act_official" and str(step) == "best" and not run.is_file():
        return run / "policy_best.ckpt"
    if run.is_file() or not (run / "policy.json").exists() and policy in ("bcrnn", "bctransformer", "act", "dp",
                                                                            "smolvla"):
        return run
    last = str(step) == "last"
    if policy in ("bcrnn", "bctransformer"):
        return run / "checkpoints" / ("last.pth" if last else f"epoch_{int(step) // 100:04d}.pth")
    if policy == "act":
        return run / "checkpoints" / "last.pt" if last else run / "train" / f"model_epoch_{int(step) // 100}.pt"
    if policy in ("dp", "smolvla"):
        return run if last else run / "train" / "checkpoints" / f"{int(step):06d}"
    if policy == "dp_robotwin":   # RUN/dp/policy/DP/checkpoints/<task>-run-<N>-<seed>/<epoch>.ckpt
        found = sorted((run / "dp" / "policy" / "DP" / "checkpoints").glob("*/*.ckpt"),
                       key=lambda f: int(f.stem) if f.stem.isdigit() else -1)
        if not last:
            found = [f for f in found if f.stem == str(step)]
        return found[-1] if found else run
    if policy == "pi05":
        steps = sorted((run / "ckpt").glob("step_*"), key=lambda f: int(f.name[5:]))
        if not last:
            steps = [f for f in steps if f.name == f"step_{step}"]
        return steps[-1] if steps else run
    if policy == "act_official":
        return run / ("policy_last.ckpt" if last else f"policy_epoch_{int(step)}_seed_{seed}.ckpt")
    if policy == "abc_dit":
        if str(step) == "swa":
            return run / "checkpoints" / "swa.pt"
        return run / "checkpoints" / ("last.pt" if last else f"{int(step)}.pt")
    return run


def command(s: dict, ckpt: Path, a) -> list:
    k = a.actions_per_chunk if a.actions_per_chunk is not None else s.get("actions_per_chunk")
    bench, policy = s["bench"], s["policy"]
    cmd = [policy_python(s), "-m", f"benchmarks.{bench}.eval", "--task", s["task"], "--arch", ARCH.get(policy, policy),
           "--ckpt", str(ckpt), "--split", a.split, "--n", str(a.n), "--start", str(a.start), "--out", a.out]
    if a.workers:
        cmd += ["--workers", str(a.workers)]
    if k:
        cmd += ["--n-action-steps", str(k)]
    if bench in ROBOSUITE and policy in ("act", "dp"):
        cmd += ["--device", "cuda"]
    if a.scenes:
        cmd += ["--scenes", a.scenes]
    if a.video:
        cmd += ["--video", a.video, "--n-videos", str(a.n_videos)]
    return cmd


def column_of(run: str, given):
    if given:
        return given
    parts = Path(run).resolve().parts
    found = [c for c in COLUMNS if c in parts]
    return found[-1] if found else "final_code"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    p.add_argument("--run", required=True, help="run directory of scripts/train.py, or a checkpoint")
    p.add_argument("--column", default=None, choices=COLUMNS, help="table column of the checkpoint (default: from --run)")
    p.add_argument("--scenes", default=None,
                   help="held-out scene file (default for --split heldout: evaluation/heldout_scenes/<setting>.npz; 'none' = seeds)")
    p.add_argument("--checkpoint", default=None, help="last or a training step (default: the setting's)")
    p.add_argument("--split", default="heldout", choices=["dev", "heldout"],
                   help="dev = development scenes; heldout = the held-out evaluation scenes")
    p.add_argument("--n", type=int, default=None, help="scenes (default: the setting's held-out set size)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--actions-per-chunk", type=int, default=None)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--video", default=None, metavar="DIR",
                   help="save mp4s of the first --n-videos episodes in DIR (robomimic, MimicGen, DexMimicGen, Adroit and "
                        "RoboCasa settings)")
    p.add_argument("--n-videos", type=int, default=3, help="episodes rendered with --video (default 3)")
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.video and SETTINGS[a.setting]["bench"] not in VIDEO:
        p.error("--video is available for the robomimic, MimicGen, DexMimicGen, Adroit and RoboCasa settings")
    a.video = a.video and str(Path(a.video).resolve())
    a.column = column_of(a.run, a.column)
    s = for_column(SETTINGS[a.setting], a.column)
    a.out = str(Path(a.out).resolve())
    if a.scenes is None and a.split == "heldout" and (ROOT / "evaluation" / "heldout_scenes" / f"{a.setting}.npz").exists():
        a.scenes = str(ROOT / "evaluation" / "heldout_scenes" / f"{a.setting}.npz")
    elif a.scenes in ("none", ""):
        a.scenes = None
    elif a.scenes:
        a.scenes = str(Path(a.scenes).resolve())
    a.n = a.n or s.get("eval_n", 200)
    step = a.checkpoint or s["checkpoint"]
    ckpt = checkpoint(s["policy"], Path(a.run).resolve(), step, s["seed"])
    cmd = command(s, ckpt, a)
    print(f"# column {a.column}: checkpoint {step}, actions per chunk "
          f"{a.actions_per_chunk if a.actions_per_chunk is not None else s.get('actions_per_chunk')}", flush=True)
    print("+", shlex.join(cmd), flush=True)
    if not a.dry_run:
        sys.exit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
