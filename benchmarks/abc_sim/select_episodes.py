#!/usr/bin/env python
"""Zero-copy selection of prepared ABC episodes by current demo index (used by `fx select`).

    python -m benchmarks.abc_sim.select_episodes SRC_ABC DST_ABC --keep 0,1,2,... [--stats STATS.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.abc_sim.prepare_abc import split_train_val  # noqa: E402


def select_abc_episodes(src_abc: Path, dst_abc: Path, keep: list[int], val_frac: float = 0.05) -> dict:
    src_abc = Path(src_abc).resolve()
    dst_abc = Path(dst_abc).resolve()
    by_idx: dict[int, Path] = {}
    for split in ("train_sim", "val_sim"):
        d = src_abc / split
        if not d.is_dir():
            continue
        for ep in sorted(d.iterdir()):
            if not (ep / "states_actions.bin").exists():
                continue
            # A symlink target retains its original demo_index, but mix.py reindexes each selection.
            if ep.name.startswith("episode_") and ep.name[8:].isdigit():
                by_idx.setdefault(int(ep.name[8:]), ep.resolve())

    missing = [i for i in keep if i not in by_idx]
    if missing:
        raise ValueError(f"missing episode indices in {src_abc}: {missing[:10]}")

    if dst_abc.exists() and any(dst_abc.iterdir()):
        raise ValueError(f"selection output must be empty: {dst_abc}")
    train_dir = dst_abc / "train_sim"
    val_dir = dst_abc / "val_sim"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    train_idx, val_idx = split_train_val(list(keep), val_frac=val_frac)
    val_set = set(val_idx)
    total_frames = 0
    for new_i, orig_i in enumerate(keep):
        src_ep = by_idx[orig_i]
        meta = json.loads((src_ep / "episode_metadata.json").read_text()) if (src_ep / "episode_metadata.json").is_file() else {}
        total_frames += int(meta.get("num_steps", 0))
        if len(keep) == 1:
            (train_dir / f"episode_{new_i:06d}").symlink_to(src_ep)
            (val_dir / f"episode_{new_i:06d}").symlink_to(src_ep)
        else:
            target = val_dir if orig_i in val_set else train_dir
            (target / f"episode_{new_i:06d}").symlink_to(src_ep)

    return {
        "num_demos": len(keep),
        "num_frames": total_frames,
        "train_episodes": len(train_idx),
        "val_episodes": len(val_idx),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--keep", required=True, help="comma-separated episode indices")
    p.add_argument("--stats", type=Path, default=None)
    p.add_argument("--val-frac", type=float, default=0.05)
    a = p.parse_args()
    keep = [int(x) for x in a.keep.split(",") if x.strip()]
    stats = select_abc_episodes(a.src, a.dst, keep, val_frac=a.val_frac)
    if a.stats is not None:
        a.stats.parent.mkdir(parents=True, exist_ok=True)
        a.stats.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"selected {stats['num_demos']} episodes ({stats['num_frames']} frames) -> {a.dst}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
