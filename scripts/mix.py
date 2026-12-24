#!/usr/bin/env python3
"""One robomimic-layout HDF5 whose demos link into other data sets (no copy).

    python scripts/mix.py OUT.hdf5 ITEM [ITEM ...]

ITEM = PATH (all demos) or PATH:N (its first N demos, in file order). Per demo: actions, states, step_index,
perturbed and every obs key are external links; `dones` and `rewards` are linked when present and otherwise written
(zeros, last done = 1). Attributes come from the first file.
"""
import sys

import h5py
import numpy as np


def mix(out: str, items: list[str]) -> int:
    with h5py.File(out, "w") as dst:
        data = dst.create_group("data")
        k, total = 0, 0
        for item in items:
            path, limit = item, None
            if item.rsplit(":", 1)[-1].isdigit():
                path, lim = item.rsplit(":", 1)
                limit = int(lim)
            with h5py.File(path, "r") as src:
                for a, v in src["data"].attrs.items():
                    if a not in data.attrs:
                        data.attrs[a] = v
                keys = sorted(src["data"], key=lambda s: int(s.split("_")[-1]))[:limit]
                if limit and len(keys) < limit:
                    sys.exit(f"{path} has only {len(keys)} demos, {limit} asked")
                for key in keys:
                    s = src["data"][key]
                    T = int(s["actions"].shape[0])
                    g = data.create_group(f"demo_{k}")
                    for a, v in s.attrs.items():
                        g.attrs[a] = v
                    g.attrs["num_samples"] = T
                    g.attrs["source"] = f"{path}:{key}"
                    for name in ("actions", "states"):
                        g[name] = h5py.ExternalLink(path, f"data/{key}/{name}")
                    for name in ("dones", "rewards"):
                        if name in s and s[name].shape == (T,):
                            g[name] = h5py.ExternalLink(path, f"data/{key}/{name}")
                        else:
                            v = np.zeros(T, dtype=np.int64 if name == "dones" else np.float64)
                            v[-1] = 1
                            g.create_dataset(name, data=v)
                    for extra in ("step_index", "perturbed", "executed", "executed_actions"):
                        if extra in s:
                            g[extra] = h5py.ExternalLink(path, f"data/{key}/{extra}")
                    o = g.create_group("obs")
                    for ok in s.get("obs", {}):
                        o[ok] = h5py.ExternalLink(path, f"data/{key}/obs/{ok}")
                    total += T
                    k += 1
        data.attrs["total"] = total
        data.attrs["num_samples"] = total
    print(f"mixed {k} demos, {total} frames -> {out}")
    return k


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    mix(sys.argv[1], sys.argv[2:])
