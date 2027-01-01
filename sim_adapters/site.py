"""Machine-specific settings of the GaP adapters.

Every value has a default that works from a plain checkout of this repository, so most users never need a settings
file. To override, copy `sim_adapters/example.toml` to `sim_adapters.toml` at the repository root, or name another file
with `$SIM_ADAPTERS_SITE`. A few values also read environment variables, which take precedence over the file:

    GAP_PYTHON             the interpreter that runs GaP graphs in a subprocess (default: this interpreter)
    GAP_SKILL_REGISTRIES   GaP skill registries, separated by `:` (default: none)
    GAP_RUNS               ledgers and scratch output of the adapters (default: <repo>/work/gap_runs)
    LIBERO_ROOT            the LIBERO checkout (the folder that contains `libero/libero/`)
    ALOHA_ACT_ROOT         the ACT checkout (tonyzhaozh/act) for the ALOHA backend
    ROBOTWIN_PYTHON        an interpreter with RoboTwin 2.0 and GaP (default: GAP_PYTHON)
    ABC_ROOT               the amazon-far/abc checkout for the ABC-Sim backend
    ABC_PYTHON             an interpreter with abc_sim and GaP (default: GAP_PYTHON)
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

REPO_ROOT = Path(__file__).resolve().parents[1]

# dotted setting -> environment variable that overrides it
ENV = {
    "python.harness": "GAP_PYTHON",
    "paths.runs": "GAP_RUNS",
    "backends.libero.root": "LIBERO_ROOT",
    "backends.aloha.act_repo": "ALOHA_ACT_ROOT",
    "backends.aloha.python": "GAP_PYTHON",
    "backends.robotwin.python": "ROBOTWIN_PYTHON",
    "backends.abc_sim.abc_repo": "ABC_ROOT",
    "backends.abc_sim.python": "ABC_PYTHON",
}

# defaults that depend on the checkout
DEFAULTS = {
    "backends.robotwin.bench_root": str(REPO_ROOT / "benchmarks" / "robotwin"),
    "backends.abc_sim.abc_repo": str(REPO_ROOT / "third_party" / "abc"),
}


class SiteError(RuntimeError):
    """A required setting is missing."""


@lru_cache(maxsize=1)
def settings() -> dict[str, Any]:
    path = Path(os.environ.get("SIM_ADAPTERS_SITE") or REPO_ROOT / "sim_adapters.toml")
    if not path.is_file():
        return {}
    if tomllib is None:
        raise SiteError(f"reading {path} needs Python >= 3.11 or the tomli package")
    return tomllib.loads(path.read_text())


def get(dotted: str, default: Any = ...) -> Any:
    """`get("backends.robotwin.python")`; raises SiteError when missing and no default is given."""
    env = ENV.get(dotted)
    if env and os.environ.get(env):
        return os.environ[env]
    node: Any = settings()
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            if dotted in DEFAULTS:
                return DEFAULTS[dotted]
            if default is ...:
                hint = f" (or set ${env})" if env else ""
                raise SiteError(f"setting {dotted!r} is missing: add it to sim_adapters.toml{hint}")
            return default
        node = node[part]
    return node


def path(dotted: str, default: Any = ...) -> Path:
    value = get(dotted, default)
    return Path(value).expanduser() if value is not None else value


def paths(dotted: str) -> list[Path]:
    return [Path(value).expanduser() for value in get(dotted, [])]


def python() -> Path:
    """The interpreter that runs GaP graphs and every in-process simulator."""
    return path("python.harness", sys.executable)


def gpus() -> list[int]:
    """GPU ids the adapters may use (`[gpus] devices`; default: CUDA_VISIBLE_DEVICES order, else GPU 0)."""
    value = get("gpus.devices", None)
    if value is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        return list(range(len([v for v in visible.split(",") if v.strip()]))) or [0]
    return [int(v) for v in value]


def runs_root() -> Path:
    """Ledgers and scratch output; never inside an agent workspace."""
    return path("paths.runs", REPO_ROOT / "work" / "gap_runs")


def skill_registry_override() -> bool:
    """Whether $GAP_SKILL_REGISTRIES names the registries of every profile."""
    return bool(os.environ.get("GAP_SKILL_REGISTRIES"))


def skill_registries(profile: str) -> list[Path]:
    """GaP skill registries for a profile: $GAP_SKILL_REGISTRIES, else `[skills] <profile>` in the settings file
    (`[skills] hybrid` is optional: by default hybrid uses `vision` then `privileged`, see profiles.py)."""
    env = os.environ.get("GAP_SKILL_REGISTRIES")
    if env:
        return [Path(p).expanduser() for p in env.split(os.pathsep) if p]
    return paths(f"skills.{profile}")


def install_sys_path() -> None:
    """Make simulator packages listed under `[paths] sys_path` importable (after this repository)."""
    for entry in paths("paths.sys_path"):
        if str(entry) not in sys.path:
            sys.path.append(str(entry))
