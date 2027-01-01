"""Simulator backends of the visibility report, by name (run.json task_meta.visibility.backend, --backend)."""
from __future__ import annotations

import importlib

BACKENDS = {   # name -> module:class
    "robosuite": "mujoco_scene:RobosuiteBackend",      # robomimic, MimicGen, LIBERO
    "aloha": "mujoco_scene:AlohaBackend",              # ALOHA sim (gym-aloha MuJoCo model)
    "robosimstudio": "robosimstudio:RoboSimStudioBackend",   # RoboSimStudio digital twins (native MuJoCo models)
    "robotwin": "robotwin:RoboTwinBackend",            # RoboTwin 2.0 (SAPIEN)
    "maniskill": "maniskill:ManiSkillBackend",         # ManiSkill3 (SAPIEN)
    "yamlab": "yamlab:YamlabBackend",                  # SimScale (Isaac Sim)
    "vabar": "vabar:VabarBackend",                     # VABAR (RoboSimStudio / Newton)
    "abc_sim": "abc_sim:AbcSimBackend",                # ABC-Sim (amazon-far/abc MuJoCo 3.8)
}


def get(name: str):
    if name not in BACKENDS:
        raise SystemExit(f"unknown visibility backend {name!r} (known: {', '.join(BACKENDS)})")
    mod, cls = BACKENDS[name].split(":")
    return getattr(importlib.import_module(f"{__name__}.{mod}"), cls)
