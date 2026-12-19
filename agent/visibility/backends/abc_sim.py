"""Visibility backend for ABC-Sim (amazon-far/abc, MuJoCo 3.8).

Rebuilds each episode's randomized MuJoCo scene via the setting's failure-analysis Scene
(agent/failure_analysis/tasks/<setting>/scene.py) and renders segmentation over `top`, `left`, `right`.
"""
from __future__ import annotations

from .mujoco_scene import MujocoSceneBackend


class AbcSimBackend(MujocoSceneBackend):
    name = "abc_sim"
    FLIP = False
    HIDE_GROUP0 = False
