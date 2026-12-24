"""The ABC-Sim task, its scene splits, and the helpers that build and replay a scene."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

TASK = "sweep_away_paper_scraps_from_table"
DATASET_TASK = "sim_sweep_away_paper_scraps_from_the_table"   # abc_minimal derives the training prompt from this name
PROMPT = "sim sweep away paper scraps from the table"
SPLIT_BASE = {"heldout": 2_000_000, "dev": 1_000_000}
SPLIT_SIZE = 1_000_000

CAMERAS = ("top", "left", "right")
RENDER_HW = (168, 224)   # the official SimEvalConfig camera size
TRAIN_HW = (224, 224)    # training videos: the same images with black bars above and below
CONTROL_HZ = 30
CHUNK_LENGTH = 30
EXECUTE_STEPS = 15       # actions executed per predicted chunk
RTC_PREFIX = 4           # actions of the running chunk that condition the next one
HORIZON = 3540           # the official 236 chunks x 15 actions


def abc_repo_path() -> Path:
    return Path(os.environ.get("ABC_ROOT") or REPO / "third_party" / "abc").expanduser().resolve()


def ensure_abc_repo() -> Path:
    repo = abc_repo_path()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def default_pretrained_ckpt() -> Path:
    given = os.environ.get("ABC_PRETRAINED_CKPT")
    return Path(given).expanduser().resolve() if given else abc_repo_path() / "cache" / "abc_dit_xl_200k_model.pt"


def split_seeds(split: str, start: int, n: int) -> list[int]:
    if start < 0 or n < 1 or start + n > SPLIT_SIZE:
        raise ValueError(f"scene range outside the {split} split")
    return [SPLIT_BASE[split] + start + i for i in range(n)]


def configure_mujoco_gl(gpu_id: int | str | None = None) -> None:
    """EGL on Linux (on gpu_id when given); macOS has none and uses MuJoCo's own default."""
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        if str(gpu_id).isdigit():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    elif os.environ.get("MUJOCO_GL") == "egl":
        del os.environ["MUJOCO_GL"]


def visible_gpu_ids() -> list[str]:
    visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if visible:
        return visible
    import torch

    return [str(i) for i in range(torch.cuda.device_count())]


# --- scenes ----------------------------------------------------------------------
def make_env(render: bool = False):
    ensure_abc_repo()
    import abc_sim

    return abc_sim.make_env(task=TASK, prompt=PROMPT, render_cameras=render, camera_backend="mujoco",
                            camera_height=RENDER_HW[0], camera_width=RENDER_HW[1])


def as_dict(randomization) -> dict:
    return randomization.to_dict() if hasattr(randomization, "to_dict") else dict(randomization or {})


def reset_scene(env, seed: int, randomization: dict | None = None):
    """Reset to a seed's scene, or to a recorded one. Returns (observation, randomization)."""
    env.forget_arm_state()   # abc_sim otherwise carries the arms' state over from the last episode
    options = {"randomization": randomization} if randomization else None
    obs, info = env.reset(seed=int(seed), options=options, randomize=True)
    actual = as_dict(info.get("randomization"))
    if randomization and actual != randomization:
        raise ValueError(f"seed {seed}: the recorded scene did not replay")
    return obs, actual


def recorded_scene(attrs) -> dict:
    """The randomization stored with a recorded episode."""
    raw = attrs["randomization_json"]
    scene = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    if not scene:
        raise ValueError("the episode has no recorded randomization")
    return scene


def recorded_model(attrs):
    """The MuJoCo model of a recorded episode (the randomizer rebuilds it for every scene)."""
    scene = recorded_scene(attrs)
    env = make_env()
    try:
        reset_scene(env, scene["seed"], scene)
        return env.model
    finally:
        env.close()


def body_subtree(m, root: int) -> set[int]:
    out = {root}
    for b in range(root + 1, m.nbody):   # MuJoCo numbers a body after its parent
        if int(m.body_parentid[b]) in out:
            out.add(b)
    return out


def arm_layout(env) -> list[dict]:
    """Per arm (left, right): the joint ids and qpos addresses, the gripper's address, and the base, hand and finger bodies."""
    import mujoco

    m = env.model
    joint_at = {int(m.jnt_qposadr[j]): j for j in range(m.njnt)}
    arms = []
    for arm in (0, 1):
        *qadr, grip = (int(i) for i in env._qpos_indices[arm * 7:arm * 7 + 7])
        joints = [joint_at[q] for q in qadr]
        first, hand = int(m.jnt_bodyid[joints[0]]), int(m.jnt_bodyid[joints[-1]])
        roots = [b for b in range(1, m.nbody) if int(m.body_parentid[b]) == hand
                 and "camera" not in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()]
        arms.append({"joints": joints, "qadr": qadr, "grip_qadr": grip, "base": int(m.body_parentid[first]) or first,
                     "hand": hand, "finger_roots": roots, "fingers": set().union(*(body_subtree(m, b) for b in roots)),
                     "limits": [m.jnt_range[j].tolist() if m.jnt_limited[j] else [-3.141592653589793, 3.141592653589793]
                                for j in joints]})
    return arms
