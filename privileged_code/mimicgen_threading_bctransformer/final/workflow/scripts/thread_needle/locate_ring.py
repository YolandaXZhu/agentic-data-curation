"""Locate the ring centre (the target point of the place) from privileged state.

The ring is drawn as 20 box segments; their mean, which the native predicate
uses, sits at tripod-local [0, 0, 0.088]. Returned in the robot-base frame
that sim.get_object_pose and the motion targets share.
"""

import logging
from typing import TypedDict

from gap import NodeContext

# ---- shared needle/tripod geometry and one-step OSC command (inlined at build) ----
import math

import numpy as np
from scipy.spatial.transform import Rotation

# Asset constants (task briefing, model geometry), in each body's own frame.
SHAFT_LOCAL = np.array([0.0, -0.02, 0.0])   # geom needle_obj_needle centre (the success point)
HANDLE_LOCAL = np.array([0.0, 0.06, 0.0])   # geom needle_obj_handle centre (the grasp)
TIP_DIR_LOCAL = np.array([0.0, -1.0, 0.0])  # shaft runs from the handle toward -y
SHAFT_HALF_LEN = 0.06
RING_LOCAL = np.array([0.0, 0.0, 0.088])    # mean of tripod_obj_ring_0..19
RING_AXIS_LOCAL = np.array([1.0, 0.0, 0.0])  # ring lies in the body y-z plane
POS_SCALE = 0.05   # output_max per action (m)
ROT_SCALE = 0.5    # output_max per action (rad)
DOWN = np.array([0.0, 0.0, -1.0])


def _vec(d):
    return np.array([float(d["x"]), float(d["y"]), float(d["z"])])


def _rot(q):
    return Rotation.from_quat([float(q["x"]), float(q["y"]), float(q["z"]), float(q["w"])]).as_matrix()


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def heading(v):
    return math.atan2(float(v[1]), float(v[0]))


def read_scene(ctx):
    """Live privileged poses, all in the robot-base frame the motion targets use."""
    n = ctx.tool("sim.get_object_pose", object_name="needle")["pose"]
    t = ctx.tool("sim.get_object_pose", object_name="tripod")["pose"]
    e = ctx.tool("robot.get_ee_pose")["pose"]
    rn, rt, re = _rot(n["rotation"]), _rot(t["rotation"]), _rot(e["rotation"])
    pn, pt = _vec(n["position"]), _vec(t["position"])
    d = rn @ TIP_DIR_LOCAL
    return {
        "needle_pos": pn, "needle_R": rn,
        "shaft": pn + rn @ SHAFT_LOCAL, "handle": pn + rn @ HANDLE_LOCAL,
        "tip_dir": d / np.linalg.norm(d),
        "tripod_pos": pt, "tripod_R": rt,
        "ring": pt + rt @ RING_LOCAL, "ring_axis": rt @ RING_AXIS_LOCAL,
        "ee_pos": _vec(e["position"]), "ee_R": re, "ee_rotation": dict(e["rotation"]),
    }


def entry_dir(scene, entry_sign):
    """Unit horizontal direction the tip must travel through the ring."""
    a = np.array(scene["ring_axis"], dtype=float)
    a[2] = 0.0
    a /= max(np.linalg.norm(a), 1e-9)
    return float(entry_sign) * a


def tilt_rotvec(ee_R, lean=0.0, at=None):
    """World rotation vector that brings the hand's approach axis to straight down, or,
    with ``lean`` (rad), down and tipped away from the arm's column at point ``at`` --
    which brings the wrist back toward the column when the hand is near full reach."""
    z = ee_R[:, 2]
    want = DOWN
    if lean and at is not None:
        out = np.array([float(at[0]), float(at[1]), 0.0])
        out /= max(np.linalg.norm(out), 1e-9)
        want = math.cos(lean) * DOWN + math.sin(lean) * out
    axis = np.cross(z, want)
    s, c = np.linalg.norm(axis), float(np.dot(z, want))
    if s < 1e-9:
        return np.zeros(3)
    return axis / s * math.atan2(s, c)


def command(ctx, dpos, rotvec, grip):
    """One control tick: world-frame translation (m) and rotation vector (rad)."""
    p = np.asarray(dpos, dtype=float) / POS_SCALE
    r = np.asarray(rotvec, dtype=float) / ROT_SCALE
    p = p / max(1.0, float(np.max(np.abs(p))))
    r = r / max(1.0, float(np.max(np.abs(r))))
    action = [float(x) for x in p] + [float(x) for x in r] + [float(grip)]
    ctx.tool("sim.apply_policy_action", action=action)


def clip_norm(v, vmax):
    n = float(np.linalg.norm(v))
    return v if n <= vmax else v * (vmax / n)


def joint7(ctx):
    js = ctx.tool("robot.get_joint_state")
    for j in js.get("joints", []):
        if str(j.get("name")) == "robot0_joint7":
            return float(j["position"])
    return float("nan")
# ---- end shared ----


log = logging.getLogger(__name__)


class Output(TypedDict):
    ring_centre: dict
    ring_axis: dict
    shaft_to_ring_m: float


def run(ctx: NodeContext) -> Output:
    sc = read_scene(ctx)
    r, a = sc["ring"], sc["ring_axis"]
    out = {
        "ring_centre": {"x": float(r[0]), "y": float(r[1]), "z": float(r[2])},
        "ring_axis": {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])},
        "shaft_to_ring_m": float(np.linalg.norm(r - sc["shaft"])),
    }
    log.info("ring", extra={"data": out})
    return out
