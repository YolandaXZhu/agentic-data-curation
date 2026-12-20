"""Reach grasping-direct-ik's pre-rotated hover with a closed-loop OSC servo.

The skill's rotate_align is a robot.go_to_pose to ``align_pose``. On this task
that servo stalled (25 non-improving ticks) on the seeds that need a large
wrist turn, because position and orientation share one OSC solve. Here the
same target is approached tick by tick from the measured TCP pose, the turn
rate is capped so translation is never starved, and the leg ends only when
both errors are inside tolerance -- or raises with the residual it measured.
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
    steps: int
    pos_err_m: float
    rot_err_rad: float
    j7: float


def run(
    ctx: NodeContext,
    pose: dict,
    turn: float = 0.0,
    pos_tol: float = 0.006,
    rot_tol: float = 0.03,
    gain: float = 2.0,
    vmax: float = 0.05,
    rot_gain: float = 1.5,
    max_rot: float = 0.4,
    max_steps: int = 90,
) -> Output:
    want_p = _vec(pose["position"])
    want_R = _rot(pose["rotation"])
    e = ctx.tool("robot.get_ee_pose")["pose"]
    psi = heading(_rot(e["rotation"])[:, 1])   # closing-axis heading, unwrapped below
    psi_goal = psi + float(turn)
    pos_err = rot_err = float("nan")
    steps = 0
    calm = 0
    for steps in range(1, max_steps + 1):
        e = ctx.tool("robot.get_ee_pose")["pose"]
        cur_R = _rot(e["rotation"])
        psi += wrap(heading(cur_R[:, 1]) - psi)
        err = want_p - _vec(e["position"])
        rotvec = Rotation.from_matrix(want_R @ cur_R.T).as_rotvec()
        pos_err, rot_err = float(np.linalg.norm(err)), float(np.linalg.norm(rotvec))
        if abs(psi_goal - psi) > 0.5:
            # Still far round a planned (possibly > 180 deg) turn: yaw the planned way
            # about world z and keep the hand pointing down, rather than the short way.
            rotvec = tilt_rotvec(cur_R) + np.array([0.0, 0.0, float(np.clip(psi_goal - psi, -max_rot, max_rot))])
        if pos_err < pos_tol and rot_err < rot_tol:
            calm += 1
            if calm >= 2:
                break
        else:
            calm = 0
        command(ctx, clip_norm(gain * err, vmax), clip_norm(rot_gain * rotvec, max_rot), -1.0)
    out = {"steps": steps, "pos_err_m": pos_err, "rot_err_rad": rot_err, "j7": joint7(ctx)}
    log.info("hover_align", extra={"data": out})
    if pos_err > 0.02 or rot_err > 0.1:
        raise RuntimeError(f"hover not reached: pos_err={pos_err * 1000:.1f} mm, rot_err={rot_err:.3f} rad")
    return out
