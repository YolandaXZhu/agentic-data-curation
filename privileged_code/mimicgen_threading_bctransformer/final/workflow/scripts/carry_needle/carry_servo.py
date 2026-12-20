"""Closed-loop carry of the held needle, one leg per graph node.

The OSC controller re-anchors its goal to the measured pose every tick, so a
leg is a loop of small world-frame deltas computed from the needle's live pose:
nothing is planned from where the needle was at the pick, and slip in the jaws
is corrected as it happens. The controlled point is the needle's shaft centre
(the point the success test measures); the controlled heading is the needle's
tip direction; the hand's approach axis is held straight down.

Legs (``leg`` input):
- ``lift``: raise the shaft centre straight up to the carry height, heading held.
- ``transit``: carry height, above the pre-insertion point on the chosen side of
  the ring, turning the needle by the planned (unwrapped) amount on the way.
- ``preinsert``: down onto the ring's axis line, tip ``standoff`` short of the
  ring centre, aligned with the live needle axis.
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
    yaw_err_rad: float
    converged: bool
    needle_lift_m: float
    j7: float


def run(
    ctx: NodeContext,
    leg: str,
    entry_sign: float,
    needle_turn: float = 0.0,
    hand_lean: float = 0.0,
    carry_above_ring: float = 0.05,
    standoff: float = 0.02,
    pos_tol: float = 0.01,
    yaw_tol: float = 0.05,
    gain: float = 2.0,
    vmax: float = 0.05,
    rot_gain: float = 1.5,
    max_rot: float = 0.35,
    max_steps: int = 60,
    min_lift: float = 0.04,
) -> Output:
    sc = read_scene(ctx)
    theta = heading(sc["tip_dir"])
    if leg == "lift":
        theta_goal = theta
    elif leg == "transit":
        # The turn was chosen at plan time to keep joint7 off its stop; keep its
        # winding, re-measured against where the needle points now.
        want = heading(entry_dir(sc, entry_sign))
        theta_goal = theta + wrap(want - theta)
        while abs(theta_goal - theta - needle_turn) > math.pi:
            theta_goal += math.copysign(2.0 * math.pi, needle_turn - (theta_goal - theta))
    elif leg == "preinsert":
        theta_goal = theta + wrap(heading(entry_dir(sc, entry_sign)) - theta)
    else:
        raise ValueError(f"unknown leg {leg!r}")
    start_shaft = sc["shaft"].copy()
    theta_prev = theta
    pos_err = yaw_err = float("nan")
    converged = False
    steps = 0
    calm = 0
    for steps in range(1, max_steps + 1):
        sc = read_scene(ctx)
        theta = theta_prev + wrap(heading(sc["tip_dir"]) - theta_prev)
        theta_prev = theta
        d_star = entry_dir(sc, entry_sign)
        if leg == "lift":
            target = start_shaft.copy()
            target[2] = float(sc["ring"][2]) + carry_above_ring
        elif leg == "transit":
            target = sc["ring"] - d_star * (SHAFT_HALF_LEN + standoff)
            target[2] = float(sc["ring"][2]) + carry_above_ring
            # fixed unwrapped goal; near the end, follow the live ring axis exactly
            if abs(theta_goal - theta) < 0.3:
                theta_goal = theta + wrap(heading(d_star) - theta)
        else:  # preinsert
            target = sc["ring"] - sc["tip_dir"] * (SHAFT_HALF_LEN + standoff)
            theta_goal = theta + wrap(heading(d_star) - theta)
        err = target - sc["shaft"]
        yaw = theta_goal - theta
        pos_err, yaw_err = float(np.linalg.norm(err)), float(abs(yaw))
        if pos_err < pos_tol and yaw_err < yaw_tol:
            calm += 1
            if calm >= 2:
                converged = True
                break
        else:
            calm = 0
        lean = 0.0 if leg == "lift" else hand_lean
        rot = tilt_rotvec(sc["ee_R"], lean, sc["handle"])
        rot = rot + np.array([0.0, 0.0, float(np.clip(rot_gain * yaw, -max_rot, max_rot))])
        command(ctx, clip_norm(gain * err, vmax), rot, 1.0)
    sc = read_scene(ctx)
    lift = float(sc["shaft"][2]) - float(start_shaft[2])
    out = {
        "steps": steps, "pos_err_m": pos_err, "yaw_err_rad": yaw_err,
        "converged": converged, "needle_lift_m": lift, "j7": joint7(ctx),
    }
    log.info(f"carry_{leg}", extra={"data": out})
    if leg == "lift":
        rise = float(sc["shaft"][2]) - float(start_shaft[2])
        if rise < min_lift:
            raise RuntimeError(f"needle not held: shaft rose only {rise * 1000:.1f} mm during lift")
    if leg == "transit" and not converged and pos_err > 0.03:
        raise RuntimeError(f"transit did not arrive: pos_err={pos_err * 1000:.1f} mm, yaw_err={yaw_err:.3f} rad")
    return out
