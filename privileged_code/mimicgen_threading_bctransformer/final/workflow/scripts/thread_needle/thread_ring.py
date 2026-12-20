"""Thread the held needle's shaft centre onto the ring centre.

placing-held-feature's composition, specialized and run closed-loop: the
feature is the shaft centre (needle-local [0, -0.02, 0], the point the native
predicate measures), the target is the ring centre (tripod-local
[0, 0, 0.088]), and both are re-read every tick. The error is split along the
needle's own live axis: the lateral part is servoed out first and continuously
(the ring opening leaves ~3 mm of clearance around the 10 mm shaft), and the
axial part is advanced only while the lateral part is small. Moving along the
needle's own axis rather than the ring's keeps a slightly pitched needle on
its line through the opening. Heading follows the live ring axis, so a tripod
nudged by contact is re-tracked.

An axial stall (the tip on the ring rim, or the tripod pushed) withdraws the
needle along its axis to the pre-insertion standoff, re-centres, and tries
again, at most ``attempts`` times; the node raises with the measured residual
when every attempt stalls, so the subgraph's ``on_error`` carries it.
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
    route: str
    steps: int
    attempts: int
    tries: list
    tripod_shift_m: float
    j7: float


def _succeeded(ctx) -> bool:
    flag = ctx.tool("sim.check_success").get("task_completed")
    return bool(flag) and str(flag) != "False"


def _leg(ctx, leg, entry_sign, standoff, lat_gain, lat_gate, axial_delta, rot_gain, max_rot,
         max_steps, stall_window, stall_m, lean):
    """One insert or backoff leg; returns (finished_ok, steps, residuals)."""
    sc = read_scene(ctx)
    theta_prev = heading(sc["tip_dir"])
    history = []
    dist = lat_n = ax = float("nan")
    ok = False
    steps = 0
    for steps in range(1, max_steps + 1):
        sc = read_scene(ctx)
        d = sc["tip_dir"]
        target = sc["ring"] if leg == "insert" else sc["ring"] - d * (SHAFT_HALF_LEN + standoff)
        e = target - sc["shaft"]
        ax = float(np.dot(e, d))
        lat = e - ax * d
        lat_n, dist = float(np.linalg.norm(lat)), float(np.linalg.norm(e))
        if leg == "insert" and _succeeded(ctx):
            ok = True
            break
        if leg == "backoff" and dist < 0.004:
            ok = True
            break
        history.append(ax)
        if leg == "insert" and len(history) > stall_window and ax > 0.01:
            if history[-stall_window - 1] - ax < stall_m:
                break  # tip is against the ring
        if leg == "insert":
            # Advance only while centred on the axis line.
            # The gate is tight only once the tip is within a ring-thickness of the ring
            # plane; further out the shaft cannot touch the rim, and advancing brings
            # an arm near the end of its reach back to where it can correct.
            tip_gap = ax - SHAFT_HALF_LEN
            gate = lat_gate if tip_gap < 0.012 else 3.0 * lat_gate
            ramp = float(np.clip(1.0 - (lat_n - gate) / gate, 0.0, 1.0))
            step_ax = float(np.clip(ax, -axial_delta, axial_delta)) * ramp
        else:
            step_ax = float(np.clip(2.0 * ax, -0.03, 0.03))
        theta = theta_prev + wrap(heading(d) - theta_prev)
        theta_prev = theta
        yaw = wrap(heading(entry_dir(sc, entry_sign)) - theta)
        rot = tilt_rotvec(sc["ee_R"], lean, sc["handle"])
        rot = rot + np.array([0.0, 0.0, float(np.clip(rot_gain * yaw, -max_rot, max_rot))])
        command(ctx, clip_norm(lat_gain * lat, 0.02) + step_ax * d, rot, 1.0)
    if leg == "backoff":
        ok = ok or dist < 0.01
    return ok, steps, {"distance_m": dist, "lateral_m": lat_n, "axial_m": ax}


def run(
    ctx: NodeContext,
    entry_sign: float,
    standoff: float = 0.02,
    lat_gain: float = 1.5,
    lat_gate: float = 0.002,
    axial_delta: float = 0.012,
    rot_gain: float = 1.5,
    max_rot: float = 0.2,
    max_steps: int = 60,
    backoff_steps: int = 25,
    attempts: int = 3,
    stall_window: int = 12,
    stall_m: float = 0.002,
    hand_lean: float = 0.0,
) -> Output:
    # A leaning shaft spans more of the opening, so the near-ring gate tightens with it.
    lat_gate = lat_gate * (1.0 - 1.8 * float(hand_lean))
    tripod0 = read_scene(ctx)["tripod_pos"].copy()
    total = 0
    tries = []
    threaded = False
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            _, n, res = _leg(ctx, "backoff", entry_sign, standoff, lat_gain, lat_gate, axial_delta,
                             rot_gain, max_rot, backoff_steps, stall_window, stall_m, hand_lean)
            total += n
            tries.append({"backoff": res, "steps": n})
        threaded, n, res = _leg(ctx, "insert", entry_sign, standoff, lat_gain, lat_gate, axial_delta,
                                rot_gain, max_rot, max_steps, stall_window, stall_m, hand_lean)
        total += n
        tries.append({"insert": res, "steps": n, "threaded": threaded})
        if threaded:
            break
    shift = float(np.linalg.norm(read_scene(ctx)["tripod_pos"] - tripod0))
    out = {"route": "threaded" if threaded else "blocked", "steps": total, "attempts": len(
        [t for t in tries if "insert" in t]), "tries": tries, "tripod_shift_m": shift, "j7": joint7(ctx)}
    log.info("thread", extra={"data": out})
    if not threaded:
        last = tries[-1]["insert"]
        raise RuntimeError(
            f"not threaded after {out['attempts']} attempts: shaft-ring {last['distance_m'] * 1000:.1f} mm "
            f"(lateral {last['lateral_m'] * 1000:.1f}, axial {last['axial_m'] * 1000:.1f}), "
            f"tripod moved {shift * 1000:.1f} mm"
        )
    return out
