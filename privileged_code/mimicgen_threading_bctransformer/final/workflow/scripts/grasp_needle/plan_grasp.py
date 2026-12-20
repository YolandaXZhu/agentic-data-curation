"""Plan the handle grasp and the threading side from privileged poses.

Specializes grasping-direct-ik's compute_grasp/refine_grasp/compute_align for
this task: the target is the needle's handle (a 40 mm cube at needle-local
[0, 0.06, 0]); the jaws close across the needle's long axis; and, because the
grasp heading (two choices, 180 degrees apart) and the side of the ring the
needle enters from (two choices) together decide how far the wrist must turn,
all four combinations are scored here so joint7 never runs into its stop and
the hand ends on the side of the ring nearer the robot.

Returns the TCP grasp pose (connector TCP sits 0.107 m above
the grip site along the hand axis), the handle box compute_align_pose hovers
above, and the plan carried to later subgraphs.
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

TCP_ABOVE_GRIP = 0.107   # briefing: tcp = raw_eef + R @ [0, 0, -0.107], hand pointing down
GRIP_ABOVE_HANDLE = 0.004  # pads centre ~4 mm behind the grip site; fingertips stay off the table
GRIP_LOCAL_Y = 0.052     # on the handle (y 0.04..0.08), pads kept off its shaft-side face
J7_LIMIT = 2.897
# joint7 model residual over 200 seeds: at the grasp sd 0.06 / max 0.19 rad, at the
# end of the insert sd 0.09 / max 0.28 rad -- so the margins differ.
J7_MARGIN_GRASP = 0.18
J7_MARGIN_FINAL = 0.30
REACH_FREE = 0.55        # hand radius from the arm column below which reach costs nothing
REACH_KNEE = 0.68        # past this the elbow straightens out; failures began at 0.71
LEAN_FROM = 0.70         # beyond this reach the hand leans outward (wrist back toward the column)
LEAN_MAX = 0.25          # rad; a 10 mm shaft leaning 0.25 rad still clears the 16 mm opening


class Output(TypedDict):
    grasp_pose: dict
    handle_obb: dict
    entry_sign: float
    grasp_turn: float
    needle_turn: float
    hand_lean: float
    plan: dict


def run(
    ctx: NodeContext,
    grip_above_handle: float = GRIP_ABOVE_HANDLE,
    grip_local_y: float = GRIP_LOCAL_Y,
    standoff: float = 0.02,
) -> Output:
    sc = read_scene(ctx)
    j7 = joint7(ctx)
    yaw_n = heading(sc["needle_R"][:, 0])      # needle body x: the direction the jaws close along
    psi0 = heading(sc["ee_R"][:, 1])           # TCP y is the hand's closing axis
    az0 = heading(sc["ee_pos"])                # joint1 follows the hand's azimuth about the column
    tip0 = heading(sc["tip_dir"])
    a_h = heading(entry_dir(sc, 1.0))
    ring = sc["ring"]
    grip = sc["needle_pos"] + sc["needle_R"] @ np.array([0.0, grip_local_y, 0.0])
    grip_to_shaft = grip_local_y - float(SHAFT_LOCAL[1])
    az_grasp = heading(grip)

    # Hand pointing down, joint7 ~ j7_now - (hand yaw turn) + (azimuth swing of joint1).
    # Turns are kept unwrapped (windings k) so a long way round is allowed when the
    # short way would run joint7 into its stop.
    options = []
    for windings in ((0,), (-1, 0, 1)):
        if options:
            break
        for s in (1.0, -1.0):
            d_s = entry_dir(sc, s)
            hand_final = ring - d_s * grip_to_shaft
            hand_pre = ring - d_s * (SHAFT_HALF_LEN + standoff + grip_to_shaft)
            rad_final = float(math.hypot(hand_final[0], hand_final[1]))
            rad_pre = float(math.hypot(hand_pre[0], hand_pre[1]))
            az_final = heading(hand_final)
            for g in (yaw_n, yaw_n + math.pi):
                for k1 in windings:
                    r1 = wrap(g - psi0) + 2.0 * math.pi * k1
                    for k2 in windings:
                        dlt = wrap((a_h if s > 0 else a_h + math.pi) - tip0) + 2.0 * math.pi * k2
                        j7_grasp = j7 - r1 + (az_grasp - az0)
                        j7_final = j7 - r1 - dlt + (az_final - az0)
                        if abs(j7_grasp) > J7_LIMIT - J7_MARGIN_GRASP or abs(j7_final) > J7_LIMIT - J7_MARGIN_FINAL:
                            continue
                        worst = max(abs(j7_grasp), abs(j7_final))
                        reach = max(rad_final, rad_pre - 0.05)
                        cost = (10.0 * max(0.0, reach - REACH_FREE) + 60.0 * max(0.0, reach - REACH_KNEE)
                                + 1.0 * (abs(r1) + abs(dlt)) + 2.0 * max(0.0, worst - 2.2))
                        options.append({
                            "close_heading": wrap(g), "entry_sign": s, "grasp_turn": r1, "needle_turn": dlt,
                            "reach": reach,
                            "j7_grasp": j7_grasp, "j7_final": j7_final, "hand_radius_final": rad_final,
                            "hand_radius_pre": rad_pre, "cost": cost,
                        })
    if not options:
        raise RuntimeError(f"no grasp/entry combination keeps joint7 off its stop: j7={j7:.2f}")
    best = min(options, key=lambda o: o["cost"])
    best["hand_lean"] = LEAN_MAX * float(np.clip((best["reach"] - LEAN_FROM) / 0.06, 0.0, 1.0))

    frame = ctx.tool(
        "robot.grasp_frame",
        approach={"x": 0.0, "y": 0.0, "z": -1.0},
        close_heading_deg=math.degrees(best["close_heading"]),
    )
    z = float(sc["handle"][2]) + grip_above_handle + TCP_ABOVE_GRIP
    rot = dict(frame["rotation"])
    grasp_pose = {"position": {"x": float(grip[0]), "y": float(grip[1]), "z": z}, "rotation": rot}
    h = sc["handle"]
    q = Rotation.from_matrix(sc["needle_R"]).as_quat()
    handle_obb = {
        "center": {"x": float(h[0]), "y": float(h[1]), "z": float(h[2])},
        "extent": {"x": 0.02, "y": 0.02, "z": 0.02},
        "orientation": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])},
    }
    plan = {"j7_now": j7, "psi0": psi0, "az0": az0, "needle_yaw": yaw_n, "tip_heading": tip0,
            "ring_axis_heading": a_h, "best": best, "n_feasible": len(options)}
    log.info("grasp_plan", extra={"data": plan})
    return {
        "grasp_pose": grasp_pose,
        "handle_obb": handle_obb,
        "entry_sign": float(best["entry_sign"]),
        "grasp_turn": float(best["grasp_turn"]),
        "needle_turn": float(best["needle_turn"]),
        "hand_lean": float(best["hand_lean"]),
        "plan": plan,
    }
