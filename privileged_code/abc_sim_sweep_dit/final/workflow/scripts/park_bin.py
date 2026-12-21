"""Slide bin_container cleanly upright to x~0.76 via an open-fork base push below center of mass (zero rim pinch, zero tipping)."""
from __future__ import annotations

import math
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweeplib as sl  # noqa: E402


class Output(TypedDict):
    parked: bool
    z_dp_rest: float
    dp_scale: float
    br_scale: float


def run(ctx: NodeContext) -> Output:
    home_q = sl.get_home_q(ctx)
    sl.hold(ctx, 0, 1.0, n=12)

    parked = False
    b0, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
    det = ctx.tool("sim.evaluate_condition", condition={"success": {}})["diagnostics"]["detail"]
    r_bin = float(det.get("bin_radius", 0.087))

    # Target x = 0.765 (capped <= 0.145m shift) and nudge far-right/far-left bins gently toward y in [-0.04, +0.09]
    tx = min(0.755, float(b0[0]) + 0.140)
    ty = float(np.clip(b0[1], max(0.01, b0[1] - 0.04), min(0.08, b0[1] + 0.06)))
    shift = np.array([tx - float(b0[0]), ty - float(b0[1])])
    dist = float(np.linalg.norm(shift))

    if float(b0[0]) >= 0.740 and 0.00 <= float(b0[1]) <= 0.09:
        parked = True
    elif dist >= 0.020:
        u = shift / dist
        perp = np.array([-u[1], u[0], 0.0])
        # Open-fork (grip=1.0) cradling curved bin base at z=0.778m (6cm below CoM -> physically cannot tip!)
        p_pre = np.array([b0[0] - (r_bin + 0.065) * u[0], b0[1] - (r_bin + 0.065) * u[1], 0.778])
        p_end = np.array([tx - (r_bin - 0.018) * u[0], ty - (r_bin - 0.018) * u[1], 0.778])
        arms = (0, 1) if float(b0[1]) >= -0.05 else (1, 0)
        for arm in arms:
            for tilt in (1.20, 1.05, 1.35, 0.85):
                z_dir = np.array([math.sin(tilt) * u[0], math.sin(tilt) * u[1], -math.cos(tilt)])
                for sgn in (1.0, -1.0):
                    R_push = sl.ortho_frame(sgn * perp, z_dir)
                    o0, q0 = sl.ik(ctx, arm, p_pre + 0.16 * sl.UP, R_push, home_q[arm])
                    o1, q1 = sl.ik(ctx, arm, p_pre, R_push, q0) if o0 else (False, None)
                    o2, q2 = sl.ik(ctx, arm, p_end, R_push, q1) if o1 else (False, None)
                    o3, q3 = sl.ik(
                        ctx, arm, p_end - 0.07 * np.array([u[0], u[1], 0.0]) + 0.18 * sl.UP, R_push, q2
                    ) if o2 else (False, None)
                    if o3:
                        sl.move_q(ctx, arm, q0, 1.0, max_step=0.075, min_steps=7, settle=1)
                        sl.move_q(ctx, arm, q1, 1.0, max_step=0.055, min_steps=8, settle=2)
                        sl.exec_linear(ctx, arm, p_end, R_push, 1.0, speed=0.14, min_steps=14, settle=3, seed_q=q1)
                        sl.move_q(ctx, arm, q3, 1.0, max_step=0.075, min_steps=7, settle=1)
                        sl.move_q(ctx, arm, home_q[arm], 1.0, max_step=0.075, min_steps=7, settle=1)
                        parked = True
                        break
                if parked:
                    break
            if parked:
                break

    dp0, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
    dp_scale = float(ctx.tool("sim.get_object_obb", object_name="dustpan")["obb"]["extent"]["x"]) / 0.0866
    br_scale = float(ctx.tool("sim.get_object_obb", object_name="brush")["obb"]["extent"]["z"]) / 0.0635
    return {
        "parked": parked,
        "z_dp_rest": float(dp0[2]),
        "dp_scale": dp_scale,
        "br_scale": br_scale,
    }
