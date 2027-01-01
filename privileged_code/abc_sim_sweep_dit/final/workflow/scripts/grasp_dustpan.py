"""Grasp the dustpan handle in the canonical right-hand lock frame and park it clear of the table."""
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
    route: str
    status: str


def _attempt_dustpan_lock(
    ctx: NodeContext,
    home_right: np.ndarray,
    dp_scale: float,
    z_dp_rest: float,
    attempt: int = 0,
) -> tuple[bool, str]:
    dp0, Rd0 = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
    t_off = np.array([0.0, 0.0032 * dp_scale, -0.0900 * dp_scale])

    # Fast path: direct canonical handle lock
    R_direct = Rd0 @ sl.R_REL_DP_OFF
    p_direct = dp0 + Rd0 @ t_off
    ok1, q1 = sl.ik(ctx, 1, p_direct - 0.10 * R_direct[:, 2], R_direct, home_right)
    ok2, q2 = sl.ik(ctx, 1, p_direct, R_direct, q1) if ok1 else (False, None)
    ok3, q3 = sl.ik(ctx, 1, p_direct + 0.16 * sl.UP, R_direct, q2) if ok2 else (False, None)
    if ok3:
        sl.move_q(ctx, 1, q1, 1.0, min_steps=8)
        sl.exec_linear(ctx, 1, p_direct, R_direct, 1.0, speed=0.22, seed_q=q1)
        sl.hold(ctx, 1, 0.0, n=18)
        sl.move_q(ctx, 1, q3, 0.0, min_steps=8)
        dp_h, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        if dp_h[2] > 0.85:
            return True, "dp:direct"

    # General path: pick handle, place aligned on open table area, then take canonical handle lock
    picked = False
    dp_h, Rd_h = dp0, Rd0
    dz_seq = [(-0.006, "shaft"), (-0.012, "shaft"), (-0.018, "tip"), (-0.024, "tip"), (0.000, "shaft")] if attempt > 0 else [(-0.009, "tip"), (-0.015, "tip"), (-0.006, "shaft"), (-0.003, "tip"), (-0.021, "tip")]
    for dz_try, mode in dz_seq:
        df = ctx.tool("sim.get_feature", entity="dustpan", feature="dustpan_handle_grip")["feature"]
        dg_p, _ = sl.pose_pr(df)
        dp0, Rd0 = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        p_bin, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
        v_rad = sl.unit([dg_p[0] - 0.25, dg_p[1] + 0.31, 0.0])
        to_bin = sl.unit([p_bin[0] - dg_p[0], p_bin[1] - dg_p[1], 0.0])
        chosen = None
        for tilt in ((0.05, 0.18, 0.32, 0.48, 0.65) if dg_p[0] > 0.71 else (0.18, 0.35, 0.50, 0.65, 0.05)):
            z_dir = np.array([math.sin(tilt) * v_rad[0], math.sin(tilt) * v_rad[1], -math.cos(tilt)])

            def sc(s: float) -> float:
                Rc_ = sl.ortho_frame(s * Rd0[:, 0], z_dir)
                return float(np.dot(Rc_[:, 1], to_bin)) * 2.0 + float(np.dot(Rc_[:, 1], Rd0[:, 2])) * 0.5

            for sgn in sorted((-1.0, 1.0), key=sc):
                Rc = sl.ortho_frame(sgn * Rd0[:, 0], z_dir)
                p_base = (dp0 + Rd0 @ np.array([0.0, 0.008 * dp_scale, -0.092 * dp_scale])) if mode == "shaft" else dg_p
                p_g = np.array([p_base[0], p_base[1], max(0.760, p_base[2] + dz_try)])
                p_hi = np.array([p_g[0], p_g[1], 0.995 if float(np.linalg.norm(dp0[:2] - p_bin[:2])) < 0.27 else 0.96])
                ok_a, q_a = sl.ik(ctx, 1, p_hi, Rc, home_right)
                if not ok_a:
                    continue
                ok_b, q_b = sl.ik(ctx, 1, p_g, Rc, q_a)
                if ok_b:
                    chosen = (Rc, p_hi, p_g, q_a, q_b)
                    break
            if chosen:
                break
        if chosen is None:
            continue
        Rc, _p_hi, p_g, q_a, _q_b = chosen
        sl.move_q(ctx, 1, q_a, 1.0, min_steps=8)
        sl.exec_linear(ctx, 1, p_g, Rc, 1.0, speed=0.20, min_steps=9, settle=3, seed_q=q_a)
        sl.hold(ctx, 1, 0.0, n=15)
        sl.move_q(ctx, 1, q_a, 0.0, min_steps=8)
        dp_h, Rd_h = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        if dp_h[2] > 0.85:
            picked = True
            break
    if not picked:
        return False, f"dp:pick_drop(z={dp_h[2]:.2f})"

    pR_h, RR_h = sl.pose_pr(ctx.tool("robot.get_ee_pose", arm_id=1))
    R_rel0 = Rd_h.T @ RR_h
    t_rel0 = Rd_h.T @ (pR_h - dp_h)
    rem, _ = sl.active_remaining_scraps(ctx)
    scraps_xy = [sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))[0][:2] for s in rem]
    bin_xy = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))[0][:2]
    placed = False
    for min_sd in (0.11, 0.05, 0.0):
        for yaw_al in (0, 20, -20, 40, -40, 60):
            u_al = np.array([math.cos(math.radians(yaw_al)), math.sin(math.radians(yaw_al)), 0.0])
            R_al = sl.dustpan_frame(u_al, 0.0)
            for px in (0.50, 0.46, 0.55, 0.42, 0.60):
                for py in (-0.32, -0.27, -0.37, -0.20, -0.42):
                    if float(np.linalg.norm(np.array([px, py]) - bin_xy)) < 0.23:
                        continue
                    if min_sd > 0 and any(float(np.linalg.norm(np.array([px, py]) - sxy)) < min_sd for sxy in scraps_xy):
                        continue
                    p_al = np.array([px, py, z_dp_rest + 0.004])
                    ok_p1, q_p1 = sl.ik(ctx, 1, p_al + 0.15 * sl.UP + R_al @ t_rel0, R_al @ R_rel0, home_right)
                    ok_p2, q_p2 = sl.ik(ctx, 1, p_al + R_al @ t_rel0, R_al @ R_rel0, q_p1) if ok_p1 else (False, None)
                    if ok_p2:
                        sl.move_q(ctx, 1, q_p1, 0.0, min_steps=8)
                        sl.move_q(ctx, 1, q_p2, 0.0, min_steps=8, settle=3)
                        sl.hold(ctx, 1, 1.0, n=7)
                        sl.move_q(ctx, 1, q_p1, 1.0, min_steps=7)
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
        if placed:
            break
    if not placed:
        return False, "dp:stage_place_ik"

    dp_u = dp_h
    for dy_try, dz_try in ((0.0, 0.0), (-0.006, 0.0), (+0.006, 0.0), (-0.012, -0.004), (0.0, +0.005)):
        dp2, Rd2 = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        dp_u = dp2
        R_g2 = Rd2 @ sl.R_REL_DP_OFF
        p_g2 = dp2 + Rd2 @ (t_off + np.array([0.0, dy_try, dz_try]))
        ok1, q1 = sl.ik(ctx, 1, p_g2 - 0.10 * R_g2[:, 2], R_g2, home_right)
        if not ok1:
            ok1, q1 = sl.ik(ctx, 1, p_g2 - 0.08 * R_g2[:, 2], R_g2)
        ok2, q2 = sl.ik(ctx, 1, p_g2, R_g2, q1) if ok1 else (False, None)
        ok3, q3 = sl.ik(ctx, 1, p_g2 + 0.18 * sl.UP, R_g2, q2) if ok2 else (False, None)
        if not ok3:
            continue
        sl.move_q(ctx, 1, q1, 1.0, min_steps=8)
        sl.exec_linear(ctx, 1, p_g2, R_g2, 1.0, speed=0.22, seed_q=q1)
        sl.hold(ctx, 1, 0.0, n=18)
        sl.move_q(ctx, 1, q3, 0.0, min_steps=8)
        dp_u, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        if dp_u[2] > 0.85:
            return True, "dp:ok"
    return False, f"dp:lock_drop(z={dp_u[2]:.2f})"


def run(ctx: NodeContext, dp_scale: float, z_dp_rest: float) -> Output:
    home_q = sl.get_home_q(ctx)
    ok, msg = False, "dp:init"
    for attempt in range(3):
        if attempt > 0:
            sl.hold(ctx, 1, 1.0, n=6)
            sl.move_q(ctx, 1, home_q[1], 1.0, min_steps=9, settle=5)
        ok, msg = _attempt_dustpan_lock(ctx, home_q[1], float(dp_scale), float(z_dp_rest), attempt=attempt)
        if ok:
            break
    return {"route": "ok" if ok else "failed", "status": msg}
