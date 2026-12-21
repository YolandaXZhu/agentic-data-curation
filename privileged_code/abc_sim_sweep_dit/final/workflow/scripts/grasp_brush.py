"""Pick up the brush and regrasp its neck in the left gripper via a bimanual handover."""
from __future__ import annotations

import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweeplib as sl  # noqa: E402


class Output(TypedDict):
    route: str
    status: str


def _attempt_neck_lock(ctx: NodeContext, home_q: list[np.ndarray], br_scale: float, attempt: int = 0) -> tuple[bool, str]:
    bf = ctx.tool("sim.get_feature", entity="brush", feature="brush_handle_grip")["feature"]
    bg_p, _ = sl.pose_pr(bf)
    bp0, Rb0 = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="brush"))

    pick_sol = None
    for zf in (0.0, 180.0):
        R_try = Rb0 @ sl.R_REL_BR_DIRECT @ Rotation.from_euler("z", zf, degrees=True).as_matrix()
        dz_seq = (-0.005, -0.010, 0.001) if attempt > 0 else (0.001, -0.005, -0.010)
        for dz_b in dz_seq:
            p_h = (bp0 + Rb0 @ np.array([0.0, -0.080 * br_scale, 0.0])) if attempt > 0 else bg_p
            p_try = np.array([p_h[0], p_h[1], max(0.763 if attempt == 0 else 0.760, p_h[2] + dz_b)])
            o1, q1_ = sl.ik(ctx, 0, p_try + 0.10 * sl.UP, R_try, home_q[0])
            if not o1:
                o1, q1_ = sl.ik(ctx, 0, p_try + 0.10 * sl.UP, R_try)
            o2, q2_ = sl.ik(ctx, 0, p_try, R_try, q1_) if o1 else (False, None)
            o3, q3_ = sl.ik(ctx, 0, p_try + 0.14 * sl.UP, R_try, q2_) if o2 else (False, None)
            if o3:
                pick_sol = (p_try, R_try, q1_, q2_, q3_)
                break
        if pick_sol:
            break
    if pick_sol is None:
        for zf in (0.0, 180.0):
            for ty in (18.0, -18.0, 34.0, -34.0):
                R_try = Rb0 @ sl.R_REL_BR_DIRECT @ Rotation.from_euler("yz", [ty, zf], degrees=True).as_matrix()
                p_try = np.array([bg_p[0], bg_p[1], max(0.761, bg_p[2] - 0.003)])
                o1, q1_ = sl.ik(ctx, 0, p_try + 0.10 * sl.UP, R_try)
                o2, q2_ = sl.ik(ctx, 0, p_try, R_try, q1_) if o1 else (False, None)
                o3, q3_ = sl.ik(ctx, 0, p_try + 0.14 * sl.UP, R_try, q2_) if o2 else (False, None)
                if o3:
                    pick_sol = (p_try, R_try, q1_, q2_, q3_)
                    break
            if pick_sol:
                break
    if pick_sol is None:
        for sgn in (1.0, -1.0):
            R_td = sl.ortho_frame(sgn * Rb0[:, 0], -sl.UP)
            p_try = np.array([bg_p[0], bg_p[1], max(0.761, bg_p[2] - 0.004)])
            o1, q1_ = sl.ik(ctx, 0, p_try + 0.11 * sl.UP, R_td)
            o2, q2_ = sl.ik(ctx, 0, p_try, R_td, q1_) if o1 else (False, None)
            o3, q3_ = sl.ik(ctx, 0, p_try + 0.14 * sl.UP, R_td, q2_) if o2 else (False, None)
            if o3:
                pick_sol = (p_try, R_td, q1_, q2_, q3_)
                break
    if pick_sol is None:
        return False, "br:pick_ik"

    p_bg, R_pick, q1, _q2, q3 = pick_sol
    sl.move_q(ctx, 0, q1, 1.0, min_steps=8)
    sl.exec_linear(ctx, 0, p_bg, R_pick, 1.0, speed=0.17, min_steps=10, settle=4, seed_q=q1)
    sl.hold(ctx, 0, 0.0, n=16)
    sl.move_q(ctx, 0, q3, 0.0, min_steps=8)

    bp_h, Rb_h = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="brush"))
    if bp_h[2] < 0.84:
        return False, "br:pick_drop"
    pL_h, RL_h = sl.pose_pr(ctx.tool("robot.get_ee_pose", arm_id=0))
    R_rel0 = Rb_h.T @ RL_h
    t_rel0 = Rb_h.T @ (pL_h - bp_h)

    chosen = None
    for Rp in ((sl.R_PRES_500B, sl.R_PRES_500) if attempt == 1 else (sl.R_PRES_500, sl.R_PRES_500B)):
        for p_pres in (
            np.array([0.44, 0.00, 1.00]),
            np.array([0.46, 0.01, 0.99]),
            np.array([0.46, -0.01, 1.01]),
            np.array([0.42, -0.02, 1.01]),
            np.array([0.48, 0.01, 0.99]),
        ):
            okL, qL = sl.ik(ctx, 0, p_pres + Rp @ t_rel0, Rp @ R_rel0, home_q[0])
            if not okL:
                continue
            p_r = p_pres + Rp @ np.array([0.0, 0.006 * br_scale, (-0.021 if attempt > 0 else -0.026) * br_scale])
            R_r = Rp @ sl.R_REL_BR_RIGHT
            okR1, qR1 = sl.ik(ctx, 1, p_r - 0.09 * R_r[:, 2], R_r, home_q[1])
            okR2, _qR2 = sl.ik(ctx, 1, p_r, R_r, qR1) if okR1 else (False, None)
            if okR2:
                chosen = (p_pres, Rp, qL)
                break
        if chosen:
            break
    if chosen is None:
        return False, "br:pres_ik"
    _p_pres, _Rp, qL = chosen
    sl.move_q(ctx, 0, qL, 0.0, min_steps=10, settle=3)

    bp_p, Rb_p = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="brush"))
    if bp_p[2] < 0.82:
        return False, "br:pres_drop"
    p_r = bp_p + Rb_p @ np.array([0.0, 0.006 * br_scale, (-0.021 if attempt > 0 else -0.026) * br_scale])
    R_r = Rb_p @ sl.R_REL_BR_RIGHT
    okR1, qR1 = sl.ik(ctx, 1, p_r - 0.09 * R_r[:, 2], R_r, home_q[1])
    okR2, qR2 = sl.ik(ctx, 1, p_r, R_r, qR1) if okR1 else (False, None)
    if not okR2:
        return False, "br:r_ik"
    sl.move_q(ctx, 1, qR1, 1.0, min_steps=8)
    sl.exec_linear(ctx, 1, p_r, R_r, 1.0, speed=0.20, min_steps=9, settle=3, seed_q=qR1)
    sl.hold(ctx, 1, 0.0, n=28)

    # Release left gripper and swing base joint J0 clear to +Y before reorienting
    sl.hold(ctx, 0, 1.0, n=7)
    pL_c, RL_c = sl.pose_pr(ctx.tool("robot.get_ee_pose", arm_id=0))
    ok_b, q_b = sl.ik(ctx, 0, pL_c - 0.09 * RL_c[:, 2], RL_c, qL)
    if ok_b:
        sl.move_q(ctx, 0, q_b, 1.0, min_steps=6)
    q_sw = (q_b if ok_b else qL).copy()
    q_sw[0] += 0.48
    sl.move_q(ctx, 0, q_sw, 1.0, min_steps=7)

    bp_v, Rb_v = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="brush"))
    if bp_v[2] < 0.82:
        return False, "br:r_drop"
    pR_v, RR_v = sl.pose_pr(ctx.tool("robot.get_ee_pose", arm_id=1))
    R_relR = Rb_v.T @ RR_v
    t_relR = Rb_v.T @ (pR_v - bp_v)

    reorient = None
    for yaw_deg in (18, 28, 8, 38, 0, -10, 48, -20, 58, -30, 68, -40):
        R_tgt = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ sl.R_PRES_500
        for p_ctr in (
            np.array([0.45, -0.02, 1.00]),
            np.array([0.46, -0.03, 1.01]),
            np.array([0.44, -0.01, 1.00]),
            np.array([0.42, 0.04, 1.00]),
            np.array([0.43, 0.02, 1.01]),
            np.array([0.47, -0.02, 0.99]),
            np.array([0.46, -0.05, 0.99]),
            np.array([0.48, -0.04, 1.00]),
            np.array([0.45, 0.03, 1.00]),
        ):
            okRm, qRm = sl.ik(ctx, 1, p_ctr + R_tgt @ t_relR, R_tgt @ R_relR, qR2)
            if not okRm:
                continue
            p_l_est = p_ctr + R_tgt @ np.array([0.0, -0.036 * br_scale, -0.002 * br_scale])
            R_l_est = R_tgt @ sl.R_REL_BR_OFF
            okL2, qL2 = sl.ik(ctx, 0, p_l_est, R_l_est, home_q[0])
            if not okL2:
                continue
            okL1, _qL1 = sl.ik(ctx, 0, p_l_est - 0.065 * R_l_est[:, 2], R_l_est, qL2)
            if okL1:
                reorient = qRm
                break
        if reorient is not None:
            break
    if reorient is None and bp_v[2] < 0.94:
        for p_ctr in (
            np.array([0.46, -0.02, 1.02]),
            np.array([0.44, 0.00, 1.00]),
            np.array([0.48, -0.04, 1.00]),
        ):
            okRm, qRm = sl.ik(ctx, 1, p_ctr + Rb_v @ t_relR, Rb_v @ R_relR, qR2)
            if okRm:
                reorient = qRm
                break
    if reorient is not None:
        sl.move_q(ctx, 1, reorient, 0.0, max_step=0.045, min_steps=11, settle=3)

    bp_v, Rb_v = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="brush"))
    if bp_v[2] < 0.82:
        return False, "br:r_shift_drop"

    l_sol = None
    for z_flip in (0.0, 180.0):
        Rz = Rotation.from_euler("z", z_flip, degrees=True).as_matrix()
        for y_try in (-0.036, -0.044, -0.028, -0.052):
            p_l = bp_v + Rb_v @ np.array([0.0, y_try * br_scale, -0.002 * br_scale])
            for dth in (0, -10, 10, -20, 20, -30, 30, -42, 42, -55, 55):
                R_l = Rb_v @ sl.R_REL_BR_OFF @ Rotation.from_euler("x", dth, degrees=True).as_matrix() @ Rz
                okL2, qL2 = sl.ik(ctx, 0, p_l, R_l, home_q[0])
                if not okL2:
                    okL2, qL2 = sl.ik(ctx, 0, p_l, R_l)
                if not okL2:
                    continue
                for offset in (
                    -0.075 * R_l[:, 2],
                    -0.055 * R_l[:, 2],
                    -0.04 * R_l[:, 2] + 0.04 * sl.UP,
                    0.06 * sl.UP - 0.03 * R_l[:, 2],
                    0.07 * sl.UP,
                ):
                    okL1, qL1 = sl.ik(ctx, 0, p_l + offset, R_l, qL2)
                    if okL1:
                        l_sol = (y_try, dth, z_flip, R_l, qL1, qL2)
                        break
                if l_sol:
                    break
            if l_sol:
                break
        if l_sol:
            break
    if l_sol is None:
        return False, "br:l_live_ik"
    y_used, dth_used, zf_used, _R_l, qL1, qL2 = l_sol
    sl.move_q(ctx, 0, qL1, 1.0, min_steps=8)
    bp_chk, Rb_chk = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="brush"))
    if float(np.linalg.norm(bp_chk - bp_v)) > 0.006:
        p_l_new = bp_chk + Rb_chk @ np.array([0.0, y_used * br_scale, -0.002 * br_scale])
        R_l_new = Rb_chk @ sl.R_REL_BR_OFF @ Rotation.from_euler("x", dth_used, degrees=True).as_matrix() @ Rotation.from_euler("z", zf_used, degrees=True).as_matrix()
        ok_new, qL2_new = sl.ik(ctx, 0, p_l_new, R_l_new, qL1)
        if ok_new:
            qL2 = qL2_new
    sl.move_q(ctx, 0, qL2, 1.0, max_step=0.048, min_steps=8, settle=2)
    sl.hold(ctx, 0, 0.0, n=28)

    # Release right arm, retract right back, pull left arm home FIRST so right arm clears brush
    sl.hold(ctx, 1, 1.0, n=10)
    pR_c, RR_c = sl.pose_pr(ctx.tool("robot.get_ee_pose", arm_id=1))
    seed_r = reorient if reorient is not None else qR2
    ok_rb, q_rb = sl.ik(ctx, 1, pR_c - 0.10 * RR_c[:, 2] - 0.03 * Rb_v[:, 2], RR_c, seed_r)
    if not ok_rb:
        ok_rb, q_rb = sl.ik(ctx, 1, pR_c - 0.09 * RR_c[:, 2], RR_c, seed_r)
    if ok_rb:
        sl.move_q(ctx, 1, q_rb, 1.0, max_step=0.055, min_steps=8, settle=2)
    sl.move_q(ctx, 0, home_q[0], 0.0, max_step=0.055, min_steps=10, settle=2)
    sl.move_q(ctx, 1, home_q[1], 1.0, min_steps=7)

    bp_f, Rb_f = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="brush"))
    pL_f, RL_f = sl.pose_pr(ctx.tool("robot.get_ee_pose", arm_id=0))
    t_rel_f = Rb_f.T @ (pL_f - bp_f)
    ok = bp_f[2] > 0.85 and abs(float((Rb_f.T @ RL_f)[0, 0])) > 0.85 and float(t_rel_f[1]) < -0.015
    return ok, ("br:ok" if ok else f"br:final(z={bp_f[2]:.2f},r00={(Rb_f.T @ RL_f)[0, 0]:.2f})")


def run(ctx: NodeContext, br_scale: float) -> Output:
    home_q = sl.get_home_q(ctx)
    ok, msg = False, "br:init"
    for attempt in range(3):
        if attempt > 0:
            sl.hold(ctx, 0, 1.0, n=6)
            sl.hold(ctx, 1, 1.0, n=6)
            sl.move_both_q(ctx, home_q[0], 1.0, home_q[1], 1.0, min_steps=10, settle=6)
        ok, msg = _attempt_neck_lock(ctx, home_q, float(br_scale), attempt=attempt)
        if ok:
            break
    return {"route": "ok" if ok else "failed", "status": msg}
