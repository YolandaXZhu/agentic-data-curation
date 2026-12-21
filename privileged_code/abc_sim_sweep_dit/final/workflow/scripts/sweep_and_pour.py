"""Sweep paper scraps into the flush-planted dustpan at fixed stations and pour them into bin_container."""
from __future__ import annotations

import math
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweeplib as sl  # noqa: E402


class Output(TypedDict):
    cycles: int
    pours: int
    remaining: int
    status: str


def run(ctx: NodeContext, br_scale: float, dp_scale: float, z_dp_rest: float) -> Output:
    home_q = sl.get_home_q(ctx)
    dp_scale = float(dp_scale)
    z_dp_rest = float(z_dp_rest)
    brush = sl.BrushController(ctx, home_q[0], float(br_scale))

    dp_h, Rd_h = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
    pR_h, RR_h = sl.pose_pr(ctx.tool("robot.get_ee_pose", arm_id=1))
    R_rel_dp = Rd_h.T @ RR_h
    t_rel_dp = Rd_h.T @ (pR_h - dp_h)

    def dp_tcp(p_dp: np.ndarray, R_dp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return p_dp + R_dp @ t_rel_dp, R_dp @ R_rel_dp

    def refresh_dp_live() -> bool:
        nonlocal R_rel_dp, t_rel_dp
        dp_c, Rd_c = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        pR_c, RR_c = sl.pose_pr(ctx.tool("robot.get_ee_pose", arm_id=1))
        if float(np.linalg.norm(pR_c - dp_c)) > 0.22:
            return False
        R_rel_dp = Rd_c.T @ RR_c
        t_rel_dp = Rd_c.T @ (pR_c - dp_c)
        return True

    def park_dp_safe() -> None:
        for p_safe in (np.array([0.42, -0.32, 1.005]), np.array([0.44, -0.30, 0.985])):
            ok_r, q_r = sl.ik(
                ctx, 1, *dp_tcp(p_safe, sl.dustpan_frame([1, 0, 0], math.radians(15))), home_q[1]
            )
            if ok_r:
                sl.move_q(ctx, 1, q_r, 0.0, min_steps=8)
                return

    def dustpan_push_to_stage(sname: str) -> bool:
        if not refresh_dp_live():
            return False
        sp, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=sname))
        p_bin_c, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
        u_diag = sl.unit([0.48 - sp[0], 0.05 - sp[1], 0.0])
        u_y = np.array([0.0, 1.0, 0.0])
        for push_len in (0.19, 0.13):
            for u_in in (u_diag, u_y):
                for yaw in (0, 15, -15, 30, 45):
                    a = math.radians(yaw)
                    u_m = np.array([math.cos(a), math.sin(a), 0.0])
                    R_p = sl.dustpan_frame(u_m, math.radians(-1.5))
                    p0 = np.array(
                        [
                            np.clip(sp[0] - 0.110 * u_in[0], 0.27, 0.78),
                            np.clip(sp[1] - 0.110 * u_in[1], -0.55, 0.05),
                            z_dp_rest + 0.008,
                        ]
                    )
                    p1 = np.array(
                        [
                            np.clip(sp[0] + push_len * u_in[0], 0.38, 0.60),
                            np.clip(sp[1] + push_len * u_in[1], -0.25, 0.08),
                            z_dp_rest + 0.008,
                        ]
                    )
                    if any(
                        float(np.linalg.norm(pt - p_bin_c[:2])) < 0.21
                        for pt in (p0[:2], 0.5 * (p0[:2] + p1[:2]), p1[:2])
                    ):
                        continue
                    ok0, q0 = sl.ik(ctx, 1, *dp_tcp(p0 + 0.18 * sl.UP, R_p), home_q[1])
                    if not ok0:
                        ok0, q0 = sl.ik(ctx, 1, *dp_tcp(p0 + 0.11 * sl.UP, R_p), home_q[1])
                    ok1, q1 = sl.ik(ctx, 1, *dp_tcp(p0, R_p), q0) if ok0 else (False, None)
                    ok2, q2 = sl.ik(ctx, 1, *dp_tcp(p1, R_p), q1) if ok1 else (False, None)
                    if ok2:
                        sl.move_q(ctx, 1, q0, 0.0, min_steps=8)
                        sl.exec_linear(ctx, 1, *dp_tcp(p0, R_p), 0.0, speed=0.15, min_steps=10, settle=2, seed_q=q0)
                        sl.exec_linear(ctx, 1, *dp_tcp(p1, R_p), 0.0, speed=0.14, seed_q=q1)
                        sl.exec_linear(ctx, 1, *dp_tcp(p1 + 0.16 * sl.UP, R_p), 0.0, speed=0.22, seed_q=q2)
                        park_dp_safe()
                        return True
        return False

    def blocking_scraps_for(p_dp: np.ndarray, R_dp: np.ndarray, scrap_map: dict[str, np.ndarray]) -> list[str]:
        blockers = []
        for sn, sp_o in scrap_map.items():
            rel = R_dp.T @ (sp_o - p_dp)
            if abs(float(rel[0])) < 0.115 * dp_scale and -0.125 <= float(rel[2]) <= 0.122 * dp_scale:
                blockers.append(sn)
        return blockers

    def scraps_deep_in_pan(names: list[str]) -> list[str]:
        dp_now, Rd_now = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        inside = []
        for s_chk in names:
            s_pos, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s_chk))
            rel = Rd_now.T @ (s_pos - dp_now)
            if (
                abs(float(rel[0])) < 0.085 * dp_scale
                and -0.045 <= float(rel[2]) <= 0.075 * dp_scale
                and -0.025 <= float(rel[1]) <= 0.080
            ):
                inside.append(s_chk)
        return inside

    def calibrated_bullseye_pour(carried_names: list[str]) -> tuple[bool, str]:
        refresh_dp_live()
        p_bin, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
        chosen = None
        for p_d, r_d, fwd, lft, z_off in sl.POUR_BANK:
            for yaw in (40, 45, 50, 35, 30, 55, 25, 60, 20, 65, 10, 70, 0, -10):
                u_d = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
                u_l = np.array([-u_d[1], u_d[0], 0.0])
                R1 = sl.dustpan_frame(u_d, math.radians(24), math.radians(0.0))
                R2 = sl.dustpan_frame(u_d, math.radians(p_d), math.radians(r_d))
                target_dp_xy = p_bin[:2] - (fwd * u_d[:2] + lft * u_l[:2]) * dp_scale
                p1 = np.array([target_dp_xy[0], target_dp_xy[1], p_bin[2] + z_off + 0.025])
                p2 = np.array([target_dp_xy[0], target_dp_xy[1], p_bin[2] + z_off])
                ok1, qa = sl.ik(ctx, 1, *dp_tcp(p1, R1), home_q[1])
                if not ok1:
                    ok1, qa = sl.ik(ctx, 1, *dp_tcp(p1, R1))
                if not ok1:
                    continue
                ok2, qb = sl.ik(ctx, 1, *dp_tcp(p2, R2), qa)
                if ok2 and float(np.max(np.abs(qb - qa))) < 2.7:
                    chosen = (u_d, target_dp_xy, p_bin[2] + z_off, p_d, r_d, qa, qb, yaw)
                    break
            if chosen:
                break
        if chosen is None:
            eul = Rotation.from_matrix(sl.R_REL_DP_OFF.T @ R_rel_dp).as_euler("xyz", degrees=True)
            return False, f"no_bullseye_ik(eul={np.round(eul, 1).tolist()})"
        u_d, target_dp_xy, z_pour, p_d, r_d, qa, qb, yaw_used = chosen
        sl.move_q(ctx, 1, qa, 0.0, max_step=0.042, min_steps=13, settle=4)
        sl.move_q(ctx, 1, qb, 0.0, max_step=0.025, min_steps=16, settle=26)

        still_in = [
            s
            for s in carried_names
            if sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))[0][2] > 0.92
        ]
        if still_in:
            sgn = -1.0 if r_d < 0 else 1.0
            for p2_d, r2_d, dz in (
                (p_d - 4, sgn * (abs(r_d) + 15), 0.015),
                (max(p_d, 0.0), sgn * min(105.0, abs(r_d) + 32), 0.028),
            ):
                R_s2 = sl.dustpan_frame(u_d, math.radians(p2_d), math.radians(r2_d))
                ok3, qc = sl.ik(
                    ctx, 1, *dp_tcp(np.array([target_dp_xy[0], target_dp_xy[1], z_pour + dz]), R_s2), qb
                )
                if ok3:
                    sl.move_q(ctx, 1, qc, 0.0, max_step=0.032, min_steps=12, settle=20)
                    qb = qc
                    still_in = [
                        s
                        for s in carried_names
                        if sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))[0][2] > 0.92
                    ]
                    if not still_in:
                        break
            if still_in:
                dp_c, Rd_c = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
                ok_u, q_u = sl.ik(ctx, 1, *dp_tcp(dp_c + 0.035 * sl.UP, Rd_c), qb)
                if ok_u:
                    sl.move_q(ctx, 1, q_u, 0.0, max_step=0.08, min_steps=5, settle=2)
                    sl.move_q(ctx, 1, qb, 0.0, max_step=0.08, min_steps=5, settle=14)
        sl.move_q(ctx, 1, qa, 0.0, max_step=0.065, min_steps=8, settle=1)
        park_dp_safe()
        return True, f"p({p_d:.0f},{r_d:.0f},y={yaw_used})"

    park_dp_safe()
    bad_st: set[int] = set()
    stuck_cnt: dict[str, int] = {}
    pours = 0

    for cycle in range(18):
        rem, _ = sl.active_remaining_scraps(ctx)
        if not sl.bin_is_upright(ctx):
            return {"cycles": cycle, "pours": pours, "remaining": len(rem), "status": "bin_tilted"}
        if not rem:
            return {"cycles": cycle, "pours": pours, "remaining": 0, "status": "ok"}
        if not brush.refresh():
            return {"cycles": cycle, "pours": pours, "remaining": len(rem), "status": "brush_dropped"}
        if not refresh_dp_live():
            return {"cycles": cycle, "pours": pours, "remaining": len(rem), "status": "dustpan_dropped"}

        scrap_map = {s: sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))[0] for s in rem}
        p_bin, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))

        # Push far-right scraps back into the central brush zone with the dustpan
        far_right = [s for s, sp in scrap_map.items() if sp[1] < -0.13]
        if far_right and dustpan_push_to_stage(far_right[0]):
            continue

        # Select an unblocked fixed sweeping station with pre-verified brush sweep IK
        station = None
        best_st_score = -1e9
        for idx_st, (sx, sy, syaw) in enumerate(sl.GOLDEN_STATIONS):
            if idx_st in bad_st:
                continue
            a = math.radians(syaw)
            u_m = np.array([math.cos(a), math.sin(a), 0.0])
            R_st = sl.dustpan_frame(u_m, math.radians(-1.5))
            p_st = np.array([sx, sy, z_dp_rest + 0.005])
            if float(np.linalg.norm(p_st[:2] - p_bin[:2])) < 0.205:
                continue
            if blocking_scraps_for(p_st, R_st, scrap_map):
                continue

            n_ready = 0
            ready_rels = []
            for sp_o in scrap_map.values():
                rel_o = R_st.T @ (sp_o - p_st)
                if abs(float(rel_o[0])) < 0.064 and 0.082 * dp_scale <= float(rel_o[2]) <= 0.28:
                    cand_ts = p_st[:2] + (float(rel_o[2]) + 0.056) * u_m[:2]
                    if sl.brush_clears_bin(cand_ts, -u_m[:2], p_bin[:2]):
                        n_ready += 1
                        ready_rels.append(rel_o)

            if n_ready > 0:
                lat_c = float(np.clip(ready_rels[0][0], -0.016, 0.016))
                fwd_c = max(0.155 * dp_scale, min(0.27, max(float(r[2]) for r in ready_rels) + 0.056))
                p_ts_c = np.array([*(p_st + R_st[:, 0] * lat_c + R_st[:, 2] * fwd_c)[:2], 0.755])
                p_tm_c = np.array([*(p_st + R_st[:, 0] * lat_c + R_st[:, 2] * (0.098 * dp_scale))[:2], 0.757])
                p_te_c = np.array([*(p_st + R_st[:, 0] * lat_c + R_st[:, 2] * (0.036 * dp_scale))[:2], 0.766])
                br_ok = False
                for ln in (6.0, 14.0, 22.0, 0.0):
                    for fl in (True, False):
                        Rb_c = sl.broom_vertical_frame(-u_m, lean_deg=ln, flip_z=fl)
                        if not sl.wrist_clears_bin(*brush.tcp(p_ts_c, Rb_c), p_bin):
                            continue
                        o0, q0_ = brush.ik_hover(p_ts_c, Rb_c, p_bin=p_bin)
                        if not o0:
                            continue
                        o1, q1_ = sl.ik(ctx, 0, *brush.tcp(p_ts_c, Rb_c), q0_)
                        if not o1:
                            continue
                        o2, q2_ = sl.ik(ctx, 0, *brush.tcp(p_tm_c, Rb_c), q1_)
                        if not o2:
                            continue
                        o3, _ = sl.ik(ctx, 0, *brush.tcp(p_te_c, Rb_c), q2_)
                        if o3:
                            br_ok = True
                            break
                    if br_ok:
                        break
                if not br_ok:
                    n_ready = 0

            ok1, qR1 = False, None
            for h_ov in (0.17, 0.13, 0.09):
                ok1, qR1 = sl.ik(ctx, 1, *dp_tcp(p_st + h_ov * sl.UP, R_st), home_q[1])
                if ok1:
                    break
            if not ok1:
                continue
            ok2, qR2 = sl.ik(ctx, 1, *dp_tcp(p_st, R_st), qR1)
            if not ok2:
                continue

            st_score = n_ready * 20.0 - idx_st * 0.5
            if st_score > best_st_score:
                best_st_score = st_score
                station = (p_st, R_st, u_m, qR1, qR2, syaw, n_ready, idx_st)
                if n_ready >= 2:
                    break

        # Clear station footprint blockers if every station is occupied
        if station is None:
            bad_st.clear()
            park_dp_safe()
            a0 = math.radians(sl.GOLDEN_STATIONS[0][2])
            u0 = np.array([math.cos(a0), math.sin(a0), 0.0])
            p0_st = np.array([sl.GOLDEN_STATIONS[0][0], sl.GOLDEN_STATIONS[0][1], z_dp_rest + 0.005])
            R0_st = sl.dustpan_frame(u0, math.radians(-1.5))
            blockers = blocking_scraps_for(p0_st, R0_st, scrap_map) or list(scrap_map.keys())
            moved = False
            for s_n in blockers:
                sp_n = scrap_map[s_n]
                if sp_n[1] < -0.10 and dustpan_push_to_stage(s_n):
                    moved = True
                    break
                sp_before = sp_n[:2].copy()
                esc = stuck_cnt.get(s_n, 0) >= 1
                tgt_b = np.array([0.56, 0.12]) if esc else sl.STAGE_XY
                if brush.corral_scrap_to(s_n, tgt_b, p_bin, force=True, escape=esc):
                    sl.move_left_safe(ctx, home_q[0], home_q[0], 0.0, min_steps=7)
                    sp_after = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s_n))[0][:2]
                    stuck_cnt[s_n] = (
                        stuck_cnt.get(s_n, 0) + 1
                        if float(np.linalg.norm(sp_after - sp_before)) < 0.025
                        else 0
                    )
                    moved = True
                    break
            if moved:
                continue
            for s_n, sp_n in sorted(
                scrap_map.items(), key=lambda kv: -float(np.linalg.norm(kv[1][:2] - sl.STAGE_XY))
            ):
                if sp_n[1] >= -0.18 and brush.corral_scrap_to(s_n, sl.STAGE_XY, p_bin, force=True):
                    bad_st.clear()
                    sl.move_left_safe(ctx, home_q[0], home_q[0], 0.0, min_steps=7)
                    moved = True
                    break
            if moved:
                continue
            return {"cycles": cycle, "pours": pours, "remaining": len(rem), "status": "station_blocked"}

        # Corral a scrap into the chosen station's mouth zone if none is ready yet
        if station[6] == 0:
            park_dp_safe()
            p_st, R_st, u_m = station[0], station[1], station[2]
            tgt_corr = p_st[:2] + 0.170 * u_m[:2]
            moved = False
            for s_n, sp_n in sorted(
                scrap_map.items(),
                key=lambda kv: (stuck_cnt.get(kv[0], 0), float(np.linalg.norm(kv[1][:2] - tgt_corr))),
            ):
                if sp_n[1] < -0.12 and dustpan_push_to_stage(s_n):
                    bad_st.clear()
                    stuck_cnt[s_n] = 0
                    moved = True
                    break
                sp_before = sp_n[:2].copy()
                esc = stuck_cnt.get(s_n, 0) >= 1
                tgt_use = np.array([0.56, 0.11]) if float(np.linalg.norm(sp_before - tgt_corr)) < 0.040 else tgt_corr
                if brush.corral_scrap_to(s_n, tgt_use, p_bin, force=True, escape=esc):
                    sl.move_left_safe(ctx, home_q[0], home_q[0], 0.0, min_steps=7)
                    sp_after = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s_n))[0][:2]
                    stuck_cnt[s_n] = (
                        stuck_cnt.get(s_n, 0) + 1
                        if float(np.linalg.norm(sp_after - sp_before)) < 0.025
                        else 0
                    )
                    bad_st.clear()
                    moved = True
                    break
            if moved:
                continue
            if bad_st:
                bad_st.clear()
                continue
            return {"cycles": cycle, "pours": pours, "remaining": len(rem), "status": "uncorralable"}

        p_st, R_st, u_m, qR1, _qR2, _syaw, _n_ready, idx_st = station

        # Plant dustpan gently until lip sits flush on table
        sl.move_q(ctx, 1, qR1, 0.0, min_steps=8, settle=2)
        refresh_dp_live()
        sl.exec_linear(ctx, 1, *dp_tcp(p_st, R_st), 0.0, speed=0.14, min_steps=11, settle=3, seed_q=qR1)
        q_curR = np.asarray(ctx.tool("robot.get_command")["command"][7:13], dtype=np.float64)

        for _ in range(2):
            dp_now, Rd_now = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
            lip_z = float((dp_now + Rd_now @ np.array([0.0, -0.029 * dp_scale, 0.101 * dp_scale]))[2])
            if lip_z <= 0.7550:
                break
            refresh_dp_live()
            dz = max(-0.006, min(-0.002, 0.7520 - lip_z))
            ok_f, q_f = sl.ik(ctx, 1, *dp_tcp(np.array([p_st[0], p_st[1], dp_now[2] + dz]), R_st), q_curR)
            if ok_f:
                sl.move_q(ctx, 1, q_f, 0.0, max_step=0.04, min_steps=6, settle=3)
                q_curR = q_f
            else:
                break

        dp_now, Rd_now = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        lip_z = float((dp_now + Rd_now @ np.array([0.0, -0.029 * dp_scale, 0.101 * dp_scale]))[2])
        if lip_z > 0.761:
            sl.move_q(ctx, 1, qR1, 0.0, min_steps=7)
            park_dp_safe()
            continue

        # Sweep scraps cleanly over the dustpan lip (up to 3 strokes to scoop multiple scraps per trip)
        got: list[str] = []
        last_brush_end = None
        for attempt in range(3):
            if not brush.refresh():
                break
            dp_now, Rd_now = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
            u_mouth = sl.unit([Rd_now[0, 2], Rd_now[1, 2], 0.0])
            u_sw = -u_mouth
            already_in = set(scraps_deep_in_pan(rem))
            in_front = []
            for s_chk in rem:
                if s_chk in already_in:
                    continue
                sp_c, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s_chk))
                rel_c = Rd_now.T @ (sp_c - dp_now)
                if abs(float(rel_c[0])) < 0.078 and 0.075 * dp_scale <= float(rel_c[2]) <= 0.28:
                    cand_ts = dp_now[:2] + (float(rel_c[2]) + 0.056) * u_mouth[:2]
                    if sl.brush_clears_bin(cand_ts, u_sw[:2], p_bin[:2]):
                        in_front.append((s_chk, rel_c))
            if not in_front:
                break

            in_front.sort(key=lambda it: abs(float(it[1][0])) + float(it[1][2]) * 0.5)
            lat = float(np.clip(in_front[0][1][0], -0.016, 0.016))
            fwd_s = max(0.155 * dp_scale, min(0.27, max(float(r[2]) for _, r in in_front) + 0.056))
            p_start_xy = (dp_now + Rd_now[:, 0] * lat + Rd_now[:, 2] * fwd_s)[:2]
            p_lip_xy = (dp_now + Rd_now[:, 0] * lat + Rd_now[:, 2] * (0.098 * dp_scale))[:2]
            p_deep_xy = (dp_now + Rd_now[:, 0] * lat + Rd_now[:, 2] * (0.036 * dp_scale))[:2]
            p_ts = np.array([p_start_xy[0], p_start_xy[1], 0.755])
            p_tm = np.array([p_lip_xy[0], p_lip_xy[1], 0.761])
            p_te = np.array([p_deep_xy[0], p_deep_xy[1], 0.772])

            stroke_plan = None
            for ln in (6.0, 14.0, 22.0, 0.0):
                for fl in (True, False):
                    Rb = sl.broom_vertical_frame(u_sw, lean_deg=ln, flip_z=fl)
                    if not sl.wrist_clears_bin(*brush.tcp(p_ts, Rb), p_bin):
                        continue
                    ok0, q0 = brush.ik_hover(p_ts, Rb, p_bin=p_bin)
                    if not ok0:
                        continue
                    ok1, q1 = sl.ik(ctx, 0, *brush.tcp(p_ts, Rb), q0)
                    if not ok1:
                        continue
                    ok2, q2 = sl.ik(ctx, 0, *brush.tcp(p_tm, Rb), q1)
                    if not ok2:
                        continue
                    ok3, q3 = sl.ik(ctx, 0, *brush.tcp(p_te, Rb), q2)
                    if ok3:
                        stroke_plan = (Rb, q0, q1, q2, q3)
                        break
                if stroke_plan:
                    break
            if stroke_plan is None:
                break
            Rb, q0, q1, q2, q3 = stroke_plan
            sl.move_left_safe(ctx, q0, home_q[0], 0.0, max_step=0.070, min_steps=8, settle=2)
            sl.move_q(ctx, 0, q1, 0.0, max_step=0.045, min_steps=11, settle=5)
            sl.exec_linear(ctx, 0, *brush.tcp(p_tm, Rb), 0.0, speed=0.14, min_steps=8, settle=0, seed_q=q1)
            sl.exec_linear(ctx, 0, *brush.tcp(p_te, Rb), 0.0, speed=0.14, min_steps=8, settle=1, seed_q=q2)
            got = scraps_deep_in_pan(rem)
            last_brush_end = (p_te, Rb, q3)

            more_in_front = False
            if got and attempt < 2:
                dp_chk, Rd_chk = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
                for s_chk in rem:
                    if s_chk in got:
                        continue
                    sp_c, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s_chk))
                    rel_c = Rd_chk.T @ (sp_c - dp_chk)
                    if abs(float(rel_c[0])) < 0.065 and 0.085 * dp_scale <= float(rel_c[2]) <= 0.24:
                        more_in_front = True
                        break
            if got and not more_in_front:
                break
            sl.exec_linear(ctx, 0, *brush.tcp(p_te + 0.14 * sl.UP, Rb), 0.0, speed=0.28, seed_q=q3)

        got = scraps_deep_in_pan(rem)
        if not got:
            sl.move_left_safe(ctx, home_q[0], home_q[0], 0.0, min_steps=7)
            bad_st.add(idx_st)
            sl.move_q(ctx, 1, qR1, 0.0, min_steps=7)
            park_dp_safe()
            continue

        # Synchronized cradle-tilt lift (+24 deg pitch) while retracting brush cleanly upward
        bad_st.clear()
        refresh_dp_live()
        dp_c, Rd_c = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="dustpan"))
        u_m_c = sl.unit([Rd_c[0, 2], Rd_c[1, 2], 0.0])
        R_carry = sl.dustpan_frame(u_m_c, pitch_up_rad=math.radians(24))
        okR_l1, qR_l1 = sl.ik(ctx, 1, *dp_tcp(dp_c + 0.08 * sl.UP, R_carry), q_curR)
        if last_brush_end is not None:
            p_te, Rb, q3 = last_brush_end
            okL_l1, qL_l1 = sl.ik(ctx, 0, *brush.tcp(p_te + 0.14 * sl.UP, Rb), q3)
            if not okL_l1:
                okL_l1, qL_l1 = sl.ik(ctx, 0, *brush.tcp(p_te + 0.10 * sl.UP, Rb), q3)
        else:
            okL_l1, qL_l1 = False, None
        if okR_l1 and okL_l1 and qL_l1 is not None:
            sl.move_both_q(ctx, qL_l1, 0.0, qR_l1, 0.0, max_step=0.050, min_steps=12, settle=2)
        else:
            if last_brush_end is not None:
                sl.exec_linear(
                    ctx,
                    0,
                    *brush.tcp(last_brush_end[0] + 0.14 * sl.UP, last_brush_end[1]),
                    0.0,
                    speed=0.28,
                    seed_q=last_brush_end[2],
                )
            sl.exec_linear(ctx, 1, *dp_tcp(dp_c + 0.08 * sl.UP, R_carry), 0.0, speed=0.18, seed_q=q_curR)

        sl.move_left_safe(ctx, home_q[0], home_q[0], 0.0, min_steps=7)
        sl.exec_linear(ctx, 1, *dp_tcp(dp_c + 0.18 * sl.UP, R_carry), 0.0, speed=0.22, seed_q=q_curR)
        carried = [
            s for s in rem if sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))[0][2] > 0.85
        ]
        if not carried:
            park_dp_safe()
            continue

        sl.exec_linear(
            ctx,
            1,
            *dp_tcp(np.array([dp_c[0], dp_c[1], 1.125]), R_carry),
            0.0,
            speed=0.24,
            seed_q=q_curR,
        )
        ok_p, msg_p = calibrated_bullseye_pour(carried)
        if not ok_p:
            return {"cycles": cycle, "pours": pours, "remaining": len(rem), "status": msg_p}
        pours += 1

    rem_final, _ = sl.active_remaining_scraps(ctx)
    return {
        "cycles": 15,
        "pours": pours,
        "remaining": len(rem_final),
        "status": "ok" if not rem_final else "max_cycles",
    }
