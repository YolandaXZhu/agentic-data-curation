"""Shared geometry, kinematics, and motion primitives for genuine brush + dustpan sweeping."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 1.0])
STAGE_XY = np.array([0.53, 0.08])

# Canonical tool-to-TCP grasp frames (verified in ABC-Sim MuJoCo coordinates)
R_REL_DP_OFF = np.array([[1.0, 0.0, 0.0], [0.0, 0.658, -0.753], [0.0, 0.753, 0.658]])
R_REL_BR_DIRECT = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
R_REL_BR_OFF = np.array([[1.0, 0.0, 0.0], [0.0, -0.946, 0.323], [0.0, -0.323, -0.946]])
R_REL_BR_RIGHT = np.array([[-1.0, 0.0, 0.0], [0.0, -0.835, -0.550], [0.0, -0.550, 0.835]])

_U, _, _Vt = np.linalg.svd(
    np.array([[0.72, -0.64, -0.28], [-0.01, -0.41, 0.91], [-0.69, -0.65, -0.30]])
)
R_PRES_500 = _U @ _Vt
if np.linalg.det(R_PRES_500) < 0:
    R_PRES_500[:, 2] *= -1
R_PRES_500B = Rotation.from_euler("z", 12, degrees=True).as_matrix() @ R_PRES_500

# Fixed dustpan sweeping stations (x, y, mouth_yaw_deg) with clean left-arm broom sweep clearance
GOLDEN_STATIONS: list[tuple[float, float, float]] = [
    (0.41, -0.03, 42.0),
    (0.40, -0.05, 36.0),
    (0.43, -0.06, 32.0),
    (0.38, -0.04, 40.0),
    (0.42, -0.01, 48.0),
    (0.44, -0.08, 26.0),
    (0.39, -0.08, 28.0),
    (0.45, -0.04, 38.0),
    (0.37, -0.06, 34.0),
    (0.46, -0.07, 24.0),
    (0.43, +0.01, 52.0),
    (0.41, -0.10, 20.0),
]

# Empirically calibrated corner-chute pour poses: (pitch_deg, roll_deg, fwd_m, lft_m, z_off_m)
POUR_BANK: list[tuple[float, float, float, float, float]] = [
    (-10.0, -45.0, 0.115, 0.085, 0.245),
    (-16.0, -35.0, 0.144, 0.064, 0.235),
    (-6.0, -52.0, 0.100, 0.095, 0.250),
    (-2.0, -62.0, 0.080, 0.105, 0.255),
    (+4.0, -75.0, 0.050, 0.115, 0.265),
    (-12.0, +40.0, 0.140, -0.095, 0.240),
    (0.0, +65.0, 0.085, -0.115, 0.255),
    (+10.0, -90.0, 0.030, 0.115, 0.270),
]


def unit(v: Any) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    return arr / (float(np.linalg.norm(arr)) + 1e-12)


def ortho_frame(x_axis: Any, z_axis: Any) -> np.ndarray:
    z = unit(z_axis)
    x = np.asarray(x_axis, dtype=np.float64)
    x = unit(x - float(np.dot(x, z)) * z)
    return np.column_stack([x, np.cross(z, x), z])


def to_pose(p: np.ndarray, R: np.ndarray) -> dict[str, Any]:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return {
        "position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
        "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)},
    }


def pose_pr(d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "pose" in d:
        d = d["pose"]
    p, r = d["position"], d["rotation"]
    return (
        np.array([p["x"], p["y"], p["z"]], dtype=np.float64),
        Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix(),
    )


def get_home_q(ctx: NodeContext) -> list[np.ndarray]:
    st = ctx.tool("robot.get_command")
    return [np.asarray(q, dtype=np.float64) for q in st["home_q"]]


def ik(
    ctx: NodeContext,
    arm: int,
    p: np.ndarray,
    R: np.ndarray,
    seed_q: np.ndarray | None = None,
) -> tuple[bool, np.ndarray]:
    kw: dict[str, Any] = {"target_pose": to_pose(p, R), "arm_id": arm}
    if seed_q is not None:
        kw["start_joints"] = [float(v) for v in seed_q]
    sol = ctx.tool("motion.plan_joint", **kw)
    return bool(sol.get("ok")), np.asarray(sol["joint_config"]["positions"], dtype=np.float64)


def move_q(
    ctx: NodeContext,
    arm: int,
    q_goal: np.ndarray,
    grip: float,
    *,
    max_step: float = 0.075,
    min_steps: int = 7,
    settle: int = 2,
) -> None:
    cmd = np.asarray(ctx.tool("robot.get_command")["command"], dtype=np.float64)
    sl = slice(arm * 7, arm * 7 + 6)
    a = cmd[sl].copy()
    g0 = float(cmd[arm * 7 + 6])
    b = np.asarray(q_goal, dtype=np.float64)
    n = max(int(min_steps), int(np.ceil(float(np.max(np.abs(b - a))) / max_step)))
    for i in range(1, n + 1):
        t = 0.5 - 0.5 * math.cos(math.pi * i / n)
        cmd[sl] = a + (b - a) * t
        cmd[arm * 7 + 6] = g0 + (float(grip) - g0) * min(1.0, i / max(1, min(6, n)))
        ctx.tool("robot.step_joint_targets", action=cmd.tolist())
    cmd[arm * 7 + 6] = float(grip)
    for _ in range(settle):
        ctx.tool("robot.step_joint_targets", action=cmd.tolist())


def move_both_q(
    ctx: NodeContext,
    qL_goal: np.ndarray,
    gL: float,
    qR_goal: np.ndarray,
    gR: float,
    *,
    max_step: float = 0.055,
    min_steps: int = 11,
    settle: int = 2,
) -> None:
    cmd = np.asarray(ctx.tool("robot.get_command")["command"], dtype=np.float64)
    aL, aR = cmd[0:6].copy(), cmd[7:13].copy()
    bL, bR = np.asarray(qL_goal, dtype=np.float64), np.asarray(qR_goal, dtype=np.float64)
    d = max(float(np.max(np.abs(bL - aL))), float(np.max(np.abs(bR - aR))))
    n = max(int(min_steps), int(np.ceil(d / max_step)))
    for i in range(1, n + 1):
        t = 0.5 - 0.5 * math.cos(math.pi * i / n)
        cmd[0:6] = aL + (bL - aL) * t
        cmd[6] = float(gL)
        cmd[7:13] = aR + (bR - aR) * t
        cmd[13] = float(gR)
        ctx.tool("robot.step_joint_targets", action=cmd.tolist())
    for _ in range(settle):
        ctx.tool("robot.step_joint_targets", action=cmd.tolist())


def exec_linear(
    ctx: NodeContext,
    arm: int,
    p: np.ndarray,
    R: np.ndarray,
    grip: float,
    *,
    speed: float = 0.22,
    min_steps: int = 7,
    settle: int = 2,
    seed_q: np.ndarray | None = None,
) -> bool:
    plan = ctx.tool(
        "motion.plan_linear",
        target_pose=to_pose(p, R),
        arm_id=arm,
        speed_mps=speed,
        min_steps=min_steps,
    )
    if not plan.get("ok"):
        ok, q = ik(ctx, arm, p, R, seed_q)
        if not ok:
            return False
        move_q(ctx, arm, q, grip, min_steps=min_steps, settle=settle)
        return True
    cmd = list(ctx.tool("robot.get_command")["command"])
    sl = slice(arm * 7, arm * 7 + 6)
    cmd[arm * 7 + 6] = float(grip)
    for wp in plan["waypoints"]:
        cmd[sl] = wp["positions"]
        ctx.tool("robot.step_joint_targets", action=cmd)
    for _ in range(settle):
        ctx.tool("robot.step_joint_targets", action=cmd)
    return True


def move_left_safe(
    ctx: NodeContext,
    q_goal: np.ndarray,
    home_left: np.ndarray,
    grip: float = 0.0,
    *,
    max_step: float = 0.070,
    min_steps: int = 8,
    settle: int = 2,
) -> None:
    """Move left arm via a polar tuck-then-rotate transit when swinging J0 across the table,
    preventing wide circular arcs from clipping bin_container."""
    cmd = np.asarray(ctx.tool("robot.get_command")["command"], dtype=np.float64)
    q_cur = cmd[0:6]
    q_goal = np.asarray(q_goal, dtype=np.float64)
    if abs(float(q_goal[0] - q_cur[0])) > 0.22:
        if float(np.max(np.abs(q_cur[1:3] - home_left[1:3]))) > 0.26:
            # Lift shoulder+elbow FIRST with wrist q[3:6] fixed so link_5 never clips bin_container!
            q_tuck = q_cur.copy()
            q_tuck[1] = home_left[1]
            q_tuck[2] = home_left[2]
            move_q(ctx, 0, q_tuck, grip, max_step=0.080, min_steps=6, settle=0)
        if float(np.max(np.abs(q_goal[1:3] - home_left[1:3]))) > 0.26:
            q_aim = home_left.copy()
            q_aim[0] = q_goal[0]
            move_q(ctx, 0, q_aim, grip, max_step=0.080, min_steps=6, settle=0)
    move_q(ctx, 0, q_goal, grip, max_step=max_step, min_steps=min_steps, settle=settle)


def hold(ctx: NodeContext, arm: int, grip: float, n: int = 10) -> None:
    cmd = list(ctx.tool("robot.get_command")["command"])
    cmd[arm * 7 + 6] = float(grip)
    for _ in range(n):
        ctx.tool("robot.step_joint_targets", action=cmd)


def dustpan_frame(mouth_dir_xy: Any, pitch_up_rad: float = 0.0, roll_rad: float = 0.0) -> np.ndarray:
    m_xy = unit([mouth_dir_xy[0], mouth_dir_xy[1], 0.0])
    z_dp = math.cos(pitch_up_rad) * m_xy + math.sin(pitch_up_rad) * UP
    y_dp = -math.sin(pitch_up_rad) * m_xy + math.cos(pitch_up_rad) * UP
    x_dp = np.cross(y_dp, z_dp)
    R0 = np.column_stack([x_dp, y_dp, z_dp])
    if abs(roll_rad) > 1e-6:
        R0 = R0 @ Rotation.from_rotvec([0.0, 0.0, roll_rad]).as_matrix()
    return R0


def broom_vertical_frame(u_sweep: Any, lean_deg: float = 10.0, flip_z: bool = False) -> np.ndarray:
    u = unit([u_sweep[0], u_sweep[1], 0.0])
    th = math.radians(lean_deg)
    y_br = -math.cos(th) * UP - math.sin(th) * u
    x_br = math.cos(th) * u - math.sin(th) * UP
    z_br = np.cross(x_br, y_br)
    if flip_z:
        x_br = -x_br
        z_br = -z_br
    return np.column_stack([x_br, y_br, z_br])


def active_remaining_scraps(ctx: NodeContext) -> tuple[list[str], dict[str, Any]]:
    """Return active paper scraps not yet inside bin_container (Y-up cylinder geometry)."""
    res = ctx.tool("sim.evaluate_condition", condition={"success": {}})
    det = res["diagnostics"]["detail"]
    active = list(det.get("active_scraps", []))
    p_bin, R_bin = pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
    r_bin = float(det.get("bin_radius", 0.087))
    y_lo = float(det.get("bin_bottom_y", -0.083))
    y_hi = float(det.get("bin_top_y", 0.118))
    rem = []
    for s in active:
        sp, _ = pose_pr(ctx.tool("sim.get_object_pose", object_name=s))
        rel = R_bin.T @ (sp - p_bin)
        if not ((math.hypot(float(rel[0]), float(rel[2])) <= r_bin) and (y_lo <= float(rel[1]) <= y_hi)):
            rem.append(s)
    return rem, det


def bin_is_upright(ctx: NodeContext, min_up_z: float = 0.980) -> bool:
    """True when bin_container (Y-up mesh) stands upright within ~11 deg of vertical."""
    _, R_bin = pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
    return float(R_bin[2, 1]) >= min_up_z


def wrist_clears_bin(p_tcp: np.ndarray, R_tcp: np.ndarray, p_bin: np.ndarray) -> bool:
    """Verify gripper TCP and wrist/link_5 (at p_tcp - 0.14*R[:,2]) stay clear of bin_container."""
    bin_top_z = float(p_bin[2]) + 0.125
    for pt, r_clear, z_pad in (
        (p_tcp, 0.115, 0.030),
        (p_tcp - 0.10 * R_tcp[:, 2], 0.128, 0.075),
        (p_tcp - 0.16 * R_tcp[:, 2], 0.130, 0.095),
    ):
        if float(pt[2]) < bin_top_z + z_pad and float(np.linalg.norm(pt[:2] - p_bin[:2])) < r_clear:
            return False
    return True


def brush_clears_bin(p_xy: np.ndarray, u_sw_xy: np.ndarray, p_bin_xy: np.ndarray) -> bool:
    v = p_xy - p_bin_xy
    d = float(np.linalg.norm(v))
    if d >= 0.205:
        return True
    if d < 0.155:
        return False
    u = unit(u_sw_xy)
    perp = np.array([-u[1], u[0]])
    return (abs(float(np.dot(v, u))) > 0.138) or (abs(float(np.dot(v, perp))) > 0.162)


class BrushController:
    """Live brush-to-TCP tracker and bin-safe sweeping/corralling helper for the left arm."""

    def __init__(self, ctx: NodeContext, home_left: np.ndarray, br_scale: float):
        self.ctx = ctx
        self.home_left = home_left
        self.br_scale = float(br_scale)
        self.R_rel = np.eye(3)
        self.t_rel = np.zeros(3)
        self.refresh()

    def refresh(self) -> bool:
        bp, Rb = pose_pr(self.ctx.tool("sim.get_object_pose", object_name="brush"))
        pL, RL = pose_pr(self.ctx.tool("robot.get_ee_pose", arm_id=0))
        if float(np.linalg.norm(pL - bp)) > 0.16:
            return False
        self.R_rel = Rb.T @ RL
        self.t_rel = Rb.T @ (pL - bp)
        return True

    def tcp(self, p_bristle_tip: np.ndarray, R_br: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_br = p_bristle_tip - R_br @ np.array([0.0, 0.0718 * self.br_scale, 0.0])
        return p_br + R_br @ self.t_rel, R_br @ self.R_rel

    def ik_hover(
        self, p_base: np.ndarray, R_br: np.ndarray, p_bin: np.ndarray | None = None
    ) -> tuple[bool, np.ndarray | None]:
        for h_ov in (0.18, 0.14, 0.11):
            p_t, R_t = self.tcp(p_base + h_ov * UP, R_br)
            if p_bin is not None and not wrist_clears_bin(p_t, R_t, p_bin):
                continue
            ok0, q0 = ik(self.ctx, 0, p_t, R_t, self.home_left)
            if ok0:
                return True, q0
        return False, None

    def exec_push(
        self, p0_xy: np.ndarray, p1_xy: np.ndarray, u_dir_xy: np.ndarray, p_bin: np.ndarray | None = None
    ) -> bool:
        p0 = np.array([p0_xy[0], p0_xy[1], 0.755])
        p1 = np.array([p1_xy[0], p1_xy[1], 0.755])
        u3 = np.array([u_dir_xy[0], u_dir_xy[1], 0.0])
        p_mid = 0.5 * (p0 + p1)
        for lean in (6.0, 16.0, 0.0):
            flips = [True, False]
            if p_bin is not None:
                def _wc_score(fz: bool) -> float:
                    Rb_ = broom_vertical_frame(u3, lean_deg=lean, flip_z=fz)
                    pt, Rt = self.tcp(p0, Rb_)
                    return float(np.linalg.norm((pt - 0.14 * Rt[:, 2])[:2] - p_bin[:2]))
                flips.sort(key=_wc_score, reverse=True)
            for fz in flips:
                Rb = broom_vertical_frame(u3, lean_deg=lean, flip_z=fz)
                if p_bin is not None:
                    if (
                        not wrist_clears_bin(*self.tcp(p0, Rb), p_bin)
                        or not wrist_clears_bin(*self.tcp(p_mid, Rb), p_bin)
                        or not wrist_clears_bin(*self.tcp(p1, Rb), p_bin)
                    ):
                        continue
                ok0, q0 = self.ik_hover(p0, Rb, p_bin=p_bin)
                if not ok0:
                    continue
                ok1, q1 = ik(self.ctx, 0, *self.tcp(p0, Rb), q0)
                if not ok1:
                    continue
                ok2, q2 = ik(self.ctx, 0, *self.tcp(p1, Rb), q1)
                if not ok2:
                    continue
                move_left_safe(self.ctx, q0, self.home_left, 0.0, max_step=0.070, min_steps=8, settle=2)
                move_q(self.ctx, 0, q1, 0.0, max_step=0.045, min_steps=11, settle=5)
                exec_linear(self.ctx, 0, *self.tcp(p1, Rb), 0.0, speed=0.13, seed_q=q1)
                exec_linear(self.ctx, 0, *self.tcp(p1 + 0.14 * UP, Rb), 0.0, speed=0.28, seed_q=q2)
                return True
        return False

    def sweep_segment(self, p0_xy: np.ndarray, p1_xy: np.ndarray, p_bin: np.ndarray) -> bool:
        if not self.refresh():
            return False
        u = unit([p1_xy[0] - p0_xy[0], p1_xy[1] - p0_xy[1]])
        mid = 0.5 * (p0_xy + p1_xy)
        if (
            not brush_clears_bin(p0_xy, u, p_bin[:2])
            or not brush_clears_bin(mid, u, p_bin[:2])
            or not brush_clears_bin(p1_xy, u, p_bin[:2])
        ):
            return False
        return self.exec_push(p0_xy, p1_xy, u, p_bin=p_bin)

    def corral_scrap_to(
        self,
        sname: str,
        target_xy: np.ndarray,
        p_bin: np.ndarray,
        *,
        force: bool = False,
        escape: bool = False,
    ) -> bool:
        if not self.refresh():
            return False
        sp, _ = pose_pr(self.ctx.tool("sim.get_object_pose", object_name=sname))
        d_bin = float(np.linalg.norm(sp[:2] - p_bin[:2]))

        # Bin-safe thin-face radial rescue: when brush pushes radially AWAY from bin (u_xy = rad),
        # only the thin 1.4cm half-thickness faces the bin wall (bin_r 0.089 + 0.014 = 0.103m),
        # so p0 >= 0.118m leaves >= 1.5cm pure air gap from bin while wrist_clears_bin points wrist AWAY!
        if d_bin < 0.210:
            rad = unit(sp[:2] - p_bin[:2])
            t1 = np.array([-rad[1], rad[0]])
            t2 = np.array([rad[1], -rad[0]])
            to_tgt = unit(target_xy - sp[:2])
            t_pref = t1 if float(np.dot(t1, to_tgt)) >= float(np.dot(t2, to_tgt)) else t2
            # Clamp radial start point strictly >= 0.118m from bin center so brush NEVER touches bin wall!
            d_start = max(d_bin - 0.016, 0.124)
            p0_rad = p_bin[:2] + d_start * rad
            p1_rad = p_bin[:2] + max(d_start + 0.135, 0.265) * rad
            # Also try angled radial-outward sweeps (20 deg left/right of rad)
            r_p = unit(0.92 * rad + 0.38 * t_pref)
            r_m = unit(0.92 * rad - 0.38 * t_pref)
            moves = [
                (p0_rad, p1_rad, rad, 0.122),
                (p_bin[:2] + max(d_bin - 0.012, 0.122) * rad - 0.025 * t_pref, p_bin[:2] + 0.26 * r_p, r_p, 0.120),
                (p_bin[:2] + max(d_bin - 0.012, 0.122) * rad + 0.025 * t_pref, p_bin[:2] + 0.26 * r_m, r_m, 0.120),
                (sp[:2] + 0.055 * rad - 0.045 * t_pref, sp[:2] + 0.12 * rad + 0.11 * t_pref, unit(0.65 * rad + 1.55 * t_pref), 0.155),
                (sp[:2] + 0.055 * rad + 0.045 * t_pref, sp[:2] + 0.12 * rad - 0.11 * t_pref, unit(0.65 * rad - 1.55 * t_pref), 0.155),
            ]
            for p0_xy, p1_xy, u_xy, min_d in moves:
                mid_xy = 0.5 * (p0_xy + p1_xy)
                if min(
                    float(np.linalg.norm(p0_xy - p_bin[:2])),
                    float(np.linalg.norm(mid_xy - p_bin[:2])),
                    float(np.linalg.norm(p1_xy - p_bin[:2])),
                ) < min_d:
                    continue
                if p0_xy[0] > p_bin[0] - 0.03 and abs(float(p0_xy[1] - p_bin[1])) < 0.15:
                    continue
                if not (0.26 <= p0_xy[0] <= 0.72 and -0.24 <= p0_xy[1] <= 0.55):
                    continue
                if not (0.32 <= p1_xy[0] <= 0.65 and -0.24 <= p1_xy[1] <= 0.42):
                    continue
                if self.exec_push(p0_xy, p1_xy, u_xy, p_bin=p_bin):
                    return True
            return False

        # Wide front-left & mid-left rescue
        if (sp[0] < 0.43 and sp[1] > 0.10) or (sp[0] < 0.54 and sp[1] > 0.18):
            ang_list = (-35, -50, -20, -65, -5, 10, -80, 25) if sp[1] > 0.20 else (15, 5, 25, -5, -20, -40, 35, -60)
            for bo_fl in (0.040, 0.026):
                for ang_fl in ang_list:
                    u_fl = np.array([math.cos(math.radians(ang_fl)), math.sin(math.radians(ang_fl))])
                    p0_fl = sp[:2] - bo_fl * u_fl
                    p1_fl = sp[:2] + 0.140 * u_fl
                    if 0.20 <= p0_fl[0] <= 0.65 and 0.34 <= p1_fl[0] <= 0.63 and -0.15 <= p1_fl[1] <= 0.42:
                        if self.sweep_segment(p0_fl, p1_fl, p_bin):
                            return True

        d_t = float(np.linalg.norm(sp[:2] - target_xy))
        if d_t < (0.030 if force else 0.045):
            return False
        u_base = unit(target_xy - sp[:2]) if d_t >= 0.02 else np.array([0.74, 0.67])
        degs = (30, -30, 55, -55, 0, 75, -75) if escape else (0, 25, -25, 50, -50, 75, -75)
        for back_off in (0.044,):
            for d_deg in degs:
                u_try = Rotation.from_euler("z", d_deg, degrees=True).as_matrix()[:2, :2] @ u_base
                p0_xy = sp[:2] - back_off * u_try
                step_d = 0.105 if escape else max(0.032, min(d_t - 0.016, 0.14))
                p1_xy = sp[:2] + step_d * u_try
                if not (0.22 <= p0_xy[0] <= 0.70 and -0.26 <= p0_xy[1] <= 0.55):
                    continue
                if not (0.36 <= p1_xy[0] <= 0.64 and -0.22 <= p1_xy[1] <= 0.40):
                    continue
                if self.sweep_segment(p0_xy, p1_xy, p_bin):
                    return True
        return False
