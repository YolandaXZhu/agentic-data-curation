"""Slide the bin clear of the paper by the rim. No simulator state changes."""
from typing import TypedDict
import numpy as np
from scipy.spatial.transform import Rotation
from gap import NodeContext


class Output(TypedDict):
    attempted: bool
    displacement: float


def to_pose(p: np.ndarray, R: np.ndarray) -> dict:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return {
        "position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
        "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)},
    }


def pos_of(ctx: NodeContext, name: str) -> np.ndarray:
    p = ctx.tool("sim.get_object_pose", object_name=name)["pose"]["position"]
    return np.array([p["x"], p["y"], p["z"]], dtype=float)


def solve_ik(ctx: NodeContext, arm: int, pos: np.ndarray, R: np.ndarray, seed: np.ndarray) -> tuple[bool, np.ndarray]:
    sol = ctx.tool(
        "motion.plan_joint",
        target_pose=to_pose(pos, R),
        arm_id=arm,
        start_joints=seed.tolist(),
    )
    return bool(sol["ok"]), np.asarray(sol["joint_config"]["positions"], dtype=float)


def run(ctx: NodeContext) -> Output:
    state = ctx.tool("robot.get_command")
    cmd = np.asarray(state["command"], dtype=float)
    home_left = np.asarray(state["home_q"][0], dtype=float)
    up = np.array([0., 0., 1.])

    def move(q, aperture, steps):
        a = cmd[:7].copy()
        b = np.r_[q, aperture]
        count = max(steps, int(np.ceil(np.max(np.abs(b[:6] - a[:6])) / .045)))
        for i in range(1, count + 1):
            t = i / count
            cmd[:7] = a + (b - a) * t
            ctx.tool("robot.step_joint_targets", action=cmd.tolist())

    move(cmd[:6], 1., 15)
    start = pos_of(ctx, "bin_container")
    info = ctx.tool("sim.evaluate_condition", condition={"success": {}})["diagnostics"]["detail"]
    target = np.array([.735, .075, start[2]])
    shift = target - start
    if np.linalg.norm(shift) < .045:
        return dict(attempted=False, displacement=0.)
    for angle in (135, 155, 115):
        radial = Rotation.from_rotvec(up * np.deg2rad(angle)).apply([1., 0., 0.])
        side = np.cross(up, radial)
        rim = start + radial * (info["bin_radius"] - .003) + up * (info["bin_top_y"] - .012)
        frame = np.stack([radial, -side, -up], axis=1)
        for pitch in (.55, .75):
            R = Rotation.from_rotvec(side * pitch).as_matrix() @ frame
            q = home_left
            path = []
            for pos in [rim + .065 * up, rim, *[rim + t * shift + .009 * up for t in np.linspace(0, 1, 11)],
                        rim + shift, rim + shift + .065 * up]:
                ok, q_next = solve_ik(ctx, 0, pos, R, q)
                if not ok or (path and np.max(np.abs(q - q_next)) > .75):
                    break
                q = q_next
                path.append(q)
            if len(path) != 15:
                continue
            move(path[0], .85, 28)
            move(path[1], .85, 18)
            move(path[1], 0., 10)
            move(path[1], 0., 6)
            for q in path[2:-2]:
                move(q, 0., 5)
            move(path[-2], 0., 6)
            move(path[-2], .85, 10)
            move(path[-1], .85, 15)
            move(home_left, 1., 28)
            end = pos_of(ctx, "bin_container")
            return dict(attempted=True, displacement=float(np.linalg.norm(end - start)))
    return dict(attempted=False, displacement=0.)
