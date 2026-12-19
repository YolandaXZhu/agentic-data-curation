"""Clear active scraps into the receptacle with the grippers, without using the brush."""
from typing import TypedDict
import numpy as np
from scipy.spatial.transform import Rotation
from gap import NodeContext


class Output(TypedDict):
    attempts: int
    lifted: int


class Finished(Exception):
    pass


UP = np.array([0., 0., 1.])


def unit(v):
    return v / np.linalg.norm(v)


def rotate(axis, angle):
    return Rotation.from_rotvec(axis * angle).as_matrix()


def to_pose(p: np.ndarray, R: np.ndarray) -> dict:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return {
        "position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
        "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)},
    }


def pos_of(ctx: NodeContext, name: str) -> np.ndarray:
    p = ctx.tool("sim.get_object_pose", object_name=name)["pose"]["position"]
    return np.array([p["x"], p["y"], p["z"]], dtype=float)


def eval_detail(ctx: NodeContext) -> tuple[bool, dict]:
    res = ctx.tool("sim.evaluate_condition", condition={"success": {}})
    return bool(res["satisfied"]), res["diagnostics"]["detail"]


def solve_ik(ctx: NodeContext, arm: int, pos: np.ndarray, R: np.ndarray, seed: np.ndarray) -> tuple[bool, np.ndarray]:
    sol = ctx.tool(
        "motion.plan_joint",
        target_pose=to_pose(pos, R),
        arm_id=arm,
        start_joints=seed.tolist(),
    )
    return bool(sol["ok"]), np.asarray(sol["joint_config"]["positions"], dtype=float)


def plan(ctx, home_q, p, drop, trial):
    # A reachable grasp is of no use if the same arm cannot clear the bin.
    for arm in (int(p[1] < 0), int(p[1] >= 0)):
        origin = np.array([.2, .36 if arm == 0 else -.36, 1.])
        tangent = unit(np.cross(UP, p - origin))
        dest_axis = unit(np.cross(-UP, drop - origin))
        top = p.copy()
        top[2] = .998
        for incline in (.38, .61, 0.):
            for yaw in ((0., .65, -.65), (.65, -.65, 0.), (-.65, 0., .65), (.35, -.35, 1.0))[trial]:
                x = rotate(UP, yaw) @ tangent
                R = np.stack([x, np.cross(-UP, x), -UP], axis=1)
                approach = rotate(tangent, -incline) @ R
                path = []
                q = home_q[arm]
                for point, rot in ((p + UP * .087, approach), (p, approach), (top, rotate(tangent, -.78) @ R)):
                    ok, q_next = solve_ik(ctx, arm, point, rot, q)
                    if not ok:
                        break
                    q = q_next
                    path.append(q)
                if len(path) < 3:
                    continue
                for pitch in (.90, 1.17, .62):
                    ok, dest = solve_ik(ctx, arm, drop, rotate(dest_axis, pitch) @ R, q)
                    if ok:
                        return arm, *path, dest
    return None


def run(ctx: NodeContext) -> Output:
    state = ctx.tool("robot.get_command")
    command = np.asarray(state["command"], dtype=float)
    home_q = [np.asarray(q, dtype=float) for q in state["home_q"]]
    steps_taken = int(state["steps"])
    max_steps = int(state["max_steps"])
    attempts = lifted = 0

    def move(arm, q, grip, steps):
        nonlocal steps_taken
        part = slice(arm * 7, arm * 7 + 7)
        start = command[part].copy()
        goal = np.r_[q, grip]
        n = max(steps, int(np.ceil(np.abs(start[:6] - q).max() / .055)))
        for t in range(1, n + 1):
            command[part] = start + (goal - start) * (t / n)
            ctx.tool("robot.step_joint_targets", action=command.tolist())
            steps_taken += 1
            done, _ = eval_detail(ctx)
            if done or steps_taken >= max_steps:
                raise Finished

    try:
        move(0, command[:6], 1., 15)
        for trial in range(4):
            _, detail = eval_detail(ctx)
            binned = set(detail.get("scraps_in_bin", []))
            rem = [n for n in detail.get("active_scraps", []) if n not in binned]
            rem.sort(key=lambda n: (round(float(pos_of(ctx, n)[0]), 2), -float(pos_of(ctx, n)[1])))
            for name in rem:
                _, cur = eval_detail(ctx)
                if name in cur.get("scraps_in_bin", []):
                    continue
                p = pos_of(ctx, name)
                if not .72 <= p[2] <= .80:
                    continue
                p[2] = 0.769 if trial == 0 else 0.773
                drop = pos_of(ctx, "bin_container")
                drop[2] = 1.015
                solution = plan(ctx, home_q, p, drop, trial)
                if solution is None:
                    continue
                arm, above, low, high, dest = solution
                attempts += 1
                move(arm, above, 1., 22)
                move(arm, low, 1., 22)
                move(arm, low, 1., 5)
                move(arm, low, 0., 10)
                move(arm, low, 0., 6)
                move(arm, above, 0., 23)
                if pos_of(ctx, name)[2] > p[2] + .045:
                    lifted += 1
                    move(arm, high, 0., 18)
                    move(arm, dest, 0., 37)
                    move(arm, dest, 0., 5)
                    move(arm, dest, 1., 8)
                    move(arm, dest, 1., 10)
                else:
                    move(arm, above, 1., 6)
                move(arm, home_q[arm], 1., 28)
    except Finished:
        pass
    return dict(attempts=attempts, lifted=lifted)
