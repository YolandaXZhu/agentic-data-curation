"""Inverse kinematics and motion plans for the two I2RT YAM 6-DoF arms in ABC-Sim.

Evaluated on a private ``MjData`` of the env's live ``MjModel`` (automatically rebound whenever a
task randomizer reloads the XML on reset). Damped least squares IK via ``mujoco.mj_jac``; dense
joint trajectories at the env's control rate (~30 Hz).
"""
from __future__ import annotations

import math
import threading
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .env import ARM_DOF, CONTROL_HZ


def pose_to_pr(pose: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """GaP pose {position:{x,y,z}, rotation:{w,x,y,z}} (or [x,y,z,qw,qx,qy,qz]) -> (p, R or None)."""
    if isinstance(pose, dict) and "pose" in pose and "position" not in pose:
        pose = pose["pose"]
    if isinstance(pose, dict):
        pos = pose["position"]
        p = np.array([pos["x"], pos["y"], pos["z"]] if isinstance(pos, dict) else pos, dtype=np.float64)
        rot = pose.get("rotation")
        if rot is None:
            return p, None
        q = [rot["w"], rot["x"], rot["y"], rot["z"]] if isinstance(rot, dict) else list(rot)
    else:
        v = np.asarray(pose, dtype=np.float64).reshape(-1)
        p, q = v[:3], (v[3:7] if len(v) >= 7 else None)
        if q is None:
            return p, None
    q = np.asarray(q, dtype=np.float64)
    return p, Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def pr_to_pose(p: np.ndarray, R: np.ndarray) -> dict:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return {
        "position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
        "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)},
    }


class ArmKinematics:
    """FK/IK for both YAM arms on a private MjData of the env's live model. Thread-safe."""

    def __init__(self, env: Any):
        self.env = env
        self.model = None
        self.data = None
        self._gen = -1
        self.lock = threading.Lock()
        self._ensure_model()

    def _ensure_model(self) -> None:
        if self._gen != self.env.model_generation or self.model is not self.env.model:
            self.model = self.env.model
            self.data = mujoco.MjData(self.model)
            self._gen = self.env.model_generation

    def _control_hz(self) -> float:
        return float(getattr(self.env, "control_hz", CONTROL_HZ))

    def _home_q(self, arm: int) -> np.ndarray:
        return np.asarray(self.env.home_q[int(arm)], dtype=np.float64).copy()

    # --- FK ---------------------------------------------------------------------
    def _set(self, arm: int, q: np.ndarray) -> None:
        self._ensure_model()
        self.data.qpos[self.env.arm_qadr[arm]] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)  # cdof, needed by mj_jac

    def _tcp(self, arm: int) -> tuple[np.ndarray, np.ndarray]:
        b = self.env.gripper_body[arm]
        R = self.data.xmat[b].reshape(3, 3).copy()
        return self.data.xpos[b] + R @ self.env.tcp_offsets[arm], R

    def fk(self, arm: int, q) -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            self._set(int(arm), np.asarray(q, dtype=np.float64)[:ARM_DOF])
            return self._tcp(int(arm))

    # --- IK ---------------------------------------------------------------------
    def _dls(
        self,
        arm: int,
        p_goal: np.ndarray,
        R_goal: np.ndarray | None,
        q0: np.ndarray,
        iterations: int = 200,
        damping: float = 1e-3,
    ) -> tuple[np.ndarray, float, float]:
        self._ensure_model()
        lo, hi = self.env.arm_limits[arm].T
        dofs = self.env.arm_dofadr[arm]
        b = self.env.gripper_body[arm]
        q = np.clip(q0.copy(), lo, hi)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        perr = rerr = np.inf
        for _ in range(iterations):
            self._set(arm, q)
            p, R = self._tcp(arm)
            e_p = p_goal - p
            perr = float(np.linalg.norm(e_p))
            if R_goal is not None:
                e_r = Rotation.from_matrix(R_goal @ R.T).as_rotvec()
                rerr = float(np.linalg.norm(e_r))
                err = np.concatenate([e_p, 0.3 * e_r])
            else:
                rerr = 0.0
                err = e_p
            if perr < 1e-4 and rerr < 1e-3:
                break
            mujoco.mj_jac(self.model, self.data, jacp, jacr, p, b)
            J = jacp[:, dofs] if R_goal is None else np.vstack([jacp[:, dofs], 0.3 * jacr[:, dofs]])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(J.shape[0]), err)
            n = float(np.max(np.abs(dq)))
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, lo, hi)
        return q, perr, rerr

    def solve(
        self,
        arm: int,
        p_goal: np.ndarray,
        R_goal: np.ndarray | None,
        seed=None,
        *,
        pos_tol: float = 0.002,
        rot_tol: float = 0.02,
    ) -> dict:
        """Best IK solution over several seeds. Returns {q, position_error_m, rotation_error_rad, ok}."""
        arm = int(arm)
        home = self._home_q(arm)
        seeds = []
        if seed is not None:
            seeds.append(np.asarray(seed, dtype=np.float64)[:ARM_DOF])
        seeds.append(home)
        rng = np.random.default_rng(0)
        lo, hi = self.env.arm_limits[arm].T
        seeds += [np.clip(home + rng.normal(0, 0.5, ARM_DOF), lo, hi) for _ in range(4)]
        best = None
        with self.lock:
            for s in seeds:
                q, pe, re = self._dls(arm, p_goal, R_goal, s)
                ok = pe <= pos_tol and re <= rot_tol
                dist = float(np.linalg.norm(q - seeds[0]))
                key = (not ok, pe + 0.05 * re if not ok else dist)
                if best is None or key < best[0]:
                    best = (key, q, pe, re, ok)
                if ok and seed is not None and s is seeds[0]:
                    break
        _, q, pe, re, ok = best
        return {"q": q, "position_error_m": pe, "rotation_error_rad": re, "ok": bool(ok)}

    # --- plans ------------------------------------------------------------------
    def plan_linear(
        self,
        arm: int,
        q_start,
        p_goal: np.ndarray,
        R_goal: np.ndarray | None,
        *,
        speed_mps: float = 0.2,
        min_steps: int = 1,
    ) -> dict:
        arm = int(arm)
        hz = self._control_hz()
        q_start = np.asarray(q_start, dtype=np.float64)[:ARM_DOF]
        p0, R0 = self.fk(arm, q_start)
        R1 = R0 if R_goal is None else R_goal
        dist = float(np.linalg.norm(p_goal - p0))
        ang = float(np.linalg.norm(Rotation.from_matrix(R1 @ R0.T).as_rotvec()))
        n = max(
            int(min_steps),
            int(math.ceil(dist / max(speed_mps / hz, 1e-5))),
            int(math.ceil(ang / (1.5 / hz))),
            1,
        )
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1])))
        q = q_start.copy()
        waypoints, worst_p, worst_r = [], 0.0, 0.0
        for k in range(1, n + 1):
            s = k / n
            s = 0.5 - 0.5 * math.cos(math.pi * s)  # ease in/out
            p = p0 + s * (p_goal - p0)
            R = slerp([s]).as_matrix()[0]
            sol = self.solve(arm, p, None if R_goal is None else R, seed=q)
            if not sol["ok"]:
                worst_p = max(worst_p, sol["position_error_m"])
                worst_r = max(worst_r, sol["rotation_error_rad"])
            q = sol["q"]
            waypoints.append({"positions": [float(v) for v in q]})
        final = self.solve(arm, p_goal, R_goal, seed=q)
        return {
            "waypoints": waypoints,
            "arm_id": arm,
            "steps": n,
            "position_error_m": final["position_error_m"],
            "rotation_error_rad": final["rotation_error_rad"],
            "worst_path_position_error_m": worst_p,
            "worst_path_rotation_error_rad": worst_r,
            "ok": bool(final["ok"] and worst_p < 0.005),
        }

    def plan_joint(
        self, arm: int, q_start, q_goal, *, max_joint_speed: float = 1.5, min_steps: int = 1
    ) -> dict:
        hz = self._control_hz()
        q_start = np.asarray(q_start, dtype=np.float64)[:ARM_DOF]
        q_goal = np.asarray(q_goal, dtype=np.float64)[:ARM_DOF]
        span = float(np.max(np.abs(q_goal - q_start)))
        n = max(int(min_steps), int(math.ceil(span / max(max_joint_speed / hz, 1e-6))), 1)
        waypoints = []
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * k / n)
            waypoints.append({"positions": [float(v) for v in q_start + s * (q_goal - q_start)]})
        return {"waypoints": waypoints, "arm_id": int(arm), "steps": n}
