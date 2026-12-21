"""Park bin_container cleanly upright toward +X so the sweeping zone and pour workspace stay open."""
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
    parked: bool
    z_dp_rest: float
    dp_scale: float
    br_scale: float


def run(ctx: NodeContext) -> Output:
    home_q = sl.get_home_q(ctx)
    sl.hold(ctx, 0, 1.0, n=18)

    parked = False
    start, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
    rem0, info = sl.active_remaining_scraps(ctx)
    scraps_xy = [sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))[0][:2] for s in rem0]
    start_clear = min((float(np.linalg.norm(start[:2] - sxy)) for sxy in scraps_xy), default=1.0)

    if 0.715 <= start[0] <= 0.750 and -0.01 <= start[1] <= 0.06 and start_clear >= 0.160:
        parked = True
    else:
        # Straight-back +X push (strictly <= 0.055m lateral Y shift so bin stays 100% upright!)
        ty_pref = float(np.clip(start[1], max(-0.02, start[1] - 0.05), min(0.06, start[1] + 0.05)))
        tx_cap = min(0.745, float(start[0]) + 0.120)
        targets = [(tx_cap, ty_pref), (min(0.730, tx_cap), ty_pref), (min(0.730, tx_cap), float(start[1]))]
        for tx, ty in targets:
            target = np.array([tx, ty, start[2]])
            shift = target - start
            if float(np.linalg.norm(shift)) < 0.025:
                parked = True
                break
            n_wp = max(10, int(np.ceil(float(np.linalg.norm(shift)) / 0.014)))
            for angle in (135, 155, 115, 95, 170):
                radial = Rotation.from_rotvec(sl.UP * np.deg2rad(angle)).apply([1.0, 0.0, 0.0])
                side = np.cross(sl.UP, radial)
                rim = start + radial * (info["bin_radius"] - 0.003) + sl.UP * (info["bin_top_y"] - 0.012)
                frame = np.stack([radial, -side, -sl.UP], axis=1)
                for pitch in (0.55, 0.75):
                    R = Rotation.from_rotvec(side * pitch).as_matrix() @ frame
                    q = home_q[0]
                    path = []
                    pts = [
                        rim + 0.085 * sl.UP,
                        rim,
                        *[rim + t * shift + 0.008 * sl.UP for t in np.linspace(0.0, 1.0, n_wp)],
                        rim + shift,
                        rim + shift + 0.110 * sl.UP,
                    ]
                    for pos in pts:
                        ok, q_next = sl.ik(ctx, 0, pos, R, q)
                        if not ok or (path and float(np.max(np.abs(q - q_next))) > 0.75):
                            break
                        q = q_next
                        path.append(q)
                    if len(path) != len(pts):
                        continue
                    sl.move_q(ctx, 0, path[0], 0.85, max_step=0.070, min_steps=9, settle=1)
                    sl.move_q(ctx, 0, path[1], 0.85, max_step=0.050, min_steps=8, settle=2)
                    sl.hold(ctx, 0, 0.0, n=9)
                    for qp in path[2:-2]:
                        sl.move_q(ctx, 0, qp, 0.0, max_step=0.055, min_steps=3, settle=0)
                    sl.move_q(ctx, 0, path[-2], 0.0, max_step=0.045, min_steps=5, settle=5)
                    sl.hold(ctx, 0, 0.85, n=7)
                    sl.move_q(ctx, 0, path[-1], 0.85, max_step=0.075, min_steps=7, settle=1)
                    sl.move_q(ctx, 0, home_q[0], 1.0, max_step=0.075, min_steps=8, settle=1)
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
