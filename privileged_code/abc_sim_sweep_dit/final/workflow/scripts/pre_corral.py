"""Pre-corral reachable paper scraps into a tight staging pile right in front of Station 0."""
from __future__ import annotations

import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweeplib as sl  # noqa: E402


class Output(TypedDict):
    corralled: int


def run(ctx: NodeContext, br_scale: float) -> Output:
    home_q = sl.get_home_q(ctx)
    brush = sl.BrushController(ctx, home_q[0], float(br_scale))
    p_bin, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
    target = np.array([0.510, 0.068])
    n_cor = 0
    for _pass in range(2):
        rem0, _ = sl.active_remaining_scraps(ctx)
        order = sorted(
            rem0,
            key=lambda s: -float(
                np.linalg.norm(
                    sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))[0][:2] - target
                )
            ),
        )
        moved_any = False
        for s in order:
            if not sl.bin_is_upright(ctx):
                break
            sp, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))
            dist = float(np.linalg.norm(sp[:2] - target))
            if sp[1] >= -0.20 and dist > (0.075 if _pass > 0 else 0.055):
                if brush.corral_scrap_to(s, target, p_bin):
                    n_cor += 1
                    moved_any = True
        if not moved_any:
            break
    sl.move_left_safe(ctx, home_q[0], home_q[0], 0.0, min_steps=8)
    return {"corralled": n_cor}
