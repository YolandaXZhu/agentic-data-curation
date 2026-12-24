"""Pre-corral reachable paper scraps into the central staging zone with the left-held brush."""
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
    rem0, _ = sl.active_remaining_scraps(ctx)
    p_bin, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name="bin_container"))
    n_cor = 0
    order = sorted(
        rem0,
        key=lambda s: -float(
            np.linalg.norm(
                sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))[0][:2] - sl.STAGE_XY
            )
        ),
    )
    for s in order:
        sp, _ = sl.pose_pr(ctx.tool("sim.get_object_pose", object_name=s))
        if sp[1] >= -0.20 and float(np.linalg.norm(sp[:2] - sl.STAGE_XY)) > 0.055:
            if brush.corral_scrap_to(s, sl.STAGE_XY, p_bin):
                n_cor += 1
    sl.move_left_safe(ctx, home_q[0], home_q[0], 0.0, min_steps=8)
    return {"corralled": n_cor}
