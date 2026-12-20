"""Auto-generated checkpoint sidecar for subgraph `thread_needle`.

Do not edit. The original builder block is preserved verbatim
below so the harness can re-exec it and capture predicate
lambdas with their original closure cells.
"""

from __future__ import annotations

import math

import numpy as np

from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

# --- original builder block ---
"""Checkpoint predicates (diagnostic, validate=True). Each is self-contained."""


def needle_in_jaws(world):
    names = [n for n in world.body_names() if "needle" in n]
    if not names:
        return False
    contacts = [str(x) for x in world.body(names[0]).contacts]
    return any(("finger" in x) or ("gripper" in x) or ("robot" in x) for x in contacts)


def needle_staged(world):
    import numpy as np
    names = [n for n in world.body_names() if "needle" in n]
    if not names:
        return False
    body = world.body(names[0])
    contacts = [str(x) for x in body.contacts]
    held = any(("finger" in x) or ("gripper" in x) or ("robot" in x) for x in contacts)
    # table top is z = 0.800 world = -0.112 in the robot-base frame
    lifted = float(np.asarray(body.position)[2]) > -0.112 + 0.10
    return held and lifted


def shaft_in_ring(world):
    import numpy as np
    from scipy.spatial.transform import Rotation

    def place(name, local):
        body = world.body(name)
        q = np.asarray(body.quaternion_wxyz, dtype=float)
        r = Rotation.from_quat([q[1], q[2], q[3], q[0]])
        return np.asarray(body.position, dtype=float) + r.apply(local)

    needle = [n for n in world.body_names() if "needle" in n]
    tripod = [n for n in world.body_names() if "tripod" in n]
    if not needle or not tripod:
        return False
    shaft = place(needle[0], [0.0, -0.02, 0.0])
    ring = place(tripod[0], [0.0, 0.0, 0.088])
    return float(np.linalg.norm(shaft - ring)) < 0.012


def needle_diag(world):
    import numpy as np
    out = {"bodies": list(world.body_names())}
    for key in ("needle", "tripod"):
        names = [n for n in world.body_names() if key in n]
        if names:
            body = world.body(names[0])
            out[key] = {
                "position": [float(v) for v in np.asarray(body.position)],
                "quaternion_wxyz": [float(v) for v in np.asarray(body.quaternion_wxyz)],
                "contacts": [str(x) for x in body.contacts][:12],
            }
    try:
        out["gripper_open_fraction"] = float(world.robot().gripper_open_fraction)
    except Exception as exc:  # noqa: BLE001
        out["robot_error"] = str(exc)
    return out

sg = Subgraph(name='thread_needle', skill='placing-held-feature')
sg.add_checkpoint('shaft_centre_in_ring', shaft_in_ring, diagnostics=needle_diag, rationale='needle shaft centre within 12 mm of the ring centre', validate=True)
# --- end original builder block ---

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(
        name=_c.name,
        subgraph=sg.name,
        predicate=_c.predicate,
        diagnostics_fn=_c.diagnostics,
        rationale=_c.rationale,
        validate=_c.validate,
        weight=_c.weight,
    )
    for _c in sg._checkpoints
]
