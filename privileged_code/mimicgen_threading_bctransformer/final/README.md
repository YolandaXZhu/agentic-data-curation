# MimicGen Threading D1: final privileged code

The initial graph with smaller, consistent wrist turns (see `../CHANGES.md`). `workflow/workflow.json` is the graph,
`workflow/scripts/` the node scripts; only `workflow/scripts/grasp_needle/plan_grasp.py` (no extra 2π windings
unless needed, turn weight 0.3 -> 1.0) and `workflow/workflow.json` (yaw rate capped at 0.25 rad/step in
`rotate_align` and `transit`, `transit` up to 90 steps) changed. It reads simulator object poses (needle and tripod)
and the robot's proprioception.

Top-level nodes: `grasp`, `carry`, `thread`, `done`, `abort`.

Held-out success: 495/500 (99.0%). Remaining failures: node_error: thread_needle.insert (5).

The final code data add noise injection (0.05) and hand pushes in every stage, set in `scripts/settings.py`.
