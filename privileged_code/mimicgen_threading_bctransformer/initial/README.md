# MimicGen Threading D1: initial privileged code

GaP privileged code written by the coding agent (scripts/write_initial_code.py, profile privileged).
`workflow/workflow.json` is the graph, `workflow/scripts/` the node scripts. It reads simulator object poses
(needle and tripod) and the robot's proprioception.

Top-level nodes: `grasp`, `carry`, `thread`, `done`, `abort`.

Held-out success: 497/500 (99.4%). Remaining failures: node_error: thread_needle.insert (3).
