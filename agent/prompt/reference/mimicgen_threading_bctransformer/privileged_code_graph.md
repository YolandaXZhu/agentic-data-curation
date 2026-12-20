# GaP graph privileged code (`workflow/` in a privileged code folder)

```
Demo collection from GaP graph privileged code (CODE_DIR/workflow/workflow.json) for robosuite-family tasks.

Graph privileged code folder:

    CODE_DIR/workflow/          the GaP workflow (workflow.json, scripts/, checkpoints/ ...)
    CODE_DIR/skills/            optional: skill bundles the workflow uses (CODE_DIR is then a GaP registry root)
    CODE_DIR/gap_program.json   optional: {"skill_registries": [extra registry roots, searched after CODE_DIR],
                                              "step_objects": {"<node or subgraph name>": "<body name>"},
                                              "self_learning": {"task": TASK_JSON, "profile": "vision"},
                                              "sys_path": [paths put first on the import path, e.g. a GaP copy],
                                              "env": {"NAME": "value"}}   (both applied in every worker before GaP loads;
                                                                           paths may use environment variables)

Vision graphs (`self_learning` set): the graph runs in the environment, camera view and tool set it was authored in
(the sim_adapters backend for TASK_JSON, a task file relative to sim_adapters/tasks/ or to the program folder: env
built from the benchmark's env_args, calibrated RGB-D cameras, vision tool filter), exactly as
`python -m sim_adapters.rollout` runs it. That env is state-identical to the benchmark's. Recorded observations still come from the lockstep benchmark Env.

The graph runs through GaP's robosuite connector on the benchmark's own environment (`make_env(task)`), seeded
exactly like the scripted privileged code (scene seed SEED_START + i; the connector seeds numpy/random and resets).
Every control step records the robomimic observation the benchmark's Env reports (what eval.py feeds a policy:
a second Env stepped in lockstep with the same commands, observed the way eval.py observes), the flat sim state and
the command the graph sent. The episode ends at the first successful step (like the
scripted collector and the official demos) or when the graph finishes. Only successful episodes are written.

Benchmarks whose Env is history-dependent (LIBERO: a reused env re-randomizes its fixtures) set
`FRESH_ENV_PER_EPISODE = True` in their env module: the recording Env is then built anew for every episode. A
module may also define `record_obs(obs) -> {key: array}` (the per-step arrays written under obs/, e.g. LIBERO's
official layout: agentview_rgb / eye_in_hand_rgb stored upside down, ee_states, gripper_states) and
`GRAPH_OBS = "image"` (the recording Env renders the policy's camera images live; LIBERO: they are exactly the
frames eval.py feeds a policy, so no re-render from states is needed).

Privileged code steps are GaP nodes: `step_names` holds the full node ids (`<subgraph>.<node>`) in the order they first
ran, `step_index` the node running at each step (the innermost node that started last and has not finished).
`--perturb STEP:...` matches a node id, its node name, or its subgraph name. `--action-noise` / `--perturb` are
applied between the graph and the simulator; the recorded action is always the graph's own command. Hand pushes
are closed-loop on the measured hand (perturb.py, track mode); an object push moves the step's `step_objects` body
or, for a step with none, the free body nearest to the hand.
```

## GaP on this task

- The graph talks to the robot only through GaP's robosuite connector: robot tools (`robot.get_ee_pose`,
  `robot.go_to_pose`, `robot.go_to_pose_cartesian`, `robot.open_gripper` / `robot.close_gripper`, ...) and the tools of
  its skill registry. The graph may read the cameras and also the simulator's state through the read-only `sim.*` tools. Motion tools turn a
  target pose into a sequence of the 7-number OSC commands described in `reference/scripted_privileged_code.md`; those commands
  are what a demonstration records. Poses are in the connector frame (the robot base), TCP convention of the connector.
- `privileged_code/base/README.md` describes the initial privileged code.
- Privileged code folder with `workflow/workflow.json` is run as a graph; `skills/` beside it is its skill registry and
  `gap_program.json` names the harness that runs it. Graph privileged code runs on the GPU machine (`fx collect`,
  `fx code-check`).
