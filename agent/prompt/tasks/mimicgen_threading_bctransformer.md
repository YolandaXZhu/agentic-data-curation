<!-- mimicgen_threading_bctransformer: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py mimicgen_threading_bctransformer` writes the prompt -->

## A_POLICY

a BC-Transformer policy

## POLICY

BC-Transformer

## TASK_NAME

MimicGen Threading

## HELDOUT_N

200

## TARGET

199

## BENCH_DEMOS

1,000

## DATA_LIMIT

Every training, and so every submitted policy, uses at most 1,000 demonstrations; you may collect more and choose which to train on.

## MAX_LENGTH

5x

## TASK

- **Robot and scene:** one Panda arm (robosuite / MimicGen `Threading_D1`).
- **Task goal:** pick up the needle and thread it through the ring of the tripod.
- **Success check:** the simulator's own check (the needle shaft within the ring radius of the ring centre).
- **Episode length:** at most 400 control steps (20 s at 20 Hz).

## POLICY_IO

- **Policy:** robomimic BC-Transformer.
- **Observations:** the low-dimensional state of the benchmark data: the hand pose and gripper (`robot0_eef_pos` (3), `robot0_eef_quat` (4), `robot0_gripper_qpos` (2)) and `object` (the task's object
  poses), the last 10 control steps of them.
- **Actions:** 7 numbers per control step: the arm's operational-space delta command (3 translation, 3 rotation, each in [-1, 1], where 1 is 5 cm or 0.5 rad per step) and the gripper command (+1 closes, -1 opens), exactly the action a demonstration records; 20 control steps per second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`), plus the GaP skill bundles it may use (`skills/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 497 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

1,000 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **29.5%** of the 200 held-out evaluation scenes.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run), `scripted_privileged_code.md` (the interface of scripted privileged code, this task's privileged state and action space, and optional helpers), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

## BUDGET_DEMOS

10,000

## TRAIN_UNIT

steps

## BUDGET_TRAIN

8,000,000

## FULL_TRAININGS

40

## FULL_LENGTH

200,000

## BUDGET_SUBMISSIONS

3

## NOISE_UNITS

in action units, where 1 is 5 cm or 0.5 rad per step

## RECIPE

robomimic BC-Transformer on the low-dimensional observations above: a 6-layer, 512-wide transformer with 8
  heads over the last 10 observations, a GMM head with 5 modes, AdamW lr 1e-4 with weight decay 0.01 decayed linearly
  to 1e-5 over the first 100 epochs, batch 100, 2,000 epochs of 100 steps = 200,000 steps, checkpoints every 10% of the
  run.

## STEP_MEANING

a checkpoint's training step

## WITHOUT

chunks

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## COST_COLLECT

no measured time (only successful demonstrations are kept and charged)

## COST_TRAIN

a few hours on one GPU slot (several trainings share a GPU)

## COST_EVAL

a few minutes when the policy succeeds, more when episodes fail
