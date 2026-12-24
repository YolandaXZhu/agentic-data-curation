<!-- abc_sim_sweep_dit: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py abc_sim_sweep_dit` writes the prompt -->

## A_POLICY

an ABC-DiT policy

## POLICY

ABC-DiT

## TASK_NAME

ABC-Sim Sweep Away Paper Scraps from Table

## HELDOUT_N

200

## TARGET

195

## BENCH_DEMOS

500

## DATA_LIMIT

Every training, and so every submitted policy, uses at most 3,000 demonstrations; you may collect more and choose which to train on.

## MAX_LENGTH

5x

## TASK

- **Robot and scene:** two I2RT YAM 6-DoF arms with parallel grippers in ABC-Sim (`amazon-far/abc`, CPU MuJoCo 3.8), task `sweep_away_paper_scraps_from_table`.
- **Task goal:** grasp the brush and dustpan, sweep all active crumpled paper scraps from the tabletop into the dustpan, and dump them into the bin container. Do not directly pinch/pick up paper scraps with the grippers to bypass the brush and dustpan.
- **Randomization:** each episode randomizes the number of active scraps (2, 3, or 4), object poses, orientations, and scales for the scraps, bin container, brush, and dustpan via ABC-Sim's `SweepRandomizer`.
- **Success check:** ABC-Sim's native `SweepEvaluator` reporting `ever_success = True` (all active scraps inside the bin container) at any control step.
- **Episode length:** up to 236 chunks x 15 actions = 3,540 control steps (~118 s at 30 Hz) for both policy evaluation and privileged code.

## POLICY_IO

- **Policy:** ABC-DiT (`abc_dit_xl_200k_model.pt`, 2.0B flow-matching DiT with a DINOv3 ViT-B/16 vision backbone and CLIP ViT-B/32 text embedder), finetuned with the official `sim_task` recipe.
- **Observations:** three RGB cameras (`top`, `left`, `right`, rendered at 168x224 and letterbox-padded to 224x224), the 14-D proprioceptive state (`[left_q(6), left_grip, right_q(6), right_grip]`), and the text prompt `"sim sweep away paper scraps from the table"`.
- **Actions:** 14 numbers per control step at ~30 Hz: absolute joint-position targets for both YAM arms (radians) and normalized parallel gripper targets (0 closed, 1 open), predicted in chunks of 30 actions.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). Its report (`reference/privileged_code_README.md`) gives its results when it was written. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on ABC-Sim (how: `reference/privileged_code_graph.md`).

## START_DATA

500 demonstrations collected from `privileged_code/base` (successful episodes only), replayed into the ABC training episode layout (`abc/train_sim/` and `abc/val_sim/`).

## START_POLICY

1 policy finetuned from `abc_dit_xl_200k_model.pt` with the official recipe on `initial` (20,000 of its 25,000 steps, training seed 101), saving checkpoints every 5,000 steps.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

## BUDGET_DEMOS

10,000

## TRAIN_UNIT

steps

## BUDGET_TRAIN

300,000

## FULL_TRAININGS

15

## FULL_LENGTH

20,000

## BUDGET_SUBMISSIONS

3

## NOISE_UNITS

radians, on the 12 arm joint targets; grippers are not noised

## RECIPE

the ADC ABC-DiT single-task sim finetuning recipe (`amazon-far/abc`, `train.py` with `--load-pretrained --mixture-preset sim_task --inherit-ckpt-norm-stats`): 2.0B DiT initialized from `abc_dit_xl_200k_model.pt`, DINOv3 ViT-B/16 vision backbone in bf16, rectified-flow matching with action-prefix conditioning (`max_action_prefix=8`, `prefix_noise_scale=0.05`), chunk length 30, AdamW (lr 1e-4, 1,000-step linear warmup, betas 0.9/0.95, weight decay 0.01, grad clip 10), global batch size 180.

## STEP_MEANING

a checkpoint's gradient step (e.g. `5000`, `10000`, `15000`, `20000`, `swa`, or `last`)

## INFERENCE

real-time chunking (RTC) with `rtc_prefix_length=4` and `execute_chunk_dim=15` actions per 30-action chunk by default; `--n-action-steps K` (4..26) changes the replanning interval, keeping the 3,540-step limit.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## COST_COLLECT

about 5-15 seconds per episode on CPU (only successful demonstrations are kept and charged); code checks run at the same speed

## COST_TRAIN

about 1 hour on 6 GPUs (DDP with `torch.compile` and fused AdamW) for 25,000 steps

## COST_EVAL

about 5-10 minutes for 200 development scenes across 8 GPUs
