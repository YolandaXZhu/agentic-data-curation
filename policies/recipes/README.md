# Training recipes

Each policy is trained with its fixed recipe: network, observations, optimizer, batch size, learning-rate schedule
and augmentation are never changed. The coding agent could change only the training length (up to 5x the official
length; 8x for the VLA rows), which saved checkpoint is evaluated, the number of actions executed per predicted
chunk at evaluation time, and the data. `policies/train.py --policy NAME` reads the file below; `--steps` sets the
length (epochs for `act_official` and `dp_robotwin`).

| setting | policy | recipe | official length | final run (what the agent changed) |
|---|---|---|---|---|
| robomimic_square_bcrnn | bcrnn | `bcrnn_robomimic.yaml` | 200k steps | 400k steps (2x), last checkpoint, seed 1; 200 demos |
| mimicgen_three_piece_assembly_bctransformer | bctransformer | `bctransformer_mimicgen.yaml` | 200k steps | 1M steps (5x), last checkpoint, seed 1; 1,000 demos |
| mimicgen_threading_bctransformer | bctransformer | `bctransformer_mimicgen.yaml` | 200k steps | official length, last checkpoint, seed 101; 866 demos (two collections of 500) |
| robotwin_pick_dual_bottles_dp | dp_robotwin | `dp_robotwin.yaml` | 600 epochs | official length, last checkpoint, seed 104; 100 demos (official 50) |
| mimicgen_kitchen_dp | dp | `dp_lerobot.yaml` | 100k steps | 500k steps (5x), last checkpoint, seed 104; 982 demos |
| yamlab_put_pot_on_cooktop_dp | dp | `dp_lerobot.yaml` | 100k steps | official length, last checkpoint, seed 105; 12 actions per chunk (default 8); 100 demos |
| aloha_insertion_act | act_official | `act_official_aloha.json` | 2000 epochs | 600 epochs, last checkpoint, seed 101; 507 demos (official 50) |
| mimicgen_coffee_act | act | `act_lerobot.yaml` | 100k steps | 100k recipe, checkpoint at 50k, seed 101; 2 actions per chunk (default 20); 992 demos |
| vabar_scissor_hanging_act | act | `act_lerobot.yaml` | 100k steps | official length, last checkpoint, seed 202; 1,000 demos (official 200) |
| maniskill_lift_peg_upright_act | act | `act_lerobot.yaml` | 100k steps | 100k recipe, checkpoint at 80k, seed 101; 1,000 demos |
| robosimstudio_insert_plate_act | act | `act_lerobot.yaml` | 100k steps | 100k recipe, checkpoint at 50k, seed 101; 40 actions per chunk (default 20); 1,000 demos |
| robosimstudio_tape_in_drawer_act | act | `act_lerobot.yaml` | 100k steps | 100k recipe, checkpoint at 20k, seed 202; 1,200 demos |
| libero_long_smolvla | smolvla | `smolvla_libero.yaml` | 25k steps | 200k steps (8x), last checkpoint, seed 14; 25 actions per chunk; 3,099 demos (official 379) |
| robotwin_5task_pi05 | pi05 | `pi05_robotwin_full.yaml` (full fine-tune) | 40k steps | official length for all three data sets, last checkpoint (EMA), seed 101; 950 demos (official 250); 4xH200 FSDP |
| abc_sim_sweep_dit | abc_dit | `abc_dit_sim_task.yaml` | 25k steps (initial code data: 20k) | 60k steps (2.4x), mean of the 55k, 57.5k and 60k checkpoints, seed 101; 1,800 demos (official 1,089) |

Notes
- `act_lerobot.yaml` is one recipe for all ACT image rows; only the dataset keys differ (`--opt image_keys=...
  proprio_keys=... student_env=...`, set per setting in `scripts/settings.py`).
- `act_lerobot.yaml` trains with bf16 autocast (`amp: true`) on GPUs with native bf16 (compute capability 8.0 and
  above, e.g. A100, L40S, H100) and in fp32 on older GPUs (e.g. V100), where bf16 is emulated.
- Schedules defined in steps are scaled with the length where the recipe says so (SmolVLA warm-up and decay; ACT
  warm-up for shorter runs); epoch-based schedules are left as they are.
- `official/` holds the published configurations the recipes reproduce (LeRobot's `smolvla_libero` train config).
