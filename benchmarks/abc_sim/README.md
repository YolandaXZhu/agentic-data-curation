# ABC-Sim (`amazon-far/abc`)

The released ADC setting for ABC-Sim is `abc_sim_sweep_dit`
(`sweep_away_paper_scraps_from_table`, ABC-DiT finetuned from `abc_dit_xl_200k_model.pt`).
Other task aliases in `common.py` are metadata for authoring new tasks.

## Setup

```bash
bash setup/abc_sim.sh
PY=envs/abc_sim/bin/python
S=abc_sim_sweep_dit
export ABC_ROOT="$PWD/third_party/abc"
"$PY" "$ABC_ROOT/prepare.py" --sim-task sweep_away_paper_scraps_from_table
"$PY" "$ABC_ROOT/prepare.py" --pretrained --cache "$ABC_ROOT/cache"
```

Use the [pinned ABC checkout](https://github.com/amazon-far/abc/blob/d0832d12651d1b260a652861a14648dc5f3660c7/abc_sim/README.md),
MuJoCo 3.8.1, FFmpeg with libx264, and Linux CUDA/EGL for training and evaluation.
Point `ABC_PRETRAINED_CKPT` at `abc_dit_xl_200k_model.pt` if stored outside `$ABC_ROOT/cache`.
Use an executable filesystem for `TMPDIR` and `TORCHINDUCTOR_CACHE_DIR` (Triton loads
compiled libraries from there, so a `noexec` mount is unsuitable).

## Reproduce `abc_sim_sweep_dit`

Run from the repository root (`--dry-run` previews every command first):

```bash
# Smoke-check the environment and final privileged code
"$PY" scripts/check_env.py --setting "$S" --n 3 --dry-run

# Collect and render the final demonstrations (1,350 clean + 450 with 0.004 rad noise, <= 2,450 steps)
"$PY" scripts/collect.py --setting "$S" --out data/sweep --workers 32 --dry-run

# Train ABC-DiT (60,000 steps + SWA over 55k/57.5k/60k; pass _num_processes=6 on 6 GPUs)
"$PY" scripts/train.py --setting "$S" --data data/sweep --out runs/sweep \
  --opt _num_processes=6 --dry-run

# Evaluate on the 200 frozen held-out scenes (evaluation/heldout_scenes/abc_sim_sweep_dit.npz)
"$PY" scripts/eval.py --setting "$S" --run runs/sweep --split heldout \
  --workers 8 --out sweep_heldout.json --dry-run
```

## Official Sweep 25k baseline

Download the official `amazon-far/abc` single-task Sweep checkpoint (`25000.pt`) and
evaluate on the exact same frozen held-out scene file:

```bash
"$PY" "$ABC_ROOT/prepare.py" --sim-checkpoint sweep@25000 --cache "$ABC_ROOT/cache"
OFFICIAL="$ABC_ROOT/cache/finetuned_sim/sim_sweep_away_paper_scraps_from_the_table/25000.pt"
"$PY" scripts/eval.py --setting "$S" --column benchmark_data --run "$OFFICIAL" \
  --split heldout --workers 8 --out work/sweep_official_heldout.json --dry-run
```

## Held-out results (`evaluation/heldout_scenes/abc_sim_sweep_dit.npz`)

| Column | Held-out success (200 scenes) | 2-scrap | 3-scrap | 4-scrap |
|---|---:|---:|---:|---:|
| Privileged code (`final`, quality-gated) | 101/200 (50.5%) | 44/77 | 33/59 | 24/64 |
| Benchmark data (Official 25k) | 103/200 (51.5%) | 47/77 | 37/59 | 19/64 |
| Initial code (`20000.pt`) | 34/200 (17.0%) | 19/77 | 10/59 | 5/64 |
| **Final code (`swa.pt`)** | **135/200 (67.5%)** | **62/77** | **46/59** | **27/64** |

See [`privileged_code/abc_sim_sweep_dit/CHANGES.md`](../../privileged_code/abc_sim_sweep_dit/CHANGES.md)
for the full breakdown and paired bootstrap intervals.

## Training and evaluation protocol

- **Recipe:** `policies/recipes/abc_dit_sim_task.yaml` fixes global batch size `180`,
  `lr=1e-4`, `1,000`-step linear warmup (scaled down only for shorter probe runs),
  `prefix_noise_scale=0.05`, `max_action_prefix=8`, `dino_bf16=true`, and inherited
  checkpoint normalization from `abc_dit_xl_200k_model.pt`. Process count `_num_processes`
  must divide `180` evenly (e.g., `1`, `2`, `4`, or `6`; `8` does not divide `180`).
- **Performance options:** `compile=true` enables upstream `torch.compile(model, fullgraph=True)`,
  `fused_adam=true` enables PyTorch fused AdamW in `policies/abc/_launch_abc.py` without
  modifying `third_party/abc`, `prepare_abc.py` distributes rendering across all visible
  CUDA/EGL GPUs (`4` workers/GPU saturates native `shadowsize=8192` rendering), and
  `eval.py` uses dynamic work-stealing across visible GPUs.
- **Determinism:** Both demonstration collection and policy evaluation run CPU MuJoCo
  (`camera_backend="mujoco"`), call `env.forget_arm_state()` before every reset, and score
  native `ever_success`. Default evaluation uses RTC (`rtc_prefix_length=4`, `15` actions
  per 30-action chunk, `3,540` control steps).
- **Seed splits:** Held-out `2,000,000-2,999,999` (frozen in `evaluation/heldout_scenes/abc_sim_sweep_dit.npz`),
  development `1,000,000-1,999,999`, training demonstrations from `3,000,000+`.
