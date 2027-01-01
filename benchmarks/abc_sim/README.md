# ABC-Sim adapter (amazon-far/abc)

*Sweep Away Paper Scraps from Table*: two I2RT YAM arms sweep 2-4 paper scraps into a dustpan with a brush and pour them
into a bin. CPU MuJoCo 3.8, joint-position control at 30 Hz, at most 3,540 steps; success = the benchmark's
`ever_success`. The policy is ABC-DiT, finetuned from `abc_dit_xl_200k_model.pt` with the benchmark's own `train.py`.

- `collect.py`: runs privileged code (a GaP program) and records commands, executed actions and simulator states. A
  demonstration is kept only if the bin stayed upright, every scrap came to rest inside it, and the brush and dustpan
  were used: the benchmark's success flag alone also accepts episodes that tip the bin.
- `prepare_abc.py`: replays each demonstration, renders the three cameras and writes ABC's training layout. A replay
  that differs from the recorded states is an error.
- `eval.py`: the benchmark's own rollout loop (`abc_minimal.eval_policy.rollout_worlds`) with its defaults: real-time
  chunking with a 4-action prefix, 15 actions per predicted chunk.

The two-arm tools (`sim_adapters/sims/abc_sim`, `sim_adapters/backends/abc_sim`) are ALOHA sim's, with this simulator and
robot behind them.

Pinned versions: amazon-far/abc @d0832d12651d1b260a652861a14648dc5f3660c7 (unmodified), mujoco 3.8.1, Python 3.12, torch
2.11. Install: [`docs/install.md`](../../docs/install.md#abc-sim). Env vars: `ABC_ROOT` (the checkout; default
`third_party/abc`), `ABC_PRETRAINED_CKPT` (default `$ABC_ROOT/cache/abc_dit_xl_200k_model.pt`). `prepare_abc.py` needs
FFmpeg with libx264. `TMPDIR` must allow executables (`torch.compile` loads libraries from it).

Scenes: held-out 2,000,200-2,000,399; development 1,000,000+; demonstrations 3,000,000+.

Repeated evaluations of one policy vary, although each scene starts identically: on the same 12 development scenes, two
runs of the final policy disagreed on 4.

```
PY=envs/abc_sim/bin/python; S=abc_sim_sweep_dit
$PY scripts/collect.py --setting $S --out data/sweep --workers 32
$PY scripts/train.py --setting $S --data data/sweep --out runs/sweep --opt _num_processes=6   # must divide the batch, 180
$PY scripts/eval.py --setting $S --run runs/sweep --split heldout --workers 8 --out sweep.json
```

The benchmark-data policy is the benchmark's released checkpoint:

```
$PY third_party/abc/prepare.py --sim-checkpoint sweep@25000 --cache third_party/abc/cache
$PY scripts/eval.py --setting $S --column benchmark_data --split heldout --workers 8 --out sweep_benchmark.json \
    --run third_party/abc/cache/finetuned_sim/sim_sweep_away_paper_scraps_from_the_table/25000.pt
```
