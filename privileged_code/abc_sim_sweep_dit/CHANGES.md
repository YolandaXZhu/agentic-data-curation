# ABC-Sim: Sweep Away Paper Scraps from Table (ABC-DiT)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 92.5 | 47.5 | 61.5 | **97.0** |

Held-out success (%) on 200 frozen held-out scenes (`evaluation/heldout_scenes/abc_sim_sweep_dit.npz`,
seeds `2,000,000-2,000,199`, `scene_mismatches = 0`, SHA-256 `bb919bae56c3588f9bcca929a3971e6854dd05eb91c359deacebd11c65d2d5f0`):
- **Final privileged code:** `185/200` (`92.5%`: `76/77` 2-scrap, `54/59` 3-scrap, `55/64` 4-scrap; initial privileged code `90/200` = `45.0%`).
- **Benchmark data** (official released `amazon-far/abc` Sweep 25k checkpoint): `95/200` (`47.5%`: `47/77` 2-scrap, `33/59` 3-scrap, `15/64` 4-scrap).
- **Initial code data** (500 demos from `initial/`, 20k steps, stock recipe): `123/200` (`61.5%`: `56/77` 2-scrap, `31/59` 3-scrap, `36/64` 4-scrap; `+14.0` pts vs. benchmark, 59 wins / 31 losses, 95% CI `[+5.0, +23.0]`).
- **Final code data** (1,500 demos from `final/`, 40k steps + SWA(`35k, 37.5k, 40k`)): **`194/200` (`97.0%`:** `74/77` 2-scrap, `58/59` 3-scrap, `62/64` 4-scrap; **`+49.5` pts** vs. benchmark, 101 wins / 2 losses, 95% CI `[+42.5, +56.5]`; **`+35.5` pts** vs. initial code, 73 wins / 2 losses, 95% CI `[+28.5, +42.5]`).

Note: Both `initial` and `final` privileged code pick up scraps directly with the parallel grippers rather than sweeping with the brush; ABC's native `SweepEvaluator` scores all active scraps inside the bin without a tool-use condition.

**What changed from `initial` to `final`:**
- **Park the bin before picking (`park_bin`, `workflow/scripts/park.py`):** Development rollouts of the `initial` policy showed severe bin tipping in 41 of 66 failures (62%) as the arms reached past or retracted across a randomly placed bin. Grasping the bin rim with the left arm and sliding it to `(0.735, 0.075)` m before transferring scraps cleared the pickup area and gave the student a consistent drop target, cutting severe bin tilts on 200 fresh development scenes by 4.1x (`41 -> 10` on 500 demos, and `3/200` on 1,500 demos vs. `6/200` for the official policy).
- **Inclined grasp clearing the table plane (`workflow/scripts/transfer.py`):** The initial vertical pinch at `z = 0.766` m grazed the table (`z = 0.750` m) and failed to reach back-center scraps (`x = 0.55-0.63` m), creating spatial blind spots in the training data. Switching to an inclined first approach (`0.38, 0.61, 0.0` rad) and raising the target pinch by 3 mm to `z = 0.769` m (`0.773` m on retries) with 4 retry passes raised unseen teacher success from `45.5%` to `92.5%` on the 200 held-out scenes (`119/128` = `93.0%` with 0 tilts on fresh dev checks).
- **Visually deterministic scrap order (`sort_x`):** All active scraps are visually identical, so iterating in raw `trash_1..N` ID order made the initial demonstrations multimodal whenever random placement inverted spatial order. Sorting remaining unbinned scraps front-to-back (`(round(x, 2), -y)`) gave every RGB frame one unambiguous next target.
- **Scaled, quality-filtered data with mild recovery noise:** Collected 1,500 demonstrations (`1,231,742` frames; stratified `450/525/525` across 2/3/4 scraps; 80% clean + 20% `0.004` rad Gaussian arm noise recording clean teacher commands for closed-loop recovery), filtered for upright bin (`min_vert >= 0.8`), accurate bin placement (`< 6.5` cm), and every active scrap lifted above `0.91` m.
- **Training length and checkpoint SWA:** Scaled training to 40,000 steps on the 1,500-demo set (~5.8 epochs) using the fixed official ABC-DiT recipe (`lr=1e-4`, 1,000-step warmup, global batch 180, `prefix_noise_scale=0.05`, inherited norm stats) and averaged weights across checkpoints `35000`, `37500`, and `40000` (`swa.pt`) to remove constant-LR checkpoint jitter without modifying the training recipe.

**Final data and training:** 1,500 demonstrations from `final/` (1,204 clean + 296 with `0.004` rad arm noise; 1,425 train / 75 clean val); official ABC-DiT `sim_task` recipe initialized from `abc_dit_xl_200k_model.pt`, 40,000 steps, seed 101, SWA(`35000,37500,40000`), evaluated at default `RTC 15/4` (3,540 steps).
