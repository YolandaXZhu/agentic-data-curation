# MimicGen: Threading D1 (BC-Transformer)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 99.0 | 41.5 | 29.5 | **90.5** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Hand pushes in every stage, every episode** (`rotate_align` 40 mm, `lift` 30, `transit` 50, `preinsert` 40,
  `insert` 25 mm sideways), with noise injection 0.05, so the demonstrations show recoveries from the needle
  positions the policy reaches. This was the decisive change: noise alone gave about 60% on development scenes;
  milder pushes in 70% of episodes gave 160/200 held-out; stronger pushes in every episode gave 181/200.
- **Smaller, consistent wrist turns** (`final/workflow/scripts/grasp_needle/plan_grasp.py`): no extra 2π windings
  unless no zero-winding option is feasible, turn weight 0.3 -> 1.0; in `workflow.json` the yaw rate is capped at
  0.25 rad/step in `rotate_align` and `transit`, and `transit` may take 90 steps instead of 70. No gain on its own,
  but part of the final pipeline.
- **Reverted:** a slower, lateral-gated insert (v1b/v2) put a sideways stall in almost every demonstration and
  dropped the policy to about 20%.

**Final data and training:** two collections of 500 scenes from the final code (887 kept in the agent's run, 866 in
the reproduction), noise 0.05 and the pushes above in every episode, mixed; official BC-Transformer recipe, 200k
steps, seed 101, last checkpoint. Final code data 90.5 is the reproduction (`scripts/collect.py`, `train.py`,
`eval.py --split heldout`: 181/200); the agent's own submission was also 181/200.

**Deviations from the paper's protocol:** the initial code was written with effort `high`; agent turns 1-5 ran with
effort `medium` before the run was restarted with the default effort; the agent's time budget was raised from 4 to
10 hours during the run. Budget used: 9,319 / 10,000 demonstrations, 2.48M / 8M training steps, 2 / 3 held-out
submissions.
