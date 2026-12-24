# ABC-Sim: Sweep Away Paper Scraps from Table (ABC-DiT)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 48.5 | 47.0 | 18.0 | **66.0** |

Held-out success (%) on 200 held-out scenes. The initial privileged code scores 41.0. Privileged code is scored more
strictly than the policies: an episode also fails if the bin tips, a scrap ends outside it, or the tools are not used.

**What the agent changed**, from the policies' failures on 100 development scenes:
- **Longer brush handover** (`grasp_brush.py`): both hands hold the brush for 28 steps instead of 12, because policies
  often dropped it in the shorter overlap.
- **More clearance from the table** (`sweeplib.py`, `sweep_and_pour.py`): the tools travel a few millimetres higher,
  because small height errors of the policy hit the table and knocked them out of the hands.
- **Scraps gathered first** (`pre_corral.py`): two passes push them into one pile before the dustpan is picked up.
- **Bin pushed instead of pinched** (`park_bin.py`, `grasp_dustpan.py`): an open gripper pushes the bin aside below its
  centre of mass; pinching its rim often tipped it. Tipped bins fell from 43 of 65 failures to 7 of 31.
- **More data and training:** 1,800 demonstrations instead of 500, and 60,000 steps instead of 20,000 (official: 1,089
  demonstrations and 25,000 steps).
- **Averaged checkpoints:** the final policy is the mean of its last three checkpoints. No other setting does this; the
  other two policies are single checkpoints.

**Final data and training:** 1,350 clean demonstrations and 450 with 0.004 rad noise on the arm joints, each at most 2,450
steps; official ABC-DiT recipe, 60,000 steps, seed 101, mean of the checkpoints at 55,000, 57,500 and 60,000 steps.
