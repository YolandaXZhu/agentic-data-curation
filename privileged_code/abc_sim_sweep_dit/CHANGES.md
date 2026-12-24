# ABC-Sim: Sweep Away Paper Scraps from Table (ABC-DiT)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 50.5 | 51.5 | 17.0 | **67.5** |

Held-out success (%) on 200 held-out scenes. The initial privileged code scores 39.5. Privileged code is scored more
strictly than the policies: an episode also fails if the bin tips, a scrap ends outside it, or the tools are not used.

| Scraps | Scenes | Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|---:|---:|
| 2 | 77 | 44 | 47 | 19 | **62** |
| 3 | 59 | 33 | 37 | 10 | **46** |
| 4 | 64 | 24 | 19 | 5 | **27** |

Final code data against benchmark data, scene by scene: +16.0 points, 57 wins and 25 losses, 95% bootstrap interval
+7.5 to +24.5. An earlier version of this setting, whose code picked scraps up with the grippers, was scored on the same
held-out scenes before this one was written.

**What the agent changed**, from the failures of the previous policy on 100 development scenes (policy success there:
16 with the initial code, 35 after the first round, 69 after the second):
- **Longer brush handover** (`grasp_brush.py`, round 1): both hands now hold the brush for 28 steps instead of 12. The
  policies executed 15 actions per prediction and often dropped the brush in the shorter overlap; dropped handovers fell
  from 17 to 4.
- **More clearance from the table** (`sweeplib.py`, `sweep_and_pour.py`, round 1): brush and dustpan travel a few
  millimetres higher, because small vertical errors of the policy hit the table and knocked the tools out of the hands.
- **Scraps gathered first** (`pre_corral.py`, round 1): two passes push the scraps into one pile before the dustpan is
  picked up.
- **Bin pushed instead of pinched** (`park_bin.py`, `grasp_dustpan.py`, round 2): 43 of the 65 failures left after round 1
  were tipped bins. An open gripper now pushes the bin away from the sweeping area below its centre of mass, where the
  code used to pinch its rim. Tipped bins remain, but are far fewer: 7 of the 31 failures after round 2.
- **More data and training:** 1,800 demonstrations instead of 500, a quarter of them with action noise, and 60,000 steps
  instead of 20,000.
- **Averaged checkpoints:** the final policy is the mean of the last three checkpoints' weights. No other setting does
  this; the benchmark-data and initial-code policies are single checkpoints.

**Final data and training:** 1,350 clean demonstrations and 450 with 0.004 rad noise on the arm joints, each at most 2,450
steps; official ABC-DiT recipe, 60,000 steps, seed 101, mean of the checkpoints at 55,000, 57,500 and 60,000 steps.
