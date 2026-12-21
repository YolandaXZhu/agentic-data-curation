# Initial privileged code — ABC-Sim Sweep (`abc_sim_sweep_dit`)

Genuine bimanual brush-and-dustpan sweeping workflow (`START -> park_bin -> grasp_brush -> pre_corral -> grasp_dustpan -> sweep_and_pour -> done`), with zero direct hand-on-scrap pickup.

- **Graph:** `workflow/workflow.json` (`park_bin` -> `grasp_brush` -> `pre_corral` -> `grasp_dustpan` -> `sweep_and_pour`, shared helpers in `workflow/scripts/sweeplib.py`).
- **Behavior:**
  1. `park_bin`: gently slides `bin_container` upright toward `+X` (`<= 12.5 cm`) to open the sweeping and pouring workspace.
  2. `grasp_brush`: picks the brush and executes a bimanual handover so the left gripper locks onto the brush neck with vertical bristle control.
  3. `pre_corral`: sweeps reachable scraps into a central staging zone (`x=0.53, y=0.08`) using bin-safe and front-left rescue strokes.
  4. `grasp_dustpan`: locks the right gripper onto the dustpan handle in its canonical pouring frame (with an open-table regrasp fallback if the initial pose is rotated).
  5. `sweep_and_pour`: plants the dustpan lip flush (`z ≈ 0.751 m`) at an unblocked fixed sweeping station, sweeps one or more scraps cleanly over the lip into the pan, cradles them at `+24°` pitch, and pours them via calibrated corner-chute poses into `bin_container` until all active scraps are inside.
- **Observed teacher rate (strict quality-gated):** `23/50` (`46.0%`, median `2,098` steps) on development seeds `1,000,000..1,000,049`; `500/1,451` (`34.5%`, mean `1,926` steps) across training collection attempts (`3,000,000+`), all passing post-settle upright-bin (`end_up >= 0.985`, `min_up >= 0.94`), settled-scrap, and tool-use verification.
