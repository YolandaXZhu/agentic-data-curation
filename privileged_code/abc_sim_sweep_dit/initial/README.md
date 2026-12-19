# Initial privileged code — ABC-Sim Sweep (`abc_sim_sweep_dit`)

Direct bimanual gripper pickup and bin deposit (`START -> clear_bin_area -> done`),
without using the brush or moving the bin.

- **Graph:** `workflow/workflow.json` (`clear_bin_area` -> `workflow/scripts/transfer.py`).
- **Behavior:** Iterates over `active_scraps` in raw evaluator order, plans a vertical
  top-down pinch at `z = 0.766` m with the arm on the scrap's side (falling back to the
  opposite arm), lifts to `z = 0.998` m, moves over `bin_container` at `z = 1.015` m,
  releases, and returns home. Up to 3 retry passes over remaining scraps.
- **Observed teacher rate (development checks):** `37/64` (`57.8%`) clean (`11` severe
  bin tilts), `14/24` (`58.3%`) under `0.005` rad action noise, `569/1,200` (`47.4%`)
  across collection attempts.
