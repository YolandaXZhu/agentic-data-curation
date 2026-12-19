# Final privileged code — ABC-Sim Sweep (`abc_sim_sweep_dit`)

Two-stage bimanual GaP workflow (`START -> park_bin -> dispose -> done`) that stabilizes
the workspace before picking paper scraps.

- **Stage 1 (`park_bin`, `workflow/scripts/park.py`):** Left arm grasps the bin rim and
  slides `bin_container` to `(0.735, 0.075)` m when displaced by more than `4.5` cm,
  creating a clear pickup zone and a consistent drop target.
- **Stage 2 (`dispose`, `workflow/scripts/transfer.py`):** Sorts unbinned active scraps in
  visually deterministic front-to-back order (`(round(x, 2), -y)`), uses an inclined first
  approach (`0.38, 0.61, 0.0` rad) at `z = 0.769` m (`0.773` m on retries) to clear the
  table plane (`z = 0.750` m) during closing, and runs up to 4 retry passes.
- **Observed teacher rate (unseen development checks):** `119/128` (`93.0%`, `0` severe
  bin tilts) clean, `58/64` (`90.6%`) under `0.005` rad action noise, and `2,171/2,400`
  (`90.5%`) across collection attempts (80% clean, 20% `0.004` rad recovery noise).
