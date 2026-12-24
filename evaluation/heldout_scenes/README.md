# Held-out scenes

The exact held-out scenes of every setting, one `.npz` file per setting (format in
[`benchmarks/scenes.py`](../../benchmarks/scenes.py)). Each file holds `seeds` (episode i of the held-out split uses
`seeds[i]`), `meta` (a JSON string: benchmark, task, simulator versions, horizon, success criterion, actions per
chunk, how the seeds were chosen, and a description of every other array) and the initial state of every scene.

`scripts/eval.py --split heldout` runs these files by default: each episode is reset with the stored seed, its initial
state is compared with the stored one (`scene_match` per episode, `scene_mismatches` in the result) and, where the
simulator allows it, the stored state is restored when they differ. `--scenes none` runs the seeds alone (the
protocol the paper's numbers were produced with; on the pinned simulator versions both give the same scenes).
Each adapter writes its file with `--export-scenes FILE` (no policy needed).

| File | Scenes | Initial state stored |
|---|---:|---|
| `robomimic_square_bcrnn.npz` | 200 (seeds 2,000,000-2,000,199) | MuJoCo `sim.get_state()` flattened, model XML (+ sha256) |
| `mimicgen_three_piece_assembly_bctransformer.npz` | 200 (2,000,000-2,000,199) | same |
| `mimicgen_threading_bctransformer.npz` | 200 (2,000,000-2,000,199) | same |
| `mimicgen_kitchen_dp.npz` | 200 (2,000,000-2,000,199) | same (the Kitchen model differs per scene) |
| `mimicgen_coffee_act.npz` | 200 (2,000,000-2,000,199) | same |
| `aloha_insertion_act.npz` | 200 (2,000,000-2,000,199) | peg and socket poses (`BOX_POSE`), physics `[time, qpos, qvel]` after reset |
| `maniskill_lift_peg_upright_act.npz` | 200 (185,900,000-185,900,199) | `env.get_state()`, demo-layout flat state, peg pose |
| `robosimstudio_insert_plate_act.npz` | 200 (249,000,000-249,000,199) | plate, rack and box stack poses after reset, drawn geometry |
| `robosimstudio_tape_in_drawer_act.npz` | 200 (245,000,000-245,000,199) | tape, drawer box and top drawer poses after reset, drawn tape and box geometry |
| `libero_long_smolvla.npz` | 500 (7,300,000 + 50 task + j; task 1 j = 30, 44 -> 7,301,100 / 7,301,101) | task id, LIBERO init state (before the 10 settle steps), settled state, object poses, model XML |
| `abc_sim_sweep_dit.npz` | 200 (seeds 2,000,200-2,000,399) | JSON-serialized `RandomizationState` per scene (scrap count, poses, orientations, and scales) |
