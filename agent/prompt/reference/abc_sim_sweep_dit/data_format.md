# Data format

`fx fetch data D` copies the low-dimensional demos (without videos) into `results/data/D/demo.hdf5`: per demo `actions` (14, the privileged code's commands), `executed_actions` (what ran: + noise / pushes), `states` ([time, qpos, qvel] of the episode's MuJoCo 3.8 model), `obs/state` (14), `step_index` + attr `step_names` (the GaP node running), `perturbed`, attrs `seed`, `task`, `success`, `reward`, `graph_steps`, `num_samples`, `perturbations`, `events`, `randomization_json`.

On the GPU machine, `benchmarks/abc_sim/prepare_abc.py` replays each demo in CPU MuJoCo (`camera_backend="mujoco"`) and writes `abc/{train_sim,val_sim}/episode_<i>/` containing:
- `states_actions.bin`: float64 `(T, 28)` (`[state_14, action_14]`)
- `combined_camera-images-rgb.mp4`: 30 fps strict-CFR H.264 vertically stacked `top`, `left`, `right` (each 224x224, letterbox-padded from 168x224)
- `episode_metadata.json` and `randomization.json`.

## Recorded states

`states` are `[time, qpos, qvel]` paired with `randomization_json`, so the scene of any recorded demo or development policy rollout can be rebuilt and set to any recorded step.
