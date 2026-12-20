# Data format

`fx fetch data D` copies the demos (without images) into `results/data/D/demo.hdf5`: robomimic layout: per demo `states`, `actions`, `obs` including object poses, `step_index` + attribute `step_names` = which privileged code step was running, `perturbed`, `model_file`, `seed`.

## Recorded states

An episode's `model_file` attribute rebuilds its MuJoCo scene (`mujoco.MjModel.from_xml_string`) and `states` are [time, qpos, qvel], so you can replay recorded states and compare policy and privileged code.
