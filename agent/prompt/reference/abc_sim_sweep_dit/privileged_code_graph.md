# GaP graph privileged code (`workflow/` in a privileged code folder)

`benchmarks/abc_sim/collect.py` runs a GaP workflow on ABC-Sim (`amazon-far/abc`, two I2RT YAM 6-DoF arms in CPU MuJoCo 3.8) via `sim_adapters/sims/abc_sim` and `sim_adapters/backends/abc_sim`.

## Robot and observation tools

- Cameras: `top`, `left`, `right` (168x224 RGB, metric depth in metres, 3x3 pinhole intrinsics, OpenCV `pose` / `pose_mat`).
- Read-only privileged tools (`sim.*` under the `hybrid` profile): `sim.list_objects`, `sim.get_pose`, `sim.get_box`, `sim.get_features`, `sim.get_velocity`, `sim.is_touching`, `sim.is_holding`, `sim.is_success`, `sim.get_step`. Always query `sim.list_objects()` or active scraps per episode because `SweepRandomizer` varies scrap count (2 to 4), poses, and scales per seed.
- Robot control (`arm_id` 0 = left YAM, 1 = right YAM): `robot.get_ee_pose`, `robot.get_joint_state`, `robot.get_gripper`, `robot.go_to_pose`, `robot.go_to_pose_cartesian`, `robot.solve_ik`, `robot.execute_trajectory`, `robot.execute_bimanual`, `robot.step_joint_targets`, `robot.open_gripper`, `robot.close_gripper`, `robot.set_grip`, `motion.plan_linear`, `motion.plan_joint`.
- Actions: 14-D absolute joint-position targets `[q_left(6), grip_left, q_right(6), grip_right]` at ~30 Hz (grip 0 closed .. 1 open).

## Noise injection and state disturbances

- `--action-noise SIGMA`: adds `N(0, SIGMA)` rad to the 12 arm joint targets (grippers unnoised); records the clean privileged commands in `actions` and the perturbed targets in `executed_actions`.
- `fx` accepts `--perturb STEP:hand|hand_left|hand_right|object:MM[:DIR[:STEPS]]`: Cartesian hand push (via MuJoCo position Jacobian DLS over `STEPS`, default 10) or instant object displacement when the graph first enters `STEP`. Named bodies are supported only by the standalone collector.
