"""The settings of the paper: benchmark, task, policy, fixed recipe options and the final run's choices.

Each entry:
  bench, task, policy     benchmark adapter (benchmarks/<bench>/), its task id, policy (policies/train.py --policy)
  parts                   the final data: collections from the final privileged code, mixed in this order;
                          n = scenes attempted, take = first demos kept from that collection (None = all),
                          noise = noise injection sigma, push = state-disturbance specs, push_share = share pushed,
                          task / program = a different task id / program subfolder for that collection,
                          seed_start = its first scene seed (default 3,000,000 + k * 50,000),
                          tasks = only these tasks of a multi-task code folder (n split over them),
                          keep_tasks = n split over every task, only these tasks' shares collected (LIBERO)
  collect_flags           extra flags of the benchmark's collect.py
  prepare                 commands turning DIR/demo.hdf5 into what the policy trains on ({d} = data dir,
                          {task} = task id, {py} = this interpreter, {lerobot_py} = $LEROBOT_PYTHON or this
                          interpreter); train_input = that file or folder
  opts                    recipe options (dataset keys only; the recipe itself is fixed)
  steps, seed, checkpoint training length, training seed, evaluated checkpoint ("last" or a step)
  actions_per_chunk       actions executed per predicted chunk at evaluation (None = the recipe's)
  eval_n                  held-out scenes (default 200)
  columns                 per-column overrides of checkpoint / actions_per_chunk for the released checkpoints of the
                          other table columns (benchmark_data, initial_code), which were trained and evaluated with
                          the benchmark's official recipe; the top-level choices are those of final_code
"""

R = "benchmarks.robosuite_common.render_images"
TO_LEROBOT = "{lerobot_py} policies/to_lerobot.py"   # $LEROBOT_PYTHON when the policy has its own environment
RENDER_224 = ("{py} -m " + R + " --bench mimicgen --task {task} --src {d}/demo.hdf5 --out {d}/images.hdf5 "
              "--size 224 --cameras agentview robot0_eye_in_hand --workers {workers}")


def render(bench: str, cameras: tuple, size: int = 224) -> str:
    """The conversion step that renders the policy cameras from the recorded states."""
    return ("{py} -m " + R + f" --bench {bench} --task {{task}} --src {{d}}/demo.hdf5 --out {{d}}/images.hdf5 "
            f"--size {size} --cameras {' '.join(cameras)} --workers {{workers}}")


def act_opts(cameras: tuple, proprio: tuple) -> list:
    """The ACT inputs of a robot other than the single Panda arm of the recipe."""
    return ["image_keys=" + ",".join(f"{c}_image" for c in cameras), "proprio_keys=" + ",".join(proprio), "student_env=yam"]


GR1_HANDS = tuple(f"robot0_{side}_{key}" for side in ("right", "left") for key in ("eef_pos", "eef_quat", "gripper_qpos"))
TWO_PANDAS = tuple(f"robot{i}_{key}" for i in (0, 1) for key in ("eef_pos", "eef_quat", "gripper_qpos"))
POURING_CAMERAS = ("agentview", "robot0_eye_in_right_hand", "robot0_eye_in_left_hand")
DRAWER_CAMERAS = ("agentview", "robot0_eye_in_hand", "robot1_eye_in_hand")
KITCHEN_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")

RSS_OPTS = ["image_keys=zed_left_rgb,left_wrist_rgb,right_wrist_rgb", "proprio_keys=state", "student_env=yam"]

# RoboSimStudio Tape in Drawer, final code data: the code versions (privileged_code/.../final/<version>), the collections
# of 200 demonstrations per version, the training seed and the evaluated checkpoint. This one entry selects the
# released final policy.
TAPE_IN_DRAWER_FINAL = dict(programs=("v19",), collections=6, seed=202, checkpoint=20_000)

# MimicGen Threading, final code data: hand pushes (mm) in every stage of the graph, sideways at the insert
THREADING_PUSH = ["rotate_align:hand:40:any", "lift:hand:30:any", "transit:hand:50:any", "preinsert:hand:40:any",
                  "insert:hand:25:side"]

# LIBERO-Long: the tasks whose final code differs from the initial code only in the all-task gripper step
LIBERO_GRIPPER_ONLY = (1, 2, 3, 4, 5, 7, 8)

SETTINGS = {
    "robomimic_square_bcrnn": dict(
        bench="robomimic", task="square", policy="bcrnn",
        parts=[dict(n=300, noise=0.1, take=200)],
        prepare=[], train_input="demo.hdf5",
        steps=400_000, seed=1, checkpoint="last", actions_per_chunk=None),
    "mimicgen_three_piece_assembly_bctransformer": dict(
        bench="mimicgen", task="three_piece_assembly_d1", policy="bctransformer",
        parts=[dict(n=1000, noise=0.05, take=334), dict(n=1000, noise=0.10, take=333),
               dict(n=1000, noise=0.15, take=333)],
        prepare=[], train_input="demo.hdf5",
        steps=1_000_000, seed=1, checkpoint="last", actions_per_chunk=None),
    "mimicgen_threading_bctransformer": dict(   # final data: two collections of 500 scenes, every episode pushed
        bench="mimicgen", task="threading_d1", policy="bctransformer",
        parts=[dict(n=500, noise=0.05, push=THREADING_PUSH, push_share=1.0),
               dict(n=500, noise=0.05, push=THREADING_PUSH, push_share=1.0)],
        prepare=[], train_input="demo.hdf5",
        steps=200_000, seed=101, checkpoint="last", actions_per_chunk=None),
    "robotwin_pick_dual_bottles_dp": dict(
        bench="robotwin", task="pick_dual_bottles", policy="dp_robotwin",
        parts=[dict(n=100)],   # the final run: 50 demos from each of two collections of the final code
        prepare=["{py} -m benchmarks.robotwin.prepare_native {d}"], train_input="native",
        opts=["task=pick_dual_bottles", "expect=100"],
        steps=600, seed=104, checkpoint="last", actions_per_chunk=None),
    "mimicgen_kitchen_dp": dict(
        bench="mimicgen", task="kitchen_d1", policy="dp",
        parts=[dict(n=1000, noise=0.05)],
        prepare=[RENDER_224, TO_LEROBOT + " {d}/images.hdf5 {d}/lerobot "
                 "--cameras agentview_image,robot0_eye_in_hand_image --size 0 --overwrite"],
        train_input="lerobot",
        steps=500_000, seed=104, checkpoint="last", actions_per_chunk=None),
    "yamlab_put_pot_on_cooktop_dp": dict(
        bench="yamlab", task="put_pot_on_cooktop", policy="dp",
        parts=[dict(n=100, noise=0.01)],   # collect.py streams the demos into DIR/lerobot as well
        prepare=[], train_input="lerobot",
        steps=100_000, seed=105, checkpoint="last", actions_per_chunk=12,
        columns={c: dict(actions_per_chunk=None) for c in ("benchmark_data", "initial_code")}),   # the policy's 8
    "aloha_insertion_act": dict(
        bench="aloha", task="insertion", policy="act_official",
        parts=[dict(n=207), dict(n=300)],
        prepare=["{py} -m benchmarks.aloha.render_demos {d}/demo.hdf5 {d}/act"], train_input="act",
        steps=600, seed=101, checkpoint="last", actions_per_chunk=None,
        columns={c: dict(checkpoint="best") for c in ("benchmark_data", "initial_code")}),   # policy_best.ckpt
        # (lowest validation loss)
    "mimicgen_coffee_act": dict(
        bench="mimicgen", task="coffee_d1", policy="act",
        parts=[dict(n=1000, noise=0.05)],
        prepare=[RENDER_224], train_input="images.hdf5",
        steps=100_000, seed=101, checkpoint=50_000, actions_per_chunk=2,
        columns={c: dict(checkpoint="last", actions_per_chunk=20) for c in ("benchmark_data", "initial_code")}),
    "vabar_scissor_hanging_act": dict(
        bench="vabar", task="scissors_level1", policy="act",
        parts=[dict(n=400), dict(n=600)],
        prepare=[], train_input="demo.hdf5",
        opts=["image_keys=eye_in_hand_left_rgb,eye_in_hand_right_rgb", "proprio_keys=state", "student_env=yam"],
        steps=100_000, seed=202, checkpoint="last", actions_per_chunk=None),
    "robosimstudio_insert_plate_act": dict(
        # a simulation digital twin of a real task; camera-aspect policy images (benchmarks/robosimstudio/common.py)
        bench="robosimstudio", task="insert_plate", policy="act",
        parts=[dict(n=1000)],
        prepare=[], train_input="demo.hdf5", opts=RSS_OPTS,
        steps=100_000, seed=101, checkpoint=50_000, actions_per_chunk=40,
        columns={"initial_code": dict(checkpoint="last", actions_per_chunk=None)}),   # 100,000 steps, the recipe's 20
    "robosimstudio_tape_in_drawer_act": dict(
        bench="robosimstudio", task="tape_in_drawer", policy="act",
        parts=[dict(n=200, program=v) for v in TAPE_IN_DRAWER_FINAL["programs"]
               for _ in range(TAPE_IN_DRAWER_FINAL["collections"])],
        prepare=[], train_input="demo.hdf5", opts=RSS_OPTS,
        steps=100_000, seed=TAPE_IN_DRAWER_FINAL["seed"], checkpoint=TAPE_IN_DRAWER_FINAL["checkpoint"],
        actions_per_chunk=None,
        columns={"initial_code": dict(checkpoint="last", seed=101)}),
    "maniskill_lift_peg_upright_act": dict(
        bench="maniskill", task="lift_peg_upright", policy="act",
        parts=[dict(n=1000, push=["rotate_align:object:25:side"], push_share=0.5)],
        prepare=[], train_input="demo.hdf5",
        opts=["image_keys=base_camera_image", "proprio_keys=qpos,qvel,tcp_pose", "student_env=yam"],
        steps=100_000, seed=101, checkpoint=80_000, actions_per_chunk=None,
        columns={c: dict(checkpoint="last") for c in ("benchmark_data", "initial_code")}),
    "libero_long_smolvla": dict(
        # final/ holds the final privileged code of all ten tasks. Four collections (n = scenes attempted, LIBERO keeps
        # the successful ones), mixed: two whose scenes are split over all ten tasks in the official proportions and
        # of which only the shares of t1-t5, t7, t8 are collected, one of all ten tasks, one more of t0, t6, t9. The
        # final code data: 287 + 869 + 1,494 + 449 = 3,099 demonstrations.
        bench="libero", task="libero_10", policy="smolvla",
        parts=[dict(n=400, seed_start=51_050_000, keep_tasks=LIBERO_GRIPPER_ONLY),
               dict(n=1200, seed_start=51_100_000, keep_tasks=LIBERO_GRIPPER_ONLY),
               dict(n=1500, seed_start=51_150_000),
               dict(n=450, seed_start=51_200_000, tasks=(0, 6, 9))],
        prepare=[TO_LEROBOT + " {d}/demo.hdf5 {d}/lerobot --cameras agentview_rgb,eye_in_hand_rgb "
                 "--rename agentview_rgb:image,eye_in_hand_rgb:image2 --state-keys ee_states,gripper_states "
                 "--rot180 --size 0 --overwrite"],
        train_input="lerobot",
        steps=200_000, seed=14, checkpoint="last", actions_per_chunk=25, eval_n=500,
        columns={c: dict(actions_per_chunk=1) for c in ("benchmark_data", "initial_code")}),
    "robotwin_5task_pi05": dict(
        # full fine-tune (policies/recipes/pi05_robotwin_full.yaml); final/ holds the final privileged code of the five tasks
        # (click_bell and blocks_ranking_size unchanged from the initial code). Ten collections (n = demonstrations
        # kept), mixed: 950 = Bell 100, Blocks 150, Bottles 210, Can/pot 210, Switch 280.
        bench="robotwin", task="multitask", policy="pi05",
        parts=[dict(n=100, seed_start=8_700_000, tasks=("click_bell", "blocks_ranking_size")),
               dict(n=50, seed_start=55_150_000, tasks=("click_bell",)),
               dict(n=40, seed_start=55_500_000, tasks=("blocks_ranking_size",),
                    push=[f"grasp_{b}.grasp:hand:12" for b in ("large", "medium", "small")], push_share=1.0),
               dict(n=60, seed_start=175_550_000, tasks=("blocks_ranking_size",),
                    push=[f"place_{b}.place:hand:12" for b in ("large", "medium", "small")], push_share=1.0),
               dict(n=150, seed_start=175_850_000, tasks=("pick_dual_bottles",)),
               dict(n=60, seed_start=175_900_000, tasks=("pick_dual_bottles",),
                    push=["grasp_bottles.approach:hand_left:15", "grasp_bottles.approach:hand_right:15",
                          "lift_and_carry.carry:hand_left:12", "lift_and_carry.carry:hand_right:12"], push_share=1.0),
               dict(n=150, seed_start=175_750_000, tasks=("move_can_pot",)),
               dict(n=60, seed_start=175_800_000, tasks=("move_can_pot",),
                    push=["grasp.approach:hand:15", "place.carry:hand:15"], push_share=1.0),
               dict(n=200, seed_start=175_650_000, tasks=("turn_switch",)),
               dict(n=80, seed_start=175_700_000, tasks=("turn_switch",),
                    push=["press.press:hand:15"], push_share=1.0)],
        prepare=["{py} -m benchmarks.robotwin.prepare_pi05 {d} --workers 8"], train_input=".",
        steps=40_000, seed=101, checkpoint="last", actions_per_chunk=None, eval_n=250),
    # ---- new tasks (docs/new_tasks.md): the official recipe; collect.py takes --program and --n for them (no parts)
    "dexmimicgen_pouring_act": dict(
        bench="dexmimicgen", task="pouring", policy="act", parts=[],
        prepare=[render("dexmimicgen", POURING_CAMERAS)], train_input="images.hdf5",
        opts=act_opts(POURING_CAMERAS, GR1_HANDS),
        steps=100_000, seed=101, checkpoint="last", actions_per_chunk=None),
    "dexmimicgen_drawer_cleanup_act": dict(
        bench="dexmimicgen", task="drawer_cleanup", policy="act", parts=[],
        prepare=[render("dexmimicgen", DRAWER_CAMERAS)], train_input="images.hdf5",
        opts=act_opts(DRAWER_CAMERAS, TWO_PANDAS),
        steps=100_000, seed=101, checkpoint="last", actions_per_chunk=None),
    "adroit_door_act": dict(
        bench="adroit", task="door", policy="act", parts=[],
        prepare=[render("adroit", ("vil_camera", "fixed"))], train_input="images.hdf5",
        opts=act_opts(("vil_camera", "fixed"), ("hand_qpos",)),
        steps=100_000, seed=101, checkpoint="last", actions_per_chunk=None),
    "robocasa_pnp_counter_to_sink_act": dict(
        bench="robocasa_kitchen", task="pnp_counter_to_sink", policy="act", parts=[],
        prepare=[render("robocasa_kitchen", KITCHEN_CAMERAS, 128)], train_input="images.hdf5",
        opts=act_opts(KITCHEN_CAMERAS, ("robot0_base_to_eef_pos", "robot0_base_to_eef_quat", "robot0_base_pos",
                                        "robot0_base_quat", "robot0_gripper_qpos")),
        steps=100_000, seed=101, checkpoint="last", actions_per_chunk=None),
    "robocasa_potato_microwave_act": dict(
        bench="robocasa", task="potato_microwave", policy="act", parts=[],
        prepare=[render("robocasa", ("egoview",))], train_input="images.hdf5",
        opts=act_opts(("egoview",), GR1_HANDS),
        steps=100_000, seed=101, checkpoint="last", actions_per_chunk=None),
    "abc_sim_sweep_dit": dict(
        # the final policy is the mean of the last three checkpoints (swa.pt)
        bench="abc_sim", task="sweep_away_paper_scraps_from_table", policy="abc_dit",
        parts=[dict(n=1350, noise=0.0), dict(n=450, noise=0.004)],
        collect_flags=["--horizon", "2450"],
        prepare=["{py} -m benchmarks.abc_sim.prepare_abc {d} --workers {workers}"], train_input="abc",
        opts=["_save_freq=2500", "swa_ckpts=55000,57500,60000", "compile=true", "fused_adam=true"],
        steps=60_000, seed=101, checkpoint="swa", actions_per_chunk=15, eval_n=200,
        columns={"benchmark_data": dict(checkpoint=25_000), "initial_code": dict(checkpoint=20_000)}),
}

COLUMNS = ("benchmark_data", "initial_code", "final_code")


def for_column(setting: dict, column: str | None) -> dict:
    """The setting's choices for one table column (final_code: the final run's)."""
    s = dict(setting)
    s.update(setting.get("columns", {}).get(column or "final_code", {}))
    return s


DEMO_SEED_START = 3_000_000   # demonstration scenes: part k of a collection starts at 3,000,000 + k * 50,000
DEMO_SEED_BLOCK = 50_000

# policies that train and run in their own environment ($LEROBOT_PYTHON, e.g. envs/lerobot_libero for LIBERO)
OWN_ENV_POLICIES = {"smolvla": "lerobot_libero"}


def policy_python(setting: dict) -> str:
    """The interpreter that trains and evaluates the setting's policy: this one, unless the policy has its own
    environment and LeRobot is not importable here; then $LEROBOT_PYTHON, or envs/<that environment>/bin/python."""
    import importlib.util
    import os
    import sys
    from pathlib import Path
    env = OWN_ENV_POLICIES.get(setting["policy"])
    if env is None or importlib.util.find_spec("lerobot") is not None:
        return sys.executable
    own = Path(__file__).resolve().parents[1] / "envs" / env / "bin" / "python"
    py = os.environ.get("LEROBOT_PYTHON") or (str(own) if own.exists() else None)
    if not py:
        raise SystemExit(f"the {setting['policy']} policy runs in its own environment: set LEROBOT_PYTHON "
                         f"(docs/install.md) or run this script with that environment's python")
    return py
