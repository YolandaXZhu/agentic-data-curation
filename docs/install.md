# Installation

One setup script per benchmark. Each script builds the benchmark's Python environment under `envs/` and puts the
benchmark's code under `third_party/`.

## 1. Requirements

- Linux with an NVIDIA GPU
- [uv](https://docs.astral.sh/uv/) and git
- `unzip` for the two RoboCasa benchmarks
- FFmpeg (e.g. `apt install ffmpeg`)
- a coding agent CLI (e.g. [Claude Code](https://docs.anthropic.com/en/docs/claude-code)) for the agent scripts

No setup script needs root.

## 2. Get the repository

```bash
git clone https://github.com/YolandaXZhu/agentic-data-curation.git
cd agentic-data-curation       # run every command below from this folder
```

## 3. Set up your benchmark

Pick your benchmark and run its block. Each block installs the benchmark, sets what a new shell needs, and checks
the installation.

| Benchmark | GPU | Settings |
|---|---|---|
| [robomimic](#robomimic-and-mimicgen) | 1, any size | `robomimic_square_bcrnn` |
| [MimicGen](#robomimic-and-mimicgen) | 1, 24 GB for ACT and DP | `mimicgen_coffee_act`<br>`mimicgen_kitchen_dp`<br>`mimicgen_three_piece_assembly_bctransformer` |
| [ALOHA sim](#aloha-sim) | 1 | `aloha_insertion_act` |
| [ManiSkill3](#maniskill3) | 1 | `maniskill_lift_peg_upright_act` |
| [RoboSimStudio](#robosimstudio) | 1 | `robosimstudio_insert_plate_act`<br>`robosimstudio_tape_in_drawer_act` |
| [LIBERO](#libero) | 1, 48 GB for training | `libero_long_smolvla` |
| [RoboTwin 2.0](#robotwin-20) | 1; π0.5 needs 48 GB to evaluate, 4 × 80 GB to fine-tune | `robotwin_pick_dual_bottles_dp`<br>`robotwin_5task_pi05` |
| [VABAR](#vabar) | 1 with RT cores | `vabar_scissor_hanging_act` |
| [SimScale](#simscale) | 1, RTX-class | `yamlab_put_pot_on_cooktop_dp` |
| [DexMimicGen](#dexmimicgen) | 1, 24 GB | `dexmimicgen_pouring_act`<br>`dexmimicgen_drawer_cleanup_act` |
| [Adroit](#adroit) | 1, 24 GB | `adroit_door_act` |
| [RoboCasa](#robocasa) | 1, 24 GB | `robocasa_pnp_counter_to_sink_act`<br>`robocasa_potato_microwave_act` |
| [ABC-Sim](#abc-sim) | CUDA and EGL; training batch 180 split evenly across processes (e.g. 1, 2, 4, or 6 GPUs) | `abc_sim_sweep_dit` |

In every block, the lines marked `# every new shell` are the ones to repeat when you open a new shell. The
interpreter on the last line is the one that runs the scripts of that benchmark's settings.

### robomimic and MimicGen

```bash
# robomimic
bash setup/robomimic.sh
envs/robomimic/bin/python scripts/check_env.py --setting robomimic_square_bcrnn

# MimicGen
bash setup/mimicgen.sh
envs/mimicgen/bin/python scripts/check_env.py --setting mimicgen_coffee_act
```

- Nothing to set in a new shell.
- The policy trains in the same environment.

### ALOHA sim

```bash
bash setup/aloha.sh
export ALOHA_ACT_ROOT=$PWD/third_party/act                 # every new shell
envs/aloha/bin/python scripts/check_env.py --setting aloha_insertion_act
```

- The policy trains in the same environment.

### ManiSkill3

```bash
bash setup/maniskill.sh
export ACT_PYTHON=$PWD/envs/mimicgen/bin/python            # every new shell
envs/maniskill/bin/python scripts/check_env.py --setting maniskill_lift_peg_upright_act
```

- `ACT_PYTHON` is the environment the policy trains and runs in. It is the MimicGen environment, which the script
  builds when it is missing.

### RoboSimStudio

```bash
bash setup/robosimstudio.sh
export LEROBOT_PYTHON=$PWD/envs/mimicgen/bin/python        # every new shell
envs/robosimstudio/bin/python scripts/check_env.py --setting robosimstudio_insert_plate_act
```

- `LEROBOT_PYTHON` is the environment the policy trains and runs in. It is the MimicGen environment, which the
  script builds when it is missing.

### LIBERO

```bash
bash setup/libero.sh
export LIBERO_ROOT=$PWD/third_party/LIBERO                 # every new shell
export LEROBOT_PYTHON=$PWD/envs/lerobot_libero/bin/python  # every new shell
envs/libero/bin/python scripts/check_env.py --setting libero_long_smolvla
```

- **Interpreters.** Collect and check with `envs/libero/bin/python`. `scripts/train.py` and `scripts/eval.py` run
  SmolVLA in `envs/lerobot_libero` (`LEROBOT_PYTHON`), whichever of the two environments starts them.
- **GPU.** Training with the recipe's batch of 32 needs 48 GB. On a smaller GPU, `--opt batch_size=8` runs a short
  check of the pipeline (not the paper's recipe).
- **First run.** Training or evaluation downloads `lerobot/smolvla_base` and
  `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` from Hugging Face (public, no login). Training loads the FFmpeg
  shared libraries (FFmpeg 4 to 8), so with an FFmpeg outside the system paths, add its `lib/` folder to
  `LD_LIBRARY_PATH`.

### RoboTwin 2.0

```bash
bash setup/robotwin.sh
bash setup/openpi.sh           # only for robotwin_5task_pi05, after setup/robotwin.sh
source envs/robotwin.env       # every new shell
python scripts/check_env.py --setting robotwin_pick_dual_bottles_dp
```

- **Environment.** `envs/robotwin.env` puts RoboTwin's `python` on the path. The script brings its own CUDA 12.1
  toolkit.
- **Assets.** The script downloads RoboTwin's assets (16 GB). Set `ROBOTWIN_ASSETS=/path/to/assets` before the
  script to reuse assets you already downloaded.
- **π0.5.** `setup/openpi.sh` installs the π0.5 policy environment. Evaluating π0.5 takes one GPU with at least
  48 GB, about 1.5 h for the 250 held-out scenes. Full fine-tuning takes 4 GPUs with 80 GB each.

### VABAR

```bash
export HF_TOKEN=<your token>   # or: huggingface-cli login
bash setup/vabar.sh
envs/vabar/bin/python scripts/check_env.py --setting vabar_scissor_hanging_act
```

- **Login.** The perception tools download SAM 3, a gated Hugging Face model, so log in before the script.
- **Interpreters.** Collect and evaluate with `envs/vabar/bin/python`. Train with `envs/mimicgen/bin/python`, which
  the script builds when it is missing.
- **GPU.** VABAR's RTX renderer needs a GPU with RT cores (GeForce RTX, RTX PRO or RTX Ada, L4, L40), so V100, A100
  and H100 cannot run it. Run the script on the machine that will run the setting. With an NVIDIA driver older
  than 580, it installs the CUDA 12 build of Warp 1.18.

### SimScale

```bash
bash setup/yamlab.sh
source envs/yamlab.env         # every new shell
python scripts/check_env.py --setting yamlab_put_pot_on_cooktop_dp
```

- **Isaac Sim.** The script installs Isaac Sim 5.1.0 and Isaac Lab. Isaac Sim is NVIDIA software under its own
  license, which the script accepts with `OMNI_KIT_ACCEPT_EULA=YES`. Set `ISAAC_PYTHON=/path/to/isaac/python`
  before the script to use an Isaac Sim 5.1.0 you already have.
- **Host.** An RTX-class GPU, about 30 GB of disk, and Ubuntu or Debian.
- **Environment.** `envs/yamlab.env` puts the Isaac Sim `python` on the path. Set `HF_TOKEN` if the download of the
  SimScale assets is rate limited.

### DexMimicGen

```bash
bash setup/dexmimicgen.sh
envs/dexmimicgen/bin/python scripts/write_initial_code.py --setting dexmimicgen_pouring_act \
    --out work/check_dexmimicgen --briefing-seeds 4 --build-only
```

- Nothing to set in a new shell.
- The policy trains in the same environment.

### Adroit

```bash
bash setup/adroit.sh
envs/adroit/bin/python scripts/write_initial_code.py --setting adroit_door_act \
    --out work/check_adroit --briefing-seeds 4 --build-only
```

- Nothing to set in a new shell.
- The policy trains in the same environment.

### RoboCasa

```bash
# Pick Counter to Sink (RoboCasa v0.2 kitchens)
bash setup/robocasa_kitchen.sh
export PYTHONHASHSEED=0                                    # every new shell
envs/robocasa_kitchen/bin/python scripts/write_initial_code.py --setting robocasa_pnp_counter_to_sink_act \
    --out work/check_robocasa_kitchen --briefing-seeds 4 --build-only

# Potato to Microwave (RoboCasa GR-1 tabletop tasks)
bash setup/robocasa.sh
export PYTHONHASHSEED=0                                    # every new shell
envs/robocasa/bin/python scripts/write_initial_code.py --setting robocasa_potato_microwave_act \
    --out work/check_robocasa --briefing-seeds 4 --build-only
```

- **Environments.** The two settings use two RoboCasa versions, so each has its own environment. The policy trains in the
  same environment.
- **Assets.** The scripts download RoboCasa's assets (13 GB) and share them. Set `ROBOCASA_ASSETS=/path/to/assets` before
  the script to keep or reuse them in another folder.

### ABC-Sim

```bash
bash setup/abc_sim.sh
export ABC_ROOT="$PWD/third_party/abc" ABC_PYTHON="$PWD/envs/abc_sim/bin/python"  # every new shell
"$ABC_PYTHON" "$ABC_ROOT/prepare.py" --sim-task sweep_away_paper_scraps_from_table
"$ABC_PYTHON" "$ABC_ROOT/prepare.py" --pretrained --cache "$ABC_ROOT/cache"
"$ABC_PYTHON" scripts/check_env.py --setting abc_sim_sweep_dit --dry-run
```

Use the ABC interpreter for collection, training, evaluation and `scripts/improve.py`.
Install the same pinned checkout and assets on each GPU host: the controller does
not copy `third_party/`. Training requires `abc_dit_xl_200k_model.pt`. Install
FFmpeg with libx264 for video preparation. Remove `--dry-run` to smoke-check the
final program. See the [ABC-Sim workflow](../benchmarks/abc_sim/README.md) for the
reproduction and multi-GPU commands.

## 4. Check the installation

The last line of each block above is the check. It runs the released privileged code on fixed scenes and compares
the result with a stored reference. Exit code 0 means the same scenes were solved as in the reference. For DexMimicGen, Adroit and
RoboCasa the last line starts the simulator and builds the workspace in which an agent writes the initial code
([new_tasks.md](new_tasks.md)).

```bash
envs/mimicgen/bin/python scripts/check_env.py --setting mimicgen_coffee_act
```

Optional checks, with the interpreter of your benchmark as `python` and your setting as `S`.

| Command | What it does |
|---|---|
| `python scripts/check_env.py --setting S --dry-run` | prints the steps and runs nothing |
| `python scripts/check_env.py --setting S --program initial` | checks the initial code instead of the final code |
| `python tests/check_programs.py` | loads and validates all released privileged code, no simulator needed |
| `python scripts/improve.py --setting S --gpus 0 --make-initial --initial-n 2 --initial-steps 200 --agent stub` | one collect, train, evaluate and analyze cycle without a model |

`check_env.py` runs the settings with released privileged code. For the settings of DexMimicGen, Adroit and RoboCasa, start
with [new_tasks.md](new_tasks.md).

[validation.md](validation.md) lists what was run on this release.

## 5. Use your own environment

The setup scripts install this repository into each environment. To use an environment you built yourself,
install the repository into it.

```bash
pip install -e /path/to/agentic-data-curation
```

- This brings `sim_adapters` and the [graph-as-policy (GaP)](https://github.com/graph-robots/graph-as-policy) runtime
  that the privileged code runs on, pinned to the commit in the [Versions](#versions) table.
- An environment that only trains or evaluates a policy does not need GaP.
- VABAR brings its own GaP, so `setup/vabar.sh` puts this repository on `PYTHONPATH` and does not install it.
- GaP's own simulator and cuRobo extras are not needed.
- Optional machine settings (interpreters, GPUs, skill registries) go in `sim_adapters.toml` at the repository
  root; copy [`sim_adapters/example.toml`](../sim_adapters/example.toml) to start it.

## 6. Reference

### Versions

Every version is pinned in its setup script. Policies run under LeRobot 0.4.4 unless noted.

| Component | Version |
|---|---|
| GaP runtime | graph-as-policy `4052ff1f02a5225d39679b270aacf66421c339eb` (`pyproject.toml`) |
| robomimic | robomimic 0.3.1 (d0b37cf), robosuite 1.5.1, mujoco 3.2.6, Python 3.10, torch 2.5.1, numpy 1.26.4. The policy runs in the same environment. |
| MimicGen | mimicgen 1.0.0 (c0fbff2), robosuite 1.4.1 (b9d8d3de), robosuite-task-zoo 74eab7f, robomimic 0.3.1 (d0b37cf), mujoco 2.3.2, Python 3.10 |
| ALOHA sim | tonyzhaozh/act 742c753, mujoco 2.3.7, dm_control 1.0.14, Python 3.10, torch 2.5.1. The policy runs in the same environment. |
| ManiSkill3 | mani-skill 3.0.0b15, SAPIEN 3.0.0b1 (CPU PhysX), Python 3.10 |
| RoboSimStudio | RoboSimStudio ba3650c (Newton 1.7, MuJoCo 3.15 physics on the CPU), Python 3.12 |
| LIBERO | LIBERO 8f1084e, robosuite 1.4.0, mujoco 3.8.1, Python 3.10 (the simulator versions of hf-libero 0.1.4). SmolVLA (`lerobot/smolvla_base`) with hf-libero 0.1.4 on Python 3.12. |
| RoboTwin 2.0 | RoboTwin `stable_2.0` 13c3c47, sapien 3.0.0b1, mplib 0.2.1, CuRobo v0.7.8, Python 3.10, torch 2.4.1+cu121. Policies are RoboTwin's DP and π0.5 in RoboTwin's openpi fork. |
| VABAR | VABAR c421a21 on RoboSimStudio 39b7a6e (Newton, Warp 1.18), GaP 06dd619, open-robot-skills b15859a, CUDA 12.8 toolkit |
| SimScale | SimScale ec0455d, Isaac Sim 5.1.0, Isaac Lab f4aa17f8, Python 3.11, torch 2.7.0+cu128 |
| DexMimicGen | dexmimicgen 940e8a1, robosuite 1.5.1 (51cc017), robomimic 9ce0651, mujoco 3.2.6, mink 0.0.5, Python 3.10, torch 2.10.0. The policy runs in the same environment. |
| Adroit | gymnasium-robotics 1.4.2, gymnasium 1.4.0, mujoco 3.17.0, robomimic 9ce0651 (training), Python 3.10, torch 2.10.0. The policy runs in the same environment. |
| RoboCasa | *Pick Counter to Sink*: robocasa 0.2 (756598a), robosuite 1.5.1 (51cc017), numpy 1.23.5. *Potato to Microwave*: robocasa-gr1-tabletop-tasks 4840e67, robosuite a071383, mink 0.0.5. Both: mujoco 3.2.6, robomimic 9ce0651 (training), Python 3.10, torch 2.10.0. The policy runs in the same environment. |

### Changes to the benchmarks

What this repository changes relative to each benchmark's release, as adapter code or as a patch the setup
script applies. Each benchmark's `benchmarks/<name>/README.md` has the details.

| Benchmark | Change | Where |
|---|---|---|
| all | demonstration collection with noise injection and state disturbances, node-aligned recording (`step_index`, `step_names`) | `benchmarks/robosuite_common/perturb.py`, each `benchmarks/<b>/collect.py` |
| all | development and held-out scene seeds (disjoint ranges per benchmark, listed in each README) | `benchmarks/<b>/eval.py`, `scripts/settings.py` |
| all | GaP connectors, tool profiles (hybrid, vision, privileged), the shared read-only privileged tools and calibrated RGB-D cameras | [`sim_adapters/`](../sim_adapters/README.md) |
| robomimic, MimicGen | environments built from the official datasets' `env_args`, with image rendering that reproduces the official frames (`vopt.geomgroup[0] = 0`) | `benchmarks/robosuite_common/rsenv.py`, `benchmarks/*/tasks/*.env.json` |
| RoboTwin 2.0 | named development and held-out scene lists (seeds RoboTwin's own scripted solution solves) | `benchmarks/robotwin/splits/`, `benchmarks/robotwin/code_check.py` |
| RoboTwin 2.0 | two compatibility patches for π0.5 training in RoboTwin's openpi fork | `benchmarks/robotwin/patches/pi05_training.patch` |
| ALOHA sim | scene of seed i = `np.random.seed(i)` + the repository's `sample_insertion_pose()`, and a GaP facade of the ACT simulator | `benchmarks/aloha/eval.py`, `sim_adapters/sims/aloha_sim/` |
| VABAR | scissors without the visual ring markers in camera images | `benchmarks/vabar/patches/no_ring_markers.patch` |
| ManiSkill3 | numpy helpers for GaP's servo without robosuite | `sim_adapters/backends/maniskill/robosuite_shim/` |
| LIBERO | 500 generated held-out scenes (sampler seeds 7,300,000 + 50 task + j) | `benchmarks/libero/env.py` |
| SimScale | evaluation environment wrapper (success latch, cameras with depth) and a GaP connector with YAM kinematics | `benchmarks/yamlab/yam_env.py`, `sim_adapters/backends/yamlab/` |
| DexMimicGen, Adroit, RoboCasa | GaP connectors for dexterous hands, whole-body inverse kinematics and the mobile base | `benchmarks/gap_common/`, each `benchmarks/<b>/gap_connector.py` |
| DexMimicGen, RoboCasa GR-1 Tabletop | environments built from the released datasets' `env_args` | `benchmarks/*/tasks/*.env.json` |
| RoboCasa | one fixed kitchen and one object category for *Pick Counter to Sink*; start scenes in which the object leaves the counter while the robot holds still are left out, and held-out evaluations run the next valid scene instead | `benchmarks/robocasa_kitchen/tasks/`, `benchmarks/robocasa_common/env.py` |
| camera programs (vision, hybrid) | perception-error presets (camera calibration and depth noise) | `sim_adapters/perturb/` |
