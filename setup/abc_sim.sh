#!/usr/bin/env bash
# ABC-Sim (amazon-far/abc): bimanual YAM arms in MuJoCo 3.8 + ABC-DiT (2.0B flow-matching DiT), Python 3.12.
# Linux CUDA (PyTorch 2.11+cu128 + torchcodec) and macOS Apple Silicon (CPU MuJoCo
# + GaP + scene export + demo collection + video preparation).
#
# Pretrained checkpoint (needed for training/eval on GPU node):
#   envs/abc_sim/bin/python "$ABC_ROOT/prepare.py" --pretrained --cache "$ABC_ROOT/cache"
source "$(dirname "$0")/_common.sh"
mkvenv abc_sim 3.12
pin_checkout https://github.com/amazon-far/abc.git d0832d12651d1b260a652861a14648dc5f3660c7 "$SRC/abc"

if [ "$(uname -s)" = "Linux" ]; then
  uv pip install -q --index https://download.pytorch.org/whl/cu128 \
    torch==2.11.0+cu128 torchvision==0.26.0+cu128 torchcodec==0.11.0+cu128
else
  # macOS (CPU/MPS): simulator, GaP authoring, scene export, and demo prep
  uv pip install -q torch torchvision
fi

# Install amazon-far/abc dependencies and packages (abc_sim + abc_minimal)
uv pip install -q mujoco==3.8.1 "gymnasium>=1.1" tyro==1.0.17 h5py scipy imageio imageio-ffmpeg \
  opencv-python-headless pyyaml pillow einops safetensors tqdm requests ftfy regex timm pytest \
  transformers accelerate huggingface-hub open_clip_torch "sentencepiece>=0.2.0" av wandb mcap mcap-protobuf-support
if [ -f "$SRC/abc/pyproject.toml" ]; then
  uv pip install -q --no-deps -e "$SRC/abc"
fi

install_release

command -v ffmpeg >/dev/null 2>&1 || echo "warning: ffmpeg not found on PATH; install ffmpeg for prepare_abc.py" >&2
echo "export ABC_ROOT=$SRC/abc"
echo "export ABC_PYTHON=$ENVS/abc_sim/bin/python"
echo "next: $ENVS/abc_sim/bin/python $SRC/abc/prepare.py --sim-task sweep_away_paper_scraps_from_table"
echo "then: $ENVS/abc_sim/bin/python scripts/check_env.py --setting abc_sim_sweep_dit --dry-run"
