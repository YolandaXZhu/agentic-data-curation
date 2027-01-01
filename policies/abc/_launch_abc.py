"""Runs amazon-far/abc's train.py, with cuDNN attention off on Blackwell GPUs (it is broken there) and, with
ABC_FUSED_ADAM=1, PyTorch's fused AdamW."""
import os
import runpy
import sys

import torch

if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 10:
    torch.backends.cuda.enable_cudnn_sdp(False)

repo = os.environ["ABC_REPO"]
sys.path.insert(0, repo)
if os.environ.get("ABC_FUSED_ADAM") == "1":
    from abc_minimal import train_loop

    build_optimizer = train_loop._build_optimizer

    def build_fused(*args, **kwargs):
        optimizer = build_optimizer(*args, **kwargs)
        for group in optimizer.param_groups:
            group.update(fused=True, foreach=None)
        return optimizer

    train_loop._build_optimizer = build_fused
sys.argv[0] = os.path.join(repo, "train.py")
runpy.run_path(sys.argv[0], run_name="__main__")
