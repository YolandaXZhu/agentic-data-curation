"""Thin launcher for amazon-far/abc train.py that disables broken cuDNN SDPA on Blackwell (sm >= 10) GPUs."""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import torch


def _enable_fused_adam(optimizer: torch.optim.Optimizer) -> torch.optim.Optimizer:
    """Enable PyTorch fused AdamW on CUDA param groups and align restored step tensors."""
    for group in optimizer.param_groups:
        group["fused"] = True
        group["foreach"] = None
    for p, state in optimizer.state.items():
        if "step" in state:
            state["step"] = state["step"].to(device=p.device, dtype=torch.float32)
    return optimizer


def _patch_abc_fused_adam() -> None:
    """Opt-in fused AdamW for DiT via ABC_FUSED_ADAM=1 without modifying third_party/abc."""
    from abc_minimal import train_loop

    orig_build = train_loop._build_optimizer
    orig_restore = train_loop.restore_training_state

    def _build_fused(model, config, is_vla, rank=0):
        opt = orig_build(model, config, is_vla, rank=rank)
        if not is_vla and torch.cuda.is_available():
            _enable_fused_adam(opt)
        return opt

    def _restore_fused(ckpt, *, optimizer, scheduler, resume_step, rank, source=None, fsdp_model=None):
        orig_restore(
            ckpt,
            optimizer=optimizer,
            scheduler=scheduler,
            resume_step=resume_step,
            rank=rank,
            source=source,
            fsdp_model=fsdp_model,
        )
        if fsdp_model is None and torch.cuda.is_available():
            _enable_fused_adam(optimizer)

    train_loop._build_optimizer = _build_fused
    train_loop.restore_training_state = _restore_fused


def main() -> None:
    if torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability(0)
        if major >= 10 and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)

    abc_repo = Path(os.environ["ABC_REPO"]).resolve()
    train_py = abc_repo / "train.py"
    if str(abc_repo) not in sys.path:
        sys.path.insert(0, str(abc_repo))
    if os.environ.get("ABC_FUSED_ADAM") == "1":
        _patch_abc_fused_adam()
    sys.argv[0] = str(train_py)
    runpy.run_path(str(train_py), run_name="__main__")


if __name__ == "__main__":
    main()
