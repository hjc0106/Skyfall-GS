"""Dataset and camera configuration of a native checkpoint directory."""
import argparse
from argparse import Namespace
import os

def load_stage1_cfg(stage1_dir: str) -> Namespace:
    cfg_path = os.path.join(stage1_dir, "cfg_args")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Stage1 cfg_args not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as handle:
        return eval(handle.read())

def apply_stage1_cfg_to_args(args: argparse.Namespace, stage1_cfg: Namespace) -> None:
    """Reuse dataset/model-loading fields from Stage1 without touching gen options."""

    for key in (
        "source_path",
        "sh_degree",
        "appearance_enabled",
        "appearance_n_fourier_freqs",
        "appearance_embedding_dim",
        "images",
        "resolution",
        "white_background",
        "data_device",
        "kernel_size",
        "eval",
        # Which rasterizer kernel the Stage1 run was trained with; downstream
        # renders keep using it instead of silently reverting to diff_gauss.
        "rasterizer_backend",
        "ray_jitter",
        "resample_gt_image",
        "load_allres",
        "sample_more_highres",
    ):
        if hasattr(stage1_cfg, key):
            setattr(args, key, getattr(stage1_cfg, key))
