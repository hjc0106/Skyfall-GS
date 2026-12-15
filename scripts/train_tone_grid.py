#!/usr/bin/env python3
"""Stage 3b: Train a strictly low-frequency 3D spatial gain/bias ToneGrid.

Freezes the base 3DGS model (`color_B_lam1` or any Stage 2/3a checkpoint) and
self-distills a coarse 3D voxel gain/bias field (`scene/tone_grid.py`) from two
frozen self-renders on curriculum poses:
  - Low-frequency tone target (`sigma_tone=8`): multi-date mean embedding (`emb_mean`)
  - High-frequency detail target (`sigma_hf=4`): clean reference embedding (`emb[appearance_idx]`)
  - 3D total-variation smoothness regularizer (`lambda_tv=0.1`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from refinement import scene_zoom as zoom
from scene import GaussianModel, Scene
from scene.tone_grid import ToneGrid, install_tone_grid
from train import checkpoint_scene_dataset, restore_stage2_model_configuration
from utils.dsm_checkpoint import restore_aux


def make_gaussian_blur(sigma: float, device: torch.device):
    radius = int(math.ceil(3.0 * sigma))
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (xs / sigma) ** 2)
    k = k / k.sum()
    kx = k.view(1, 1, 1, -1)
    ky = k.view(1, 1, -1, 1)

    def blur(x: torch.Tensor) -> torch.Tensor:
        c = x.shape[0]
        kx_c = kx.expand(c, 1, 1, -1)
        ky_c = ky.expand(c, 1, -1, 1)
        y = torch.nn.functional.pad(x[None], (radius, radius, 0, 0), mode="reflect")
        y = torch.nn.functional.conv2d(y, kx_c, groups=c)
        y = torch.nn.functional.pad(y, (0, 0, radius, radius), mode="reflect")
        y = torch.nn.functional.conv2d(y, ky_c, groups=c)
        return y[0]

    return blur, radius


def main() -> None:
    assert os.environ.get("MEM_VISIBLE_SUBSET", "") in ("", "0"), (
        f"MEM_VISIBLE_SUBSET must be unset/0 when training ToneGrid, got {os.environ.get('MEM_VISIBLE_SUBSET')}"
    )
    ap = argparse.ArgumentParser(description="Train a low-frequency 3D ToneGrid on a frozen 3DGS checkpoint.")
    ap.add_argument("--ckpt", required=True, type=Path, help="Frozen base checkpoint (.pth).")
    ap.add_argument("--source-path", required=True, type=Path, help="Scene COLMAP source directory.")
    ap.add_argument("--sup-json", required=True, type=Path, help="SR2 supervision.json providing curriculum poses.")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for tone_grid.pt.")
    ap.add_argument("--voxel-m", type=float, default=2.0, help="3D voxel spacing in scene units/meters (default: 2.0).")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--sigma-tone", type=float, default=8.0)
    ap.add_argument("--sigma-hf", type=float, default=4.0)
    ap.add_argument("--lambda-tone", type=float, default=1.0)
    ap.add_argument("--lambda-hf", type=float, default=1.0)
    ap.add_argument("--lambda-tv", type=float, default=0.1)
    ap.add_argument("--kernel-size", type=float, default=0.1)
    ap.add_argument("--appearance-idx", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    parent_sha = hashlib.sha256(args.ckpt.read_bytes()).hexdigest()
    payload, _ = torch.load(args.ckpt, map_location="cuda", weights_only=False)

    parser = argparse.ArgumentParser(add_help=False)
    mp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    ns = parser.parse_args([])
    for k, v in payload["dataset"].items():
        if hasattr(ns, k):
            setattr(ns, k, v)
    for k, v in payload["optimization"].items():
        if hasattr(ns, k):
            setattr(ns, k, v)
    ns.source_path = str(args.source_path)
    ns.model_path = str(args.out_dir)

    dataset = mp.extract(ns)
    opt = op.extract(ns)
    pipe = pp.extract(ns)
    restore_stage2_model_configuration(payload, dataset, require_dsm=False)

    gaussians = GaussianModel(
        dataset.sh_degree,
        dataset.appearance_enabled,
        dataset.appearance_n_fourier_freqs,
        dataset.appearance_embedding_dim,
    )
    scene = Scene(checkpoint_scene_dataset(dataset), gaussians, shuffle=False)
    train_cams = list(scene.getTrainCameras())
    gaussians.training_setup(opt, num_train_cameras=len(train_cams), from_scratch=False)
    gaussians.restore(payload["model_state"], opt, iterative_datasets_update=True)
    restore_aux(payload, gaussians)
    assert gaussians.get_xyz.is_cuda and gaussians.filter_3D.is_cuda
    assert gaussians.appearance_enabled and gaussians.appearance_mlp is not None

    gaussians.freeze_params()
    gaussians.appearance_mlp.eval()
    for p in gaussians.appearance_mlp.parameters():
        p.requires_grad_(False)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    sup = json.loads(args.sup_json.read_text())
    pose_metas = [v["camera"] for v in sup["views"]]

    device = torch.device("cuda")
    blur_tone, _ = make_gaussian_blur(args.sigma_tone, device)
    blur_hf, _ = make_gaussian_blur(args.sigma_hf, device)
    emb_idx = min(args.appearance_idx, len(gaussians.appearance_embeddings) - 1)
    emb_ref = gaussians.appearance_embeddings[emb_idx].detach()
    emb_mean = gaussians.appearance_embeddings.mean(dim=0).detach()

    tone = ToneGrid(gaussians.get_xyz.detach(), args.voxel_m)
    init_path = args.out_dir / "tone_grid_init.pt"
    torch.save(
        {
            "state": tone.state(),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "parent_ckpt": str(args.ckpt),
            "parent_sha256": parent_sha,
        },
        init_path,
    )
    wrapper = install_tone_grid(gaussians, tone)
    optim = torch.optim.Adam([tone.grid], lr=args.lr, eps=1e-15)

    print(
        f"[tone-grid] voxel_m={args.voxel_m} res(W,H,D)={tone.res} n_pts={tone.n_points} "
        f"steps={args.steps} lr={args.lr} lam=({args.lambda_tone},{args.lambda_hf},{args.lambda_tv}) "
        f"kernel={args.kernel_size} poses={len(pose_metas)}",
        flush=True,
    )

    teacher_cache = {}

    def get_pose_cam(pidx: int):
        mc = pose_metas[pidx]
        return zoom._camera_from_fields(
            colmap_id=mc.get("colmap_id", 1000), R=mc["R"], T=mc["T"],
            fov_x=mc["fov_x"], fov_y=mc["fov_y"], cx=mc["cx"], cy=mc["cy"],
            width=mc["image_width"], height=mc["image_height"],
            uid=mc.get("uid", 1000), name=mc.get("image_name", f"pose_{pidx}"),
            data_device="cpu",
        )

    def get_teacher_targets(pidx: int, cam):
        if pidx not in teacher_cache:
            with torch.no_grad():
                orig_mlp = wrapper.mlp
                gaussians.appearance_mlp = orig_mlp
                try:
                    f_mean = render(
                        cam, gaussians, pipe, background, kernel_size=args.kernel_size,
                        testing=True, appearance_embedding=emb_mean,
                    )["render"]
                    f_ref = render(
                        cam, gaussians, pipe, background, kernel_size=args.kernel_size,
                        testing=True, appearance_embedding=emb_ref,
                    )["render"]
                finally:
                    gaussians.appearance_mlp = wrapper
                tone_t = blur_tone(f_mean).half().cpu()
                hp_t = (f_ref - blur_hf(f_ref)).half().cpu()
                teacher_cache[pidx] = (tone_t, hp_t)
        tc, hc = teacher_cache[pidx]
        return tc.float().cuda(), hc.float().cuda()

    pose_stack = []
    t0 = time.monotonic()
    ema_t, ema_h, ema_tv, ema_all = 0.0, 0.0, 0.0, 0.0

    for step in range(1, args.steps + 1):
        if not pose_stack:
            pose_stack = list(range(len(pose_metas)))
            random.shuffle(pose_stack)
        pidx = pose_stack.pop()
        pcam = get_pose_cam(pidx)

        tone_t, hp_t = get_teacher_targets(pidx, pcam)
        live = render(
            pcam, gaussians, pipe, background, kernel_size=args.kernel_size,
            testing=True, appearance_embedding=emb_ref,
        )["render"]
        loss_tone = (blur_tone(live) - tone_t).abs().mean()
        loss_hf = ((live - blur_hf(live)) - hp_t).abs().mean()
        loss_tv = tone.tv()
        loss = args.lambda_tone * loss_tone + args.lambda_hf * loss_hf + args.lambda_tv * loss_tv

        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

        t_v, h_v, tv_v, a_v = (
            float(loss_tone.item()), float(loss_hf.item()), float(loss_tv.item()), float(loss.item())
        )
        if step == 1:
            ema_t, ema_h, ema_tv, ema_all = t_v, h_v, tv_v, a_v
        else:
            ema_t = 0.9 * ema_t + 0.1 * t_v
            ema_h = 0.9 * ema_h + 0.1 * h_v
            ema_tv = 0.9 * ema_tv + 0.1 * tv_v
            ema_all = 0.9 * ema_all + 0.1 * a_v

        if step == 1 or step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                g_abs = float(tone.grid[:, :3].abs().mean().item())
                b_abs = float(tone.grid[:, 3:].abs().mean().item())
            dt = time.monotonic() - t0
            print(
                f"[step {step:4d}/{args.steps}] dt={dt:6.1f}s tone={ema_t:.5f} hf={ema_h:.5f} "
                f"tv={ema_tv:.6f} tot={ema_all:.5f} |log_g|={g_abs:.4f} |b|={b_abs:.4f} cached={len(teacher_cache)}",
                flush=True,
            )

    out_pt = args.out_dir / "tone_grid.pt"
    torch.save(
        {
            "state": tone.state(),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "parent_ckpt": str(args.ckpt),
            "parent_sha256": parent_sha,
        },
        out_pt,
    )
    stats = {
        "voxel_m": args.voxel_m,
        "res": tone.res,
        "lo": tone.lo.detach().cpu().tolist(),
        "hi": tone.hi.detach().cpu().tolist(),
        "n_points": tone.n_points,
        "steps": args.steps,
        "lr": args.lr,
        "kernel_size": args.kernel_size,
        "parent_ckpt": str(args.ckpt),
        "parent_sha256": parent_sha,
        "ema_tone": ema_t,
        "ema_hf": ema_h,
        "ema_tv": ema_tv,
        "ema_total": ema_all,
        "elapsed_sec": time.monotonic() - t0,
        "cached_poses": len(teacher_cache),
    }
    (args.out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"SAVED {out_pt}", flush=True)


if __name__ == "__main__":
    main()
