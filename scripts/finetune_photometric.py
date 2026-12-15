#!/usr/bin/env python3
"""Stage 3a: Photo-supervised photometric & appearance calibration with HF preservation.

Freezes all 3DGS geometry, scales, rotations, opacities, higher-order SH, and
appearance embeddings, and finetunes:
  - Variant A: SH0 (`_features_dc`) only.
  - Variant B (default): SH0 (`_features_dc`) + `appearance_mlp`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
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
from render_video import get_path_from_json
from scene import GaussianModel, Scene
from train import checkpoint_scene_dataset, restore_stage2_model_configuration
from utils.dsm_checkpoint import capture_stage1, restore_aux


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    ap = argparse.ArgumentParser(description="Stage 3a photometric calibration on training satellite photos + HF preservation.")
    ap.add_argument("--ckpt", required=True, type=Path, help="Stage 2 checkpoint (.pth).")
    ap.add_argument("--source-path", required=True, type=Path, help="Scene COLMAP source directory.")
    ap.add_argument("--sup-json", required=True, type=Path, help="SR2 supervision.json providing curriculum poses.")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for calibrated checkpoint.")
    ap.add_argument("--variant", choices=["A", "B"], default="B", help="A: SH0 only; B: SH0 + appearance_mlp (default).")
    ap.add_argument("--lambda-hf", type=float, default=1.0, help="High-pass preservation weight.")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--feature-lr", type=float, default=0.0025)
    ap.add_argument("--mlp-lr", type=float, default=0.0005)
    ap.add_argument("--appearance-idx", type=int, default=6, help="Reference appearance embedding index for HF preservation.")
    ap.add_argument("--zero-step-ref-orbit", type=Path, default=None, help="Optional reference orbit PNG dir for step-0 parity check.")
    ap.add_argument("--zero-step-camera-path", type=Path, default=None, help="Camera path JSON used with --zero-step-ref-orbit.")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload, first_iter = torch.load(args.ckpt, map_location="cuda", weights_only=False)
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
    with open(args.out_dir / "cfg_args", "w") as f:
        f.write(str(argparse.Namespace(**vars(dataset))))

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

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    emb_idx = min(args.appearance_idx, len(gaussians.appearance_embeddings) - 1)

    if args.zero_step_ref_orbit is not None:
        cam_json = args.zero_step_camera_path or (ROOT / "camera_paths/JAX/068/r328_e17_fov20.json")
        print("[zero-step-check] Verifying 30 orbit frames bit-identical before step 1...", flush=True)
        infos, _ = get_path_from_json(json.loads(cam_json.read_text()))
        zdir = args.out_dir / "zero_step_orbit"
        zdir.mkdir(parents=True, exist_ok=True)
        emb_chk = gaussians.appearance_embeddings[emb_idx].detach()
        n_exact = 0
        with torch.no_grad():
            for i in [j for j in range(len(infos)) if j % 10 == 5]:
                info = infos[i]
                cam = zoom._camera_from_fields(
                    colmap_id=info.uid, R=info.R, T=info.T, fov_x=info.FovX, fov_y=info.FovY,
                    cx=info.cx, cy=info.cy, width=info.width, height=info.height, uid=info.uid,
                    name=f"orbit_{i:03d}", data_device="cpu",
                )
                rgb = render(cam, gaussians, pipe, background, kernel_size=dataset.kernel_size,
                             testing=True, appearance_embedding=emb_chk)["render"].clamp(0, 1)
                out_p = zdir / f"frame_{i:05d}.png"
                zoom._save_png(zoom._tensor_to_pil(rgb), out_p)
                if _sha256(out_p) == _sha256(args.zero_step_ref_orbit / f"frame_{i:05d}.png"):
                    n_exact += 1
        print(f"[zero-step-check] bit-exact={n_exact}/30", flush=True)
        assert n_exact == 30, f"Zero-step parity failed: {n_exact}/30"

    dc_frozen = gaussians._features_dc.detach().clone()
    mlp_frozen = (
        copy.deepcopy(gaussians.appearance_mlp).eval()
        if (args.variant == "B" and gaussians.appearance_enabled)
        else None
    )
    if mlp_frozen is not None:
        for p in mlp_frozen.parameters():
            p.requires_grad_(False)

    gaussians.freeze_params()
    gaussians._features_dc.requires_grad_(True)
    param_groups = [{"params": [gaussians._features_dc], "lr": args.feature_lr, "name": "f_dc"}]
    if args.variant == "B" and gaussians.appearance_enabled:
        for p in gaussians.appearance_mlp.parameters():
            p.requires_grad_(True)
        param_groups.append(
            {"params": list(gaussians.appearance_mlp.parameters()), "lr": args.mlp_lr, "name": "appearance_mlp"}
        )
    optim = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)

    sup = json.loads(args.sup_json.read_text())
    pose_metas = [v["camera"] for v in sup["views"]]
    print(
        f"[photometric] variant={args.variant} lambda_hf={args.lambda_hf} steps={args.steps} "
        f"train_cams={len(train_cams)} hp_poses={len(pose_metas)}",
        flush=True,
    )

    blur, _ = make_gaussian_blur(args.sigma, torch.device("cuda"))
    emb_ref = gaussians.appearance_embeddings[emb_idx].detach()

    train_gt_lp_cache = {}
    for tc in train_cams:
        with torch.no_grad():
            gt = tc.original_image.cuda()
            m = (tc.original_mask > 0).float()
            if m.shape[1:] != gt.shape[1:]:
                m = m.expand(1, gt.shape[1], gt.shape[2])
            m = m.cuda()
            lp_gt = blur(gt * m) / blur(m).clamp(min=1e-6)
            train_gt_lp_cache[tc.uid] = (lp_gt.cpu(), m.cpu())

    frozen_hp_cache = {}

    def get_pose_cam(pidx: int):
        mc = pose_metas[pidx]
        return zoom._camera_from_fields(
            colmap_id=mc.get("colmap_id", 1000), R=mc["R"], T=mc["T"],
            fov_x=mc["fov_x"], fov_y=mc["fov_y"], cx=mc["cx"], cy=mc["cy"],
            width=mc["image_width"], height=mc["image_height"],
            uid=mc.get("uid", 1000), name=mc.get("image_name", f"pose_{pidx}"),
            data_device="cpu",
        )

    def get_frozen_hp(pidx: int, cam):
        if pidx not in frozen_hp_cache:
            with torch.no_grad():
                dc_live = gaussians._features_dc
                mlp_live = gaussians.appearance_mlp
                gaussians._features_dc = dc_frozen
                if mlp_frozen is not None:
                    gaussians.appearance_mlp = mlp_frozen
                f_img = render(
                    cam, gaussians, pipe, background, kernel_size=dataset.kernel_size,
                    testing=True, appearance_embedding=emb_ref,
                )["render"]
                gaussians._features_dc = dc_live
                gaussians.appearance_mlp = mlp_live
                frozen_hp_cache[pidx] = (f_img - blur(f_img)).half().cpu()
        return frozen_hp_cache[pidx].float().cuda()

    train_stack, pose_stack = [], []
    t0 = time.monotonic()
    ema_p, ema_h, ema_t = 0.0, 0.0, 0.0

    for step in range(1, args.steps + 1):
        if not train_stack:
            train_stack = list(range(len(train_cams)))
            random.shuffle(train_stack)
        if not pose_stack:
            pose_stack = list(range(len(pose_metas)))
            random.shuffle(pose_stack)
        tc = train_cams[train_stack.pop()]
        pidx = pose_stack.pop()
        pcam = get_pose_cam(pidx)

        pkg_t = render(tc, gaussians, pipe, background, kernel_size=dataset.kernel_size, testing=False)
        img_t = pkg_t["render"]
        lp_gt_cpu, m_cpu = train_gt_lp_cache[tc.uid]
        m = m_cpu.cuda()
        lp_gt = lp_gt_cpu.cuda()
        lp_img = blur(img_t * m) / blur(m).clamp(min=1e-6)
        loss_photo = (m * (lp_img - lp_gt).abs()).sum() / (m.sum() * 3.0).clamp(min=1.0)

        frozen_hp = get_frozen_hp(pidx, pcam)
        pkg_p = render(
            pcam, gaussians, pipe, background, kernel_size=dataset.kernel_size,
            testing=True, appearance_embedding=emb_ref,
        )
        img_p = pkg_p["render"]
        loss_hf = ((img_p - blur(img_p)) - frozen_hp).abs().mean()

        loss = loss_photo + args.lambda_hf * loss_hf
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

        lp_v, lh_v, lt_v = float(loss_photo.item()), float(loss_hf.item()), float(loss.item())
        if step == 1:
            ema_p, ema_h, ema_t = lp_v, lh_v, lt_v
        else:
            ema_p = 0.9 * ema_p + 0.1 * lp_v
            ema_h = 0.9 * ema_h + 0.1 * lh_v
            ema_t = 0.9 * ema_t + 0.1 * lt_v
        if step % 100 == 0 or step == 1 or step == args.steps:
            dt = time.monotonic() - t0
            print(
                f"[step {step:4d}/{args.steps}] dt={dt:6.1f}s photo_lp={ema_p:.5f} "
                f"hf_l1={ema_h:.5f} total={ema_t:.5f} cached_poses={len(frozen_hp_cache)}",
                flush=True,
            )

    final_iter = first_iter + args.steps
    new_payload = capture_stage1(
        gaussians, dataset, opt,
        {
            "phase": f"photometric_{args.variant}_lam{args.lambda_hf}",
            "variant": args.variant,
            "lambda_hf": args.lambda_hf,
            "steps": args.steps,
            "parent_ckpt": str(args.ckpt),
        },
    )
    for key in ("prior_sha256", "source_hashes", "coordinates"):
        if key in payload:
            new_payload[key] = payload[key]
    ckpt_out = args.out_dir / f"chkpnt{final_iter}.pth"
    torch.save((new_payload, final_iter), ckpt_out)
    scene.save(final_iter)
    (args.out_dir / "finetune_stats.json").write_text(
        json.dumps(
            {
                "variant": args.variant,
                "lambda_hf": args.lambda_hf,
                "steps": args.steps,
                "final_iter": final_iter,
                "ckpt_out": str(ckpt_out),
                "ema_photo_lp": ema_p,
                "ema_hf_l1": ema_h,
                "ema_total": ema_t,
                "elapsed_sec": time.monotonic() - t0,
                "cached_poses": len(frozen_hp_cache),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"SAVED {ckpt_out}", flush=True)


if __name__ == "__main__":
    main()
