#!/usr/bin/env python3
"""Render orbital trajectories and held-out satellite test views with optional ToneGrid & EWA AA."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from refinement import scene_zoom as zoom
from render_video import get_path_from_json
from scene.tone_grid import install_tone_grid


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Render orbital frames & held-out photos with ToneGrid and 2D EWA AA.")
    ap.add_argument("--ckpt", required=True, type=Path, help="Checkpoint path (.pth).")
    ap.add_argument("--source-path", required=True, type=Path, help="Scene COLMAP source directory.")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory.")
    ap.add_argument(
        "--camera-path",
        type=Path,
        default=ROOT / "camera_paths/JAX/068/r328_e17_fov20.json",
        help="Camera trajectory JSON (default: JAX_068 r328_e17_fov20).",
    )
    ap.add_argument("--ref-orbit", type=Path, default=None, help="Optional reference orbit PNG dir for bit-exact parity check.")
    ap.add_argument("--indices", default="all300", choices=["p2dev", "all300"])
    ap.add_argument("--filter3d-scale", type=float, default=1.0)
    ap.add_argument(
        "--kernel-size",
        type=float,
        default=1.0,
        help="2D EWA screen-space kernel size (1.0 = standard 1px AA; -1 = keep checkpoint value).",
    )
    ap.add_argument("--sh-degree", type=int, default=-1)
    ap.add_argument("--emb", default="uid6", choices=["uid6", "mean"])
    ap.add_argument("--appearance-idx", type=int, default=6)
    ap.add_argument("--tone-grid", type=Path, default=None, help="Optional trained ToneGrid checkpoint (tone_grid.pt).")
    ap.add_argument("--save-photos", action="store_true", help="Save held-out test photo renders alongside PSNR summary.")
    args = ap.parse_args()

    if args.tone_grid is not None:
        assert os.environ.get("MEM_VISIBLE_SUBSET", "") in ("", "0"), (
            f"MEM_VISIBLE_SUBSET must be unset/0 when using --tone-grid, got {os.environ.get('MEM_VISIBLE_SUBSET')}"
        )

    out_dir = args.out_dir
    orbit_dir = out_dir / "orbit"
    orbit_dir.mkdir(parents=True, exist_ok=True)
    photos_dir = out_dir / "photos"
    if args.save_photos:
        photos_dir.mkdir(parents=True, exist_ok=True)

    cfg = zoom.SceneZoomConfig(
        start_checkpoint=str(args.ckpt),
        output_dir=str(out_dir / "ctx"),
        source_path=str(args.source_path),
        gs_backend="skyfall_native",
        rasterizer_backend="diff_gauss",
        zoom_factors=[2.0],
        resolution=0,
    )
    ctx = zoom.load_parent_render_context(cfg, zoom.build_arg_namespace(cfg))
    g = ctx["gaussians"]
    if args.filter3d_scale != 1.0:
        g.filter_3D = g.filter_3D * float(args.filter3d_scale)
    if args.kernel_size >= 0.0:
        ctx["kernel_size"] = float(args.kernel_size)
    if args.sh_degree >= 0:
        g.active_sh_degree = int(args.sh_degree)

    emb_idx = min(args.appearance_idx, len(g.appearance_embeddings) - 1)
    emb = (
        g.appearance_embeddings.mean(dim=0).detach()
        if args.emb == "mean"
        else g.appearance_embeddings[emb_idx].detach()
    )

    grid_sha = None
    if args.tone_grid is not None:
        grid_sha = _sha256(args.tone_grid)
        tstate = torch.load(args.tone_grid, map_location="cpu", weights_only=False)
        install_tone_grid(g, tstate)

    traj = json.loads(args.camera_path.read_text())
    infos, _ = get_path_from_json(traj)
    idxs = [i for i in range(len(infos)) if i % 10 == 5] if args.indices == "p2dev" else list(range(len(infos)))

    parity = []
    with torch.no_grad():
        for i in idxs:
            info = infos[i]
            cam = zoom._camera_from_fields(
                colmap_id=info.uid, R=info.R, T=info.T, fov_x=info.FovX, fov_y=info.FovY,
                cx=info.cx, cy=info.cy, width=info.width, height=info.height,
                uid=info.uid, name=f"orbit_{i:03d}", data_device="cpu",
            )
            pkg = zoom._render_view_package(ctx, cam, emb)
            rgb = pkg["render"].clamp(0, 1)
            out_png = orbit_dir / f"frame_{i:05d}.png"
            zoom._save_png(zoom._tensor_to_pil(rgb), out_png)
            if args.ref_orbit is not None:
                ref_png = args.ref_orbit / f"frame_{i:05d}.png"
                a = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
                b = np.asarray(Image.open(ref_png).convert("RGB"), dtype=np.float32) / 255.0
                mse = float(np.mean((a - b) ** 2))
                psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))
                parity.append({"index": i, "psnr": psnr, "bit_exact": _sha256(out_png) == _sha256(ref_png)})

        photos = []
        for cam in list(ctx["scene"].getTestCameras()):
            pkg = zoom._render_view_package(ctx, cam, emb)
            rgb = pkg["render"].clamp(0, 1)
            gt = cam.original_image.to(rgb.device)
            mask = cam.original_mask.to(rgb.device).expand_as(rgb) > 0
            mse = float((rgb - gt)[mask].square().mean())
            l1 = float((rgb - gt)[mask].abs().mean())
            if args.save_photos:
                zoom._save_png(zoom._tensor_to_pil(rgb), photos_dir / f"{cam.image_name}_render.png")
                zoom._save_png(zoom._tensor_to_pil(gt.clamp(0, 1)), photos_dir / f"{cam.image_name}_gt.png")
                om = cam.original_mask
                m2d = (om[0] > 0) if om.ndim == 3 else (om > 0)
                Image.fromarray(m2d.detach().cpu().numpy().astype(np.uint8) * 255, mode="L").save(
                    photos_dir / f"{cam.image_name}_mask.png"
                )
            photos.append(
                {
                    "image": cam.image_name,
                    "psnr": -10.0 * math.log10(mse) if mse > 0 else float("inf"),
                    "l1": l1,
                    "valid_channel_samples": int(mask.sum()),
                }
            )

    summary = {
        "ckpt": str(args.ckpt),
        "render_args": {
            "filter3d_scale": args.filter3d_scale,
            "kernel_size": args.kernel_size,
            "effective_kernel_size": float(ctx["kernel_size"]),
            "sh_degree": args.sh_degree,
            "emb": args.emb,
            "active_sh_degree": int(g.active_sh_degree),
            "tone_grid": str(args.tone_grid) if args.tone_grid is not None else None,
            "tone_grid_sha256": grid_sha,
        },
        "n_points": int(g.get_xyz.shape[0]),
        "n_orbit": len(idxs),
        "photos": photos,
        "photo_mean_psnr": float(np.mean([p["psnr"] for p in photos])) if photos else None,
    }
    if parity:
        finite_psnr = [p["psnr"] for p in parity if math.isfinite(p["psnr"])]
        summary["parity"] = {
            "bit_exact_frames": sum(p["bit_exact"] for p in parity),
            "min_psnr": min(p["psnr"] for p in parity),
            "mean_finite_psnr": float(np.mean(finite_psnr)) if finite_psnr else float("inf"),
            "per_frame": parity[:5],
        }
    (out_dir / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
