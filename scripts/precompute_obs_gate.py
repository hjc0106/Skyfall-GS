#!/usr/bin/env python3
"""Precompute multi-view observation gate maps (`gate_full.pt`) for SR densification.

Renders expected camera-Z depth from the frozen parent checkpoint over all
supervision poses at 2048x2048 and downsamples by 2x (1024x1024, intrinsics
halved) to match `scene/obs_gate.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gaussian_renderer import render
from refinement.geometry_warp import expected_surface_depth
from refinement.scene_zoom import (
    SceneZoomConfig,
    _camera_from_fields,
    build_arg_namespace,
    load_parent_render_context,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ParentRenderer:
    def __init__(self, checkpoint: str, source_path: str, scratch: Path):
        scratch.mkdir(parents=True, exist_ok=True)
        cfg = SceneZoomConfig(
            start_checkpoint=checkpoint,
            source_path=source_path,
            output_dir=str(scratch),
            zoom_factors=(2.0,),
            progressive=True,
            step_scale=2.0,
            gs_backend="skyfall_native",
            rasterizer_backend="diff_gauss",
        )
        namespace = build_arg_namespace(cfg)
        self.ctx = load_parent_render_context(cfg, namespace)
        g = self.ctx["gaussians"]
        self.embedding = None
        if getattr(g, "appearance_enabled", False):
            self.embedding = g.appearance_embeddings[min(6, len(g.appearance_embeddings) - 1)].detach()

    @torch.no_grad()
    def render_depth_alpha(self, camera):
        pkg = render(
            camera,
            self.ctx["gaussians"],
            self.ctx["pipe"],
            self.ctx["background"],
            kernel_size=self.ctx["kernel_size"],
            testing=False,
            appearance_embedding=self.embedding,
        )
        rgb = pkg["render"].clamp(0, 1).float()
        alpha = pkg["render_alpha"].float().reshape(rgb.shape[-2:])
        depth = expected_surface_depth(pkg["render_depth"], alpha, rasterizer_backend="diff_gauss")
        return depth.reshape(rgb.shape[-2:]), alpha


def _make_camera(snap: dict, width: int, height: int, name: str):
    return _camera_from_fields(
        colmap_id=int(snap.get("colmap_id", 0)),
        R=snap["R"],
        T=snap["T"],
        fov_x=float(snap["fov_x"]),
        fov_y=float(snap["fov_y"]),
        cx=float(snap.get("cx", 0.0)),
        cy=float(snap.get("cy", 0.0)),
        width=width,
        height=height,
        uid=int(snap.get("uid", 0)),
        name=name,
        data_device="cpu",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Precompute observation-gate depth maps from parent checkpoint.")
    ap.add_argument("--supervision", required=True, type=Path, help="Path to SR stage supervision.json.")
    ap.add_argument("--source-path", required=True, type=Path, help="Dataset scene directory (COLMAP source_path).")
    ap.add_argument("--out", required=True, type=Path, help="Output gate tensor path (e.g., gate_full.pt).")
    ap.add_argument("--base-checkpoint", type=str, default=None, help="Override parent checkpoint in supervision.json.")
    ap.add_argument("--max-poses", type=int, default=0, help="Optional pose cap for quick smoke tests (0 = all).")
    args = ap.parse_args()

    sup = json.loads(args.supervision.read_text())
    parent_ckpt = args.base_checkpoint or sup["base_checkpoint"]
    views = {v["id"]: v for v in sup["views"]}
    keys = sorted({s["view_id"].rsplit("_s", 1)[0] for s in sup["levels"][0]["samples"]})
    if args.max_poses > 0:
        keys = keys[:: max(1, len(keys) // args.max_poses)][: args.max_poses]

    _log(f"{len(keys)} poses; parent {parent_ckpt}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    parent = ParentRenderer(parent_ckpt, str(args.source_path), args.out.parent / "scratch_gate")

    depth_list, rs_list, ts_list, intr_list = [], [], [], []
    for n, k in enumerate(keys):
        cam = _make_camera(views[f"{k}_s00"]["camera"], 2048, 2048, k)
        dp, alpha = parent.render_depth_alpha(cam)
        d_half = torch.where(alpha > 0.5, dp, torch.zeros_like(dp))[0::2, 0::2].contiguous().cpu()
        depth_list.append(d_half)

        fx = float(getattr(cam, "focal_x", 2048.0 / (2.0 * math.tan(float(cam.FoVx) / 2.0))))
        fy = float(getattr(cam, "focal_y", 2048.0 / (2.0 * math.tan(float(cam.FoVy) / 2.0))))
        cx = (float(cam.cx) / 2.0 + 0.5) * 2048.0
        cy = (float(cam.cy) / 2.0 + 0.5) * 2048.0
        intr_list.append([fx / 2.0, fy / 2.0, cx / 2.0, cy / 2.0])
        rs_list.append(torch.as_tensor(cam.R, dtype=torch.float32))
        ts_list.append(torch.as_tensor(cam.T, dtype=torch.float32).reshape(3))
        if (n + 1) % 54 == 0 or (n + 1) == len(keys):
            _log(f"precomputed {n + 1}/{len(keys)}")

    payload = {
        "depth": torch.stack(depth_list),
        "R": torch.stack(rs_list),
        "T": torch.stack(ts_list),
        "intr": torch.tensor(intr_list, dtype=torch.float32),
        "conf": torch.zeros(len(keys), 1, 1, dtype=torch.float16),
        "keys": keys,
        "parent": parent_ckpt,
        "info": {"poses": len(keys), "depth_res": 1024},
    }
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(payload, tmp_out)
    tmp_out.replace(args.out)
    _log(f"saved {args.out}")


if __name__ == "__main__":
    main()
