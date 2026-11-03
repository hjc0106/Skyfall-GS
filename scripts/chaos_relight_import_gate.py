"""Render identical local geometry through isolated backends; no training before gate."""

import argparse, json, math, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from chaos_relight_flowedit import ensure_idle, dump
from chaos_relight_common import read_skyfall_arrays

REPO = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--backend", choices=["source", "skyfall", "gsir", "compare"], required=True
    )
    p.add_argument("--gpu", type=int)
    a = p.parse_args()
    names = json.loads((a.root / "data/fixed_views.json").read_text())["names"]
    out = a.root / "import_gate"
    if a.backend == "compare":
        rows = []
        for name in names:
            paths = [
                out / backend / (Path(name).stem + ".npz")
                for backend in ["source", "skyfall", "gsir"]
            ]
            if not all(p.exists() for p in paths):
                raise RuntimeError("Missing GPU render: gate remains pending")
            values = [np.load(p) for p in paths]
            source, skyfall, gsir = [v["rgb"] for v in values]

            def psnr(x, y):
                return float(-10 * np.log10(max(float(np.mean((x - y) ** 2)), 1e-16)))

            rows.append(
                {
                    "name": name,
                    "source_to_fused_skyfall_PSNR": psnr(source, skyfall),
                    "fused_skyfall_to_gsir_PSNR": psnr(skyfall, gsir),
                    "same_renderer_alpha_max_error": float(
                        np.max(abs(values[0]["alpha"] - values[1]["alpha"]))
                    ),
                    "same_renderer_depth_max_error": float(
                        np.max(abs(values[0]["depth"] - values[1]["depth"]))
                    ),
                }
            )
        passed = all(
            r["source_to_fused_skyfall_PSNR"] >= 35
            and r["fused_skyfall_to_gsir_PSNR"] >= 35
            for r in rows
        )
        dump(
            a.root / "audit/import_gate.json",
            {
                "passed": passed,
                "minimum_PSNR_db": 35,
                "rows": rows,
                "note": "Depth/alpha differences compared only within Skyfall; cross-backend RGB measures full adapter including pixel filtering. No Gaussian/camera parameter fitting.",
            },
        )
        print(json.dumps(rows, indent=2))
        return
    if a.gpu is None:
        p.error("Rendering requires explicit --gpu")
    gpu_before = ensure_idle(a.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    sys.path.insert(0, str(REPO / "third_party/GS-IR" if a.backend == "gsir" else REPO))
    import torch
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    from utils.graphics_utils import getProjectionMatrix
    from PIL import Image

    dest = out / a.backend
    dest.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    gaussians = (
        GaussianModel(1) if a.backend == "gsir" else GaussianModel(1, False, 4, 32)
    )
    model = {
        "source": "G0_source_unfused.ply",
        "skyfall": "G0_skyfall.ply",
        "gsir": "G0_gsir_uncalibrated.ply",
    }[a.backend]
    if a.backend == "gsir":
        gaussians.load_ply(str(a.root / "geometry" / model))
    else:
        for key, value in read_skyfall_arrays(a.root / "geometry" / model).items():
            tensor = torch.tensor(value, dtype=torch.float32, device="cuda")
            setattr(
                gaussians,
                key,
                (
                    tensor
                    if key == "filter_3D"
                    else torch.nn.Parameter(tensor, requires_grad=False)
                ),
            )
    gaussians.active_sh_degree = 1
    for value in vars(gaussians).values():
        if isinstance(value, torch.nn.Parameter):
            value.requires_grad_(False)
    frames = {
        Path(f["file_path"]).name: f
        for f in json.loads((a.root / "data/transforms_validation.json").read_text())[
            "frames"
        ]
    }
    pipe = SimpleNamespace(
        convert_SHs_python=True, compute_cov3D_python=False, debug=False
    )
    for name in names:
        f = frames[name]
        c2w = np.array(f["transform_matrix"])
        view = torch.tensor(np.linalg.inv(c2w).T, dtype=torch.float32, device="cuda")
        fovx = 2 * math.atan(f["w"] / (2 * f["fl_x"]))
        fovy = 2 * math.atan(f["h"] / (2 * f["fl_y"]))
        offsets = (
            {}
            if a.backend == "gsir"
            else {
                "cx": (f["cx"] - f["w"] / 2) / f["w"] * 2,
                "cy": (f["cy"] - f["h"] / 2) / f["h"] * 2,
            }
        )
        projection = getProjectionMatrix(
            znear=0.01, zfar=500.0, fovX=fovx, fovY=fovy, **offsets
        ).T.cuda()
        if a.backend == "gsir" and (
            abs(f["cx"] - f["w"] / 2) > 1e-5 or abs(f["cy"] - f["h"] / 2) > 1e-5
        ):
            raise ValueError("GS-IR backend currently requires centred principal point")
        cam = SimpleNamespace(
            image_width=f["w"],
            image_height=f["h"],
            FoVx=fovx,
            FoVy=fovy,
            world_view_transform=view,
            full_proj_transform=view @ projection,
            camera_center=torch.tensor(c2w[:3, 3], dtype=torch.float32, device="cuda"),
        )
        with torch.inference_mode():
            result = render(
                cam,
                gaussians,
                pipe,
                torch.zeros(3, device="cuda"),
                **(
                    {"inference": True, "derive_normal": True}
                    if a.backend == "gsir"
                    else {"kernel_size": 0.1, "testing": True}
                )
            )
        rgb = result["render"].permute(1, 2, 0).cpu().numpy()
        depth = (
            result["depth_map" if a.backend == "gsir" else "render_depth"].cpu().numpy()
        )
        alpha = (
            result["opacity_map" if a.backend == "gsir" else "render_alpha"]
            .cpu()
            .numpy()
        )
        if not all(np.isfinite(x).all() for x in [rgb, depth, alpha]):
            raise ValueError("Nonfinite render")
        np.savez_compressed(
            dest / (Path(name).stem + ".npz"), rgb=rgb, depth=depth, alpha=alpha
        )
        Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(
            dest / (Path(name).stem + ".png")
        )
    torch.cuda.synchronize()
    dump(
        dest / "resources.json",
        {
            "backend": a.backend,
            "gpu_before": gpu_before,
            "wall_seconds": time.monotonic() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "training_started": False,
        },
    )


if __name__ == "__main__":
    main()
