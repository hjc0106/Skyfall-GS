"""Per-view mountain relighting wrapper; explicit prompts, padding, seeds and GPU gate."""

import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def pad_for_flux(image):
    image = image.convert("RGB")
    w, h = image.size
    pw = (-w) % 16
    ph = (-h) % 16
    return Image.fromarray(
        np.pad(np.array(image), ((0, ph), (0, pw), (0, 0)), mode="reflect")
    ), [pw, ph]


def unpad_flux(image, original_size):
    w, h = original_size
    expected = (w + (-w) % 16, h + (-h) % 16)
    if image.size != expected:
        raise ValueError(
            f"Decoded size mismatch: {image.size} != {expected}; refusing silent rescale"
        )
    return image.crop((0, 0, w, h))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def ensure_idle(gpu):
    output = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    i, mem, util = [int(x.strip()) for x in output.split(",")]
    if mem > 1024 or util > 5:
        raise RuntimeError(
            f"GPU {gpu} is in use ({mem} MiB, {util}%); experiment not started"
        )
    return {"gpu_index": i, "memory_used_MiB": mem, "utilization_percent": util}


def jobs_for(root):
    config = json.loads((root / "source_snapshot/plan.json").read_text())
    fixed = json.loads((root / "data/fixed_views.json").read_text())["names"]
    frames = {
        Path(f["file_path"]).name: f
        for f in json.loads((root / "data/transforms_validation.json").read_text())[
            "frames"
        ]
    }
    light = json.loads((root / "illumination.json").read_text())["profiles"]
    jobs = []
    source = "An aerial photograph of a high alpine rocky canyon with the original terrain, rock formations, gullies, snow patches, vegetation and pools, under its original captured lighting."
    styles = {
        "afternoon": "clear neutral afternoon daylight, sunlight and physically plausible terrain shading",
        "evening": "warm low-angle evening light, long terrain shadows and dim cool ambient skylight",
        "moonlit_night": "a dim moonlit night, faint cool moonlight and very dark shaded terrain, no sunlight",
    }
    for name in fixed:
        frame = frames[name]
        for profile, l in light.items():
            direction = np.array(frame["transform_matrix"])[:3, :3].T @ np.array(
                l["toward_light_local"]
            )
            horizontal = "camera-right" if direction[0] >= 0 else "camera-left"
            vertical = (
                "below the camera optical axis"
                if direction[1] >= 0
                else "above the camera optical axis"
            )
            depth = (
                "in front of the camera" if direction[2] >= 0 else "behind the camera"
            )
            target = f"The exact same aerial photograph of this high alpine rocky canyon, relit with {styles[profile]}. The world-fixed light source is toward {horizontal}, {vertical}, and {depth}. Preserve every rock, gully, snow patch, pool and vegetation patch in exactly the same location and shape. Change illumination and shadows only. Do not add a sky, stars, lamps, buildings, people, objects or new snow. Preserve the camera and composition."
            seed = (
                int.from_bytes(
                    hashlib.sha256((name + ":" + profile + ":0").encode()).digest()[:4],
                    "little",
                )
                % 2147483647
            )
            for n_max in config["generative_track"]["n_max_validation_candidates"]:
                jobs.append(
                    {
                        "image": name,
                        "role": "validation",
                        "profile": profile,
                        "seed": seed,
                        "source_prompt": source,
                        "target_prompt": target,
                        "light_direction_camera": direction.tolist(),
                        "T_steps": 28,
                        "n_avg": 1,
                        "src_guidance_scale": 1.5,
                        "tar_guidance_scale": 5.5,
                        "n_min": 0,
                        "n_max": n_max,
                        "output": f"{profile}/nmax_{n_max}/{Path(name).stem}.png",
                    }
                )
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("/datacc05/hongjiacheng/flux"))
    p.add_argument("--execute", action="store_true")
    p.add_argument("--gpu", type=int)
    p.add_argument(
        "--profile",
        choices=["afternoon", "evening", "moonlit_night"],
        default="afternoon",
    )
    p.add_argument("--n-max", type=int, choices=[8, 12, 16], default=8)
    a = p.parse_args()
    out = a.root / "generative_preview"
    out.mkdir(exist_ok=True)
    jobs = jobs_for(a.root)
    if not a.execute:
        dump(
            out / "planned_jobs.json",
            {
                "state": "planned_not_edited",
                "count": len(jobs),
                "weights": str(a.weights),
                "pixel_handling": "Reflect-pad right/bottom to multiples of16; unpad after decode. No resizing or camera crop.",
                "outputs": "uncalibrated LDR; no additional physical EV",
                "jobs": jobs,
            },
        )
        print(
            f"{len(jobs)} jobs planned: 6 validation x3 profiles x3 fixed n_max; no GPU execution"
        )
        return
    if a.gpu is None:
        p.error("--execute requires explicit --gpu")
    snapshot = ensure_idle(a.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    import torch
    from diffusers import FluxPipeline

    sys.path.insert(0, str(REPO / "submodules/FlowEdit"))
    from FlowEdit_utils import FlowEditFLUX

    selected = [j for j in jobs if j["profile"] == a.profile and j["n_max"] == a.n_max]
    if any((out / j["output"]).exists() for j in selected):
        raise FileExistsError("Refusing to overwrite edited images")
    torch.cuda.reset_peak_memory_stats()
    load_start = time.monotonic()
    pipe = FluxPipeline.from_pretrained(
        str(a.weights), torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    pipe.vae.enable_tiling()
    load_seconds = time.monotonic() - load_start
    records = []
    for job in selected:
        torch.manual_seed(job["seed"])
        torch.cuda.manual_seed_all(job["seed"])
        im = Image.open(a.root / "data/images" / job["image"]).convert("RGB")
        w, h = im.size
        padded, padding = pad_for_flux(im)
        torch.cuda.synchronize()
        t = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pixels = pipe.image_processor.preprocess(padded).to(
                "cuda", dtype=torch.bfloat16
            )
            latent = pipe.vae.encode(pixels).latent_dist.mode()
            latent = (
                latent - pipe.vae.config.shift_factor
            ) * pipe.vae.config.scaling_factor
            result = FlowEditFLUX(
                pipe,
                pipe.scheduler,
                latent,
                job["source_prompt"],
                job["target_prompt"],
                "",
                T_steps=job["T_steps"],
                n_avg=job["n_avg"],
                src_guidance_scale=job["src_guidance_scale"],
                tar_guidance_scale=job["tar_guidance_scale"],
                n_min=job["n_min"],
                n_max=job["n_max"],
            )
            pixels = pipe.vae.decode(
                result / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor,
                return_dict=False,
            )[0]
            edited = pipe.image_processor.postprocess(pixels)[0]
        edited = unpad_flux(edited, (w, h))
        path = out / job["output"]
        path.parent.mkdir(parents=True, exist_ok=True)
        edited.save(path)
        torch.cuda.synchronize()
        record = dict(
            job,
            seconds=time.monotonic() - t,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            padding_right_bottom=padding,
        )
        records.append(record)
        dump(
            out / f"{a.profile}_nmax{a.n_max}_resources.json",
            {
                "gpu_before": snapshot,
                "load_seconds": load_seconds,
                "records": records,
                "training_targets_generated": False,
            },
        )
        print(job["image"], record["seconds"], flush=True)


if __name__ == "__main__":
    main()
