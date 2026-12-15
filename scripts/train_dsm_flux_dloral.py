#!/usr/bin/env python3
"""DSM Stage1 C -> original FLUX.1-dev FlowEdit curriculum -> DLoRAL 2x/4x native fitting.

Paths and Python environments come exclusively from the JSON config. --plan-only
prints real commands without probing GPUs, loading models or writing artifacts.
Generation uses the existing geometry/Qwen/DLoRAL algorithms and resumable journals.
sr_only continues a saved native GS using explicit historical camera manifests.
"""
from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULTS = {
    "source_path": None, "output_dir": None, "dsm_prior": None,
    "coordinate_report": None, "base_checkpoint": None, "base_iterations": 30000,
    "python": None, "vlm_python": None, "dloral_python": None,
    "flux_model_path": None, "vlm_model_path": None, "dloral_root": None,
    "dloral_sd_path": None, "dloral_ckpt": None, "dloral_spynet": None,
    "moge_model_path": None,
    "max_zoom": 4, "curriculum_source": None,
    "curriculum_only": False, "curriculum_episode_offset": 0,
    "sr_only": False, "sr_camera_manifests": [],
    "gpu_indices": [0], "lock_dir": None,
    "idle_seconds": 60, "poll_seconds": 10, "min_free_mib": 40000,
    "max_utilization": 5, "port_base": 16540,
    "elevations": [85, 75, 65, 55, 45], "radii": [300, 275, 275, 250, 250],
    "grid_size": 3, "grid_width": 512, "grid_height": 512,
    "cameras_per_target": 6, "samples_per_pose": 2, "raster": 1024, "fov": 60,
    "idu_steps_per_episode": 10000,
    "curriculum_images_per_shard": 18, "sr_views_per_shard": 6,
    "dsm_geometry": {
        "enabled": False, "depth_weight": .05, "coverage_weight": .05,
        "guard_weight": .005, "stage2_scale": .2, "warmup": 500,
        "depth_huber": 1.0, "alpha_min": .95, "guard_clearance": 3.0,
        "guard_sigma": 2.0, "guard_sample": 65536, "min_confidence": .5,
        "min_normal_z": .7, "max_height_jump": 2.0, "min_view_cos": .2,
        "border": 1, "cache_dir": None, "init_mode": "surface_coverage",
        "max_init_points": 65536,
    },
    "sampler": {
        "n_min": 4, "n_max": 10, "n_max_end": None, "steps": 28, "n_avg": 1,
        "src_guidance": 1.5, "tar_guidance": 5.5,
        "seed_policy": "sample index; reset per image, independent of shard scheduling",
        "original_upstream_prompts": True,
    },
    "sr": {"2": {"steps": 10800, "densify_until": None}, "4": {"steps": 43200, "densify_until": None}},
}

def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)

def merge_config(defaults: dict, overrides: dict, prefix: str = "") -> dict:
    if not isinstance(overrides, dict):
        raise ValueError(f"{prefix or 'config'} must be a JSON object")
    result = copy.deepcopy(defaults)
    for key, value in overrides.items():
        if key not in defaults:
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
        result[key] = (merge_config(defaults[key], value, prefix + key + ".")
                       if isinstance(defaults[key], dict) else value)
    return result


GEOMETRY_OPTIONS = {
    "depth_weight": "lambda_dsm_depth", "coverage_weight": "lambda_dsm_coverage",
    "guard_weight": "lambda_dsm_guard", "stage2_scale": "dsm_geometry_stage2_scale",
    "warmup": "dsm_geometry_warmup", "depth_huber": "dsm_depth_huber",
    "alpha_min": "dsm_depth_alpha_min", "guard_clearance": "dsm_guard_clearance",
    "guard_sigma": "dsm_guard_sigma", "guard_sample": "dsm_guard_sample",
    "min_confidence": "dsm_target_min_confidence", "min_normal_z": "dsm_target_min_normal_z",
    "max_height_jump": "dsm_target_max_height_jump", "min_view_cos": "dsm_target_min_view_cos",
    "border": "dsm_target_border",
}


def resolve_geometry(protocol: dict, config_path: Path) -> None:
    geometry = protocol["dsm_geometry"]
    if type(geometry["enabled"]) is not bool:
        raise ValueError("dsm_geometry.enabled must be a boolean")
    for key in GEOMETRY_OPTIONS:
        value = geometry[key]
        if key in ("warmup", "guard_sample", "border"):
            minimum = 1 if key == "guard_sample" else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"dsm_geometry.{key} must be an integer >= {minimum}")
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"dsm_geometry.{key} must be finite numeric")
        elif key in ("alpha_min", "min_confidence", "min_normal_z", "min_view_cos"):
            if not 0 <= value <= 1 or (key == "alpha_min" and value == 0):
                raise ValueError(f"dsm_geometry.{key} is outside its allowed unit interval")
        elif value < 0 or (key not in ("guard_clearance", "guard_sigma") and value == 0):
            raise ValueError(f"dsm_geometry.{key} must be positive (clearance/sigma may be zero)")
    if type(geometry["max_init_points"]) is not int or geometry["max_init_points"] <= 0:
        raise ValueError("dsm_geometry.max_init_points must be a positive integer")
    if geometry["init_mode"] not in ("surface_coverage", "replace_budgeted"):
        raise ValueError("dsm_geometry.init_mode must be surface_coverage or replace_budgeted")
    cache = geometry["cache_dir"]
    if cache is None:
        if not geometry["enabled"]:
            return
        cache = str(Path(protocol["output_dir"]) / "dsm_geometry_targets")
    if not isinstance(cache, str) or not cache.strip():
        raise ValueError("dsm_geometry.cache_dir must be a nonempty path or null")
    cache = (config_path.parent / Path(os.path.expandvars(cache)).expanduser()).resolve()
    if cache.exists() and not cache.is_dir():
        raise ValueError("dsm_geometry.cache_dir must be a directory")
    for protected in (REPO_ROOT, Path(protocol["source_path"])):
        protected = protected.resolve()
        if cache == protected or protected in cache.parents or cache in protected.parents:
            raise ValueError("dsm_geometry.cache_dir must be private, outside the checkout and dataset")
    geometry["cache_dir"] = str(cache)


def geometry_arguments(protocol: dict, *, fresh_base: bool = False) -> list[str]:
    geometry = protocol.get("dsm_geometry", {})
    if not geometry.get("enabled", False):
        return []
    arguments = ["--dsm_geometry", "--no_dsm_surface", "--dsm_depth_cache", geometry["cache_dir"]]
    if not fresh_base:
        arguments += ["--dsm_prior", protocol["dsm_prior"]]
    for key, option in GEOMETRY_OPTIONS.items():
        arguments += ["--" + option, str(geometry[key])]
    if fresh_base:
        arguments += ["--dsm_init_mode", geometry["init_mode"],
                      "--dsm_max_init_points", str(geometry["max_init_points"])]
    return arguments


def geometry_recipe(protocol: dict) -> dict:
    geometry = protocol.get("dsm_geometry", {})
    if not geometry.get("enabled", False):
        return {"enabled": False}
    return {key: value for key, value in geometry.items() if key != "cache_dir"}


def geometry_outputs(protocol: dict, checkpoint: Path, outputs: list[str]) -> list[str]:
    if protocol.get("dsm_geometry", {}).get("enabled", False):
        return outputs + [str(checkpoint.parent / "dsm_geometry_summary.json")]
    return outputs


def validate_geometry_summary(protocol: dict, checkpoint: Path, *, stage2: bool | None,
                              start_iteration: int | None = None, check_cache: bool = True) -> dict | None:
    """Require evidence from actual optimizer updates, not a requested flag."""
    if not protocol.get("dsm_geometry", {}).get("enabled", False):
        return None
    path = checkpoint.parent / "dsm_geometry_summary.json"
    receipt = load(path)

    def require(condition, detail):
        if not condition:
            raise ValueError(f"Invalid DSM geometry summary {path}: {detail}")

    require(isinstance(receipt, dict), "must be an object")
    require(type(receipt.get("schema_version")) is int and receipt["schema_version"] == 1
            and receipt.get("enabled") is True
            and receipt.get("scope") == "since_process_start", "missing actual enabled receipt")
    require(type(receipt.get("stage2")) is bool
            and (stage2 is None or receipt["stage2"] == stage2), "stage2 mismatch")
    prior = receipt.get("prior", {})
    require(isinstance(prior, dict) and prior.get("path") == protocol["dsm_prior"]
            and prior.get("sha256") == digest(Path(protocol["dsm_prior"])), "prior identity mismatch")
    expected_config = {option: protocol["dsm_geometry"][key] for key, option in GEOMETRY_OPTIONS.items()}
    config = receipt.get("config")
    require(config == expected_config and all(type(config[key]) in (int, float)
            and math.isfinite(config[key]) for key in expected_config), "geometry configuration mismatch")
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                          allow_nan=False).encode()).hexdigest()
    require(receipt.get("config_sha256") == config_sha, "configuration digest mismatch")
    cache = receipt.get("cache", {})
    require(isinstance(cache, dict) and (not check_cache
            or cache.get("directory") == protocol["dsm_geometry"]["cache_dir"]),
            "private shared cache mismatch")
    end_iteration = (protocol["base_iterations"]
                     if checkpoint.resolve() == Path(protocol["base_checkpoint"]).resolve()
                     else int(checkpoint.stem.removeprefix("chkpnt")))
    first, last = receipt.get("iteration_start"), receipt.get("iteration_end")
    steps, updates = receipt.get("steps"), receipt.get("optimizer_steps")
    require(type(first) is int and type(last) is int and 0 < first <= last
            and last == end_iteration, "observed iteration range mismatch")
    require(type(steps) is int and steps == last - first + 1
            and type(updates) is int and updates == steps - 1 and updates > 0,
            "actual optimizer steps mismatch")
    require(start_iteration is None or first == start_iteration + 1, "start iteration mismatch")
    for key, maximum in (("supported_steps", steps), ("supported_optimizer_steps", updates)):
        support = receipt.get(key, {})
        require(isinstance(support, dict) and all(
            type(support.get(term)) is int and 0 < support[term] <= maximum
            for term in ("depth", "coverage", "guard")), f"missing actual {key}")
    require(all(receipt["supported_optimizer_steps"][term] <= receipt["supported_steps"][term]
                for term in ("depth", "coverage", "guard")), "optimizer support exceeds observed support")
    require(receipt.get("target_algorithm") == "dsm-camera-z-triangles-v1", "target algorithm mismatch")
    for key in ("loss_sums", "loss_means", "optimizer_loss_sums"):
        statistics = receipt.get(key, {})
        require(isinstance(statistics, dict) and all(
            type(statistics.get(term)) in (int, float)
            and math.isfinite(statistics[term]) and statistics[term] >= 0
            for term in ("depth", "coverage", "guard")), f"missing finite {key}")
    return {"path": str(path), "sha256": digest(path), "summary": receipt}


def require_geometry_record(actual: dict | None, recorded, context: str) -> None:
    if actual is not None and actual != recorded:
        raise ValueError(f"DSM geometry receipt changed or missing in {context}")

def gpu_command(protocol: dict, script: str, *argv) -> list[str]:
    return [protocol["python"], "-u", str(REPO_ROOT / script), *map(str, argv)]

def resolve_config(args) -> dict:
    config_path = args.config.expanduser().resolve()
    configured = load(config_path)
    protocol = merge_config(DEFAULTS, configured)
    for key in ("source_path", "output_dir", "base_checkpoint"):
        override = getattr(args, key)
        if override is not None:
            protocol[key] = os.path.abspath(os.path.expanduser(override))
    if args.gpu_indices is not None:
        protocol["gpu_indices"] = [int(value) for value in args.gpu_indices.split(",")]
    for key in ("curriculum_only", "sr_only"):
        if type(protocol[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if protocol["sr_only"]:
        if protocol["curriculum_only"] or protocol["curriculum_source"] is not None:
            raise ValueError("sr_only is mutually exclusive with curriculum_only and curriculum_source")
        if protocol["base_checkpoint"] is None or "base_iterations" not in configured:
            raise ValueError("sr_only requires an explicit base_checkpoint and base_iterations")
        if protocol["curriculum_episode_offset"] != 0:
            raise ValueError("sr_only requires curriculum_episode_offset=0")
    camera_paths = protocol["sr_camera_manifests"]
    if not isinstance(camera_paths, list) or any(not isinstance(p, str) or not p.strip() for p in camera_paths):
        raise ValueError("sr_camera_manifests must be a list of nonempty paths")
    if bool(camera_paths) != protocol["sr_only"]:
        raise ValueError("sr_only requires sr_camera_manifests; camera manifests are only valid in sr_only mode")
    protocol["sr_camera_manifests"] = [
        str((config_path.parent / Path(os.path.expandvars(p)).expanduser()).resolve()) for p in camera_paths
    ]
    offset = protocol["curriculum_episode_offset"]
    if type(offset) is not int or offset < 0:
        raise ValueError("curriculum_episode_offset must be a nonnegative integer")
    if offset > 0:
        if protocol["curriculum_source"] is not None:
            raise ValueError("curriculum_source only supports a complete course with curriculum_episode_offset=0")
        if protocol["base_checkpoint"] is None:
            raise ValueError("curriculum_episode_offset > 0 requires an explicit base_checkpoint")
    protocol["python"] = protocol["python"] or sys.executable
    path_keys = ("source_path", "output_dir", "base_checkpoint", "dsm_prior", "coordinate_report",
                 "flux_model_path", "vlm_model_path", "dloral_root", "dloral_sd_path",
                 "dloral_ckpt", "dloral_spynet", "lock_dir", "moge_model_path", "curriculum_source")
    sr_paths = ("vlm_model_path", "dloral_root", "dloral_sd_path", "dloral_ckpt", "dloral_spynet")
    for key in path_keys:
        value = protocol[key]
        if value is None and key in ("base_checkpoint", "coordinate_report", "moge_model_path", "curriculum_source"):
            continue
        if value is None and protocol["curriculum_only"] and key in sr_paths:
            continue
        if value is None and protocol["sr_only"] and key == "flux_model_path":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Set a nonempty {key} in {config_path}")
        path = Path(os.path.expandvars(value)).expanduser()
        protocol[key] = str((path if path.is_absolute() else config_path.parent / path).resolve())
    for key in ("python", "vlm_python", "dloral_python"):
        value = protocol[key]
        if value is None and protocol["curriculum_only"] and key != "python":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Set {key}; generation uses isolated model environments")
        expanded = os.path.expandvars(os.path.expanduser(value))
        found = shutil.which(expanded) if Path(expanded).name == expanded else None
        protocol[key] = found or os.path.abspath(config_path.parent / expanded)
    for key in ("base_iterations", "grid_size", "cameras_per_target", "samples_per_pose", "raster",
                "idu_steps_per_episode", "curriculum_images_per_shard", "sr_views_per_shard"):
        if type(protocol[key]) is not int or protocol[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(protocol["max_zoom"]) is not int or protocol["max_zoom"] not in (2, 4):
        raise ValueError("max_zoom must be 2 or 4")
    if protocol["raster"] % 4:
        raise ValueError("raster must be divisible by four for the progressive pyramid")
    elevations, radii = protocol["elevations"], protocol["radii"]
    if (not isinstance(elevations, list) or not isinstance(radii, list) or not elevations
            or len(elevations) != len(radii)):
        raise ValueError("elevations and radii must be nonempty equal-length lists")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in elevations + radii):
        raise ValueError("Camera courses must contain finite numbers")
    if any(not 0 < x < 90 for x in elevations) or any(x <= 0 for x in radii):
        raise ValueError("Elevations must be in (0,90) and radii positive")
    if any(current >= previous for previous, current in zip(elevations, elevations[1:])):
        raise ValueError("Course elevations must be strictly descending")
    if not 0 < protocol["fov"] < 180:
        raise ValueError("fov must be in (0,180)")
    if type(protocol["port_base"]) is not int or not 1 < protocol["port_base"] < 65532 - len(elevations):
        raise ValueError("port_base must leave room for every fitting stage")
    indices = protocol["gpu_indices"]
    if (not isinstance(indices, list) or not indices or len(indices) != len(set(indices))
            or any(type(i) is not int or i < 0 for i in indices)):
        raise ValueError("gpu_indices must explicitly select distinct nonnegative physical GPUs")
    for zoom in ("2", "4"):
        steps = protocol["sr"][zoom]["steps"]
        if type(steps) is not int or steps <= 0:
            raise ValueError(f"sr.{zoom}.steps must be a positive integer")
        until = protocol["sr"][zoom].get("densify_until")
        if until is not None and (type(until) is not int or not 0 <= until < steps):
            raise ValueError(f"sr.{zoom}.densify_until must be an integer within the SR episode")
    root, dataset = Path(protocol["output_dir"]), Path(protocol["source_path"])
    if root == REPO_ROOT or root == dataset or dataset in root.parents or root in dataset.parents:
        raise ValueError("output_dir must be separate from the source checkout and dataset")
    resolve_geometry(protocol, config_path)
    protocol.update(repo_root=str(REPO_ROOT), gs_backend="skyfall_native", curriculum_teacher="flowedit",
                    prior_curriculum_manifests=[], config_path=str(config_path),
                    reuse_verified_stage1=protocol["base_checkpoint"] is not None)
    if protocol["base_checkpoint"] is None:
        protocol["base_checkpoint"] = str(root / "stage1_dsm" / f"chkpnt{protocol['base_iterations']}.pth")
    if protocol["sr_only"]:
        protocol["sr_camera_manifest_identities"] = validate_sr_camera_manifests(protocol)
        images = sum(item["view_count"] for item in protocol["sr_camera_manifest_identities"])
    else:
        images = len(elevations) * protocol["grid_size"] ** 2 * protocol["cameras_per_target"] * protocol["samples_per_pose"]
    protocol.update(curriculum_image_count=0 if protocol["sr_only"] else images,
                    sr_view_count=images,
                    sr_teacher_counts={str(z): images*z*z for z in zoom_levels(protocol)}, run=root.name)
    if protocol["curriculum_source"] is not None:
        reuse = validate_curriculum_source(protocol)
        if protocol["reuse_verified_stage1"] and protocol["base_checkpoint"] != reuse["base_checkpoint"]:
            raise ValueError("base_checkpoint conflicts with curriculum_source G0")
        protocol.update(curriculum_reuse=reuse, base_checkpoint=reuse["base_checkpoint"],
                        reuse_verified_stage1=True)
    return protocol


def zoom_levels(protocol: dict) -> tuple[int, ...]:
    if protocol.get("curriculum_only", False):
        return ()
    return (2,) if protocol["max_zoom"] == 2 else (2, 4)


def base_command(protocol: dict) -> list[str]:
    # Keep the historical Stage1 recipe unchanged unless geometry is enabled.
    profile = load(REPO_ROOT / "configs/stage1_dsm.json")
    arguments = profile["arguments"]
    if protocol.get("dsm_geometry", {}).get("enabled", False):
        # These switches are mutually exclusive in the native parser.
        arguments = [value for value in arguments if value not in ("--dsm_surface", "--no_dsm_surface")]
    steps = protocol["base_iterations"]
    return gpu_command(protocol, "train.py", "-s", protocol["source_path"],
        "-m", Path(protocol["base_checkpoint"]).parent, "--port", protocol["port_base"] - 1,
        *arguments, "--dsm_prior", protocol["dsm_prior"], "--seed", 0, "--dsm_seed", 0,
        "--iterations", steps, "--position_lr_max_steps", steps,
        "--checkpoint_iterations", steps, "--save_iterations", steps, "--test_iterations", steps,
        "--data_device", "cpu", *geometry_arguments(protocol, fresh_base=True))


def episode_directory(protocol: dict, index: int) -> Path:
    episode = protocol["curriculum_episode_offset"] + index
    return Path(protocol["output_dir"]) / "curriculum" / f"e{episode:02d}_{protocol['elevations'][index]:02g}"

def native_command(protocol: dict, index: int, checkpoint: Path, manifest: Path) -> list[str]:
    sampler = protocol["sampler"]
    return gpu_command(protocol, "train.py", "-s", protocol["source_path"],
        "-m", episode_directory(protocol, index) / "gs", "--eval",
        "--port", protocol["port_base"] + index, "--start_checkpoint", checkpoint,
        "--rasterizer_backend", "diff_gauss", "--native_density_mode", "baseline",
        "--iterative_datasets_update",
        "--kernel_size", "0.1", "--resolution", "1", "--sh_degree", "1",
        "--appearance_enabled", "--lambda_dssim", "0.2", "--lambda_depth", "0",
        "--lambda_opacity", "0", "--opacity_reset_interval", "10000000",
        "--idu_opacity_reset_interval", "5000", "--densify_grad_threshold", "0.0002",
        "--datasets_type", "jax_v1", "--idu_num_cams", protocol["cameras_per_target"],
        "--idu_grid_size", protocol["grid_size"], "--idu_grid_width", protocol["grid_width"],
        "--idu_grid_height", protocol["grid_height"], "--idu_episode_iterations", protocol["idu_steps_per_episode"],
        "--idu_opacity_cooling_iterations", "500", "--lambda_pseudo_depth", "0.5",
        "--depth_loss_mode", "finite_positive",
        "--sample_pseudo_interval", "10", "--idu_densify_until_iter", min(9000, protocol["idu_steps_per_episode"] - 1),
        "--idu_train_ratio", "0.75", "--idu_render_size", protocol["raster"], "--idu_seed", "0",
        "--idu_refine_backend", "flowedit", "--idu_supervision_manifest", manifest,
        "--idu_episode_count", "1", "--idu_num_samples_per_view", protocol["samples_per_pose"],
        "--idu_flow_edit_n_min", sampler["n_min"], "--idu_flow_edit_n_max", sampler["n_max"],
        "--idu_flow_edit_n_max_end", -1 if sampler["n_max_end"] is None else sampler["n_max_end"],
        "--flux_model_path", protocol["flux_model_path"], "--data_device", "cpu",
        *geometry_arguments(protocol))

def native_sr_command(protocol: dict, level: int, checkpoint: Path, supervision: Path) -> list[str]:
    """Continue the ordinary Skyfall model with the unchanged native IDU objective."""
    settings = protocol["sr"][str(2 ** level)]
    return gpu_command(protocol, "train.py", "-s", protocol["source_path"],
        "-m", Path(protocol["output_dir"]) / f"sr{2 ** level}_train", "--eval",
        "--port", protocol["port_base"] + len(protocol["elevations"]) + level,
        "--start_checkpoint", checkpoint, "--rasterizer_backend", "diff_gauss",
        "--native_density_mode", "baseline", "--iterative_datasets_update",
        "--kernel_size", "0.1", "--resolution", "1", "--sh_degree", "1",
        "--appearance_enabled", "--lambda_dssim", "0.2", "--lambda_depth", "0",
        "--lambda_opacity", "0", "--lambda_pseudo_depth", "0.5",
        "--depth_loss_mode", "finite_positive",
        "--sample_pseudo_interval", "10", "--datasets_type", "jax_v1",
        "--opacity_reset_interval", "10000000", "--idu_opacity_reset_interval", "5000",
        "--idu_opacity_cooling_iterations", "500", "--densify_grad_threshold", "0.0002",
        "--idu_densify_until_iter", int(settings.get("densify_until") or min(9000, settings["steps"] - 1)),
        "--idu_train_ratio", "0.75", "--idu_seed", "0",
        "--idu_refine_backend", "dloral", "--idu_sr_supervision", supervision,
        "--idu_sr_producer_checkpoint", checkpoint,
        "--idu_sr_zoom", 2 ** level, "--idu_episode_count", "1",
        "--idu_episode_iterations", settings["steps"], "--data_device", "cpu",
        *geometry_arguments(protocol))

def teacher_jobs(protocol: dict, folder: Path, count: int) -> list[dict]:
    jobs = []
    for start in range(0, count, protocol["curriculum_images_per_shard"]):
        indices = list(range(start, min(count, start + protocol["curriculum_images_per_shard"])))
        result = folder / "shards" / f"{start:05d}.json"
        jobs.append({"id": f"images_{start:05d}", "command": gpu_command(protocol,
            "scripts/run_widefe_shard.py", "--protocol", Path(protocol["output_dir"]) / "protocol.json",
            "--prepared", folder / "flowedit_prepared.json", "--indices", ",".join(map(str, indices)),
            "--result-json", result), "expected_outputs": [str(result)] +
            [str(folder / "render_refine" / f"{i:05d}.png") for i in indices]})
    return jobs


def validate_curriculum_source(protocol: dict) -> dict:
    """Read, never copy or update, a complete native FlowEdit curriculum."""
    from PIL import Image

    source = Path(protocol["curriculum_source"]).resolve()
    root = Path(protocol["output_dir"]).resolve()
    if root == source or root in source.parents or source in root.parents:
        raise ValueError("curriculum_source and output_dir must be disjoint")
    prior = load(source / "protocol.json")
    status = load(source / "run_status.json")
    if geometry_recipe(prior) != geometry_recipe(protocol):
        raise ValueError("Incompatible curriculum_source dsm_geometry recipe")
    compatible = ("source_path", "dsm_prior", "base_iterations", "flux_model_path", "sampler",
                  "elevations", "radii", "grid_size", "grid_width", "grid_height",
                  "cameras_per_target", "samples_per_pose", "raster", "fov",
                  "idu_steps_per_episode", "gs_backend", "curriculum_teacher",
                  "curriculum_episode_offset", "prior_curriculum_manifests")
    for key in compatible:
        if key not in prior or prior[key] != protocol[key]:
            raise ValueError(f"Incompatible curriculum_source {key}")
    if (Path(prior["output_dir"]).resolve() != source
            or prior["gs_backend"] != "skyfall_native"
            or prior["curriculum_teacher"] != "flowedit"
            or prior["curriculum_episode_offset"] != 0 or prior["prior_curriculum_manifests"]):
        raise ValueError("curriculum_source must contain the complete native FlowEdit course")

    def same_path(actual, expected):
        return isinstance(actual, str) and Path(actual).resolve() == Path(expected).resolve()

    def require(condition, message):
        if not condition:
            raise ValueError("Invalid curriculum_source: " + message)

    def verified_dispatch(stage, expected_command):
        dispatch = load(source / "monitors" / stage / "dispatch.json")
        jobs = dispatch.get("jobs", [])
        # Frozen checkouts may differ; the complete train.py argv must not.
        require(len(jobs) == 1 and jobs[0].get("status") == "completed",
                f"{stage} has no completed training receipt")
        command = jobs[0].get("command", [])
        require(len(command) >= 3 and Path(command[2]).name == "train.py"
                and command[3:] == expected_command[3:],
                f"{stage} does not use the native DSM/IDU recipe")

    base = Path(prior["base_checkpoint"]).resolve()
    checkpoint = base
    checkpoint_sha = digest(base)
    require(checkpoint_sha == prior.get("base_sha256"), "G0 checkpoint identity changed")
    if not prior["reuse_verified_stage1"]:
        require("stage1_base" in status.get("completed", []), "G0 training incomplete")
        verified_dispatch("stage1_base", base_command(prior))
    base_geometry = validate_geometry_summary(prior, base,
        stage2=None if prior["reuse_verified_stage1"] else False,
        start_iteration=None if prior["reuse_verified_stage1"] else 0, check_cache=False)
    require_geometry_record(base_geometry, status.get("dsm_geometry", {}).get("stage1_base"),
                            "curriculum_source G0")
    records = status.get("episodes", [])
    require(len(records) == len(protocol["elevations"])
            and {item.get("episode") for item in records} == set(range(len(records))),
            "missing or duplicate curriculum episodes")
    poses = protocol["grid_size"] ** 2 * protocol["cameras_per_target"]
    count = poses * protocol["samples_per_pose"]
    reused = []
    for index, (elevation, radius) in enumerate(zip(protocol["elevations"], protocol["radii"])):
        key = f"e{index:02d}_{elevation:02g}"
        folder = episode_directory(prior, index)
        manifest_path = folder / "flowedit_views.json"
        prepared = load(folder / "flowedit_prepared.json")
        manifest = load(manifest_path)
        course = load(folder / "flowedit_camera_course.json")
        record = next(item for item in records if item["episode"] == index)
        iteration = protocol["base_iterations"] + (index + 1) * protocol["idu_steps_per_episode"]
        final = folder / "gs" / f"chkpnt{iteration}.pth"
        coverage_path = folder / "gs/native_teacher_coverage.json"
        coverage = load(coverage_path)
        expected_ids = {f"idu_e{index:02d}_v{view:05d}_s{sample:02d}"
                        for view in range(poses) for sample in range(protocol["samples_per_pose"])}
        require(all(stage + key in status.get("completed", [])
                    for stage in ("prepare_", "flowedit_", "native_")), f"{key} incomplete phases")
        require(prepared.get("kind") == "flowedit_stage2_prepared"
                and prepared.get("teacher_backend") == "flowedit"
                and prepared.get("num_views") == poses
                and prepared.get("samples_per_view") == protocol["samples_per_pose"]
                and len(prepared.get("views", [])) == poses, f"{key} prepared cameras")
        for field, expected in {
            "teacher_backend": "flowedit", "episode_idx": index, "elevation": elevation,
            "radius": radius, "raster": protocol["raster"], "fov_degrees": protocol["fov"],
            "cameras_per_target": protocol["cameras_per_target"],
            "samples_per_pose": protocol["samples_per_pose"], "num_views": poses,
            "num_images": count, "sampler": protocol["sampler"],
            "flux_model_path": protocol["flux_model_path"], "checkpoint_sha256": checkpoint_sha,
        }.items():
            require(course.get(field) == expected, f"{key} camera course {field}")
        require(all(course.get("grid", {}).get(field) == protocol["grid_" + field]
                    for field in ("size", "width", "height")), f"{key} camera grid")
        require(same_path(course.get("checkpoint"), checkpoint), f"{key} camera producer")
        views = manifest.get("views", [])
        require(manifest.get("kind") == "skyfall_flowedit_views"
                and manifest.get("teacher_backend") == "flowedit"
                and manifest.get("episode_idx") == index
                and manifest.get("checkpoint_sha256") == checkpoint_sha
                and same_path(manifest.get("checkpoint"), checkpoint)
                and manifest.get("sampler") == protocol["sampler"]
                and manifest.get("teacher_model_path") == protocol["flux_model_path"]
                and manifest.get("elevation") == elevation and manifest.get("radius") == radius
                and len(views) == count and {view.get("id") for view in views} == expected_ids,
                f"{key} teacher manifest/producer")
        for flat, view in enumerate(views):
            pose, sample = divmod(flat, protocol["samples_per_pose"])
            prepared_view = prepared["views"][pose]
            image = folder / "render_refine" / f"{flat:05d}.png"
            input_image = Path(prepared_view["render_path"])
            require(prepared_view.get("index") == pose
                    and input_image.resolve() == (folder / "render" / f"view_{pose:05d}.png").resolve(),
                    f"{key} original GS render {pose}")
            require(view.get("id") == f"idu_e{index:02d}_v{pose:05d}_s{sample:02d}"
                    and view.get("camera") == prepared_view.get("camera")
                    and view.get("teacher_backend") == "flowedit"
                    and view.get("source_stage") == "stage2" and view.get("appearance_uid") == 6
                    and view.get("sample_seed") == sample
                    and same_path(view.get("image_path"), image)
                    and same_path(view.get("input_image_path"), input_image)
                    and view.get("image_sha256") == digest(image)
                    and view.get("input_sha256") == digest(input_image),
                    f"{key} teacher target identity {flat}")
            with Image.open(image) as raster:
                require(raster.size == (protocol["raster"], protocol["raster"]), f"{key} teacher raster")
                raster.verify()
        targets = coverage.get("targets", [])
        require(coverage.get("teacher_backend") == "flowedit"
                and coverage.get("gs_backend") == "skyfall_native"
                and coverage.get("coverage_complete") is True
                and coverage.get("target_count") == count and coverage.get("visited_target_count") == count
                and coverage.get("optimizer_updates") == protocol["idu_steps_per_episode"] - 1
                and coverage.get("start_iteration") == iteration - protocol["idu_steps_per_episode"]
                and coverage.get("end_iteration") == iteration
                and same_path(coverage.get("checkpoint"), final)
                and same_path(coverage.get("supervision_manifest"), manifest_path)
                and len(targets) == count and {item.get("sample_id") for item in targets} == expected_ids
                and all(item.get("optimizer_updates", 0) > 0 for item in targets),
                f"{key} target/update coverage")
        final_sha = digest(final)
        require(all(record.get(field) == expected for field, expected in {
            "elevation": elevation, "radius": radius, "teacher_backend": "flowedit",
            "unique_camera_poses": poses, "teacher_images": count,
            "loop_iterations": protocol["idu_steps_per_episode"],
            "optimizer_updates": protocol["idu_steps_per_episode"] - 1,
            "output_sha256": final_sha,
        }.items()) and same_path(record.get("input_checkpoint"), checkpoint)
            and same_path(record.get("output_checkpoint"), final)
            and same_path(record.get("teacher_manifest"), manifest_path)
            and same_path(record.get("coverage"), coverage_path), f"{key} checkpoint record")
        verified_dispatch("native_" + key, native_command(prior, index, checkpoint, manifest_path))
        geometry = validate_geometry_summary(prior, final, stage2=True,
            start_iteration=iteration - protocol["idu_steps_per_episode"])
        require_geometry_record(geometry, record.get("dsm_geometry"), f"curriculum_source {key}")
        require_geometry_record(geometry, status.get("dsm_geometry", {}).get("native_" + key),
                                f"curriculum_source {key} state")
        reused.append(dict(record, teacher_manifest_sha256=digest(manifest_path),
                           coverage_sha256=digest(coverage_path)))
        checkpoint, checkpoint_sha = final, final_sha
    return {"source": str(source), "base_checkpoint": str(base), "base_sha256": prior["base_sha256"],
            "episodes": reused, "final_checkpoint": str(checkpoint), "final_sha256": checkpoint_sha}


def validate_sr_camera_manifests(protocol: dict) -> list[dict]:
    """Validate camera/provenance inputs, not their historical curriculum training."""
    from refinement.flowedit_stage2 import load_flowedit_views_manifest

    paths = protocol["sr_camera_manifests"]
    if len(paths) != len(protocol["elevations"]) or len(set(paths)) != len(paths):
        raise ValueError("sr_camera_manifests needs one distinct source per configured elevation")
    poses = protocol["grid_size"] ** 2 * protocol["cameras_per_target"]
    samples = protocol["samples_per_pose"]
    root = Path(protocol["output_dir"])
    seen_ids, seen_episodes = set(), set()
    identities = []
    for path, elevation, radius in zip(paths, protocol["elevations"], protocol["radii"]):
        manifest_path = Path(path)
        if manifest_path == root or root in manifest_path.parents:
            raise ValueError("sr_camera_manifests must be read-only inputs outside output_dir")
        manifest = load_flowedit_views_manifest(path, expected_backend="flowedit")
        episode = manifest["episode_idx"]
        views = manifest["views"]
        if (episode in seen_episodes or manifest.get("elevation") != elevation
                or manifest.get("radius") != radius or len(views) != poses * samples):
            raise ValueError(f"Invalid sr_camera_manifests course/count: {path}")
        seen_episodes.add(episode)
        grouped = {}
        for view in views:
            view_id = view["id"]
            if view_id in seen_ids:
                raise ValueError(f"Duplicate sr_camera_manifests view id: {view_id}")
            seen_ids.add(view_id)
            prefix = f"idu_e{episode:02d}_v"
            pose_id, separator, sample_id = view_id.removeprefix(prefix).partition("_s")
            if (not view_id.startswith(prefix) or not separator or not pose_id.isdigit()
                    or not sample_id.isdigit() or int(sample_id) not in range(samples)
                    or view.get("sample_seed") != int(sample_id)):
                raise ValueError(f"Invalid sr_camera_manifests pose/sample id: {view_id}")
            camera = view["camera"]
            if (camera["image_width"] != protocol["raster"] or camera["image_height"] != protocol["raster"]
                    or any(not math.isclose(camera[key], math.radians(protocol["fov"]), abs_tol=1e-6)
                           for key in ("fov_x", "fov_y"))
                    or camera["cx"] != 0 or camera["cy"] != 0):
                raise ValueError(f"Invalid sr_camera_manifests raster/intrinsics: {view_id}")
            group = grouped.setdefault(int(pose_id), [])
            if group and camera != group[0]["camera"]:
                raise ValueError(f"Inconsistent sr_camera_manifests camera samples: {view_id}")
            group.append(view)
        if (len(grouped) != poses
                or any(len(group) != samples or {int(v["id"].rsplit("_s", 1)[1]) for v in group} != set(range(samples))
                       for group in grouped.values())):
            raise ValueError(f"Incomplete sr_camera_manifests pose/sample coverage: {path}")
        camera_poses = {json.dumps({"R": group[0]["camera"]["R"], "T": group[0]["camera"]["T"]}, sort_keys=True)
                        for group in grouped.values()}
        if len(camera_poses) != poses:
            raise ValueError(f"Duplicate sr_camera_manifests camera poses: {path}")
        identities.append({"path": path, "sha256": digest(manifest_path), "episode": episode,
                           "elevation": elevation, "radius": radius, "view_count": len(views)})
    return identities


def training_plan(protocol: dict) -> list[dict]:
    root = Path(protocol["output_dir"])
    checkpoint = Path(protocol["base_checkpoint"])
    reused_base = protocol["reuse_verified_stage1"]
    plan = [{"stage": "g0", "action": "reuse" if reused_base else "train",
             "checkpoint": str(checkpoint), "checkpoint_iteration": protocol["base_iterations"],
             "loop_iterations": 0 if reused_base else protocol["base_iterations"],
             "optimizer_updates": 0 if reused_base else protocol["base_iterations"] - 1,
             "command": None if reused_base else base_command(protocol)}]
    reuse = protocol.get("curriculum_reuse")
    if reuse:
        plan[0]["source"] = reuse["source"]
    manifests = list(protocol["sr_camera_manifests"] if protocol["sr_only"]
                     else protocol["prior_curriculum_manifests"])
    courses = () if protocol["sr_only"] else enumerate(zip(protocol["elevations"], protocol["radii"]))
    for index, (elevation, radius) in courses:
        episode = protocol["curriculum_episode_offset"] + index
        if reuse:
            record = reuse["episodes"][index]
            plan.append({"stage": f"curriculum_{episode}", "action": "reuse",
                         "source": reuse["source"], **record})
            checkpoint = Path(record["output_checkpoint"])
            manifests.append(record["teacher_manifest"])
            continue
        folder = episode_directory(protocol, index)
        manifest = folder / f"{protocol['curriculum_teacher']}_views.json"
        count = protocol["grid_size"] ** 2 * protocol["cameras_per_target"] * protocol["samples_per_pose"]
        iteration = protocol["base_iterations"] + (index + 1) * protocol["idu_steps_per_episode"]
        plan.append({"stage": f"curriculum_{episode}", "episode": episode,
                     "elevation": elevation, "radius": radius,
                     "input_checkpoint": str(checkpoint), "teacher_images": count,
                     "teacher_backend": protocol["curriculum_teacher"],
                     "teacher_shards": math.ceil(count / protocol["curriculum_images_per_shard"]),
                     "loop_iterations": protocol["idu_steps_per_episode"],
                     "optimizer_updates": protocol["idu_steps_per_episode"] - 1,
                     "prepare_command": gpu_command(protocol, "scripts/prepare_widefe.py",
                         "--protocol", root / "protocol.json", "--checkpoint", checkpoint,
                         "--output-dir", folder, "--episode-index",
                         episode, "--elevation", elevation, "--radius", radius),
                     "train_command": native_command(protocol, index, checkpoint, manifest)})
        plan[-1]["generation_commands"] = teacher_jobs(protocol, folder, count)
        checkpoint = folder / "gs" / f"chkpnt{iteration}.pth"
        manifests.append(str(manifest))
    parent = previous = None
    iteration = protocol["base_iterations"]
    if not protocol["sr_only"]:
        iteration += len(protocol["elevations"]) * protocol["idu_steps_per_episode"]
    for level, zoom in enumerate(zoom_levels(protocol), 1):
        sr_dir = root / f"sr{zoom}"
        command = gpu_command(protocol, "scripts/prepare_scene_zoom_shards.py", "plan",
            "--protocol", root / "protocol.json", "--checkpoint", checkpoint,
            "--zoom", zoom, "--output-dir", sr_dir, "--flowedit-manifests", *manifests,
            "--views-per-shard", protocol["sr_views_per_shard"])
        if previous is not None:
            command += ["--previous-supervision", str(previous)]
        plan.append({"stage": f"sr{zoom}", "cumulative_zoom": zoom,
                     "new_teacher_images": protocol["sr_teacher_counts"][str(zoom)],
                     "input_native_checkpoint": str(checkpoint),
                     "loop_iterations": protocol["sr"][str(zoom)]["steps"],
                     "optimizer_updates": protocol["sr"][str(zoom)]["steps"] - 1,
                     "prepare_command": command,
                     "generation_command": gpu_command(protocol, "scripts/prepare_scene_zoom_shards.py", "execute",
                         "--protocol", root / "protocol.json", "--plan", sr_dir / "plan.json",
                         "--state-dir", root / "monitors" / f"sr{zoom}_generation"),
                     "merge_command": gpu_command(protocol, "scripts/prepare_scene_zoom_shards.py", "merge", "--plan", sr_dir / "plan.json"),
                     "train_command": native_sr_command(protocol, level, checkpoint, sr_dir / "supervision.json")})
        iteration += protocol["sr"][str(zoom)]["steps"]
        parent = root / f"sr{zoom}_train/chkpnt{iteration}.pth"
        previous = sr_dir / "supervision.json"
        checkpoint = parent
    evaluation = checkpoint.parent / f"stage1_eval_{iteration}.json"
    plan.append({
        "stage": "final_evaluation", "input_checkpoint": str(checkpoint),
        "evaluation_report": str(evaluation),
        "command": gpu_command(protocol, "scripts/evaluate_stage1.py",
            "--model", checkpoint.parent, "--source", protocol["source_path"],
            "--prior", protocol["dsm_prior"], "--iteration", iteration, "--rgb-views", 2),
        "expected_outputs": [str(evaluation), str(checkpoint.parent / f"dsm_pred_iter_{iteration}.npz")],
    })
    return plan

def check_assets(protocol: dict) -> None:
    directories = ["source_path"]
    if not protocol["sr_only"]:
        directories.append("flux_model_path")
    files = ["python", "dsm_prior"]
    if not protocol["curriculum_only"]:
        directories += ["vlm_model_path", "dloral_root", "dloral_sd_path"]
        files += ["vlm_python", "dloral_python", "dloral_ckpt", "dloral_spynet"]
    for key in directories:
        if not Path(protocol[key]).is_dir():
            raise FileNotFoundError(f"{key}: {protocol[key]}")
    for key in files:
        if not Path(protocol[key]).is_file():
            raise FileNotFoundError(f"{key}: {protocol[key]}")
    if protocol["moge_model_path"] is not None and not Path(protocol["moge_model_path"]).is_file():
        raise FileNotFoundError(protocol["moge_model_path"])
    if protocol["coordinate_report"] is not None:
        from scripts.run_stage1_comparison import check_coordinate_gate
        check_coordinate_gate(protocol["coordinate_report"], protocol["source_path"], protocol["dsm_prior"])
    if protocol["reuse_verified_stage1"]:
        validate_initial_checkpoint(protocol)
    dependencies = ["submodules/MoGe/idu_depth.py", "scripts/wait_for_idle_gpu.py"]
    if not protocol["sr_only"]:
        dependencies += ["submodules/FlowEdit/idu_refine.py", "scripts/run_widefe_shard.py"]
    if not protocol["curriculum_only"]:
        dependencies.append("scripts/prepare_scene_zoom_shards.py")
    for relative in dependencies:
        if not (REPO_ROOT / relative).is_file():
            raise FileNotFoundError(f"Required dependency missing: {relative}")
    # The native satellite reader may create this cache if absent. Require it
    # pre-existing so running the chain never writes inside the input dataset.
    if not (Path(protocol["source_path"]) / "points3D.ply").is_file():
        raise FileNotFoundError("Input dataset needs its points3D.ply cache prepared in a separate data-preparation step")


def validate_initial_checkpoint(protocol: dict) -> None:
    """Inspect the saved iteration without materializing model tensors on a GPU."""
    import torch

    checkpoint = Path(protocol["base_checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location="meta", weights_only=False)
    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise ValueError(f"base_checkpoint must contain (model, iteration): {checkpoint}")
    iteration = payload[1]
    if type(iteration) is not int or iteration != protocol["base_iterations"]:
        raise ValueError(
            f"base_checkpoint iteration {iteration!r} does not match "
            f"base_iterations={protocol['base_iterations']}: {checkpoint}"
        )


def runtime_environment(protocol: dict) -> dict[str, str]:
    return {"MOGE_MODEL_PATH": protocol["moge_model_path"]} if protocol["moge_model_path"] else {}


def _execute(protocol: dict) -> None:
    from scripts.idle_dispatch import run_jobs
    if protocol.get("curriculum_source") is not None:
        if validate_curriculum_source(protocol) != protocol.get("curriculum_reuse"):
            raise ValueError("curriculum_source changed after request validation")
    if protocol["sr_only"]:
        if validate_sr_camera_manifests(protocol) != protocol["sr_camera_manifest_identities"]:
            raise ValueError("sr_camera_manifests changed after request validation")
    check_assets(protocol)
    os.environ.update(runtime_environment(protocol))
    root = Path(protocol["output_dir"])
    if root == REPO_ROOT or root == Path(protocol["source_path"]):
        raise ValueError("output_dir cannot be the source checkout or input dataset")
    status_path = root / "run_status.json"
    bootstrap = {".training.lock", "tmp", "gpu_policy.json"}
    if Path(protocol["config_path"]).parent == root:
        bootstrap.add(Path(protocol["config_path"]).name)
    if root.exists() and any(path.name not in bootstrap for path in root.iterdir()) and not status_path.exists():
        raise ValueError("output_dir contains unrelated artifacts without this trainer's run_status.json")
    request_identity = dict(protocol)
    if not protocol.get("dsm_geometry", {}).get("enabled", False):
        request_identity.pop("dsm_geometry", None)
    request_sha = hashlib.sha256(json.dumps(request_identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    resuming = status_path.exists()
    state = load(status_path) if resuming else {
        "status": "preparing", "request_sha256": request_sha, "completed": [],
        "episodes": [], "stage_seconds": {}, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if state.get("request_sha256") != request_sha:
        raise ValueError("Training configuration changed; refusing to mix an existing run with new settings")
    if protocol["sr_only"]:
        identities = protocol["sr_camera_manifest_identities"]
        if (status_path.exists() and state.get("camera_sources") != identities) or state["episodes"]:
            raise ValueError("SR-only camera sources or curriculum state changed")
        state["camera_sources"] = copy.deepcopy(identities)
    root.mkdir(parents=True, exist_ok=True)
    save(root / "request.json", protocol)
    save(status_path, state)

    def phase(name: str, jobs: list[dict] | None = None, *, generation_plan: Path | None = None,
              geometry_checkpoint: Path | None = None, start_iteration: int | None = None,
              stage2: bool = True) -> None:
        state.update(status="running", active_stage=name)
        save(status_path, state)
        print("PHASE_START " + name, flush=True)
        started = time.monotonic()
        if generation_plan is None:
            records = run_jobs(jobs, protocol=protocol, stage_dir=str(root / "monitors" / name))
        else:
            from scripts.scene_zoom_stage import execute_stage
            outcome = execute_stage(str(generation_plan), protocol=protocol,
                                    stage_dir=str(root / "monitors" / name))
            records = outcome["dispatch_records"]
            state.setdefault("generation_reports", {})[name] = outcome["merge_report"]
        if geometry_checkpoint is not None:
            geometry = validate_geometry_summary(protocol, geometry_checkpoint,
                stage2=stage2, start_iteration=start_iteration)
            if geometry is not None:
                recorded = state.get("dsm_geometry", {}).get(name)
                if name in state["completed"]:
                    require_geometry_record(geometry, recorded, name)
                state.setdefault("dsm_geometry", {})[name] = geometry
        if name not in state["completed"]:
            state["completed"].append(name)
            state["stage_seconds"][name] = time.monotonic() - started
        state["last_dispatch"] = records
        save(status_path, state)
        print("PHASE_DONE " + name, flush=True)

    def cpu(command: list[str]) -> None:
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        subprocess.run(command, check=True, cwd=REPO_ROOT, env=environment)

    try:
        checkpoint = Path(protocol["base_checkpoint"])
        if not protocol["reuse_verified_stage1"]:
            phase("stage1_base", [{"id": "train", "command": base_command(protocol),
                "expected_outputs": geometry_outputs(protocol, checkpoint,
                    [str(checkpoint), str(checkpoint.parent / "cfg_args")])}],
                geometry_checkpoint=checkpoint, start_iteration=0, stage2=False)
        else:
            geometry = validate_geometry_summary(protocol, checkpoint, stage2=None, check_cache=False)
            if geometry is not None:
                recorded = state.get("dsm_geometry", {}).get("stage1_base")
                if resuming:
                    require_geometry_record(geometry, recorded, "initial checkpoint")
                state.setdefault("dsm_geometry", {})["stage1_base"] = geometry
                save(status_path, state)
        base_sha = digest(checkpoint)
        protocol_path = root / "protocol.json"
        if protocol_path.exists():
            existing = load(protocol_path)
            if existing.get("base_sha256") != base_sha:
                raise ValueError("The run's verified G0 checkpoint changed")
        protocol["base_sha256"] = base_sha
        save(protocol_path, protocol)
        from PIL import Image
        reuse = protocol.get("curriculum_reuse")
        plan = training_plan(protocol)
        stages = {stage["stage"]: stage for stage in plan}
        expected_poses = protocol["grid_size"] ** 2 * protocol["cameras_per_target"]
        manifests = []
        teacher = protocol["curriculum_teacher"]
        teacher_sampler = protocol["sampler"]
        teacher_model = protocol["flux_model_path"]
        iteration = protocol["base_iterations"]
        if not protocol["sr_only"]:
            iteration += len(protocol["elevations"]) * protocol["idu_steps_per_episode"]
        if reuse:
            state["episodes"] = copy.deepcopy(reuse["episodes"])
            state["curriculum_source"] = reuse["source"]
            state["curriculum_reused"] = True
            checkpoint = Path(reuse["final_checkpoint"])
            manifests = [item["teacher_manifest"] for item in reuse["episodes"]]
            save(status_path, state)
        courses = () if reuse or protocol["sr_only"] else enumerate(zip(protocol["elevations"], protocol["radii"]))
        for index, (elevation, radius) in courses:
            from refinement.flowedit_stage2 import build_flowedit_views_manifest
            episode = protocol["curriculum_episode_offset"] + index
            key = f"e{episode:02d}_{elevation:02g}"
            folder = episode_directory(protocol, index)
            folder.mkdir(parents=True, exist_ok=True)
            prepared_path = folder / "flowedit_prepared.json"
            phase("prepare_" + key, [{"id": "render", "command": stages[f"curriculum_{episode}"]["prepare_command"],
                                      "expected_outputs": [str(prepared_path)]}])
            prepared = load(prepared_path)
            count = prepared["num_views"] * prepared["samples_per_view"]
            if prepared["num_views"] != expected_poses or prepared["samples_per_view"] != protocol["samples_per_pose"]:
                raise ValueError(f"Incomplete or incompatible camera course: {key}")
            jobs = teacher_jobs(protocol, folder, count)
            phase(teacher + "_" + key, jobs)
            manifest = build_flowedit_views_manifest(prepared, checkpoint=str(checkpoint),
                episode_idx=episode, samples_per_view=protocol["samples_per_pose"], teacher_backend=teacher)
            manifest.update(checkpoint_sha256=digest(checkpoint), elevation=elevation,
                            radius=radius, sampler=teacher_sampler, teacher_model_path=teacher_model,
                            generator_receipts=[job["expected_outputs"][0] for job in jobs])
            for flat, entry in enumerate(manifest["views"]):
                output = Path(entry["image_path"])
                with Image.open(output) as image:
                    if image.size != (protocol["raster"], protocol["raster"]):
                        raise ValueError(f"Unexpected native {teacher} raster: {output}")
                    image.verify()
                source = Path(prepared["views"][flat // protocol["samples_per_pose"]]["render_path"])
                entry.update(appearance_uid=6, image_sha256=digest(output), input_image_path=str(source),
                             input_sha256=digest(source), sample_seed=flat % protocol["samples_per_pose"],
                             synthesis_stage=f"pure_wide_{teacher}", teacher_backend=teacher)
            manifest_path = folder / f"{teacher}_views.json"
            save(manifest_path, manifest)
            manifests.append(str(manifest_path))
            iteration = protocol["base_iterations"] + (index + 1) * protocol["idu_steps_per_episode"]
            next_checkpoint = folder / "gs" / f"chkpnt{iteration}.pth"
            coverage_path = folder / "gs/native_teacher_coverage.json"
            phase("native_" + key, [{"id": "train", "command": stages[f"curriculum_{episode}"]["train_command"],
                "expected_outputs": geometry_outputs(protocol, next_checkpoint,
                    [str(next_checkpoint), str(folder / "gs/cfg_args"), str(coverage_path),
                     str(folder / "gs/point_cloud" / f"iteration_{iteration}" / "point_cloud.ply")])}],
                geometry_checkpoint=next_checkpoint,
                start_iteration=iteration - protocol["idu_steps_per_episode"])
            coverage = load(coverage_path)
            targets = coverage.get("targets", [])
            if (coverage.get("coverage_complete") is not True
                    or coverage.get("target_count") != count or coverage.get("visited_target_count") != count
                    or coverage.get("optimizer_updates") != protocol["idu_steps_per_episode"] - 1
                    or coverage.get("end_iteration") != iteration
                    or coverage.get("start_iteration") != iteration - protocol["idu_steps_per_episode"]
                    or len(targets) != count
                    or {target["sample_id"] for target in targets} != {view["id"] for view in manifest["views"]}
                    or any(target.get("optimizer_updates", 0) < 1 for target in targets)):
                raise ValueError(f"Native course has incomplete target/update coverage: {key}")
            record = {"episode": episode, "elevation": elevation, "radius": radius,
                      "input_checkpoint": str(checkpoint), "output_checkpoint": str(next_checkpoint),
                      "output_sha256": digest(next_checkpoint), "teacher_manifest": str(manifest_path),
                      "teacher_backend": teacher, "unique_camera_poses": expected_poses, "teacher_images": count,
                      "loop_iterations": protocol["idu_steps_per_episode"],
                      "optimizer_updates": coverage["optimizer_updates"],
                      "coverage": str(coverage_path)}
            if protocol["dsm_geometry"]["enabled"]:
                record["dsm_geometry"] = state["dsm_geometry"]["native_" + key]
            previous_record = next((item for item in state["episodes"] if item["episode"] == episode), None)
            if previous_record and previous_record["output_sha256"] != record["output_sha256"]:
                raise ValueError(f"Previously completed checkpoint changed: {next_checkpoint}")
            state["episodes"] = [item for item in state["episodes"] if item["episode"] != episode] + [record]
            checkpoint = next_checkpoint
            save(status_path, state)
        for level, zoom in enumerate(zoom_levels(protocol), 1):
            stage = stages[f"sr{zoom}"]
            directory = root / f"sr{zoom}"
            cpu(stage["prepare_command"])
            phase(f"sr{zoom}_generation", generation_plan=directory / "plan.json")
            supervision = directory / "supervision.json"
            payload = load(supervision)
            samples = next(item["samples"] for item in payload["levels"] if float(item["zoom_factor"]) == zoom)
            if len(samples) != protocol["sr_teacher_counts"][str(zoom)]:
                raise ValueError(f"{zoom}x teacher count mismatch: {len(samples)}")
            training = root / f"sr{zoom}_train"
            iteration += protocol["sr"][str(zoom)]["steps"]
            final = training / f"chkpnt{iteration}.pth"
            receipt_path = training / "native_sr_coverage.json"
            phase(f"sr{zoom}_training", [{"id": "train", "command": stage["train_command"],
                "expected_outputs": geometry_outputs(protocol, final,
                    [str(final), str(training / "cfg_args"), str(receipt_path),
                     str(training / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply")])}],
                geometry_checkpoint=final, start_iteration=iteration - protocol["sr"][str(zoom)]["steps"])
            receipt = load(receipt_path)
            expected_ids = {sample["sample_id"] for sample in samples}
            targets = receipt.get("targets", [])
            if (receipt.get("zoom_factor") != zoom or receipt.get("coverage_complete") is not True
                    or len(expected_ids) != len(samples)
                    or receipt.get("target_count") != len(samples)
                    or receipt.get("visited_target_count") != len(samples)
                    or receipt.get("optimizer_updates") != protocol["sr"][str(zoom)]["steps"] - 1
                    or receipt.get("start_iteration") != iteration - protocol["sr"][str(zoom)]["steps"]
                    or receipt.get("end_iteration") != iteration
                    or Path(receipt.get("checkpoint", "")).resolve() != final.resolve()
                    or len(targets) != len(samples)
                    or {item["sample_id"] for item in targets} != expected_ids
                    or any(item.get("optimizer_updates", 0) < 1 for item in targets)):
                raise ValueError(f"{zoom}x native fitting has incomplete target/update coverage")
            record = {"checkpoint": str(final), "sha256": digest(final),
                "supervision": str(supervision), "new_teacher_count": len(samples),
                "coverage_complete": True, "summary": receipt}
            if protocol["dsm_geometry"]["enabled"]:
                record["dsm_geometry"] = state["dsm_geometry"][f"sr{zoom}_training"]
            checkpoint = final
            identity_keys = ("sha256",)
            previous_record = state.get(f"sr{zoom}")
            if previous_record and any(previous_record[key] != record[key] for key in identity_keys):
                raise ValueError(f"Previously completed fitting checkpoint changed: {final}")
            state[f"sr{zoom}"] = record
            save(status_path, state)
        evaluation_stage = plan[-1]
        phase("final_evaluation", [{
            "id": "evaluate_saved_model", "command": evaluation_stage["command"],
            "expected_outputs": evaluation_stage["expected_outputs"],
        }])
        evaluation = load(Path(evaluation_stage["evaluation_report"]))
        if evaluation.get("iteration") != iteration or not evaluation.get("rgb"):
            raise ValueError("Final saved-model evaluation did not produce held-out RGB results")
        state["final_evaluation"] = evaluation_stage["evaluation_report"]
        state.update(status="training_complete", active_stage=None,
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            final_native_checkpoint=str(checkpoint))
        save(status_path, state)
        print("FULL_TRAINING_COMPLETE " + str(status_path), flush=True)
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        save(status_path, state)
        raise

def execute(protocol: dict) -> None:
    root = Path(protocol["output_dir"])
    if root == REPO_ROOT or root == Path(protocol["source_path"]):
        raise ValueError("output_dir cannot be the source checkout or input dataset")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another training controller already owns {root}") from error
        _execute(copy.deepcopy(protocol))

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="JSON config; paths are relative to this file")
    parser.add_argument("--source-path", dest="source_path", help="Override the dataset path")
    parser.add_argument("--output-dir", dest="output_dir", help="Override the artifact directory")
    parser.add_argument("--base-checkpoint", dest="base_checkpoint", help="Reuse G0 instead of training it")
    parser.add_argument("--gpu-indices", help="Explicit comma-separated physical GPU indices")
    parser.add_argument("--plan-only", action="store_true", help="Print the full stage plan without file writes, model loads, or GPU work")
    args = parser.parse_args(argv)
    try:
        protocol = resolve_config(args)
        if args.plan_only:
            method = "dsm_flux_dloral_native"
            print(json.dumps({"method": method, "protocol": protocol,
                              "environment": runtime_environment(protocol),
                              "stages": training_plan(protocol)}, indent=2, allow_nan=False))
            return 0
        execute(protocol)
        return 0
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

if __name__ == "__main__":
    raise SystemExit(main())
