"""Disk-backed scene-zoom DLoRAL targets for the original whole-GS IDU loop.

No LoD model, renderer, loss or density rule is imported here. Target pixels are
never resized. The camera math matches scene.cameras.Camera, including the NDC
principal point; a shared bounded CPU cache keeps full curricula affordable.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from refinement.hybrid_depth import file_sha256
from refinement.flowedit_stage2 import _validate_camera_snapshot
from utils.graphics_utils import getProjectionMatrix, getWorld2View2
from utils.compact_retention import atomic_write_json


def checkpoint_identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": file_sha256(path)}


def _resolve(root, path):
    path = Path(path).expanduser()
    return str((root / path if not path.is_absolute() else path).resolve(strict=True))


class NativeTargetCache:
    """LRU of at most 32 CPU rasters, shared by every synthetic camera."""

    def __init__(self, maxsize=32):
        if maxsize < 1:
            raise ValueError("Native target cache must have a positive bound")
        self.maxsize = maxsize
        self._store = OrderedDict()

    def load(self, path, width, height, *, mask=False):
        key = (path, width, height, mask)
        if key not in self._store:
            with Image.open(path) as image:
                if image.size != (width, height):
                    raise ValueError(f"Native SR raster changed: {path}: {image.size} != {(width, height)}")
                pixels = np.array(image.convert("L" if mask else "RGB"), copy=True)
            value = torch.from_numpy(pixels)
            value = value.unsqueeze(0) if mask else value.permute(2, 0, 1)
            self._store[key] = value.float().div_(255).contiguous()
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)
        self._store.move_to_end(key)
        return self._store[key]


class NativeSRCamera:
    """Native projection with lazy CPU RGB/mask and unused finite-zero depth."""

    def __init__(self, sample, cache, *, device="cuda"):
        snapshot = sample["zoom_camera"]
        self.sample_id = str(sample["sample_id"])
        self.image_name = str(snapshot["image_name"])
        self.uid = int(snapshot["uid"])
        self.colmap_id = snapshot.get("colmap_id")
        self.R = np.asarray(snapshot["R"], dtype=np.float64)
        self.T = np.asarray(snapshot["T"], dtype=np.float64)
        self.FoVx, self.FoVy = float(snapshot["fov_x"]), float(snapshot["fov_y"])
        self.cx, self.cy = float(snapshot["cx"]), float(snapshot["cy"])
        self.image_width, self.image_height = int(snapshot["image_width"]), int(snapshot["image_height"])
        self.znear, self.zfar = float(snapshot.get("znear", 0.01)), float(snapshot.get("zfar", 100.0))
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T), device=device).T
        self.projection_matrix = getProjectionMatrix(
            znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy,
            cx=self.cx, cy=self.cy,
        ).T.to(device)
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(
            self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        self.focal_x = self.image_width / (2 * math.tan(self.FoVx / 2))
        self.focal_y = self.image_height / (2 * math.tan(self.FoVy / 2))
        self.data_device = torch.device("cpu")
        self._cache = cache
        self._image_path, self._mask_path = sample["image_path"], sample.get("mask_path")
        # Expanded views cost one scalar, not a dense raster per target. These
        # satisfy native logging/loss contracts without inventing teacher depth.
        self.original_depth = torch.zeros(1, 1, 1).expand(1, self.image_height, self.image_width)
        self._full_mask = torch.ones(1, 1, 1).expand(1, self.image_height, self.image_width)

    @property
    def original_image(self):
        return self._cache.load(self._image_path, self.image_width, self.image_height)

    @property
    def original_mask(self):
        if not self._mask_path:
            return self._full_mask
        return self._cache.load(self._mask_path, self.image_width, self.image_height, mask=True)


def load_native_sr_supervision(manifest_path, *, zoom, start_checkpoint, producer_checkpoint,
                               device="cuda"):
    """Select an entire zoom level, refusing a different producer/student GS.

    A new 4x manifest must name the newly fitted 2x native checkpoint as its
    base, not the old G0. Explicit producer identity is required even when the
    producer and student paths happen to be identical.
    """
    if zoom not in (2, 4):
        raise ValueError("--idu_sr_zoom must be 2 or 4")
    if not producer_checkpoint:
        raise ValueError("--idu_sr_producer_checkpoint is required for DLoRAL supervision")
    path = Path(manifest_path).expanduser().resolve(strict=True)
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("kind") != "skyfall_scene_zoom" or manifest.get("schema_version") != 1:
        raise ValueError("Native SR requires skyfall_scene_zoom schema_version 1")
    producer = checkpoint_identity(producer_checkpoint)
    student_path = str(Path(start_checkpoint).expanduser().resolve(strict=True))
    source_path = _resolve(path.parent, manifest["base_checkpoint"])
    identities = {producer["path"]: producer}
    for checkpoint in (student_path, source_path):
        if checkpoint not in identities:
            identities[checkpoint] = checkpoint_identity(checkpoint)
    student, source = identities[student_path], identities[source_path]
    if source["sha256"] != producer["sha256"] or student["sha256"] != producer["sha256"]:
        raise ValueError("Native SR source checkpoint identity differs from producer/start checkpoint")
    progressive = manifest.get("progressive") or {}
    if progressive.get("parent_lod_checkpoint") or progressive.get("parent_appearance"):
        raise ValueError("Native SR cannot consume supervision rendered from a LoD parent")
    if progressive.get("start_checkpoint") and progressive["start_checkpoint"].get("sha256") != producer["sha256"]:
        raise ValueError("Native SR progressive source checkpoint identity mismatch")
    levels = [level for level in manifest.get("levels", ()) if float(level["zoom_factor"]) == zoom]
    if len(levels) != 1 or not levels[0].get("samples"):
        raise ValueError(f"Native SR needs one nonempty zoom {zoom} level")
    cache = NativeTargetCache()
    cameras, records, seen = [], [], set()
    for entry in levels[0]["samples"]:
        sample = dict(entry)
        sample_id = str(sample["sample_id"])
        if sample_id in seen:
            raise ValueError(f"Duplicate native SR target: {sample_id}")
        seen.add(sample_id)
        if float(sample["zoom_factor"]) != zoom or sample.get("backend", {}).get("backend") != "dloral":
            raise ValueError(f"{sample_id}: expected DLoRAL target at selected zoom")
        for parent in ((sample.get("progressive") or {}).get("parent_identity"),
                       ((sample.get("geometry") or {}).get("geometry_identity") or {}).get("parent")):
            if parent:
                if parent.get("parent_lod_checkpoint") or parent.get("parent_appearance"):
                    raise ValueError(f"{sample_id}: LoD producer is not a native GS")
                if (parent.get("start_checkpoint") or {}).get("sha256") != producer["sha256"]:
                    raise ValueError(f"{sample_id}: source checkpoint identity mismatch")
        snapshot = sample["zoom_camera"]
        _validate_camera_snapshot(snapshot, f"native SR {sample_id}")
        width, height = int(snapshot["image_width"]), int(snapshot["image_height"])
        backend = sample["backend"]
        expected_size = [width, height]
        if (list(sample.get("base_raster", ())) != expected_size
                or list(backend.get("raw_output_size") or ()) != expected_size
                or list(backend.get("requested_size") or ()) != expected_size):
            raise ValueError(f"{sample_id}: target is not a native unresized SR raster")
        sample["image_path"] = _resolve(path.parent, sample["image_path"])
        sample["mask_path"] = _resolve(path.parent, sample["mask_path"]) if sample.get("mask_path") else None
        for raster_path in (sample["image_path"], sample["mask_path"]):
            if raster_path:
                with Image.open(raster_path) as raster:
                    if raster.size != (width, height):
                        raise ValueError(f"{sample_id}: target/mask raster differs from camera")
        cameras.append(NativeSRCamera(sample, cache, device=device))
        records.append({"sample_id": sample_id, "view_id": str(sample["view_id"]),
                        "image_path": sample["image_path"], "mask_path": sample["mask_path"],
                        "camera": snapshot, "optimizer_updates": 0})
    return cameras, {
        "schema_version": 1, "kind": "skyfall_native_sr_coverage", "teacher_backend": "dloral",
        "gs_backend": "skyfall_native", "rasterizer_backend": "diff_gauss",
        "native_density_mode": "baseline", "zoom_factor": zoom,
        "supervision_manifest": str(path), "supervision_manifest_sha256": file_sha256(path),
        "producer_checkpoint_identity": producer, "start_checkpoint_identity": student,
        "target_count": len(cameras), "teacher_moge_calls": 0,
        "synthetic_appearance_policy": "native_fixed_embedding_min_6",
        "teacher_depth_supervision": False, "target_cache_max_entries": cache.maxsize,
        "targets": records,
    }


class NativeSRCoverage:
    """Count actual optimizer updates, not renders, evaluations or backward calls."""

    def __init__(self, receipt, *, filename="native_sr_coverage.json"):
        self.receipt = receipt
        self.filename = filename
        self._targets = {record["sample_id"]: record for record in receipt["targets"]}
        self.optimizer_updates = self.target_optimizer_updates = self.photo_optimizer_updates = 0

    def record_update(self, camera, *, synthetic):
        self.optimizer_updates += 1
        if synthetic:
            self._targets[camera.sample_id]["optimizer_updates"] += 1
            self.target_optimizer_updates += 1
        else:
            self.photo_optimizer_updates += 1

    def write(self, model_path, *, start_iteration, end_iteration, checkpoint=None):
        visited = sum(record["optimizer_updates"] > 0 for record in self._targets.values())
        self.receipt.update(
            start_iteration=start_iteration, end_iteration=end_iteration,
            optimizer_updates=self.optimizer_updates, target_optimizer_updates=self.target_optimizer_updates,
            photo_optimizer_updates=self.photo_optimizer_updates, visited_target_count=visited,
            coverage_complete=visited == len(self._targets), checkpoint=checkpoint,
            point_cloud=str(Path(model_path).resolve() / "point_cloud" / f"iteration_{end_iteration}" / "point_cloud.ply")
            if checkpoint else None,
        )
        atomic_write_json(Path(model_path) / self.filename, self.receipt)
        return self.receipt["coverage_complete"]
