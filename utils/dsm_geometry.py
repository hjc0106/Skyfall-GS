"""Fixed registered-DSM camera-Z targets and bounded, all-lineage geometry losses.

Targets use native row-vector camera matrices and pixel centers.  Untrusted but
geometrically valid triangles still write the z-buffer: confidence is *not* a
visibility mask.  No target depends on a Gaussian model or generated RGB.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter, minimum_filter
import torch
import torch.nn.functional as F


TARGET_ALGORITHM = "dsm-camera-z-triangles-v1"
ALPHA_EPS = 1e-4
CONFIG_DEFAULTS = {
    "lambda_dsm_depth": .05, "lambda_dsm_coverage": .05,
    "lambda_dsm_guard": .005, "dsm_geometry_stage2_scale": .2,
    "dsm_depth_huber": 1., "dsm_depth_alpha_min": .95,
    "dsm_geometry_warmup": 500, "dsm_guard_clearance": 3.,
    "dsm_guard_sigma": 2., "dsm_guard_sample": 65536,
    "dsm_target_min_confidence": .5, "dsm_target_min_normal_z": .7,
    "dsm_target_max_height_jump": 2., "dsm_target_min_view_cos": .2,
    "dsm_target_border": 1,
}
TARGET_OPTIONS = ("dsm_target_min_confidence", "dsm_target_min_normal_z",
                  "dsm_target_max_height_jump", "dsm_target_min_view_cos",
                  "dsm_target_border")


def _digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _configuration(opt):
    config = {}
    for name, default in CONFIG_DEFAULTS.items():
        value = getattr(opt, name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if isinstance(default, int):
            if int(value) != value:
                raise ValueError(f"{name} must be an integer")
            value = int(value)
        else:
            value = float(value)
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
        config[name] = value
    for name in ("dsm_target_min_confidence", "dsm_target_min_normal_z", "dsm_target_min_view_cos"):
        if config[name] > 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if not 0 < config["dsm_depth_alpha_min"] <= 1:
        raise ValueError("dsm_depth_alpha_min must be in (0, 1]")
    if config["dsm_depth_huber"] <= 0 or config["dsm_guard_sample"] <= 0:
        raise ValueError("DSM Huber delta and guard sample must be positive")
    if config["dsm_guard_sample"] > 65536:
        raise ValueError("dsm_guard_sample must not exceed 65536")
    return config


def reliable_vertex_confidence(prior, config):
    """Conservative reliability, separately from actual mesh validity."""
    height = prior.height.detach().cpu().numpy().reshape(prior.H, prior.W).astype(np.float64)
    normal = prior.normal.detach().cpu().numpy()[0].transpose(1, 2, 0)
    confidence = prior.confidence.detach().cpu().numpy().reshape(prior.H, prior.W)
    valid = prior.valid.detach().cpu().numpy().reshape(prior.H, prior.W).astype(bool)
    holdout = prior.holdout.detach().cpu().numpy().reshape(prior.H, prior.W).astype(bool)
    geometry_valid = valid & np.isfinite(height)
    high = maximum_filter(np.where(geometry_valid, height, -np.inf), size=3, mode="nearest")
    low = minimum_filter(np.where(geometry_valid, height, np.inf), size=3, mode="nearest")
    reliable = (geometry_valid & ~holdout & np.isfinite(confidence) & np.isfinite(normal).all(axis=-1)
                & (confidence >= config["dsm_target_min_confidence"])
                & (normal[..., 2] >= config["dsm_target_min_normal_z"])
                & ((high - low) <= config["dsm_target_max_height_jump"]))
    # Do not interpolate a guard or target across an actual hole or a holdout.
    reliable &= minimum_filter((geometry_valid & ~holdout).astype(np.uint8), size=3, mode="nearest") > 0
    return height, geometry_valid, np.where(reliable, confidence, 0).astype(np.float32)


@njit(cache=True)
def _raster_triangle(vertices, weight, depth, confidence, near, polygon, work, tri, px, py):
    """Clip camera-Z/clip-W before division, then perspective-correct rasterize."""
    # Attributes: clip x,y,z,w, camera z. Clipping preserves linear attributes.
    polygon[:3] = vertices
    count = 3
    for plane in range(2):
        output_count = 0
        for i in range(count):
            a = polygon[(i + count - 1) % count]
            b = polygon[i]
            da = a[4] - near if plane == 0 else a[3] - 1e-10
            db = b[4] - near if plane == 0 else b[3] - 1e-10
            if (da >= 0) != (db >= 0):
                t = da / (da - db)
                for attribute in range(5):
                    work[output_count, attribute] = a[attribute] + t * (b[attribute] - a[attribute])
                output_count += 1
            if db >= 0:
                work[output_count] = b
                output_count += 1
        count = output_count
        if count < 3:
            return
        polygon[:count] = work[:count]
    h, w = depth.shape
    for fan in range(1, count - 1):
        tri[0] = polygon[0]
        tri[1] = polygon[fan]
        tri[2] = polygon[fan + 1]
        for j in range(3):
            px[j] = ((tri[j, 0] / tri[j, 3] + 1) * w - 1) * .5
            py[j] = ((tri[j, 1] / tri[j, 3] + 1) * h - 1) * .5
        area = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(area) < 1e-12:
            continue
        minx, maxx = min(px[0], px[1], px[2]), max(px[0], px[1], px[2])
        miny, maxy = min(py[0], py[1], py[2]), max(py[0], py[1], py[2])
        if minx > w - 1 + 1e-9 or maxx < -1e-9 or miny > h - 1 + 1e-9 or maxy < -1e-9:
            continue
        xmin = int(math.ceil(max(0., minx) - 1e-9))
        xmax = int(math.floor(min(w - 1., maxx) + 1e-9))
        ymin = int(math.ceil(max(0., miny) - 1e-9))
        ymax = int(math.floor(min(h - 1., maxy) + 1e-9))
        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                a = ((py[1] - py[2]) * (x - px[2]) + (px[2] - px[1]) * (y - py[2])) / area
                b = ((py[2] - py[0]) * (x - px[2]) + (px[0] - px[2]) * (y - py[2])) / area
                c = 1 - a - b
                if min(a, b, c) < -1e-10:
                    continue
                invw = a / tri[0, 3] + b / tri[1, 3] + c / tri[2, 3]
                z = (a * tri[0, 4] / tri[0, 3] + b * tri[1, 4] / tri[1, 3] + c * tri[2, 4] / tri[2, 3]) / invw
                if z < depth[y, x] - 1e-9:
                    depth[y, x] = z
                    confidence[y, x] = weight
                elif abs(z - depth[y, x]) <= 1e-9:
                    # Shared boundaries are untrusted if either incident face is.
                    confidence[y, x] = min(confidence[y, x], weight)


@njit(cache=True)
def _raster_mesh(camera_points, clip, faces, face_weights, height, width, near, min_view_cos, perspective):
    depth = np.full((height, width), np.inf, np.float64)
    confidence = np.zeros((height, width), np.float32)
    vertices = np.empty((3, 5), np.float64)
    polygon = np.empty((8, 5), np.float64)
    work = np.empty((8, 5), np.float64)
    tri = np.empty((3, 5), np.float64)
    px = np.empty(3, np.float64)
    py = np.empty(3, np.float64)
    for i in range(faces.shape[0]):
        face = faces[i]
        p0, p1, p2 = camera_points[face[0], :3], camera_points[face[1], :3], camera_points[face[2], :3]
        ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if norm <= 1e-15:
            continue
        if perspective:
            rx = (p0[0] + p1[0] + p2[0]) / 3
            ry = (p0[1] + p1[1] + p2[1]) / 3
            rz = (p0[2] + p1[2] + p2[2]) / 3
            raynorm = math.sqrt(rx * rx + ry * ry + rz * rz)
            view_cos = abs(nx * rx + ny * ry + nz * rz) / max(norm * raynorm, 1e-15)
        else:
            view_cos = abs(nz) / norm
        weight = face_weights[i] if view_cos >= min_view_cos else 0.
        for j in range(3):
            vertices[j, :4] = clip[face[j]]
            vertices[j, 4] = camera_points[face[j], 2]
        _raster_triangle(vertices, weight, depth, confidence, near, polygon, work, tri, px, py)
    for y in range(height):
        for x in range(width):
            if not np.isfinite(depth[y, x]):
                depth[y, x] = 0.
    return depth.astype(np.float32), confidence


def camera_calibration(camera):
    width, height = int(camera.image_width), int(camera.image_height)
    if width <= 0 or height <= 0:
        raise ValueError("DSM camera raster dimensions must be positive")
    matrices = []
    for name in ("world_view_transform", "full_proj_transform"):
        value = getattr(camera, name)
        value = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (4, 4) or not np.isfinite(value).all():
            raise ValueError(f"Invalid DSM camera {name}")
        # Satellite camera translations can be O(1e6) or larger: an SVD
        # relative-rank cutoff can incorrectly reject these invertible cameras.
        sign, logdet = np.linalg.slogdet(value)
        if sign == 0 or not np.isfinite(logdet):
            raise ValueError(f"Invalid DSM camera {name}")
        matrices.append(np.ascontiguousarray(value))
    near = float(getattr(camera, "znear", .01))
    if not math.isfinite(near) or near <= 0:
        raise ValueError("DSM camera znear must be positive")
    return width, height, matrices[0], matrices[1], near


def rasterize_triangles(points, faces, face_weights, camera, min_view_cos=0., border=0):
    """Analytic CPU entry point; vertices are world XYZ, faces integer triples."""
    width, height, view, projection, near = camera_calibration(camera)
    points = np.asarray(points, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    weights = np.asarray(face_weights, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("DSM mesh points must be finite Nx3")
    if faces.ndim != 2 or faces.shape[1] != 3 or weights.shape != (len(faces),):
        raise ValueError("DSM mesh faces/weights have incompatible shapes")
    if len(faces) and (faces.min() < 0 or faces.max() >= len(points)):
        raise ValueError("DSM mesh face index outside vertices")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("DSM mesh confidence must be finite and nonnegative")
    homogeneous = np.column_stack((points, np.ones(len(points))))
    camera_points, clip = homogeneous @ view, homogeneous @ projection
    if not np.isfinite(camera_points).all() or not np.isfinite(clip).all():
        raise ValueError("DSM camera produces nonfinite transformed geometry")
    projection_only = np.linalg.solve(view, projection)
    perspective = np.linalg.norm(projection_only[:3, 3]) > 1e-12
    depth, confidence = _raster_mesh(camera_points, clip, faces, weights, height, width, near, min_view_cos, perspective)
    if border:
        confidence = minimum_filter(confidence, size=2 * border + 1, mode="constant", cval=0)
    return depth, np.ascontiguousarray(confidence)


def _plane(tensor, name):
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be HxW or 1xHxW")
    return tensor.float()


def metric_depth_losses(accumulated_depth, alpha, target_depth, confidence, *, huber=1., alpha_min=.95, image_mask=None):
    """Absolute expected-camera-Z loss and opacity-independent coverage support."""
    depth, opacity = _plane(accumulated_depth, "render_depth"), _plane(alpha, "render_alpha")
    target, weights = _plane(target_depth, "target_depth"), _plane(confidence, "confidence")
    if not depth.shape == opacity.shape == target.shape == weights.shape:
        raise ValueError("DSM depth, alpha, target and confidence raster shapes must match")
    fixed_valid = torch.isfinite(target) & (target > 0) & torch.isfinite(weights) & (weights > 0)
    if image_mask is not None:
        mask = _plane(image_mask, "image_mask").to(device=depth.device)
        try:
            mask = torch.broadcast_to(mask, depth.shape)
        except RuntimeError as error:
            raise ValueError("DSM image mask shape mismatch") from error
        fixed_valid &= torch.isfinite(mask) & (mask > 0)
    weights = torch.where(fixed_valid, weights, torch.zeros_like(weights)).detach()
    finite = torch.isfinite(depth) & torch.isfinite(opacity)
    valid = fixed_valid & finite & (opacity > ALPHA_EPS)
    safe_alpha = torch.where(torch.isfinite(opacity), opacity, torch.zeros_like(opacity))
    safe_depth = torch.where(finite, depth, torch.zeros_like(depth))
    expected = safe_depth / safe_alpha.clamp_min(ALPHA_EPS)
    residual = torch.where(valid, expected - target, torch.zeros_like(expected))
    depth_weights = weights * valid
    depth_loss = (F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=huber, reduction="none") * depth_weights).sum() / depth_weights.sum().clamp_min(1e-12)
    coverage = (F.relu(alpha_min - safe_alpha).square() * weights).sum() / weights.sum().clamp_min(1e-12)
    return depth_loss, coverage, valid.sum(), fixed_valid.sum()


def rotating_indices(count, limit, iteration, device):
    """O(limit) rotating strided traversal; all rows, independent of ancestry."""
    if count <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    stride = max(1, math.ceil(count / limit))
    start = int(iteration) % stride
    return torch.arange(start, count, stride, device=device, dtype=torch.long)


def vertical_sigma(scales, rotations):
    """sqrt((R diag(raw_scale²) R^T)_zz), wxyz quaternions, no 3D filter."""
    q = F.normalize(rotations, dim=-1)
    w, x, y, z = q.unbind(-1)
    row_z = torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x.square() + y.square())), dim=-1)
    return (row_z.square() * scales.square()).sum(-1).clamp_min(1e-20).sqrt()


def geometry_guard(gaussians, prior, reliability, iteration, *, sample=65536, clearance=3., sigma=2.):
    xyz = gaussians.get_xyz
    indices = rotating_indices(len(xyz), sample, iteration, xyz.device)
    if indices.numel() == 0:
        return xyz.sum() * 0, torch.zeros((), device=xyz.device, dtype=torch.long)
    points = xyz[indices]
    row = (prior.y0 - points[:, 1]) / prior.gsd
    col = (points[:, 0] - prior.x0) / prior.gsd
    grid = torch.stack((2 * col / (prior.W - 1) - 1, 2 * row / (prior.H - 1) - 1), dim=-1).view(1, 1, -1, 2)
    # Reliability is discrete and detached; do not let XY seek a confidence edge.
    reliability_sample = F.grid_sample(reliability, grid.detach(), align_corners=True, padding_mode="zeros").view(-1)
    support_sample = F.grid_sample((reliability > 0).to(reliability.dtype), grid.detach(), align_corners=True, padding_mode="zeros").view(-1)
    inside = (row >= 0) & (row <= prior.H - 1) & (col >= 0) & (col <= prior.W - 1)
    reliable = inside & (support_sample >= 1 - 1e-6)
    height = F.grid_sample(prior.height, grid, align_corners=True, padding_mode="zeros").view(-1)
    # Index before scale/rotation activation: no O(N) temporary on every step.
    if hasattr(gaussians, "_scaling"):
        scales = torch.exp(gaussians._scaling[indices])
    else:
        scales = gaussians.get_scaling[indices]
    if hasattr(gaussians, "_rotation"):
        rotations = gaussians._rotation[indices]
    else:
        rotations = gaussians.get_rotation[indices]
    if hasattr(gaussians, "_opacity"):
        opacity = torch.sigmoid(gaussians._opacity[indices]).view(-1).detach()
    else:
        opacity = gaussians.get_opacity[indices].view(-1).detach()
    weights = (reliability_sample * opacity * reliable).detach()
    excess = F.relu(points[:, 2] + sigma * vertical_sigma(scales, rotations) - height - clearance)
    loss = (F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none", beta=1.) * weights).sum() / weights.sum().clamp_min(1e-12)
    return loss, (weights > 0).sum()


def resample_targets(depth, confidence, offset, base_grid=None):
    """Jitter weighted depth and confidence together, excluding invalid zeros."""
    h, w = depth.shape
    if offset.shape != (h, w, 2):
        raise ValueError("DSM subpixel offset must be HxWx2")
    if base_grid is None:
        yy, xx = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing="ij")
        base_grid = torch.stack((xx, yy), dim=-1).to(depth.dtype)
    coords = base_grid + offset.detach()
    grid = torch.stack(((2 * coords[..., 0] + 1) / w - 1, (2 * coords[..., 1] + 1) / h - 1), dim=-1)[None]
    packed = torch.stack((depth * confidence, confidence, (confidence > 0).to(confidence.dtype)))[None]
    sampled = F.grid_sample(packed, grid, align_corners=False, padding_mode="zeros")[0]
    # Do not blend supervision across a zero-weight occluder or raster edge.
    weights = torch.where(sampled[2] >= 1 - 1e-6, sampled[1], torch.zeros_like(sampled[1]))
    target = torch.where(weights > 0, sampled[0] / weights.clamp_min(1e-12), torch.zeros_like(weights))
    return target, weights


class DsmGeometrySupervisor:
    """Per-process accounting plus disk targets, 4-entry/128MiB CPU LRU, one GPU target."""
    max_cache_entries = 4
    max_cache_bytes = 128 * 1024 * 1024

    def __init__(self, prior, prior_path, opt, cache_dir, stage2=False):
        self.prior = prior
        self.config = _configuration(opt)
        self.stage2 = bool(stage2)
        self.prior_path = str(Path(prior_path).resolve())
        self.prior_sha256 = _file_sha256(self.prior_path)
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        height, valid, reliability = reliable_vertex_confidence(prior, self.config)
        self.reliability = torch.from_numpy(reliability)[None, None].to(prior.height.device)
        rows, cols = np.indices(height.shape)
        self.points = np.column_stack(((prior.x0 + cols * prior.gsd).ravel(), (prior.y0 - rows * prior.gsd).ravel(), height.ravel()))
        self.points[~valid.ravel(), 2] = 0  # No face ever references invalid geometry.
        cells = np.arange((prior.H - 1) * (prior.W - 1))
        top = cells // (prior.W - 1) * prior.W + cells % (prior.W - 1)
        faces = np.concatenate((np.stack((top, top + 1, top + prior.W), axis=1), np.stack((top + 1, top + prior.W + 1, top + prior.W), axis=1)))
        self.faces = np.ascontiguousarray(faces[valid.ravel()[faces].all(axis=1)])
        self.face_weights = reliability.ravel()[self.faces].min(axis=1)
        self.target_identity = {"algorithm": TARGET_ALGORITHM, "prior_sha256": self.prior_sha256,
                                "options": {name: self.config[name] for name in TARGET_OPTIONS}}
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._camera_keys = OrderedDict()
        self._device_target = None
        self._base_grid = None
        self._hits = self._misses = self._steps = self._updates = 0
        self._iteration_start = self._iteration_end = None
        device = prior.height.device
        self._loss_sums = torch.zeros(3, dtype=torch.float64, device=device)
        self._supported = torch.zeros(3, dtype=torch.int64, device=device)
        self._update_supported = torch.zeros(3, dtype=torch.int64, device=device)
        self._update_loss_sums = torch.zeros(3, dtype=torch.float64, device=device)
        self._support_sums = torch.zeros(3, dtype=torch.int64, device=device)
        self._update_support_sums = torch.zeros(3, dtype=torch.int64, device=device)
        self._weight_sums = torch.zeros(3, dtype=torch.float64, device=device)
        self._update_weight_sums = torch.zeros(3, dtype=torch.float64, device=device)
        self._pending = None

    def _key(self, camera):
        # Torch version counters detect calibration edits without a device sync on
        # every optimization step. Keep only a bounded collection of camera refs.
        values = [getattr(camera, name) for name in ("world_view_transform", "full_proj_transform")]
        token = tuple((id(v), v._version) if torch.is_tensor(v) else None for v in values)
        stamp = (token, int(camera.image_width), int(camera.image_height), float(getattr(camera, "znear", .01)))
        cached = self._camera_keys.get(id(camera))
        if all(torch.is_tensor(v) for v in values) and cached is not None and cached[0] is camera and cached[1] == stamp:
            self._camera_keys.move_to_end(id(camera))
            return cached[2]
        width, height, view, projection, near = camera_calibration(camera)
        key = _digest_json({**self.target_identity, "width": width, "height": height,
                            "view": view.tolist(), "projection": projection.tolist(), "near": near})
        self._camera_keys[id(camera)] = (camera, stamp, key)
        if len(self._camera_keys) > 256:
            self._camera_keys.popitem(last=False)
        return key

    def target_key(self, camera):
        return self._key(camera)

    def target(self, camera):
        """Return immutable CPU float32 depth/confidence for exact calibration."""
        key = self._key(camera)
        if key in self._cache:
            self._hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        path = self.cache_dir / f"{key}.npz"
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    if str(data["key"].item()) != key or str(data["algorithm"].item()) != TARGET_ALGORITHM:
                        raise ValueError("identity mismatch")
                    depth, confidence = data["depth"], data["confidence"]
                shape = (int(camera.image_height), int(camera.image_width))
                if (depth.shape != shape or confidence.shape != shape or depth.dtype != np.float32
                        or confidence.dtype != np.float32 or not np.isfinite(depth).all()
                        or not np.isfinite(confidence).all() or (depth < 0).any() or (confidence < 0).any()
                        or ((confidence > 0) & (depth <= 0)).any()):
                    raise ValueError("invalid target arrays")
            except Exception as error:
                raise ValueError(f"Corrupt DSM target cache {path}: {error}") from error
            self._hits += 1
        else:
            self._misses += 1
            depth, confidence = rasterize_triangles(self.points, self.faces, self.face_weights, camera,
                                                    self.config["dsm_target_min_view_cos"], self.config["dsm_target_border"])
            fd, temporary = tempfile.mkstemp(prefix=f".{key}.", suffix=".npz", dir=self.cache_dir)
            try:
                with os.fdopen(fd, "wb") as stream:
                    np.savez_compressed(stream, key=np.array(key), algorithm=np.array(TARGET_ALGORITHM), depth=depth, confidence=confidence)
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        depth.setflags(write=False)
        confidence.setflags(write=False)
        size = depth.nbytes + confidence.nbytes
        if size <= self.max_cache_bytes:
            while self._cache and (len(self._cache) >= self.max_cache_entries or self._cache_bytes + size > self.max_cache_bytes):
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old[0].nbytes + old[1].nbytes
            self._cache[key] = (depth, confidence)
            self._cache_bytes += size
        return depth, confidence

    def losses(self, render_pkg, gaussians, camera, iteration, image_mask=None, subpixel_offset=None):
        key = self._key(camera)
        reference = render_pkg["render_depth"]
        if self._device_target is None or self._device_target[0] != (key, reference.device):
            depth, confidence = self.target(camera)
            # Copy read-only cache arrays; one resident device target, never full
            # scene-size tensors per step or an unbounded GPU camera cache.
            self._device_target = ((key, reference.device), torch.tensor(depth, device=reference.device), torch.tensor(confidence, device=reference.device))
        target_depth, confidence = self._device_target[1:]
        if subpixel_offset is not None:
            shape = (*target_depth.shape, 2)
            if self._base_grid is None or self._base_grid.shape != shape or self._base_grid.device != reference.device:
                yy, xx = torch.meshgrid(torch.arange(shape[0], device=reference.device), torch.arange(shape[1], device=reference.device), indexing="ij")
                self._base_grid = torch.stack((xx, yy), dim=-1).float()
            target_depth, confidence = resample_targets(target_depth, confidence, subpixel_offset, self._base_grid)
        d, c, nd, nc = metric_depth_losses(reference, render_pkg["render_alpha"], target_depth, confidence,
                                          huber=self.config["dsm_depth_huber"], alpha_min=self.config["dsm_depth_alpha_min"], image_mask=image_mask)
        g, ng = geometry_guard(gaussians.guard_view() if hasattr(gaussians, "guard_view") else gaussians, self.prior, self.reliability, iteration,
                               sample=self.config["dsm_guard_sample"], clearance=self.config["dsm_guard_clearance"], sigma=self.config["dsm_guard_sigma"])
        warmup = self.config["dsm_geometry_warmup"]
        scale = self.config["dsm_geometry_stage2_scale"] if self.stage2 else min(1., max(0., iteration / max(warmup, 1)))
        coefficients = reference.new_tensor([self.config["lambda_dsm_depth"], self.config["lambda_dsm_coverage"], self.config["lambda_dsm_guard"]]) * scale
        losses = torch.stack((d, c, g))
        counts = torch.stack((nd, nc, ng)).detach()
        support = counts > 0
        # Counts mean loss terms actually enabled at this step, not merely a
        # configured lambda or points which never enter the optimizer.
        support = support & (coefficients > 0)
        detached = losses.detach().to(torch.float64)
        effective_weights = (coefficients * support).detach().to(torch.float64)
        self._support_sums += counts
        self._weight_sums += effective_weights
        self._loss_sums += detached
        self._supported += support.to(torch.int64)
        self._steps += 1
        self._iteration_start = iteration if self._iteration_start is None else self._iteration_start
        self._iteration_end = iteration
        self._pending = (support.detach(), detached, counts, effective_weights)
        total = (losses * coefficients).sum()
        logs = dict(zip(("dsm_depth_loss", "dsm_coverage_loss", "dsm_guard_loss"), losses.detach()))
        logs.update(dsm_depth_pixels=nd.detach(), dsm_coverage_pixels=nc.detach(), dsm_guard_points=ng.detach(), dsm_geometry_scale=reference.new_tensor(scale))
        logs.update(dict(zip(("dsm_depth_effective_weight", "dsm_coverage_effective_weight", "dsm_guard_effective_weight"), effective_weights)))
        return total, logs

    def record_optimizer_step(self):
        if self._pending is None:
            raise RuntimeError("DSM optimizer update has no unrecorded loss forward")
        support, losses, counts, effective_weights = self._pending
        self._update_supported += support.to(torch.int64)
        self._update_loss_sums += losses
        self._update_support_sums += counts
        self._update_weight_sums += effective_weights
        self._updates += 1
        self._pending = None

    def summary(self):
        names = ("depth", "coverage", "guard")
        sums = self._loss_sums.cpu().tolist()
        update_sums = self._update_loss_sums.cpu().tolist()
        support_sums = self._support_sums.cpu().tolist()
        update_support_sums = self._update_support_sums.cpu().tolist()
        weights = self._weight_sums.cpu().tolist()
        update_weights = self._update_weight_sums.cpu().tolist()
        return {"schema_version": 1, "enabled": True, "scope": "since_process_start", "stage2": self.stage2,
                "prior": {"path": self.prior_path, "sha256": self.prior_sha256},
                "config": self.config.copy(), "config_sha256": _digest_json(self.config), "target_algorithm": TARGET_ALGORITHM,
                "steps": self._steps, "optimizer_steps": self._updates,
                "iteration_start": self._iteration_start, "iteration_end": self._iteration_end,
                "supported_steps": dict(zip(names, self._supported.cpu().tolist())),
                "supported_optimizer_steps": dict(zip(names, self._update_supported.cpu().tolist())),
                "loss_sums": dict(zip(names, sums)), "loss_means": dict(zip(names, [v / max(self._steps, 1) for v in sums])),
                "optimizer_loss_sums": dict(zip(names, update_sums)),
                "optimizer_loss_means": dict(zip(names, [v / max(self._updates, 1) for v in update_sums])),
                "support_units": {"depth": "pixels", "coverage": "pixels", "guard": "gaussians"},
                "support_sums": dict(zip(names, support_sums)),
                "support_means": dict(zip(names, [v / max(self._steps, 1) for v in support_sums])),
                "optimizer_support_sums": dict(zip(names, update_support_sums)),
                "optimizer_support_means": dict(zip(names, [v / max(self._updates, 1) for v in update_support_sums])),
                "effective_weight_sums": dict(zip(names, weights)),
                "effective_weight_means": dict(zip(names, [v / max(self._steps, 1) for v in weights])),
                "optimizer_effective_weight_sums": dict(zip(names, update_weights)),
                "optimizer_effective_weight_means": dict(zip(names, [v / max(self._updates, 1) for v in update_weights])),
                "cache": {"directory": str(self.cache_dir), "hits": self._hits, "misses": self._misses,
                          "entries": len(self._cache), "bytes": self._cache_bytes,
                          "max_entries": self.max_cache_entries, "max_bytes": self.max_cache_bytes,
                          "identity": self.target_identity}}

    def save_summary(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(self.summary(), stream, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
