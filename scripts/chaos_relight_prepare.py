"""CPU-only local relighting preparation. Visibility/import gates remain pending GPU."""

import argparse, concurrent.futures, hashlib, json, math, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
from scipy.special import expit, logit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from chaos_relight_common import apply, dump, sha


def load_frames(data):
    out = []
    for role in ["train", "test"]:
        for frame in json.loads((data / f"transforms_{role}.json").read_text())[
            "frames"
        ]:
            out.append(
                dict(frame, original_role=role, name=Path(frame["file_path"]).name)
            )
    return sorted(out, key=lambda f: f["name"])


def projection(points, f):
    c = apply(points, np.linalg.inv(f["transform_matrix"]))
    uv = np.c_[
        f["fl_x"] * c[:, 0] / np.maximum(c[:, 2], 1e-9) + f["cx"],
        f["fl_y"] * c[:, 1] / np.maximum(c[:, 2], 1e-9) + f["cy"],
    ]
    valid = (
        (c[:, 2] > 0.01)
        & (uv[:, 0] >= 2)
        & (uv[:, 0] < f["w"] - 2)
        & (uv[:, 1] >= 2)
        & (uv[:, 1] < f["h"] - 2)
    )
    return uv, valid


def choose(candidates, n, support, camera_centers, score):
    if len(candidates) < n:
        raise RuntimeError(f"Insufficient eligible cameras: {len(candidates)} < {n}")
    remaining = list(candidates)
    selected = []
    counts = np.zeros(support.shape[1])
    while len(selected) < n:
        values = []
        for i in remaining:
            coverage = np.sum(support[i] / (1 + counts)) / support.shape[1]
            spread = (
                0
                if not selected
                else min(
                    np.linalg.norm(camera_centers[i] - camera_centers[j])
                    for j in selected
                )
            )
            values.append(
                coverage * (0.9 + 0.1 * score[i]) + 0.03 * min(spread / 20, 1)
            )
        k = int(np.argmax(values))
        i = remaining.pop(k)
        selected.append(i)
        counts += support[i]
    return selected


def pose(eye, target, up):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    m = np.eye(4)
    m[:3, :3] = np.stack([right, down, forward], 1)
    m[:3, 3] = eye
    return m


def fixed_diverse_views(candidates, frames, centers, coverage, width, n=6):
    selected = [max(candidates, key=lambda i: coverage[i])]
    while len(selected) < n:

        def value(i):
            R = np.array(frames[i]["transform_matrix"])[:3, :3]
            distances = []
            for j in selected:
                Q = np.array(frames[j]["transform_matrix"])[:3, :3]
                angle = np.arccos(np.clip((np.trace(R.T @ Q) - 1) / 2, -1, 1)) / np.pi
                distances.append(
                    np.linalg.norm(centers[i] - centers[j]) / width + angle
                )
            return min(distances) * (0.5 + 0.5 * coverage[i])

        selected.append(max([i for i in candidates if i not in selected], key=value))
    return selected


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        type=Path,
        default=REPO / "configs/chaos_canyon_relighting_pilot.json",
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--source-model", type=Path)
    p.add_argument("--registration-cache", type=Path)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    data = a.dataset or Path(config["dataset"])
    model = a.source_model or Path(config["source_model"])
    root = a.output or Path(config["proposed_output_root"])
    root.mkdir(exist_ok=False)
    config.update(
        dataset=str(data), source_model=str(model), proposed_output_root=str(root)
    )
    for name in ["data/images", "geometry", "audit", "trajectories", "source_snapshot"]:
        (root / name).mkdir(parents=True)
    dump(
        root / "status.json",
        {
            "state": "CPU_preparation_in_progress",
            "training_started": False,
            "registration_accepted": False,
        },
    )
    dump(root / "source_snapshot/plan.json", config)
    shutil.copy2(__file__, root / "source_snapshot/chaos_relight_prepare.py")
    frames = load_frames(data)
    anchor = next(f for f in frames if f["name"] == "DJI_0180.JPG")
    registration = a.registration_cache or Path(
        config.get(
            "registration_cache",
            str(
                data.parent
                / "chaos_canyon_experiments/GEOMETRY_INIT_COLMAP_v1/registration"
            ),
        )
    )
    config["registration_cache"] = str(registration)
    dump(root / "source_snapshot/plan.json", config)
    dump(root / "source_snapshot/original_camera_frames.json", frames)
    gps = np.load(registration / "gps_coarse.npz")["local_to_source_guess"]
    scale = np.cbrt(np.linalg.det(gps[:3, :3]))
    rotation = gps[:3, :3] / scale
    sparse = np.load(registration / "colmap_points_local.npy")
    uv, valid = projection(sparse, anchor)
    ray_mask = valid & (np.linalg.norm(uv - [551, 476.5], axis=1) < 8)
    cam = apply(sparse[ray_mask], np.linalg.inv(anchor["transform_matrix"]))
    z = np.median(cam[:, 2])
    center_local = apply(
        np.array(
            [
                [
                    (551 - anchor["cx"]) / anchor["fl_x"] * z,
                    (476.5 - anchor["cy"]) / anchor["fl_y"] * z,
                    z,
                ]
            ]
        ),
        np.array(anchor["transform_matrix"]),
    )[0]
    center = apply(center_local[None], gps)[0]
    fused = PlyData.read(model / "fused_30000.ply", mmap="r")["vertex"].data
    xyz = np.stack([fused[k] for k in ["x", "y", "z"]], 1)
    approx = apply(xyz, gps) - center
    proposals = []
    for width in [150, 130, 110, 90, 70, 50]:
        core = (abs(approx[:, 0]) <= width / 2) & (abs(approx[:, 1]) <= width / 2)
        context = (abs(approx[:, 0]) <= width / 2 + 20) & (
            abs(approx[:, 1]) <= width / 2 + 20
        )
        proposals.append(
            {
                "core_width_estimated_m": width,
                "core_gaussians": int(core.sum()),
                "context_gaussians": int(context.sum()),
            }
        )
        if 500000 <= context.sum() <= 1500000:
            break
    else:
        raise RuntimeError("No complete local geometry meets point budget")
    ids = np.flatnonzero(context)
    local = fused[ids].copy()
    local_xyz = xyz[ids]
    local_enu = approx[ids]
    is_core = core[ids]
    np.save(root / "geometry/source_gaussian_indices.npy", ids)
    np.save(root / "geometry/core_membership.npy", is_core)
    PlyData([PlyElement.describe(local, "vertex")]).write(
        root / "geometry/G0_fused.ply"
    )
    sky = np.empty(len(local), dtype=list(local.dtype.descr) + [("filter_3D", "<f4")])
    for name in local.dtype.names:
        sky[name] = local[name]
    sky["filter_3D"] = 0.0
    PlyData([PlyElement.describe(sky, "vertex")]).write(
        root / "geometry/G0_skyfall.ply"
    )
    source_raw = model / "point_cloud/iteration_30000/point_cloud.ply"
    raw = PlyData.read(source_raw, mmap="r")["vertex"].data
    if len(raw) != len(fused):
        raise ValueError("Source raw/fused count mismatch")
    raw_local = raw[ids].copy()
    for k in ["x", "y", "z"]:
        np.testing.assert_array_equal(raw_local[k], local[k])
    PlyData([PlyElement.describe(raw_local, "vertex")]).write(
        root / "geometry/G0_source_unfused.ply"
    )
    s = np.stack([raw_local[f"scale_{k}"] for k in range(3)], 1)
    filtered = np.sqrt(np.exp(2 * s) + raw_local["filter_3D"][:, None] ** 2)
    effective_opacity = expit(raw_local["opacity"]) * np.prod(
        np.exp(s) / filtered, axis=1
    )
    bake = {
        "max_effective_scale_difference": float(
            np.max(
                abs(
                    filtered
                    - np.exp(np.stack([local[f"scale_{k}"] for k in range(3)], 1))
                )
            )
        ),
        "max_effective_opacity_difference": float(
            np.max(abs(effective_opacity - expit(local["opacity"])))
        ),
        "render_pair_psnr_db": None,
        "render_pair_gate_passed": False,
        "note": "CPU parameter identity check only; both Skyfall and GS-IR RGB render pair checks pending GPU.",
    }
    # Independent normal prior only; calibration has not happened.
    extra = (
        [(f"normal_{k}", "<f4") for k in range(3)]
        + [(f"albedo_{k}", "<f4") for k in range(3)]
        + [("roughness", "<f4"), ("metallic", "<f4")]
    )
    ir = np.empty(len(local), dtype=list(local.dtype.descr) + extra)
    for name in local.dtype.names:
        ir[name] = local[name]
    up = rotation.T @ np.array([0.0, 0.0, 1.0])
    for k in range(3):
        ir[f"normal_{k}"] = up[k]
        ir[f"albedo_{k}"] = logit(
            np.clip(0.28209479177387814 * local[f"f_dc_{k}"] + 0.5, 0.02, 0.98)
        )
    ir["roughness"] = logit(0.8)
    ir["metallic"] = -20.0
    PlyData([PlyElement.describe(ir, "vertex")]).write(
        root / "geometry/G0_gsir_uncalibrated.ply"
    )
    # One high-opacity representative per 2 m XY cell, for approximate coverage only.
    core_ids = np.flatnonzero(is_core)
    bins = np.floor((local_enu[core_ids, :2] + width / 2) / 2).astype(int)
    cell = bins[:, 1] * (math.ceil(width / 2) + 1) + bins[:, 0]
    order = np.lexsort((-local["opacity"][core_ids], cell))
    _, first = np.unique(cell[order], return_index=True)
    proxy_ids = core_ids[order[first]]
    proxy = local_xyz[proxy_ids]
    np.save(root / "audit/core_coverage_proxy_local.npy", proxy)
    support = []
    coverage = []
    for f in frames:
        _, ok = projection(proxy, f)
        support.append(ok)
        coverage.append(float(ok.mean()))
    support = np.array(support)
    camera_centers = np.array([np.array(f["transform_matrix"])[:3, 3] for f in frames])
    camera_centers = apply(camera_centers, gps)

    def image_quality(f):
        import cv2

        with Image.open(data / f["file_path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((768, 768))
            gray = np.array(im.convert("L"))
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            return sharp

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        sharp = np.array(list(pool.map(image_quality, frames)))
    score = np.clip(sharp / max(np.median(sharp), 1), 0, 2) / 2
    excluded = {
        "DJI_0806.JPG": "artificial object / close occlusion flagged by plan",
        "DJI_0808.JPG": "landing-pad close view flagged by plan",
    }
    eligible = [
        i
        for i, f in enumerate(frames)
        if coverage[i] >= 0.15 and sharp[i] >= 10 and f["name"] not in excluded
    ]
    test_pool = [i for i in eligible if frames[i]["original_role"] == "test"]
    train_pool = [i for i in eligible if frames[i]["original_role"] == "train"]
    if len(test_pool) < 8 or len(eligible) < 64 or len(train_pool) < 24:
        raise RuntimeError(
            f"Coverage minimum not met: train pool {len(train_pool)}, test pool {len(test_pool)}"
        )
    test = choose(test_pool, min(12, len(test_pool)), support, camera_centers, score)
    validation = choose(train_pool, 12, support, camera_centers, score)
    train = choose(
        [i for i in train_pool if i not in validation],
        min(72, len(train_pool) - 12),
        support,
        camera_centers,
        score,
    )
    if len(train) + len(validation) + len(test) < 64:
        raise RuntimeError("Selected split below minimum64")
    selected = {"train": train, "validation": validation, "test": test}
    fixed = fixed_diverse_views(validation, frames, camera_centers, coverage, width)
    audit = []
    for i, f in enumerate(frames):
        role = next((r for r, ix in selected.items() if i in ix), None)
        reason = (
            "selected"
            if role
            else excluded.get(
                f["name"],
                (
                    "insufficient projected overlap"
                    if coverage[i] < 0.15
                    else (
                        "low sharpness"
                        if sharp[i] < 10
                        else "not selected by coverage/view spread budget"
                    )
                ),
            )
        )
        audit.append(
            {
                "name": f["name"],
                "original_role": f["original_role"],
                "assigned_role": role,
                "projected_proxy_fraction": coverage[i],
                "laplacian_variance_768": float(sharp[i]),
                "reason": reason,
            }
        )
    dump(root / "audit/all_675_views.json", audit)
    for role, indices in selected.items():
        exported = []
        for i in indices:
            f = frames[i]
            new = {k: v for k, v in f.items() if k not in ["original_role", "name"]}
            path = root / "data/images" / f["name"]
            with Image.open(data / f["file_path"]) as im:
                w, h = im.size
                ww = 768
                hh = round(h * ww / w)
                im.convert("RGB").resize((ww, hh), Image.Resampling.LANCZOS).save(
                    path, quality=97, subsampling=0
                )
            for k in ["fl_x", "cx"]:
                new[k] *= ww / w
            for k in ["fl_y", "cy"]:
                new[k] *= hh / h
            new.update(w=ww, h=hh, file_path="images/" + f["name"])
            exported.append(new)
        dump(
            root / f"data/transforms_{role}.json",
            {
                "camera_convention": "OpenCV c2w; existing COLMAP local coordinates, no renormalization",
                "frames": exported,
            },
        )
    split = {
        role: [frames[i]["name"] for i in indices] for role, indices in selected.items()
    }
    dump(root / "data/split.json", split)
    dump(
        root / "data/fixed_views.json",
        {
            "names": [frames[i]["name"] for i in fixed],
            "role": "validation",
            "selection": "farthest camera pose (position and rotation) weighted by core coverage; frozen before editing",
            "training_light_anchors": [
                frames[i]["name"]
                for i in choose(train, 8, support, camera_centers, score)
            ],
        },
    )
    # Local trajectories use GPS-derived approximate up and scale, not LAS alignment.
    inverse = np.linalg.inv(gps)
    up_source = np.array([0.0, 0.0, 1.0])
    terrain_zmax = float(np.percentile(local_enu[is_core, 2], 99.9))
    trajs = {}
    for label, count in [("topdown", 288), ("horizontal_orbit", 432)]:
        sequence = []
        for t in np.linspace(0, 1, count, endpoint=label == "topdown"):
            if label == "topdown":
                eye_source = center + np.array(
                    [(t - 0.5) * width * 1.1, 0, terrain_zmax + width * 1.1]
                )
                target_source = center + np.array([(t - 0.5) * width * 0.35, 0, 0.0])
                up_hint = np.array([0.0, 1.0, 0.0])
            else:
                eye_source = center + np.array(
                    [
                        width * 1.1 * np.cos(t * 2 * np.pi),
                        width * 1.1 * np.sin(t * 2 * np.pi),
                        terrain_zmax + 20,
                    ]
                )
                target_source = center
                up_hint = up_source
            eye = apply(eye_source[None], inverse)[0]
            target = apply(target_source[None], inverse)[0]
            hint = rotation.T @ up_hint
            sequence.append(
                {
                    "transform_matrix": pose(eye, target, hint).tolist(),
                    "w": 768,
                    "h": 576,
                    "fl_x": 665.1075101064489,
                    "fl_y": 665.1075101064489,
                    "cx": 384.0,
                    "cy": 288.0,
                }
            )
        dump(
            root / f"trajectories/{label}.json",
            {"fps": 24, "frames": sequence, "novel_view_coverage_unverified": True},
        )
        trajs[label] = count
    profiles = config["illumination"]["profiles"]
    for profile in profiles.values():
        az, el = np.radians([profile["azimuth_degrees"], profile["elevation_degrees"]])
        enu = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
        profile["toward_light_local"] = (rotation.T @ enu).tolist()
    dump(
        root / "illumination.json",
        {
            "profiles": profiles,
            "orientation": "GPS coarse, unaccepted geographic calibration",
            "original_light_fitted": False,
        },
    )
    enu_from_local = gps.copy()
    enu_from_local[:3, 3] -= center
    dump(
        root / "coordinate_transform.json",
        {
            "T_approx_ENU_centered_from_local": enu_from_local.tolist(),
            "T_local_from_approx_ENU_centered": np.linalg.inv(enu_from_local).tolist(),
            "source_GPS_coarse_matrix": gps.tolist(),
            "scale_estimated_m_per_local_unit": float(scale),
            "anchor_local": center_local.tolist(),
            "anchor_support_points": int(ray_mask.sum()),
            "core_width_estimated_m": width,
            "context_estimated_m": 20,
            "accepted_geographic_registration": False,
        },
    )
    hashes = {}
    for path in sorted((root / "geometry").glob("*")):
        hashes[str(path.relative_to(root))] = sha(path)
    for path in sorted((root / "data").rglob("*")):
        if path.is_file():
            hashes[str(path.relative_to(root))] = sha(path)
    for path in [
        root / "coordinate_transform.json",
        root / "illumination.json",
        root / "source_snapshot/original_camera_frames.json",
        *sorted((root / "trajectories").glob("*.json")),
    ]:
        hashes[str(path.relative_to(root))] = sha(path)
    hashes["source_fused_model"] = sha(model / "fused_30000.ply")
    hashes["source_unfused_model"] = sha(source_raw)
    hashes["source_split"] = sha(data / "split.json")
    hashes["source_gps_coarse"] = sha(registration / "gps_coarse.npz")
    dump(root / "frozen_input_hashes.json", hashes)
    field_hashes = {
        k: hashlib.sha256(np.ascontiguousarray(local[k]).tobytes()).hexdigest()
        for k in [
            "x",
            "y",
            "z",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
            "opacity",
        ]
    }
    dump(root / "geometry/frozen_field_hashes.json", field_hashes)
    cov = {
        r: {
            "proxy_cells": len(proxy),
            "seen_by_2_or_more_views_fraction": float((support[ix].sum(0) >= 2).mean()),
            "unseen_fraction": float((support[ix].sum(0) == 0).mean()),
        }
        for r, ix in selected.items()
    }
    summary = {
        "state": "CPU_prepared_pending_GPU_visibility_and_import_gate",
        "source_gaussians": len(fused),
        "context_gaussians": len(local),
        "core_gaussians": int(is_core.sum()),
        "roi_proposals": proposals,
        "actual_split": {r: len(ix) for r, ix in selected.items()},
        "projected_core_support": cov,
        "support_warning": "Frustum/proxy diagnostic only, ignores occlusion; GPU alpha/depth masks and coverage audit pending. Camera/geometry data frozen, masks not frozen.",
        "bake_check": bake,
        "trajectories": trajs,
        "normal_calibrated": False,
        "gsir_import_validated": False,
        "training_started": False,
        "registration_accepted": False,
    }
    dump(root / "audit/preparation.json", summary)
    dump(root / "status.json", summary)
    sheet = Image.new("RGB", (768 * 3, 610 * 2), "white")
    draw = ImageDraw.Draw(sheet)
    for j, i in enumerate(fixed):
        im = Image.open(root / "data/images" / frames[i]["name"])
        sheet.paste(im, ((j % 3) * 768, (j // 3) * 610 + 25))
        draw.text(
            ((j % 3) * 768 + 6, (j // 3) * 610 + 5),
            frames[i]["name"] + " validation",
            fill="black",
        )
    sheet.save(root / "audit/six_validation_views.jpg", quality=93)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
