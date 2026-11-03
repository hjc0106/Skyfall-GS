"""Check frozen CPU preparation, camera scaling, splits and offline FLUX shard headers."""

import argparse, json, sys
from pathlib import Path
import numpy as np
from plyfile import PlyData
from chaos_relight_prepare import load_frames, projection
from chaos_relight_common import sha, dump
from chaos_relight_flowedit import jobs_for


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("/datacc05/hongjiacheng/flux"))
    a = p.parse_args()
    root = a.root
    config = json.loads((root / "source_snapshot/plan.json").read_text())
    data = Path(config["dataset"])
    snapshot = root / "source_snapshot/original_camera_frames.json"
    original = {
        f["name"]: f
        for f in (
            json.loads(snapshot.read_text()) if snapshot.exists() else load_frames(data)
        )
    }
    split = json.loads((root / "data/split.json").read_text())
    seen = set()
    rng = np.random.default_rng(0)
    camera_error = 0
    for role, names in split.items():
        assert not seen.intersection(names)
        seen.update(names)
        exported = json.loads((root / f"data/transforms_{role}.json").read_text())[
            "frames"
        ]
        assert {Path(f["file_path"]).name for f in exported} == set(names)
        for f in exported:
            o = original[Path(f["file_path"]).name]
            assert o["original_role"] == ("test" if role == "test" else "train")
            np.testing.assert_array_equal(f["transform_matrix"], o["transform_matrix"])
            camera = np.array(f["transform_matrix"])
            pc = rng.uniform([-1, -1, 5], [1, 1, 10], (10, 3))
            world = pc @ camera[:3, :3].T + camera[:3, 3]
            uv, _ = projection(world, o)
            vv, _ = projection(world, f)
            error = np.max(abs(vv - uv * np.array([f["w"] / o["w"], f["h"] / o["h"]])))
            camera_error = max(camera_error, float(error))
            assert error < 1e-9
    assert len(seen) >= 64 and len(split["test"]) >= 8
    hashes = json.loads((root / "frozen_input_hashes.json").read_text())
    checked = 0
    for rel, digest in hashes.items():
        if rel in {
            "source_fused_model",
            "source_unfused_model",
            "source_split",
            "source_gps_coarse",
        }:
            continue
        assert sha(root / rel) == digest, rel
        checked += 1
    expected = json.loads((root / "geometry/frozen_field_hashes.json").read_text())
    import hashlib

    for name in ["G0_fused.ply", "G0_skyfall.ply", "G0_gsir_uncalibrated.ply"]:
        points = PlyData.read(root / "geometry" / name, mmap="r")["vertex"].data
        for key, digest in expected.items():
            assert (
                hashlib.sha256(np.ascontiguousarray(points[key]).tobytes()).hexdigest()
                == digest
            ), (name, key)
        for key in points.dtype.names:
            assert np.isfinite(points[key]).all(), (name, key)
    trajectories = {}
    for file, n in [("topdown", 288), ("horizontal_orbit", 432)]:
        frames = json.loads((root / f"trajectories/{file}.json").read_text())["frames"]
        assert len(frames) == n
        for f in frames:
            R = np.array(f["transform_matrix"])[:3, :3]
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-10)
            assert abs(np.linalg.det(R) - 1) < 1e-10
        trajectories[file] = n
    jobs = jobs_for(root)
    assert len(jobs) == 54
    for name in {j["image"] for j in jobs}:
        assert name in split["validation"]
        for profile in {j["profile"] for j in jobs}:
            candidates = [
                j for j in jobs if j["image"] == name and j["profile"] == profile
            ]
            assert len({j["seed"] for j in candidates}) == 1
    from safetensors import safe_open

    weights = []
    for component in ["transformer", "text_encoder_2"]:
        file = next((a.weights / component).glob("*.index.json"))
        index = json.loads(file.read_text())["weight_map"]
        headers = {}
        for shard in sorted(set(index.values())):
            with safe_open(
                a.weights / component / shard, framework="pt", device="cpu"
            ) as sf:
                headers[shard] = set(sf.keys())
            weights.append(
                {
                    "component": component,
                    "file": shard,
                    "bytes": (a.weights / component / shard).stat().st_size,
                }
            )
        for tensor, shard in index.items():
            assert tensor in headers[shard], tensor
    for component in ["text_encoder", "vae"]:
        files = list((a.weights / component).glob("*.safetensors"))
        assert files, component
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as sf:
                assert len(list(sf.keys())) > 0
            weights.append(
                {
                    "component": component,
                    "file": file.name,
                    "bytes": file.stat().st_size,
                }
            )
    report = {
        "CPU_checks_passed": True,
        "actual_split": {r: len(n) for r, n in split.items()},
        "camera_identity_preserved": True,
        "max_scaled_projection_difference_px": camera_error,
        "frozen_files_checked": checked,
        "geometry_frozen_fields_match_all_adapters": True,
        "trajectories": trajectories,
        "FlowEdit_planned_jobs": len(jobs),
        "FlowEdit_seed_shared_across_n_max_comparison": True,
        "FLUX_shard_header_checks": weights,
        "GPU_tests_run": False,
        "import_render_gate_passed": False,
        "training_started": False,
    }
    dump(root / "audit/CPU_verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
