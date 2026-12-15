import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from refinement.native_sr import NativeSRCoverage, load_native_sr_supervision
from refinement.hybrid_depth import masked_pearson_depth_loss


@pytest.fixture
def sr_manifest(tmp_path):
    checkpoint = tmp_path / "producer.pth"
    checkpoint.write_bytes(b"checkpoint identity for manifest validation")
    raster = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    Image.fromarray(raster).save(tmp_path / "target.png")
    camera = {
        "uid": 1000, "image_name": "zoom_2", "image_width": 4, "image_height": 3,
        "fov_x": 0.8, "fov_y": 0.6, "cx": 0.1, "cy": -0.2,
        "R": np.eye(3).tolist(), "T": [0.0, 0.0, 5.0],
    }
    sample = {
        "sample_id": "view0_zoom2", "view_id": "view0", "zoom_factor": 2,
        "zoom_camera": camera, "image_path": "target.png", "base_raster": [4, 3],
        "backend": {"backend": "dloral", "raw_output_size": [4, 3], "requested_size": [4, 3]},
    }
    manifest = {"schema_version": 1, "kind": "skyfall_scene_zoom",
                "base_checkpoint": "producer.pth", "levels": [{"zoom_factor": 2, "samples": [sample]}]}
    path = tmp_path / "supervision.json"
    path.write_text(json.dumps(manifest))
    return path, checkpoint, manifest, raster


def test_coverage_counts_only_explicit_optimizer_updates(tmp_path):
    coverage = NativeSRCoverage({"targets": [
        {"sample_id": "a", "optimizer_updates": 0}, {"sample_id": "b", "optimizer_updates": 0},
    ]})
    coverage.record_update(SimpleNamespace(sample_id="a"), synthetic=True)
    coverage.record_update(SimpleNamespace(), synthetic=False)
    assert not coverage.write(tmp_path, start_iteration=30000, end_iteration=30004)
    partial = json.loads((tmp_path / "native_sr_coverage.json").read_text())
    assert partial["optimizer_updates"] == 2
    assert partial["photo_optimizer_updates"] == 1
    assert partial["visited_target_count"] == 1
    assert partial["checkpoint"] is None
    coverage.record_update(SimpleNamespace(sample_id="b"), synthetic=True)
    assert coverage.write(tmp_path, start_iteration=30000, end_iteration=30004, checkpoint="student.pth")
    assert coverage.receipt["coverage_complete"]
    assert coverage.receipt["target_optimizer_updates"] == 2


def test_refuses_different_student_checkpoint(sr_manifest, tmp_path):
    path, producer, _, _ = sr_manifest
    student = tmp_path / "different.pth"
    student.write_bytes(b"different GS checkpoint")
    with pytest.raises(ValueError, match="identity differs"):
        load_native_sr_supervision(path, zoom=2, start_checkpoint=student,
                                   producer_checkpoint=producer, device="cpu")


def test_refuses_resized_teacher_raster(sr_manifest):
    path, checkpoint, manifest, _ = sr_manifest
    manifest["levels"][0]["samples"][0]["backend"]["raw_output_size"] = [8, 6]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unresized SR raster"):
        load_native_sr_supervision(path, zoom=2, start_checkpoint=checkpoint,
                                   producer_checkpoint=checkpoint, device="cpu")


def test_finite_positive_depth_excludes_moge_infinity_without_skipping_gradient():
    target = torch.tensor([1.0, float("inf"), 2.0, 4.0, 0.0])
    prediction = torch.tensor([1.1, 8.0, 2.2, 3.8, 5.0], requires_grad=True)
    loss, support = masked_pearson_depth_loss(target, prediction)
    assert support == 3
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[1] == 0 and prediction.grad[4] == 0
    assert prediction.grad[[0, 2, 3]].abs().sum() > 0
