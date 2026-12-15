"""CPU behavioral tests: fixed geometry, real rasterization and autograd only."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from utils.dsm_prior import DSMPrior
from utils.dsm_geometry import (
    CONFIG_DEFAULTS, DsmGeometrySupervisor, camera_calibration, geometry_guard,
    metric_depth_losses, rasterize_triangles, reliable_vertex_confidence,
    resample_targets, rotating_indices, vertical_sigma,
)


def write_prior(path, *, height=None, confidence=None, holdout=None, valid=None, normal=None):
    shape = (9, 9)
    if height is None:
        height = np.zeros(shape, np.float32)
    if normal is None:
        normal = np.zeros(shape + (3,), np.float32)
        normal[..., 2] = 1
    np.savez(path, height_world=np.asarray(height, np.float32), normal=normal,
             confidence=np.ones(shape, np.float32) if confidence is None else confidence,
             valid=np.ones(shape, bool) if valid is None else valid,
             holdout=np.zeros(shape, bool) if holdout is None else holdout,
             edges=np.empty((0, 2), np.int64), x0=-4., y0=4., gsd=1.,
             sample_step=1, coarse_h=9, coarse_w=9)
    return DSMPrior.load(path)


def ortho_camera(size=9, shift=0.):
    view = torch.diag(torch.tensor([1., -1., -1., 1.], dtype=torch.float64))
    view[3, 0] = shift
    view[3, 2] = 10.
    projection = torch.eye(4, dtype=torch.float64)
    projection[0, 0] = projection[1, 1] = 2. / size
    projection[2, 2] = .01
    return SimpleNamespace(image_width=size, image_height=size,
                           world_view_transform=view, full_proj_transform=view @ projection,
                           znear=.01, uid=1, image_name="same-name")


def perspective_camera(size=9):
    projection = torch.zeros(4, 4, dtype=torch.float64)
    projection[0, 0] = projection[1, 1] = 1.
    projection[2, 2] = 100. / 99.99
    projection[2, 3] = 1.
    projection[3, 2] = -.01 * 100. / 99.99
    return SimpleNamespace(image_width=size, image_height=size,
                           world_view_transform=torch.eye(4, dtype=torch.float64),
                           full_proj_transform=projection, znear=.01)


def gaussians(points=((0., 0., 8.),), scales=None, rotations=None):
    xyz = torch.tensor(points, dtype=torch.float32).reshape(-1, 3).requires_grad_()
    n = len(xyz)
    scale = torch.full((n, 3), .2) if scales is None else torch.tensor(scales, dtype=torch.float32)
    rotation = torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1) if rotations is None else torch.tensor(rotations, dtype=torch.float32)
    return SimpleNamespace(get_xyz=xyz, _scaling=scale.log().requires_grad_(),
                           _rotation=rotation.requires_grad_(),
                           _opacity=torch.zeros(n, 1, requires_grad=True),
                           dsm_confidence=torch.zeros(n))


def supervisor(tmp_path, **options):
    path = tmp_path / "prior.npz"
    prior = write_prior(path)
    return DsmGeometrySupervisor(prior, path, SimpleNamespace(**options), tmp_path / "cache")


def test_perspective_camera_z_is_reciprocal_w_not_affine():
    points = np.array([[-4., -4., 2.], [8., -8., 4.], [0., 12., 6.]])
    depth, confidence = rasterize_triangles(points, [[0, 1, 2]], [1.], perspective_camera())
    # Center screen barycentrics are (1/4,1/4,1/2). Camera-Z must not
    # be interpolated affinely (which would give 4.5).
    expected = 1. / (.25 / 2. + .25 / 4. + .5 / 6.)
    assert confidence[4, 4] == 1.
    assert depth[4, 4] == pytest.approx(expected, rel=1e-6)
    assert abs(depth[4, 4] - 4.5) > .5
    # Independent analytic plane/ray intersection, not the rasterizer formula.
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    assert depth[4, 4] == pytest.approx(np.dot(normal, points[0]) / normal[2], rel=1e-6)


def test_registered_heightfield_orthographic_metric_plane(tmp_path):
    rows, cols = np.indices((9, 9))
    height = .1 * (cols - 4) + .15 * (4 - rows)
    path = tmp_path / "plane.npz"
    prior = write_prior(path, height=height)
    owner = DsmGeometrySupervisor(prior, path, SimpleNamespace(), tmp_path / "cache")
    depth, confidence = owner.target(ortho_camera())
    np.testing.assert_allclose(depth, 10. - height, atol=1e-6)
    assert (confidence[1:-1, 1:-1] > 0).all()
    assert not confidence[0].any() and not confidence[-1].any()
    assert not confidence[:, 0].any() and not confidence[:, -1].any()


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_zero_weight_foreground_remains_an_occluder(order):
    # Identical projected triangles, different camera-Z; front confidence zero.
    points = np.array([[-4., -4., 2.], [4., -4., 2.], [0., 4., 2.],
                       [-8., -8., 4.], [8., -8., 4.], [0., 8., 4.]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])[order]
    weights = np.array([0., 1.])[order]
    depth, confidence = rasterize_triangles(points, faces, weights, perspective_camera())
    assert depth[4, 4] == pytest.approx(2.)
    assert confidence[4, 4] == 0.


@pytest.mark.parametrize("field", ["holdout", "confidence", "normal", "height", "valid"])
def test_untrusted_dsm_geometry_and_actual_holes_are_distinct(tmp_path, field):
    options = {}
    if field == "holdout":
        options[field] = np.zeros((9, 9), bool)
        options[field][4, 4] = True
    elif field == "confidence":
        options[field] = np.ones((9, 9), np.float32)
        options[field][4, 4] = .1
    elif field == "normal":
        options[field] = np.zeros((9, 9, 3), np.float32)
        options[field][..., 2] = 1.
        options[field][4, 4] = [1., 0., 0.]
    elif field == "height":
        options[field] = np.zeros((9, 9), np.float32)
        options[field][4, 4] = 4.
    else:
        options[field] = np.ones((9, 9), bool)
        options[field][4, 4] = False
    path = tmp_path / "masked.npz"
    prior = write_prior(path, **options)
    owner = DsmGeometrySupervisor(prior, path, SimpleNamespace(dsm_target_border=0), tmp_path / "cache")
    depth, confidence = owner.target(ortho_camera())
    assert confidence[4, 4] == 0
    if field == "valid":
        assert depth[4, 4] == 0  # No invented geometry spanning a hole.
    else:
        assert depth[4, 4] == pytest.approx(6. if field == "height" else 10.)
    assert confidence[1, 1] > 0


def test_grazing_view_preserves_depth_but_disables_supervision():
    points = [[-2., -2., 1.], [2., -2., 1.], [0., 2., 4.]]
    depth, confidence = rasterize_triangles(points, [[0, 1, 2]], [1.], perspective_camera(), min_view_cos=.99)
    assert depth[4, 4] > 0
    assert confidence[4, 4] == 0


def test_near_plane_crossing_empty_and_subpixel_faces():
    camera = perspective_camera()
    points = [[-1., -1., -.5], [2., -1., 2.], [0., 2., 2.]]
    depth, confidence = rasterize_triangles(points, [[0, 1, 2]], [1.], camera)
    assert np.isfinite(depth).all() and (confidence > 0).any()
    assert depth[depth > 0].min() >= camera.znear - 1e-6
    tiny = [[.01, .01, 2.], [.0101, .01, 2.], [.01, .0101, 2.]]
    depth, confidence = rasterize_triangles(tiny, [[0, 1, 2]], [1.], camera)
    assert not depth.any() and not confidence.any()
    depth, confidence = rasterize_triangles(np.empty((0, 3)), np.empty((0, 3), np.int64), [], camera)
    assert not depth.any() and not confidence.any()


@pytest.mark.parametrize("fault", ["nan", "singular", "near", "size"])
def test_invalid_cameras_fail_deliberately(fault):
    camera = ortho_camera()
    if fault == "nan":
        camera.full_proj_transform[0, 0] = float("nan")
    elif fault == "singular":
        camera.world_view_transform.zero_()
    elif fault == "near":
        camera.znear = 0
    else:
        camera.image_width = 0
    with pytest.raises(ValueError):
        camera_calibration(camera)


def test_large_satellite_translation_is_not_a_singular_camera():
    camera = ortho_camera(shift=1e8)
    camera_calibration(camera)
    points = [[-1e8 - 3., 3., 0.], [-1e8 + 3., 3., 0.], [-1e8, -3., 0.]]
    depth, confidence = rasterize_triangles(points, [[0, 1, 2]], [1.], camera)
    assert confidence[4, 4] == 1 and depth[4, 4] == pytest.approx(10.)


def test_expected_depth_normalization_and_absolute_offset_not_alignment():
    alpha = torch.full((3, 4), .5)
    target = torch.full((3, 4), 10.)
    weight = torch.ones_like(target)
    depth_loss, coverage, nd, nc = metric_depth_losses(target * alpha, alpha, target, weight)
    assert depth_loss == 0
    assert coverage == pytest.approx((.95 - .5) ** 2)
    assert nd == nc == 12
    shifted, _, _, _ = metric_depth_losses((target + 10.) * alpha, alpha, target, weight)
    assert shifted == pytest.approx(9.5)  # A 10m absolute error cannot align away.
    default_mask_loss, _, _, default_mask_support = metric_depth_losses(
        target * alpha, alpha, target, weight, image_mask=torch.ones(1, 1, 1))
    assert default_mask_loss == 0 and default_mask_support == 12


def test_depth_gradients_and_opacity_escape_penalty_are_real():
    depth = torch.full((2, 2), 10., requires_grad=True)
    alpha = torch.full((2, 2), .5, requires_grad=True)
    target, weight = torch.full((2, 2), 10.), torch.ones(2, 2)
    loss, coverage, _, _ = metric_depth_losses(depth, alpha, target, weight)
    gd, ga = torch.autograd.grad(loss, (depth, alpha), retain_graph=True)
    assert (gd > 0).all() and (ga < 0).all()
    ca = torch.autograd.grad(coverage, alpha)[0]
    assert (ca < 0).all()
    zero_alpha = torch.zeros((2, 2), requires_grad=True)
    d, c, nd, nc = metric_depth_losses(depth, zero_alpha, target, weight)
    assert d == 0 and nd == 0 and nc == 4 and c > .9
    assert (torch.autograd.grad(c, zero_alpha)[0] < 0).all()


def test_fixed_masks_empty_support_and_nonfinite_render():
    target = torch.full((2, 3), 10.)
    weight = torch.tensor([[1., 0., 1.], [1., 1., 1.]])
    mask = torch.tensor([[1., 1., 0.], [0., 0., 0.]])
    depth = torch.full((2, 3), 20., requires_grad=True)
    alpha = torch.ones_like(depth)
    d, c, nd, nc = metric_depth_losses(depth, alpha, target, weight, image_mask=mask)
    assert d == 9.5 and c == 0 and nd == nc == 1
    grad = torch.autograd.grad(d, depth)[0]
    assert grad[0, 0] == 1 and grad.count_nonzero() == 1
    alpha[0, 0] = float("nan")
    d, c, nd, nc = metric_depth_losses(depth, alpha, target, weight, image_mask=mask)
    assert d == 0 and c > 0 and nd == 0 and nc == 1
    d, c, nd, nc = metric_depth_losses(depth, alpha, target, torch.zeros_like(weight))
    assert d == c == nd == nc == 0
    assert torch.isfinite(torch.autograd.grad(d + c, depth)[0]).all()


def test_jitter_weighted_resampling_and_occluder_boundary():
    depth = torch.tensor([[10., 20.], [10., 20.]])
    confidence = torch.tensor([[1., .5], [1., .5]])
    offset = torch.zeros(2, 2, 2)
    offset[:, 0, 0] = .5
    sampled, weights = resample_targets(depth, confidence, offset)
    torch.testing.assert_close(sampled[:, 0], torch.full((2,), 40. / 3.))
    torch.testing.assert_close(weights[:, 0], torch.full((2,), .75))
    # A zero-weight foreground does not become a background depth blend.
    confidence[:, 1] = 0
    sampled, weights = resample_targets(depth, confidence, offset)
    assert not weights[:, 0].any() and not sampled[:, 0].any()
    # Singleton raster also follows the native pixel-center convention.
    single, conf = resample_targets(torch.tensor([[7.]]), torch.ones(1, 1), torch.zeros(1, 1, 2))
    assert single.item() == 7 and conf.item() == 1


def test_all_lineage_guard_gradients_and_detached_opacity(tmp_path):
    owner = supervisor(tmp_path)
    g = gaussians(((0., 0., 8.), (1., 1., 7.)))
    assert not g.dsm_confidence.any()  # Both are non-DSM / newly grown lineages.
    loss, count = geometry_guard(g, owner.prior, owner.reliability, 0)
    assert count == 2 and loss > 0
    xyz_grad, scale_grad, opacity_grad = torch.autograd.grad(loss, (g.get_xyz, g._scaling, g._opacity), allow_unused=True)
    assert (xyz_grad[:, 2] > 0).all()
    assert (scale_grad[:, 2] > 0).all() and not scale_grad[:, :2].any()
    assert opacity_grad is None
    safe = gaussians(((0., 0., -1.),))
    loss, count = geometry_guard(safe, owner.prior, owner.reliability, 0)
    assert loss == 0 and count == 1  # Support is not synonymous with violation.
    assert torch.autograd.grad(loss, safe.get_xyz)[0].count_nonzero() == 0


def test_rotated_raw_covariance_changes_vertical_envelope_and_gradients():
    scales = torch.tensor([[1., 2., 3.]], requires_grad=True)
    identity = torch.tensor([[1., 0., 0., 0.]])
    torch.testing.assert_close(vertical_sigma(scales, identity), torch.tensor([3.]))
    halfturn = torch.tensor([[2. ** -.5, 0., 2. ** -.5, 0.]])
    torch.testing.assert_close(vertical_sigma(scales, halfturn), torch.tensor([1.]), atol=1e-6, rtol=1e-6)
    angle = torch.tensor(.4, requires_grad=True)
    q = torch.stack((torch.cos(angle / 2), angle * 0, torch.sin(angle / 2), angle * 0))[None]
    sigma = vertical_sigma(scales, q)
    expected = torch.sqrt(torch.sin(angle).square() + 9 * torch.cos(angle).square())
    torch.testing.assert_close(sigma[0], expected)
    assert torch.autograd.grad(sigma.sum(), angle)[0].abs() > 0


def test_guard_bounds_holes_and_height_discontinuity(tmp_path):
    path = tmp_path / "prior.npz"
    holdout = np.zeros((9, 9), bool)
    holdout[4, 4] = True
    prior = write_prior(path, holdout=holdout)
    _, _, conf = reliable_vertex_confidence(prior, CONFIG_DEFAULTS)
    reliability = torch.from_numpy(conf)[None, None]
    g = gaussians(((0., 0., 8.), (-4.01, 0., 8.), (3., 3., 8.)))
    loss, count = geometry_guard(g, prior, reliability, 0)
    assert count == 1 and loss > 0
    grad = torch.autograd.grad(loss, g.get_xyz)[0]
    assert not grad[:2].any() and grad[2, 2] > 0
    empty = gaussians(())
    loss, count = geometry_guard(empty, prior, reliability, 0)
    assert count == loss == 0
    height = np.zeros((9, 9), np.float32)
    height[:, 4:] = 4.
    prior = write_prior(path, height=height)
    _, _, conf = reliable_vertex_confidence(prior, CONFIG_DEFAULTS)
    assert not conf[:, 3:5].any()
    assert conf[4, 1] > 0


def test_rotating_sampler_is_bounded_complete_and_deterministic():
    count, limit = 1003, 100
    stride = 11
    seen = set()
    for iteration in range(stride):
        selected = rotating_indices(count, limit, iteration, "cpu")
        assert selected.numel() <= limit
        assert len(set(selected.tolist())) == selected.numel()
        torch.testing.assert_close(selected, rotating_indices(count, limit, iteration, "cpu"))
        seen.update(selected.tolist())
    assert seen == set(range(count))
    assert rotating_indices(0, 100, 0, "cpu").numel() == 0


def test_cache_identity_binds_calibration_options_and_prior_content(tmp_path):
    owner = supervisor(tmp_path)
    camera = ortho_camera()
    duplicate = ortho_camera()
    duplicate.uid, duplicate.image_name = 999, "different"
    assert owner.target_key(camera) == owner.target_key(duplicate)
    initial = owner.target_key(camera)
    camera.full_proj_transform[3, 0] += .1
    assert owner.target_key(camera) != initial  # Same UID, edited real matrix.
    assert owner.target_key(ortho_camera(size=11)) != initial
    alternate = DsmGeometrySupervisor(owner.prior, owner.prior_path, SimpleNamespace(dsm_target_border=0), owner.cache_dir)
    assert alternate.target_key(duplicate) != initial
    path = Path(owner.prior_path)
    new_prior = write_prior(path, height=np.ones((9, 9), np.float32))
    changed = DsmGeometrySupervisor(new_prior, path, SimpleNamespace(), owner.cache_dir)
    assert changed.target_key(duplicate) != initial
    assert changed.prior_sha256 != owner.prior_sha256


def test_cache_disk_roundtrip_corruption_and_bounded_lru(tmp_path):
    owner = supervisor(tmp_path)
    camera = ortho_camera()
    depth, confidence = owner.target(camera)
    assert not depth.flags.writeable and not confidence.flags.writeable
    fresh = DsmGeometrySupervisor(owner.prior, owner.prior_path, SimpleNamespace(), owner.cache_dir)
    actual = fresh.target(camera)
    np.testing.assert_array_equal(actual[0], depth)
    np.testing.assert_array_equal(actual[1], confidence)
    assert fresh.summary()["cache"]["hits"] == 1
    for shift in range(1, 8):
        owner.target(ortho_camera(shift=shift * .1))
    info = owner.summary()["cache"]
    assert info["entries"] <= info["max_entries"] and info["bytes"] <= info["max_bytes"]
    key = fresh.target_key(camera)
    (owner.cache_dir / f"{key}.npz").write_bytes(b"corrupt")
    uncached = DsmGeometrySupervisor(owner.prior, owner.prior_path, SimpleNamespace(), owner.cache_dir)
    with pytest.raises(ValueError, match="Corrupt DSM target cache"):
        uncached.target(camera)
    np.savez(owner.cache_dir / f"{key}.npz", key=np.array("wrong"), algorithm=np.array("wrong"), depth=depth, confidence=confidence)
    with pytest.raises(ValueError, match="identity mismatch"):
        uncached.target(camera)
    assert not list(owner.cache_dir.glob(".*.npz"))  # Atomic writes leave no debris.


def test_supervisor_real_losses_update_accounting_and_stage_scale(tmp_path):
    owner = supervisor(tmp_path)
    camera, g = ortho_camera(), gaussians()
    alpha = torch.full((1, 9, 9), .5, requires_grad=True)
    packet = {"render_depth": torch.full((1, 9, 9), 10., requires_grad=True), "render_alpha": alpha}
    total, logs = owner.losses(packet, g, camera, 500)
    expected = .05 * 9.5 + .05 * (.95 - .5) ** 2 + .005 * (8. + .4 - 3. - .5)
    assert total.detach() == pytest.approx(expected)
    assert logs["dsm_depth_pixels"] > 0 and logs["dsm_guard_points"] == 1
    grad = torch.autograd.grad(total, packet["render_depth"], retain_graph=True)[0]
    assert grad.count_nonzero() > 0
    owner.record_optimizer_step()
    owner.losses(packet, g, camera, 501)  # Native final forward, no optimizer step.
    receipt = owner.summary()
    assert receipt["scope"] == "since_process_start"
    assert receipt["steps"] == 2 and receipt["optimizer_steps"] == 1
    assert receipt["supported_optimizer_steps"] == dict(depth=1, coverage=1, guard=1)
    assert receipt["supported_steps"] == dict(depth=2, coverage=2, guard=2)
    assert receipt["iteration_start"] == 500 and receipt["iteration_end"] == 501
    assert receipt["support_means"]["depth"] == logs["dsm_depth_pixels"]
    assert receipt["optimizer_support_means"]["coverage"] == logs["dsm_coverage_pixels"]
    assert receipt["optimizer_support_means"]["guard"] == 1
    assert receipt["optimizer_support_sums"]["depth"] * 2 == receipt["support_sums"]["depth"]
    assert receipt["effective_weight_means"] == pytest.approx(dict(depth=.05, coverage=.05, guard=.005))
    assert receipt["optimizer_effective_weight_means"] == pytest.approx(receipt["effective_weight_means"])
    assert receipt["optimizer_loss_means"] == pytest.approx(receipt["loss_means"])
    config_bytes = json.dumps(receipt["config"], sort_keys=True, separators=(",", ":")).encode()
    assert receipt["config_sha256"] == hashlib.sha256(config_bytes).hexdigest()
    path = tmp_path / "dsm_geometry_summary.json"
    owner.save_summary(path)
    assert json.loads(path.read_text()) == receipt
    stage2 = DsmGeometrySupervisor(owner.prior, owner.prior_path, SimpleNamespace(), owner.cache_dir, stage2=True)
    stage2_total, _ = stage2.losses(packet, g, camera, 1)
    torch.testing.assert_close(stage2_total, total * .2)
    warm = DsmGeometrySupervisor(owner.prior, owner.prior_path, SimpleNamespace(), owner.cache_dir)
    warm_total, _ = warm.losses(packet, g, camera, 250)
    torch.testing.assert_close(warm_total, total * .5)
    with pytest.raises(RuntimeError):
        stage2.record_optimizer_step()
        stage2.record_optimizer_step()


@pytest.mark.parametrize("option,value", [("dsm_depth_huber", 0), ("dsm_guard_sample", 0),
                                         ("dsm_guard_sample", 65537),
                                         ("dsm_guard_sample", 2.5), ("dsm_depth_alpha_min", 1.1),
                                         ("lambda_dsm_depth", float("nan")), ("dsm_target_border", -1)])
def test_geometry_configuration_validation(tmp_path, option, value):
    with pytest.raises(ValueError):
        supervisor(tmp_path, **{option: value})
