"""Unit tests for low-frequency 3D spatial ToneGrid (`scene/tone_grid.py`)."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from scene.tone_grid import C0, ToneGrid, ToneWrappedMLP, install_tone_grid


class _DummyMLP(nn.Module):
    def forward(self, gemb, aemb, color, viewdir=None):
        return color.clone()


class _DummyGaussians:
    def __init__(self, xyz: torch.Tensor, max_sh_degree: int = 1):
        self._xyz = xyz
        self.max_sh_degree = max_sh_degree
        self.appearance_mlp = _DummyMLP()

    @property
    def get_xyz(self) -> torch.Tensor:
        return self._xyz


def test_tone_grid_zero_init_exact_identity():
    torch.manual_seed(0)
    xyz = torch.randn(128, 3) * 10.0
    grid = ToneGrid(xyz, voxel_m=4.0)
    gain, bias = grid()
    assert gain.shape == (128, 3)
    assert bias.shape == (128, 3)
    assert torch.equal(gain, torch.ones_like(gain))
    assert torch.equal(bias, torch.zeros_like(bias))
    assert float(grid.tv().item()) == 0.0

    g = _DummyGaussians(xyz, max_sh_degree=1)
    shdim = (g.max_sh_degree + 1) ** 2
    raw = torch.randn(128, shdim * 3)
    raw_out = g.appearance_mlp(None, None, raw)
    install_tone_grid(g, grid)
    wrapped_out = g.appearance_mlp(None, None, raw)
    assert torch.equal(wrapped_out, raw_out)


def test_tone_grid_dc_only_bias_and_tv():
    torch.manual_seed(1)
    xyz = torch.randn(64, 3) * 5.0
    grid = ToneGrid(xyz, voxel_m=2.0)
    with torch.no_grad():
        grid.grid[:, :3].fill_(0.1)  # uniform log_g = 0.1
        grid.grid[:, 3:].fill_(0.05)  # uniform bias = 0.05
    assert float(grid.tv().item()) == pytest.approx(0.0, abs=1e-7)

    with torch.no_grad():
        grid.grid[0, 0, 0, 0, 0] = 0.5
    assert float(grid.tv().item()) > 0.0

    # Verify uniform gain scales all SH bands and bias only affects DC (band 0)
    grid_u = ToneGrid(xyz, voxel_m=2.0)
    with torch.no_grad():
        grid_u.grid[:, :3].fill_(0.2)
        grid_u.grid[:, 3:].fill_(0.1)
    wrapper = ToneWrappedMLP(_DummyMLP(), grid_u, shdim=4)
    raw = torch.randn(64, 4, 3)
    out = wrapper(None, None, raw.reshape(64, 12)).reshape(64, 4, 3)
    expected_gain = torch.exp(torch.tensor(0.2))
    expected_dc = raw[:, 0, :] * expected_gain + (0.1 / C0)
    expected_rest = raw[:, 1:, :] * expected_gain
    assert torch.allclose(out[:, 0, :], expected_dc, atol=1e-5)
    assert torch.allclose(out[:, 1:, :], expected_rest, atol=1e-5)


def test_tone_grid_state_roundtrip_and_subset_guard():
    torch.manual_seed(2)
    xyz = torch.randn(96, 3) * 8.0
    grid = ToneGrid(xyz, voxel_m=2.0)
    with torch.no_grad():
        grid.grid.normal_(0.0, 0.02)
    restored = ToneGrid.from_state({"state": grid.state()}, xyz)
    g1, b1 = grid()
    g2, b2 = restored()
    assert torch.equal(g1, g2)
    assert torch.equal(b1, b2)

    wrapper = ToneWrappedMLP(_DummyMLP(), restored, shdim=4)
    with pytest.raises(AssertionError, match="full point cloud"):
        wrapper(None, None, torch.randn(32, 12))
