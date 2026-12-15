#!/usr/bin/env python3
"""Low-frequency 3D spatial gain/bias tone grid wrapping GaussianModel.appearance_mlp."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

C0 = 0.28209479177387814


class ToneGrid(nn.Module):
    def __init__(self, xyz: torch.Tensor, voxel_m: float, state: dict | None = None):
        super().__init__()
        self.voxel_m = float(voxel_m)
        self.n_points = int(xyz.shape[0])

        if state is None:
            n = xyz.shape[0]
            if n > 2_000_000:
                gen = torch.Generator(device='cpu').manual_seed(0)
                idx = torch.randperm(n, generator=gen)[:2_000_000].to(xyz.device)
                sub = xyz[idx]
            else:
                sub = xyz
            sub_np = sub.detach().float().cpu().numpy()
            q_lo = np.quantile(sub_np, 0.005, axis=0)
            q_hi = np.quantile(sub_np, 0.995, axis=0)
            lo_np = q_lo.astype(np.float32) - self.voxel_m
            hi_np = q_hi.astype(np.float32) + self.voxel_m
            res = [max(2, int(math.ceil(float(hi_np[k] - lo_np[k]) / self.voxel_m))) for k in range(3)]
            w, h, d = res
            lo = torch.tensor(lo_np, dtype=torch.float32, device=xyz.device)
            hi = torch.tensor(hi_np, dtype=torch.float32, device=xyz.device)
            self.grid = nn.Parameter(torch.zeros((1, 6, d, h, w), dtype=torch.float32, device=xyz.device))
        else:
            assert int(state['n_points']) == self.n_points, (
                f"n_points mismatch: state={state['n_points']} vs xyz={self.n_points}"
            )
            self.voxel_m = float(state['voxel_m'])
            res = [int(x) for x in state['res']]
            lo = state['lo'].to(device=xyz.device, dtype=torch.float32)
            hi = state['hi'].to(device=xyz.device, dtype=torch.float32)
            self.grid = nn.Parameter(state['grid'].to(device=xyz.device, dtype=torch.float32).clone())

        self.res = res  # [W, H, D] corresponding to (x, y, z)
        self.register_buffer('lo', lo)
        self.register_buffer('hi', hi)
        coords = ((xyz.detach().float() - lo) / (hi - lo).clamp(min=1e-6) * 2.0 - 1.0).clamp(-1.0, 1.0)
        self.register_buffer('coords', coords.view(1, 1, 1, self.n_points, 3))

    def forward(self):
        s = F.grid_sample(self.grid, self.coords, mode='bilinear', padding_mode='border', align_corners=True)
        s = s[0, :, 0, 0, :].transpose(0, 1).contiguous()  # [N, 6]
        gain = torch.exp(s[:, :3])
        bias = s[:, 3:]
        return gain, bias

    def tv(self) -> torch.Tensor:
        g = self.grid
        dz = (g[:, :, 1:, :, :] - g[:, :, :-1, :, :]).square().mean()
        dy = (g[:, :, :, 1:, :] - g[:, :, :, :-1, :]).square().mean()
        dx = (g[:, :, :, :, 1:] - g[:, :, :, :, :-1]).square().mean()
        return (dz + dy + dx) / 3.0

    def state(self) -> dict:
        return {
            'grid': self.grid.detach().cpu(),
            'lo': self.lo.detach().cpu(),
            'hi': self.hi.detach().cpu(),
            'res': list(self.res),
            'voxel_m': self.voxel_m,
            'n_points': self.n_points,
        }

    @classmethod
    def from_state(cls, state: dict, xyz: torch.Tensor) -> 'ToneGrid':
        if 'state' in state and 'grid' not in state:
            state = state['state']
        return cls(xyz, float(state['voxel_m']), state=state)


class ToneWrappedMLP(nn.Module):
    def __init__(self, mlp: nn.Module, tone: ToneGrid, shdim: int):
        super().__init__()
        self.mlp = mlp
        self.tone = tone
        self.shdim = int(shdim)

    def forward(self, gemb, aemb, color, viewdir=None):
        out = self.mlp(gemb, aemb, color)
        o = out.reshape(-1, self.shdim, 3)
        assert o.shape[0] == self.tone.n_points, (
            f"ToneWrappedMLP requires full point cloud ({self.tone.n_points}), got {o.shape[0]} (unset MEM_VISIBLE_SUBSET!)"
        )
        gain, bias = self.tone()
        o = o * gain[:, None, :]
        o = torch.cat([o[:, :1, :] + (bias / C0)[:, None, :], o[:, 1:, :]], dim=1)
        return o.reshape(out.shape)


def install_tone_grid(gaussians, state_or_grid: dict | ToneGrid) -> ToneWrappedMLP:
    mlp = gaussians.appearance_mlp
    while isinstance(mlp, ToneWrappedMLP):
        mlp = mlp.mlp
    tone = state_or_grid if isinstance(state_or_grid, ToneGrid) else ToneGrid.from_state(state_or_grid, gaussians.get_xyz)
    shdim = (int(gaussians.max_sh_degree) + 1) ** 2
    wrapper = ToneWrappedMLP(mlp, tone, shdim)
    gaussians.appearance_mlp = wrapper
    return wrapper
