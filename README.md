# Skyfall-GS (`dsm-gatesplit-tonegrid`)

This branch implements our clean, end-to-end satellite-to-ground 3D Gaussian Splatting pipeline built on top of [Skyfall-GS](https://skyfall-gs.jayinnn.dev/):

1. **(a) DSM-Guided Initialization**: Multi-date satellite imagery + pure-satellite metric stereo DSM (e.g., SeasonStereo registered strictly via `scene.loc` and sparse COLMAP SfM points) supervise initial 3DGS $\mathcal{G}_0$ with color/MoGe pseudo-depth ($\mathcal{L}_{\mathrm{rgb}} + \mathcal{L}_{\mathrm{moge}}$), metric DSM depth & coverage ($\mathcal{L}_{\mathrm{depth}} + \mathcal{L}_{\mathrm{cov}}$), and height-envelope floater guard ($\mathcal{L}_{\mathrm{guard}}$).
2. **(b) Interleaved Curriculum & Parent-GS $2\times$ SR**: Progressive descending-elevation curriculum ($85^\circ \to 45^\circ \to \text{SR1} \to 35^\circ \to 17.7^\circ \to \text{SR2}$) interleaving FlowEdit IDU with parent-GS-guided $2\times$ super-resolution (`Qwen3-VL` semantic prompts + depth-guided neighbor warping + `DLoRAL` $2\times$ SR).
3. **(c) Observation-Gated Densification, Low-Frequency 3D Tone Grid & EWA Anti-Aliasing**:
   - **Observation-Gated Split (`scene/obs_gate.py`)**: During SR1/SR2, screen-space splitting ($\sigma_{\mathrm{scr}} \ge 8\text{ px}$, top-1% max-grad) is gated to multi-view well-observed Gaussians ($n_{\mathrm{obs}}(g) \ge K$, $K=12$) to prevent single-view overfit holes, paired with `MEM_VISIBLE_SUBSET=1` visible-subset rendering.
   - **Stage 3a Photometric Calibration (`scripts/finetune_photometric.py`)**: Geometry-frozen SH0 + `appearance_mlp` calibration on training satellite photos with high-pass preservation.
   - **Stage 3b Low-Frequency 3D Tone Grid (`scene/tone_grid.py`, `scripts/train_tone_grid.py`)**: Coarse `2.0 m` 3D voxel affine gain/bias field wrapping `appearance_mlp`, self-distilled from multi-date mean-embedding low-frequency tone ($\sigma=8$) and reference-embedding high-frequency detail ($\sigma=4$) with 3D TV smoothness (zero GES supervision).
   - **2D EWA Anti-Aliasing (`scripts/render_orbit.py`, `render_video.py`)**: Energy-conserving `kernel_size=1.0` screen-space EWA low-pass filtering eliminates sub-pixel aliasing and spotting at $17.7^\circ$ oblique views.

---

## Repository Structure

```text
Skyfall-GS/
├── train.py                          # Core 3DGS Stage 1 / Stage 2 IDU & SR trainer
├── render_video.py                   # Trajectory video renderer (--tone_grid, --kernel_size_override)
├── eval.py                           # Official P1 video evaluation (PSNR, SSIM, LPIPS, FID-CLIP, CMMD)
├── scene/
│   ├── gaussian_model.py             # 3DGS model, MEM_VISIBLE_SUBSET, observation-gated split
│   ├── obs_gate.py                   # Multi-view visibility gate n_obs(g)
│   └── tone_grid.py                  # Low-frequency 3D spatial gain/bias ToneGrid & ToneWrappedMLP
├── gaussian_renderer/                # Diff-Gaussian-Rasterization + visible-subset pre-pass
├── priors/ & utils/dsm_*.py          # Metric DSM prior loading, geometry loss & checkpoint helpers
├── refinement/                       # FlowEdit IDU, parent-GS zoom SR, depth warp, Qwen3-VL, DLoRAL
├── configs/
│   ├── stage1_dsm.json               # Stage 1 DSM-guided initialization config
│   └── stage2_gatesplit_example.json # Stage 2 curriculum + observation-gated SR template
├── scripts/
│   ├── build_stereo_dsm_prior.py     # Pure-satellite stereo DSM -> 3DGS ENU world NPZ registration
│   ├── prepare_dsm_prior.py          # Stage 1 coordinate & DSM preflight
│   ├── start_stage1_dsm.py           # Checked Stage 1 launch entry
│   ├── train_dsm_flux_dloral.py      # Stage 2 interleaved FlowEdit + 2x Zoom SR controller
│   ├── precompute_obs_gate.py        # Self-contained parent-depth observation gate precomputer
│   ├── run_sr_with_obs_gate.sh       # Portable Stage 2 SR wrapper (MEM_VISIBLE_SUBSET + gate_split)
│   ├── finetune_photometric.py       # Stage 3a photo-supervised SH0 + appearance_mlp calibration
│   ├── train_tone_grid.py            # Stage 3b self-distilled low-frequency 3D ToneGrid trainer
│   ├── render_orbit.py               # Orbit & held-out photo renderer (--tone-grid, --kernel-size 1.0)
│   └── analyze_spot_hole.py          # Hole / spot diagnostic summary with block-bootstrap CIs
└── tests/                            # Unit tests (DSM migration, geometry, ToneGrid, SR controller)
```

---

## Quick Start (End-to-End Pipeline)

### 1. Environment Setup

Install standard Skyfall-GS dependencies and CUDA submodules (`diff-gaussian-rasterization-depth`, `simple-knn`, `fused-ssim`), plus Stage 1 DSM / Stage 2 dependencies:

```bash
git submodule update --init --recursive
pip install -r requirements.txt -r requirements-dsm.txt
```

See [README_STAGE1_DSM.md](README_STAGE1_DSM.md) for full CUDA compiler and Stage 1 data preparation instructions.

### 2. Stage 1: Pure-Satellite Stereo DSM Registration & Initialization

Register a satellite stereo DSM (e.g., SeasonStereo `all8_lr1px_evidence.tif`) into the 3DGS ENU world frame using only `scene.loc`, tile bounds, and sparse SfM points:

```bash
python scripts/build_stereo_dsm_prior.py \
  --stereo-tif path/to/all8_lr1px_evidence.tif \
  --scene-loc path/to/scene.loc \
  --tile-bounds-txt path/to/JAX_068_DSM.txt \
  --points3d data/JAX_068/sparse/0/points3D.txt \
  --out outputs/jax068/dsm_stereo_world.npz
```

Train Stage 1 DSM-guided initial 3DGS $\mathcal{G}_0$ (see `configs/stage1_dsm.json` and `scripts/start_stage1_dsm.py`).

### 3. Stage 2: Interleaved FlowEdit + $2\times$ Zoom SR with Observation-Gated Split

Configure your scene paths based on `configs/stage2_gatesplit_example.json` (using `"python": "scripts/run_sr_with_obs_gate.sh"`, which enables `MEM_VISIBLE_SUBSET=1`, precomputes `gate_full.pt` via `scripts/precompute_obs_gate.py`, and activates observation-gated screen splitting with $K=12$ and $\sigma_{\mathrm{scr}} \ge 8\text{ px}$ during SR1/SR2), then run:

```bash
python scripts/train_dsm_flux_dloral.py --config path/to/config_high.json
python scripts/train_dsm_flux_dloral.py --config path/to/config_low.json
python scripts/train_dsm_flux_dloral.py --config path/to/config_sr2.json
```

### 4. Stage 3a: Photometric Calibration (`SH0 + appearance_mlp`)

```bash
python scripts/finetune_photometric.py \
  --ckpt outputs/jax068/sr2_training/sr2_train/chkpnt148880.pth \
  --source-path data/JAX_068 \
  --sup-json outputs/jax068/sr2_training/sr2/supervision.json \
  --variant B --lambda-hf 1.0 --steps 2000 \
  --out-dir outputs/jax068/photometric_B_lam1
```

### 5. Stage 3b: Low-Frequency 3D Tone Grid Self-Distillation

> **Note**: `ToneGrid` operates on the full point cloud; keep `MEM_VISIBLE_SUBSET` unset or `0`.

```bash
unset MEM_VISIBLE_SUBSET
python scripts/train_tone_grid.py \
  --ckpt outputs/jax068/photometric_B_lam1/chkpnt150880.pth \
  --source-path data/JAX_068 \
  --sup-json outputs/jax068/sr2_training/sr2/supervision.json \
  --voxel-m 2.0 --steps 3000 --lr 0.005 \
  --lambda-tone 1.0 --lambda-hf 1.0 --lambda-tv 0.1 --kernel-size 0.1 \
  --out-dir outputs/jax068/tone_grid_2m
```

### 6. Rendering with 3D Tone Grid + 2D EWA Anti-Aliasing (`kernel_size=1.0`)

```bash
unset MEM_VISIBLE_SUBSET
python scripts/render_orbit.py \
  --ckpt outputs/jax068/photometric_B_lam1/chkpnt150880.pth \
  --source-path data/JAX_068 \
  --camera-path camera_paths/JAX/068/r328_e17_fov20.json \
  --tone-grid outputs/jax068/tone_grid_2m/tone_grid.pt \
  --kernel-size 1.0 --indices all300 --save-photos \
  --out-dir outputs/jax068/render_gA_k100
```

Or via `render_video.py`:

```bash
python render_video.py -m outputs/jax068/photometric_B_lam1 -s data/JAX_068 \
  --iteration 150880 --load_from_checkpoints \
  --camera_path camera_paths/JAX/068/r328_e17_fov20.json \
  --tone_grid outputs/jax068/tone_grid_2m/tone_grid.pt \
  --kernel_size_override 1.0 --save_images
```

---

## JAX_068 Benchmark Results (Official P1 Video Protocol, CRF18 MP4)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID-CLIP ↓ | CMMD ↓ |
|---|---:|---:|---:|---:|---:|
| Skyfall-GS (Paper Table 8) | 11.79 | 0.2931 | 0.821 | 28.35 | 2.845 |
| Skyfall-GS (`official_repro_crf18`) | 11.9618 | **0.29849** | 0.81680 | 36.7782 | 3.3739 |
| Ours base (`color_B_lam1`, no grid, `k=0.1`) | 11.8453 | 0.27895 | 0.66687 | 21.1848 | 2.0354 |
| Ours `+AA` (`k=1.0`, no grid) | 11.8967 | 0.28578 | 0.71193 | 22.3382 | **1.7933** |
| Ours `+grid` (`2m` ToneGrid, `k=0.1`) | 12.2643 | 0.28182 | **0.66255** | **18.7098** | 2.1995 |
| **Ours `+grid+AA` (`gA_k100`, `2m` ToneGrid + `k=1.0`)** | **12.3206** | 0.28935 | 0.70831 | 19.5084 | 2.0241 |

---

## Acknowledgements

Built upon [Skyfall-GS](https://github.com/jayin92/Skyfall-GS), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [Mip-Splatting](https://github.com/autonomousvision/mip-splatting), [MoGe](https://github.com/microsoft/MoGe), [FlowEdit](https://github.com/fallenshock/FlowEdit), and [DLoRAL](https://github.com/yjsunnn/DLoRAL).
