#!/usr/bin/env python3
"""Register a pure-satellite stereo DSM GeoTIFF into the 3DGS ENU world frame.

Zero LiDAR truth is used for alignment: the ENU origin comes from satellite
metadata (`scene.loc` or explicit `--enu-origin`), the tile grid comes from the
dataset tile bounds (`*_DSM.txt`), and the vertical offset `dz_sat` is computed
as the MAD-filtered median residual against sparse SfM points (`points3D.txt`
or `input.ply`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.dsm_georef import load_dsm, load_enu_origin


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_sparse_points(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".ply":
        from plyfile import PlyData

        v = PlyData.read(str(path))["vertex"]
        return (
            np.asarray(v["x"], dtype=np.float64),
            np.asarray(v["y"], dtype=np.float64),
            np.asarray(v["z"], dtype=np.float64),
        )
    xs, ys, zs = [], [], []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        xs.append(float(parts[1]))
        ys.append(float(parts[2]))
        zs.append(float(parts[3]))
    if not xs:
        raise ValueError(f"No valid 3D points found in {path}")
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), np.asarray(zs, dtype=np.float64)


def _score_against_ruler(pred: np.ndarray, ref: np.ndarray) -> dict:
    valid = np.isfinite(pred) & np.isfinite(ref)
    diff = pred[valid] - ref[valid]
    ad = np.abs(diff)
    return {
        "domain_pixels": int(ref.size),
        "valid_pixels": int(valid.sum()),
        "completeness": float(valid.mean()),
        "mae_m": float(ad.mean()),
        "median_abs_dz_m": float(np.median(ad)),
        "rmse_m": float(np.sqrt(np.mean(diff ** 2))),
        "bias_m": float(diff.mean()),
        "p95_abs_dz_m": float(np.percentile(ad, 95)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build pure-satellite stereo DSM prior in 3DGS world coordinates.")
    ap.add_argument("--stereo-tif", required=True, type=Path, help="Satellite stereo DSM GeoTIFF (e.g., SeasonStereo).")
    ap.add_argument("--tile-bounds-txt", required=True, type=Path, help="4-value tile bounds file (xoff, yoff, size, gsd).")
    ap.add_argument("--points3d", required=True, type=Path, help="Sparse SfM points (.ply or COLMAP points3D.txt).")
    ap.add_argument("--scene-loc", type=Path, default=None, help="Satellite scene.loc JSON for ENU origin.")
    ap.add_argument(
        "--enu-origin",
        type=float,
        nargs=3,
        default=None,
        metavar=("E0", "N0", "H0"),
        help="Explicit UTM ENU origin (easting, northing, altitude_m) if --scene-loc is omitted.",
    )
    ap.add_argument("--out", required=True, type=Path, help="Output compressed NPZ path (dsm_stereo_world.npz).")
    ap.add_argument("--gt-dsm-tif", type=Path, default=None, help="Optional GT DSM GeoTIFF for post-hoc accuracy reporting only.")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional JSON report path.")
    args = ap.parse_args()

    if args.scene_loc is not None:
        enu = load_enu_origin(args.scene_loc)
        e0, n0, h0 = float(enu["utm_easting"]), float(enu["utm_northing"]), float(enu["alt"])
    elif args.enu_origin is not None:
        e0, n0, h0 = map(float, args.enu_origin)
    else:
        raise ValueError("Provide either --scene-loc or --enu-origin E0 N0 H0.")

    dsm_info = load_dsm(args.stereo_tif, args.tile_bounds_txt)
    sat = dsm_info["height"]
    xoff, yoff, res = dsm_info["west"], dsm_info["south"], dsm_info["gsd"]
    h_px, w_px = sat.shape

    px, py, pz = _load_sparse_points(args.points3d)
    cols = np.round((e0 + px - xoff) / res - 0.5).astype(int)
    rows = np.round((yoff + h_px * res - (n0 + py)) / res - 0.5).astype(int)
    in_b = (cols >= 0) & (cols < w_px) & (rows >= 0) & (rows < h_px)
    sat_at_pts = np.where(in_b, sat[np.clip(rows, 0, h_px - 1), np.clip(cols, 0, w_px - 1)], np.nan)
    ok = in_b & np.isfinite(sat_at_pts)
    if int(ok.sum()) == 0:
        raise RuntimeError("No sparse SfM points fall on valid stereo DSM pixels.")

    res_sat = sat_at_pts[ok] - (h0 + pz[ok])
    med_res = float(np.median(res_sat))
    mad_res = float(np.median(np.abs(res_sat - med_res)))
    inliers = np.abs(res_sat - med_res) <= 3.0 * max(1.4826 * mad_res, 0.5)
    dz_sat = float(np.median(res_sat[inliers]))

    z_world_sat = (sat - (h0 + dz_sat)).astype(np.float32)
    x_grid = (xoff + (np.arange(w_px) + 0.5) * res - e0)[None, :].repeat(h_px, axis=0).astype(np.float32)
    y_grid = (yoff + (h_px - np.arange(h_px) - 0.5) * res - n0)[:, None].repeat(w_px, axis=1).astype(np.float32)
    valid_sat = np.isfinite(sat)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        height_world=z_world_sat,
        height_utm=sat.astype(np.float32),
        valid=valid_sat,
        x_grid=x_grid,
        y_grid=y_grid,
        E0=np.float64(e0),
        N0=np.float64(n0),
        h0=np.float64(h0),
        dz_sat=np.float64(dz_sat),
        xoff=np.float64(xoff),
        yoff=np.float64(yoff),
        res=np.float64(res),
    )

    report = {
        "stereo_source_tif": str(args.stereo_tif),
        "stereo_source_sha256": _sha256(args.stereo_tif),
        "out_npz": str(args.out),
        "out_sha256": _sha256(args.out),
        "world_alignment": {
            "E0": e0,
            "N0": n0,
            "h0": h0,
            "dz_sat": dz_sat,
            "mad_m": mad_res,
            "n_points_inside": int(ok.sum()),
            "n_inliers": int(inliers.sum()),
            "valid_fraction": float(valid_sat.mean()),
        },
    }
    if args.gt_dsm_tif is not None:
        gt = load_dsm(args.gt_dsm_tif, args.tile_bounds_txt)["height"]
        report["gt_ruler_eval"] = _score_against_ruler(sat, gt)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
