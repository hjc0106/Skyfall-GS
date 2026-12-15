"""Observation / agreement gate for densification (gated_densify_exp_20261118).

State-free: at every densification call the gate is recomputed from the current Gaussian centres against fixed, precomputed
maps (written by precompute_gate.py from the parent checkpoint 120800):
  depth [P,H,W] fp32  parent expected camera-Z depth of the P=54 45-degree training poses at 2048 px (0 where alpha <= 0.5)
  R,T,intr            camera matrices (world->camera: x @ R + T, same convention as refinement.geometry_warp) and fx,fy,cx,cy
  conf  [P,h,w] fp16  cross-view agreement of the ORIGINAL teacher in each pose (local NCC of high-pass teacher detail against the
                      depth-warped teacher of the neighbouring views, <=20 deg view angle, bidirectional depth check); -1 = unconfirmed
n_obs(g)  = number of the 54 poses that see the centre of g without occlusion (|z - depth| <= max(tol, 1% z), alpha > 0.5, in image)
agree(g)  = mean of conf at the projection of g over the poses that see it and have a confirmed value (nan if none)
Env: DENS_GATE_FILE (path), DENS_GATE_OBS_K (>=K poses), DENS_GATE_AGREE_TAU (>=tau; 0 = off), DENS_GATE_TOL (abs tolerance, m).
"""
import os
import torch

_STATE = {}


def _mem_mode():
    return os.environ.get("MEM_VISIBLE_SUBSET", "0") not in ("", "0")


def _load():
    if "d" not in _STATE:
        if _mem_mode():
            # MEM_VISIBLE_SUBSET: keep the big per-pose maps (depth ~1.7 GiB, conf) in host RAM; only the small camera
            # tables live on the GPU and one pose of depth/conf is moved at a time inside gate_scores.
            d = torch.load(os.environ["DENS_GATE_FILE"], map_location="cpu")
            for k in ("R", "T", "intr"):
                d[k] = d[k].to("cuda")
        else:
            d = torch.load(os.environ["DENS_GATE_FILE"], map_location="cuda")
        _STATE["d"] = d
    return _STATE["d"]


@torch.no_grad()
def _gate_scores_pose_major(xyz, need_conf, d, tol, chunk):
    """Same arithmetic as gate_scores, loop order pose-outer / chunk-inner so each pose's depth/conf map is copied to the GPU
    once per call. Per Gaussian the accumulation order over poses is unchanged, so nobs / agree are bit-identical."""
    depth, Rm, Tm, intr, conf = d["depth"], d["R"], d["T"], d["intr"], d["conf"]
    P, H, W = depth.shape
    h, w = conf.shape[1:]
    n = xyz.shape[0]
    nobs = torch.zeros(n, device=xyz.device, dtype=torch.int32)
    csum = torch.zeros(n, device=xyz.device)
    ccnt = torch.zeros(n, device=xyz.device)
    for p in range(P):
        depth_p = depth[p].to(xyz.device, non_blocking=True)
        conf_p = conf[p].to(xyz.device, non_blocking=True) if need_conf else None
        fx, fy, cx, cy = intr[p]
        for a in range(0, n, chunk):
            pts = xyz[a:a + chunk].detach().float()
            pc = pts @ Rm[p] + Tm[p]
            z = pc[:, 2]
            zs = z.clamp_min(1e-6)
            u = pc[:, 0] / zs * fx + cx
            v = pc[:, 1] / zs * fy + cy
            inb = (z > 0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            ui = u.round().long().clamp(0, W - 1)
            vi = v.round().long().clamp(0, H - 1)
            ds = depth_p[vi, ui]
            vis = inb & (ds > 0) & ((z - ds).abs() <= torch.clamp(0.01 * z, min=tol))
            nobs[a:a + chunk] += vis.int()
            if need_conf:
                cf = conf_p[(vi * h // H), (ui * w // W)].float()
                ok = vis & (cf >= 0)
                csum[a:a + chunk] += torch.where(ok, cf, torch.zeros_like(cf))
                ccnt[a:a + chunk] += ok.float()
    agree = torch.where(ccnt > 0, csum / ccnt.clamp_min(1), torch.full_like(csum, float("nan"))) if need_conf else None
    return nobs, agree


@torch.no_grad()
def gate_scores(xyz, need_conf, d=None, tol=None, chunk=1_000_000):
    d = d or _load()
    tol = float(os.environ.get("DENS_GATE_TOL", "0.5")) if tol is None else tol
    if _mem_mode() and not d["depth"].is_cuda:
        return _gate_scores_pose_major(xyz, need_conf, d, tol, chunk)
    depth, Rm, Tm, intr, conf = d["depth"], d["R"], d["T"], d["intr"], d["conf"]
    P, H, W = depth.shape
    h, w = conf.shape[1:]
    n = xyz.shape[0]
    nobs = torch.zeros(n, device=xyz.device, dtype=torch.int32)
    csum = torch.zeros(n, device=xyz.device)
    ccnt = torch.zeros(n, device=xyz.device)
    for a in range(0, n, chunk):
        pts = xyz[a:a + chunk].detach().float()
        for p in range(P):
            pc = pts @ Rm[p] + Tm[p]
            z = pc[:, 2]
            zs = z.clamp_min(1e-6)
            fx, fy, cx, cy = intr[p]
            u = pc[:, 0] / zs * fx + cx
            v = pc[:, 1] / zs * fy + cy
            inb = (z > 0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            ui = u.round().long().clamp(0, W - 1)
            vi = v.round().long().clamp(0, H - 1)
            ds = depth[p][vi, ui]
            vis = inb & (ds > 0) & ((z - ds).abs() <= torch.clamp(0.01 * z, min=tol))
            nobs[a:a + chunk] += vis.int()
            if need_conf:
                cf = conf[p][(vi * h // H), (ui * w // W)].float()
                ok = vis & (cf >= 0)
                csum[a:a + chunk] += torch.where(ok, cf, torch.zeros_like(cf))
                ccnt[a:a + chunk] += ok.float()
    agree = torch.where(ccnt > 0, csum / ccnt.clamp_min(1), torch.full_like(csum, float("nan"))) if need_conf else None
    return nobs, agree


def gate_mask(xyz):
    """Returns (ok mask [n] bool, info dict)."""
    k = int(float(os.environ.get("DENS_GATE_OBS_K", "0") or 0))
    tau = float(os.environ.get("DENS_GATE_AGREE_TAU", "0") or 0)
    nobs, agree = gate_scores(xyz, need_conf=tau > 0)
    ok = nobs >= k
    if tau > 0:
        ok = ok & (agree >= tau)  # nan -> False
    return ok, {"obs_ok": float((nobs >= k).float().mean()), "ok": float(ok.float().mean())}
