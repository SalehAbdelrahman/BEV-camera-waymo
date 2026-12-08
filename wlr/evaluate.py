"""Shared scoring for milestone 6: held-out view synthesis (PSNR / SSIM) and depth vs lidar.

Every method (live sources and the offline 3DGS) is scored the same way on the same held-out
images (wlr.splat.held_out_frames): render the method's Gaussians into the real camera, compare with
the photo on static, non-sky pixels (moving objects and sky are not part of a static map), and
compare its rendered depth with the lidar returns in that image.
"""
import math

import numpy as np
import torch

from .splat import _ssim_map, box_mask


@torch.no_grad()
def keep_mask(f, cv, sky: torch.Tensor | None) -> torch.Tensor:
    """HxW bool: pixels scored (not sky, not a moving object)."""
    h, w = cv.image.shape[:2]
    keep = ~torch.as_tensor(box_mask(f, cv), device="cuda")
    if sky is not None:
        keep &= ~sky[:h, :w]
    return keep


@torch.no_grad()
def image_scores(rgb: torch.Tensor, gt: torch.Tensor, keep: torch.Tensor) -> dict:
    """rgb, gt: [H,W,3] float 0..1 (GPU). PSNR and SSIM over kept pixels."""
    rgb = rgb.clamp(0, 1)
    km = keep[..., None].float()
    mse = (((rgb - gt) ** 2) * km).sum() / (3 * km.sum())
    x = torch.where(keep[..., None], rgb, gt).permute(2, 0, 1)[None]
    s = _ssim_map(x, gt.permute(2, 0, 1)[None])[0].mean(0)
    return {"psnr": float(-10 * torch.log10(mse)), "ssim": float((s * keep).sum() / keep.sum())}


def depth_scores(ds, i: int, cam: str, depth: np.ndarray, alpha: np.ndarray, min_alpha: float = 0.5) -> np.ndarray:
    """Rendered depth at the lidar pixels of image (i, cam): [N,2] (pred, lidar) where the render
    is opaque enough to have a surface, plus the share of lidar pixels that do (coverage) as
    a third return."""
    uv, zl = ds.lidar_depth(i, cam)
    keep = (zl > 1) & (zl < 80)
    uv, zl = uv[keep], zl[keep]
    h, w = depth.shape
    u = np.clip(uv[:, 0].astype(int), 0, w - 1)
    v = np.clip(uv[:, 1].astype(int), 0, h - 1)
    ok = (alpha[v, u] > min_alpha) & (depth[v, u] > 0)
    return np.stack([depth[v, u][ok], zl[ok]], 1), float(ok.mean()) if len(ok) else math.nan


def summarise_depth(pairs: np.ndarray) -> dict:
    p, l = pairs[:, 0], pairs[:, 1]
    rel = np.abs(p - l) / l
    return {"absrel_median": float(np.median(rel)), "absrel_mean": float(rel.mean()),
            "d1": float(np.mean(np.maximum(p / l, l / p) < 1.25))}
