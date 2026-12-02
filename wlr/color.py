"""Colour enhancement for presentation.

Waymo frames are flat (hazy, often overcast), and splats inherit that. These run on the Gaussian
colours source images before building, so the 3D scene looks closer to what people expect
from a visualisation. Purely cosmetic: depth and geometry are untouched.
"""
import cv2
import numpy as np
import torch


@torch.no_grad()
def enhance_levels(rgb: torch.Tensor, low_pct=1.0, high_pct=99.0, saturation=1.25, gamma=0.95,
                   white_balance=0.5):
    """GPU: partial grey-world white balance, per-image percentile stretch, saturation boost,
    gentle gamma. rgb: [B,H,W,3] float in 0..1 (zeros = padding are ignored).

    white_balance: 0 = off, 1 = full grey-world. Overcast frames are blue; without it the
    saturation boost amplifies the cast."""
    out = []
    for im in rgb:
        lum = im.mean(-1)
        valid = lum > 0
        v = lum[valid]
        if v.numel() < 100:
            out.append(im)
            continue
        if white_balance > 0:
            means = im[valid].mean(0)                                  # per-channel mean
            gain = (means.mean() / means.clamp_min(1e-3)) ** white_balance
            im = (im * gain).clamp(0, 1)
            lum = im.mean(-1)
            v = lum[valid]
        q = torch.quantile(v[torch.randint(len(v), (min(len(v), 50000),), device=v.device)],
                           torch.tensor([low_pct / 100, high_pct / 100], device=v.device))
        x = ((im - q[0]) / (q[1] - q[0]).clamp_min(1e-3)).clamp(0, 1)
        grey = x.mean(-1, keepdim=True)
        x = (grey + saturation * (x - grey)).clamp(0, 1) ** gamma
        out.append(torch.where(valid[..., None], x, im))
    return torch.stack(out)


def enhance_clahe(rgb: np.ndarray, clip=2.0, tiles=8, saturation=1.2) -> np.ndarray:
    """CPU (OpenCV): CLAHE on lightness for local contrast, then a saturation boost.
    rgb: [B,H,W,3] or [H,W,3] uint8."""
    single = rgb.ndim == 3
    batch = rgb[None] if single else rgb
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    out = np.empty_like(batch)
    for b, im in enumerate(batch):
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        x = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
        out[b] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out[0] if single else out
