"""Turn coloured 3D points into Gaussians that look like surfaces, not noise.

Two corrections over fixed-size isotropic blobs:

1. Size from local spacing. Each point's k nearest neighbours give the local sampling density,
   so sparse/far regions get bigger splats (no holes) and dense/near regions get small ones
   (no smearing). Clamped to [min_size, max_size].

2. Plane correction ("surfels"). PCA of the neighbourhood gives a local frame: the two largest
   eigenvectors span the surface, the smallest is the normal. The Gaussian is flattened along
   the normal and stretched in-plane, so road, walls and kerbs render as continuous sheets.
   Non-planar neighbourhoods (foliage) have three similar eigenvalues and stay roundish by
   themselves. No threshold needed.
"""
from dataclasses import dataclass, replace

import numpy as np
import torch


@dataclass
class SplatStyle:
    mode: str = "surfel"       # "fixed" | "knn" (isotropic, sized by spacing) | "surfel" (plane-corrected)
    fixed_size: float = 0.07   # metres, for mode="fixed"
    k: int = 10                # neighbours for spacing / PCA
    size_scale: float = 0.6    # sigma = size_scale * neighbourhood std along each axis
    min_size: float = 0.015
    max_size: float = 0.5
    thickness: float = 0.08    # normal-axis sigma floor, as a fraction of the smaller in-plane sigma
    max_aniso: float = 3.0     # cap in-plane elongation (lidar rings would otherwise make streaks)
    opacity: float = 0.95
    dedupe_voxel: float = 0.01  # merge points closer than this (a point can be seen by two cameras)

    def with_(self, **kw) -> "SplatStyle":
        return replace(self, **kw)


def _dedupe(pts: torch.Tensor, rgb: torch.Tensor, voxel: float):
    if voxel <= 0 or len(pts) == 0:
        return pts, rgb
    key = torch.round(pts / voxel).long()
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    first = torch.full((int(inv.max()) + 1,), len(pts), device=pts.device, dtype=torch.long)
    first.scatter_reduce_(0, inv, torch.arange(len(pts), device=pts.device), reduce="amin")
    return pts[first], rgb[first]


@torch.no_grad()
def local_pca(pts: torch.Tensor, k: int, chunk: int = 2048):
    """kNN PCA for every point. Returns eigenvalues [N,3] (ascending) and eigenvectors [N,3,3]
    (columns, matching eigenvalues). Brute force on GPU, chunked; ~O(N^2) but fine for one
    frame (~40k points)."""
    n = len(pts)
    k = min(k, n - 1)
    evals = torch.empty((n, 3), device=pts.device)
    evecs = torch.empty((n, 3, 3), device=pts.device)
    for s in range(0, n, chunk):
        q = pts[s:s + chunk]
        d = torch.cdist(q, pts)                          # [B, N]
        idx = d.topk(k + 1, largest=False).indices       # includes the point itself
        nb = pts[idx]                                    # [B, k+1, 3]
        nb = nb - nb.mean(1, keepdim=True)
        cov = nb.transpose(1, 2) @ nb / k
        cov = cov + 1e-8 * torch.eye(3, device=pts.device)
        evals[s:s + chunk], evecs[s:s + chunk] = torch.linalg.eigh(cov)
    return evals.clamp_min(0), evecs


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """[N,3,3] rotation matrices -> [N,4] unit quaternions (w, x, y, z), as gsplat expects.
    Batched and stable: builds the 4 candidate solutions and keeps the best-conditioned one."""
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    q_abs = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                         1 - m00 + m11 - m22, 1 - m00 - m11 + m22], 1).clamp_min(0).sqrt()
    cands = torch.stack([
        torch.stack([q_abs[:, 0] ** 2, m21 - m12, m02 - m20, m10 - m01], -1),
        torch.stack([m21 - m12, q_abs[:, 1] ** 2, m10 + m01, m02 + m20], -1),
        torch.stack([m02 - m20, m10 + m01, q_abs[:, 2] ** 2, m12 + m21], -1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[:, 3] ** 2], -1),
    ], 1) / (2 * q_abs.clamp_min(0.1)[..., None])
    best = q_abs.argmax(1)
    q = cands[torch.arange(len(R), device=R.device), best]
    return q / q.norm(dim=1, keepdim=True)


@torch.no_grad()
def build_gaussians(pts: np.ndarray, rgb: np.ndarray, style: SplatStyle = SplatStyle(),
                    device: str = "cuda") -> dict:
    """Coloured points -> gsplat Gaussian dict (means, quats, scales, opacities, colors)."""
    P = torch.as_tensor(np.ascontiguousarray(pts), dtype=torch.float32, device=device)
    C = torch.as_tensor(np.ascontiguousarray(rgb), dtype=torch.float32, device=device) / 255.0
    P, C = _dedupe(P, C, style.dedupe_voxel)
    n = len(P)
    quats = torch.zeros((n, 4), device=device)
    quats[:, 0] = 1

    if style.mode == "fixed" or n < 4:
        scales = torch.full((n, 3), style.fixed_size, device=device)
    else:
        evals, evecs = local_pca(P, style.k)
        sig = style.size_scale * evals.sqrt()            # ascending: [normal, minor, major]
        if style.mode == "knn":
            s = sig[:, 1:].mean(1, keepdim=True).clamp(style.min_size, style.max_size)
            scales = s.expand(n, 3).contiguous()
        elif style.mode == "surfel":
            minor = sig[:, 1].clamp(style.min_size, style.max_size)
            major = torch.minimum(sig[:, 2].clamp(style.min_size, style.max_size),
                                  minor * style.max_aniso)
            normal = torch.maximum(sig[:, 0], style.thickness * minor).clamp(max=style.max_size)
            # local frame columns: major, minor, normal  (right-handed)
            R = torch.stack([evecs[:, :, 2], evecs[:, :, 1], evecs[:, :, 0]], 2)
            flip = torch.linalg.det(R) < 0
            R[flip, :, 2] *= -1
            quats = rotmat_to_quat(R)
            scales = torch.stack([major, minor, normal], 1)
        else:
            raise ValueError(f"unknown mode {style.mode}")

    return dict(means=P, quats=quats, scales=scales,
                opacities=torch.full((n,), style.opacity, device=device), colors=C)


def concat(gs: list) -> dict:
    return {k: torch.cat([g[k] for g in gs]) for k in gs[0]}


def covariances(g: dict) -> np.ndarray:
    """[N,3,3] world covariances R S^2 R^T (for viser's add_gaussian_splats)."""
    w, x, y, z = g["quats"].unbind(1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
    S2 = torch.diag_embed(g["scales"] ** 2)
    return (R @ S2 @ R.transpose(1, 2)).cpu().numpy()
