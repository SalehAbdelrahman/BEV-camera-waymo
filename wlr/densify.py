"""Sparse lidar depth -> dense per-camera depth image (debug/reference path).

Lidar hits each camera image as rings: dense along a ring, with gaps of up to ~30 px
between rings (at 1/4 resolution) for the widely spaced lower beams. The gaps are filled by
LINEAR INTERPOLATION OF INVERSE DEPTH between neighbouring returns on the same surface.
On any plane, inverse depth is linear in pixel coordinates, so the filled pixels lie exactly
on the plane. Copy-based fills (morphological dilation, as in IP-Basic) produce a staircase of
fronto-parallel steps instead, which render as stripes from any other viewpoint.

Regions without returns on both sides (sky, above the top beam) stay empty.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def sparse_to_grid(uv: np.ndarray, depth: np.ndarray, h: int, w: int, scale: float) -> np.ndarray:
    """Scatter (u, v, depth) into an (h, w) grid at `scale` x image resolution; nearest wins."""
    g = np.zeros((h, w), np.float32)
    if len(depth) == 0:
        return g
    u = np.clip(np.round(uv[:, 0] * scale).astype(int), 0, w - 1)
    v = np.clip(np.round(uv[:, 1] * scale).astype(int), 0, h - 1)
    order = np.argsort(-depth)                     # write far first, near last -> near wins
    g[v[order], u[order]] = depth[order]
    return g


def interp_inverse_depth(invd: torch.Tensor, max_gap: int, same_surface: float, dim: int,
                         slope: bool = False):
    """Fill zeros of an inverse-depth tensor [B,H,W] by linear interpolation along `dim`
    (1 = columns/vertical, 2 = rows/horizontal), between the nearest valid samples before and
    after, if they are <= max_gap apart and their depths differ by < `same_surface` (relative).
    slope: compare the far sample with the near one extended along the local gradient (the step
    from each sample's outer neighbour, averaged) instead of with the near one itself, so a
    sloped surface (road, a wall seen at an angle) passes at any gap length while a depth edge
    still fails."""
    n = invd.shape[dim]
    valid = invd > 0
    shape = [1, 1, 1]
    shape[dim] = n
    idx = torch.arange(n, device=invd.device).view(shape).expand_as(invd)
    prev = torch.cummax(torch.where(valid, idx, torch.full_like(idx, -1)), dim).values
    nxt = torch.cummin(torch.where(valid, idx, torch.full_like(idx, n)).flip(dim), dim).values.flip(dim)
    ok = ~valid & (prev >= 0) & (nxt < n) & (nxt - prev <= max_gap)
    pv = torch.gather(invd, dim, prev.clamp(0, n - 1))
    nv = torch.gather(invd, dim, nxt.clamp(0, n - 1))
    if slope:
        def outer(pos, step):                               # value one sample further out, 0 if none
            q = (pos + step).clamp(0, n - 1)
            val = torch.gather(invd, dim, q)
            return torch.where((pos + step >= 0) & (pos + step < n), val, torch.zeros_like(val))
        po, no = outer(prev, -1), outer(nxt, 1)
        sp = torch.where(po > 0, pv - po, torch.zeros_like(pv))         # gradient entering the gap
        sn = torch.where(no > 0, no - nv, torch.zeros_like(nv))         # gradient leaving it
        cnt = (po > 0).float() + (no > 0).float()
        g = (sp + sn) / cnt.clamp_min(1)
        pred = pv + g * (nxt - prev).float()
        ok &= (pred - nv).abs() <= same_surface * torch.maximum(pv, nv)
    else:
        ok &= (pv - nv).abs() <= same_surface * torch.maximum(pv, nv)
    t = (idx - prev).float() / (nxt - prev).clamp_min(1).float()
    return torch.where(ok, (1 - t) * pv + t * nv, invd)


@torch.no_grad()
def complete_depth(sparse, max_vgap: int = 31, max_hgap: int = 6, same_surface: float = 0.3):
    """Densify sparse depth grids (0 = empty). [B,H,W] or [H,W], numpy or torch (GPU if
    available). Returns a torch tensor of the same shape, 0 where unknown."""
    d = torch.as_tensor(sparse, device="cuda" if torch.cuda.is_available() else "cpu").float()
    squeeze = d.dim() == 2
    if squeeze:
        d = d[None]
    valid = d > 0.1
    # Drop isolated returns (dust, spray, multipath): no other return within 2 px.
    nbrs = F.avg_pool2d(valid.float()[:, None], 5, 1, 2, count_include_pad=True)[:, 0] * 25
    valid &= nbrs >= 1.5
    invd = torch.where(valid, 1.0 / d.clamp_min(1e-3), torch.zeros_like(d))
    invd = interp_inverse_depth(invd, max_hgap, same_surface, dim=2)   # along rings
    invd = interp_inverse_depth(invd, max_vgap, same_surface, dim=1)   # between rings
    invd = interp_inverse_depth(invd, max_hgap, same_surface, dim=2)   # leftovers
    out = torch.where(invd > 0, 1.0 / invd.clamp_min(1e-6), torch.zeros_like(invd))
    return out[0] if squeeze else out


@torch.no_grad()
def fill_holes(depth: torch.Tensor, max_gap: int, same_surface: float) -> torch.Tensor:
    """Fill gaps in a dense-but-holey depth map [H,W] or [B,H,W] (e.g. multi-view stereo) from the
    nearest valid pixels on either side: inverse depth is interpolated along rows, then columns,
    then rows again, between neighbours <= max_gap px apart that lie on one surface (the far one
    within same_surface, relative, of the near one extended along its local gradient). On a
    plane this is exact; a depth edge or an open border (sky, image edge) is never
    bridged, so nothing is extrapolated."""
    squeeze = depth.dim() == 2
    d = depth[None] if squeeze else depth
    invd = torch.where(d > 0, 1.0 / d.clamp_min(1e-3), torch.zeros_like(d))
    for dim in (2, 1, 2):
        invd = interp_inverse_depth(invd, max_gap, same_surface, dim=dim, slope=True)
    out = torch.where(invd > 0, 1.0 / invd.clamp_min(1e-6), torch.zeros_like(invd))
    return out[0] if squeeze else out


def lidar_frame_gaussians(ds, f, style, grid_scale: float = 0.5, stride: int = 2) -> dict:
    """All cameras of one frame: sparse lidar -> dense depth -> pixel-aligned Gaussians (world).

    grid_scale is relative to the loaded image (1/2 res by default -> 1/4 of full res), where
    lidar rings are ~3 px apart, which IP-Basic's kernels close well. stride subsamples the
    completed grid when building Gaussians. Cameras are padded into one batch.
    """
    from .gaussians import gaussians_from_depth

    cams = list(f.cams.values())
    H = max(int(cv.image.shape[0] * grid_scale) for cv in cams)
    W = max(int(cv.image.shape[1] * grid_scale) for cv in cams)
    sparse = np.zeros((len(cams), H, W), np.float32)
    rgb = np.zeros((len(cams), H, W, 3), np.uint8)
    Ks, Ts = [], []
    for b, cv in enumerate(cams):
        h, w = int(cv.image.shape[0] * grid_scale), int(cv.image.shape[1] * grid_scale)
        uv, d = ds.lidar_depth(f.index, cv.name)
        sparse[b, :h, :w] = sparse_to_grid(uv, d, h, w, grid_scale)
        rgb[b, :h, :w] = cv2.resize(cv.image, (w, h), interpolation=cv2.INTER_AREA)
        K = cv.K.copy()
        K[:2] *= grid_scale
        Ks.append(K)
        Ts.append(cv.T_cam_to_world)
    depth = complete_depth(sparse)  # one batched GPU call for all cameras
    return gaussians_from_depth(depth, rgb, np.stack(Ks), np.stack(Ts), style, stride=stride)
