"""Gaussians that look like surfaces, not noise.

Main path: gaussians_from_depth(). Every source (dense lidar for debugging now, monocular
depth in milestone 3) arrives as per-camera depth images, and the pixel grid gives each
sample its neighbours for free:

1. Size from spacing. A Gaussian spans the vectors to its neighbouring samples, so sparse/far
   regions get big splats (no holes) and dense/near regions small ones (no smearing).

2. Plane correction (surfels). The two neighbour vectors span the local surface. The Gaussian
   is flattened along their normal, so road, walls and kerbs render as continuous sheets from
   any viewpoint, including the grazing chase-cam angle where camera-facing discs show gaps.
   Pixels at depth discontinuities fall back to camera-facing discs.

build_gaussians() is the plain fixed-size isotropic version for raw points (the original look).
"""
from dataclasses import dataclass, replace

import numpy as np
import torch


@dataclass
class SplatStyle:
    mode: str = "surfel"       # "fixed" | "footprint" (isotropic, sized by spacing) | "surfel" (plane-corrected)
    fixed_size: float = 0.07   # metres, for mode="fixed"
    size_scale: float = 0.6    # sigma = size_scale * neighbourhood std along each axis
    min_size: float = 0.015
    max_size: float = 0.5
    thickness: float = 0.08    # normal-axis sigma floor, as a fraction of the smaller in-plane sigma
    max_aniso: float = 3.0     # cap in-plane elongation (grazing-angle ground gets very long otherwise)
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
def build_gaussians(pts: np.ndarray, rgb: np.ndarray, style: SplatStyle = SplatStyle(mode="fixed"),
                    device: str = "cuda") -> dict:
    """Raw coloured points -> fixed-size isotropic Gaussians (the original 'points' look)."""
    P = torch.as_tensor(np.ascontiguousarray(pts), dtype=torch.float32, device=device)
    C = torch.as_tensor(np.ascontiguousarray(rgb), dtype=torch.float32, device=device) / 255.0
    P, C = _dedupe(P, C, style.dedupe_voxel)
    n = len(P)
    quats = torch.zeros((n, 4), device=device)
    quats[:, 0] = 1
    return dict(means=P, quats=quats, scales=torch.full((n, 3), style.fixed_size, device=device),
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


# ---------------------------------------------------------------------------------------------
# Depth image -> pixel-aligned Gaussians. This is the main path: dense lidar (debug) and
# monocular depth (milestone 3) both arrive as per-camera depth images.
# ---------------------------------------------------------------------------------------------

def _pick_side(P, invd, valid, dim, planar_tol, jump_rel):
    """For each pixel, the difference vector to its neighbour along `dim` (2 = x, 1 = y for
    [B,h,w] grids) that lies on the same surface. Returns (vec [B,h,w,3], ok [B,h,w]).

    Same-surface test uses inverse depth, which is LINEAR in pixel coordinates on any plane:
      * planar: forward and backward inverse-depth slopes agree (works at grazing angles too)
      * otherwise accept the flatter side if its jump is < jump_rel * invd
    """
    def shift(t, k):  # t[.., i+k, ..] along dim, zero past the border
        out = torch.zeros_like(t)
        n = t.shape[dim]
        src = t.narrow(dim, max(k, 0), n - abs(k))
        out.narrow(dim, max(-k, 0), n - abs(k)).copy_(src)
        return out

    vf = shift(valid, 1) & valid
    vb = shift(valid, -1) & valid
    sf = shift(invd, 1) - invd
    sb = invd - shift(invd, -1)
    df = shift(P, 1) - P
    db = P - shift(P, -1)
    both = vf & vb
    planar = both & ((sf - sb).abs() <= planar_tol * torch.maximum(sf.abs(), sb.abs()) + 1e-3 * invd)
    use_f = vf & (~vb | (sf.abs() <= sb.abs()))
    s_ = torch.where(use_f, sf, sb)
    vec = torch.where(use_f[..., None], df, db)
    ok = (vf | vb) & (planar | (s_.abs() < jump_rel * invd))
    return vec, ok


def _pool_blocks(D: torch.Tensor, C: torch.Tensor, s: int, tol: float):
    """Average each s x s block of depth into one sample, without smearing across depth edges.

    Inverse depth is linear in pixel coordinates on any plane, so a least-squares plane fit of a
    block's valid pixels gives the exact value at their centroid: the mean inverse depth, placed
    at the mean pixel position. Pixel-level noise averages out (the surfel normals come from
    differences of neighbouring samples, which amplify it) and planes stay exact.
    A block whose pixels deviate from that plane by more than tol * mean inverse depth spans a
    depth edge; it keeps its centre pixel instead (the unpooled behaviour), so foreground and
    background are never blended. Blocks with fewer than half their pixels valid do the same.
    Colour is averaged over the same pixels.

    D [B,H,W], C [B,H,W,3] -> depth [B,h,w], colour [B,h,w,3], u [B,h,w], v [B,h,w] (pixel coords
    of each sample, OpenCV convention: pixel j is centred at coordinate j)."""
    B, H, W = D.shape
    h, w = -(-H // s), -(-W // s)
    D = torch.nn.functional.pad(D, (0, w * s - W, 0, h * s - H))
    C = torch.nn.functional.pad(C, (0, 0, 0, w * s - W, 0, h * s - H))
    blk = lambda t: t.reshape(B, h, s, w, s, *t.shape[3:]).transpose(2, 3).reshape(B, h, w, s * s, *t.shape[3:])
    Db, Cb = blk(D), blk(C)
    ok = Db > 0
    n = ok.sum(-1).clamp_min(1)
    okf = ok.float()
    inv = torch.where(ok, 1.0 / Db.clamp_min(1e-3), torch.zeros_like(Db))
    off = torch.arange(s, device=D.device, dtype=torch.float32)
    du = off.repeat(s)                      # offsets inside the block, row-major (dy, dx)
    dv = off.repeat_interleave(s)
    mu = (okf * du).sum(-1) / n
    mv = (okf * dv).sum(-1) / n
    mi = inv.sum(-1) / n
    # plane fit (in inverse depth) about the centroid: slopes from the 2x2 normal equations
    xu, xv = (du - mu[..., None]) * okf, (dv - mv[..., None]) * okf
    ri = (inv - mi[..., None]) * okf
    a, b, c = (xu * xu).sum(-1), (xu * xv).sum(-1), (xv * xv).sum(-1)
    pu, pv = (xu * ri).sum(-1), (xv * ri).sum(-1)
    det = (a * c - b * b).clamp_min(1e-6)
    gu, gv = (c * pu - b * pv) / det, (a * pv - b * pu) / det
    resid = (ri - gu[..., None] * xu - gv[..., None] * xv).abs() * okf
    pooled = (n * 2 >= s * s) & (resid.amax(-1) <= tol * mi)
    # fallback: the block's centre pixel, as without pooling
    k = (s // 2) * s + s // 2
    d_c, c_c = Db[..., k], Cb[..., k, :]
    depth = torch.where(pooled, 1.0 / mi.clamp_min(1e-6), d_c)
    colour = torch.where(pooled[..., None], (Cb * okf[..., None]).sum(-2) / n[..., None], c_c)
    jj = torch.arange(w, device=D.device, dtype=torch.float32)[None, None, :] * s
    ii = torch.arange(h, device=D.device, dtype=torch.float32)[None, :, None] * s
    u = jj + torch.where(pooled, mu, torch.full_like(mu, float(s // 2)))
    v = ii + torch.where(pooled, mv, torch.full_like(mv, float(s // 2)))
    return depth, colour, u, v


@torch.no_grad()
def gaussians_from_depth(depth, rgb, K, T_cam_to_world, style: SplatStyle = SplatStyle(),
                         stride: int = 1, planar_tol: float = 0.25, jump_rel: float = 0.08,
                         pool: bool = True, device: str = "cuda") -> dict:
    """Depth images (0 = unknown) + colour images of the SAME size -> Gaussians in world frame.

    Batched over cameras: depth [B,H,W] (or [H,W]), rgb [B,H,W,3] uint8 or float 0..1,
    K [B,3,3], T_cam_to_world [B,4,4]. Pad smaller cameras with depth 0. numpy or torch.

    Modes: "fixed" isotropic fixed_size | "footprint" isotropic, sized by the pixel footprint
    depth*stride/f | "surfel" plane-corrected discs spanning the vectors to neighbouring pixels
    (no gaps between neighbours, flat along the local normal). Pixels at depth discontinuities
    fall back to camera-facing footprint discs so foreground never smears into background.

    pool (stride > 1): each sample is the edge-aware average of its stride x stride block
    (_pool_blocks) instead of one pixel, so per-pixel depth noise doesn't tilt the surfels.
    """
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a) if isinstance(a, np.ndarray) else a,
                                  device=device).float()
    D, C, Kt, Tt = t(depth), t(rgb), t(K), t(T_cam_to_world)
    if D.dim() == 2:
        D, C, Kt, Tt = D[None], C[None], Kt[None], Tt[None]
    if C.max() > 1.5:
        C = C / 255.0
    if pool and stride > 1:
        # average each stride x stride block (inverse depth, edge-aware) instead of keeping one pixel
        D, C, u, v = _pool_blocks(D, C, stride, tol=jump_rel)
    else:
        D, C = D[:, ::stride, ::stride], C[:, ::stride, ::stride]
        # D[::stride] keeps pixel j*stride, whose centre is at coordinate j*stride (OpenCV convention)
        v = (torch.arange(D.shape[1], device=device) * stride).float()[None, :, None]
        u = (torch.arange(D.shape[2], device=device) * stride).float()[None, None, :]
    B, h, w = D.shape
    fx, fy = Kt[:, 0, 0, None, None], Kt[:, 1, 1, None, None]
    cx, cy = Kt[:, 0, 2, None, None], Kt[:, 1, 2, None, None]
    valid = D > 0
    P = torch.stack([(u - cx) / fx * D, (v - cy) / fy * D, D], -1)          # camera frame
    invd = torch.where(valid, 1.0 / D.clamp_min(1e-3), torch.zeros_like(D))
    foot = (D * stride / fx).clamp_min(1e-4)                                # metres per sample

    bidx = torch.arange(B, device=device)[:, None, None].expand(B, h, w)[valid]
    Rc2w = Tt[:, :3, :3][bidx]                                              # [n,3,3]
    means = (Rc2w @ P[valid][..., None])[..., 0] + Tt[:, :3, 3][bidx]
    n = len(means)
    lo, hi, c = style.min_size, style.max_size, style.size_scale

    if style.mode == "fixed":
        scales = torch.full((n, 3), style.fixed_size, device=device)
        R = Rc2w
    elif style.mode == "footprint":
        scales = (c * foot[valid]).clamp(lo, hi)[:, None].expand(n, 3).contiguous()
        R = Rc2w
    elif style.mode == "surfel":
        ex, okx = _pick_side(P, invd, valid, 2, planar_tol, jump_rel)
        ey, oky = _pick_side(P, invd, valid, 1, planar_tol, jump_rel)
        ex, ey, ok = ex[valid], ey[valid], (okx & oky)[valid]
        nrm = torch.cross(ex, ey, dim=1)
        nn = nrm.norm(dim=1)
        ok &= nn > 1e-9
        t1 = ex / ex.norm(dim=1, keepdim=True).clamp_min(1e-9)
        nz = nrm / nn.clamp_min(1e-12)[:, None]
        t2 = torch.cross(nz, t1, dim=1)
        s1 = c * ex.norm(dim=1)
        s2 = c * (ey * t2).sum(1).abs()
        minor = torch.minimum(s1, s2).clamp(lo, hi)
        s1 = torch.minimum(s1.clamp(lo, hi), minor * style.max_aniso)
        s2 = torch.minimum(s2.clamp(lo, hi), minor * style.max_aniso)
        Rcam = torch.stack([t1, t2, nz], 2)
        # fallback at depth discontinuities: camera-facing disc of footprint size
        fs = (c * foot[valid]).clamp(lo, hi)
        Rcam = torch.where(ok[:, None, None], Rcam, torch.eye(3, device=device).expand(n, 3, 3))
        s1, s2 = torch.where(ok, s1, fs), torch.where(ok, s2, fs)
        scales = torch.stack([s1, s2, style.thickness * torch.minimum(s1, s2)], 1)
        R = Rc2w @ Rcam
    else:
        raise ValueError(f"unknown mode {style.mode}")

    return dict(means=means, quats=rotmat_to_quat(R.contiguous()), scales=scales,
                opacities=torch.full((n,), style.opacity, device=device), colors=C[valid])
