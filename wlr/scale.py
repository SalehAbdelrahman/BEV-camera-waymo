"""Camera-only metric scale correction from the ground plane.

Every Waymo camera is mounted at a known height above the road (2.12 m; the vehicle frame
origin is on the ground). If predicted depth has the wrong scale s, the road it reconstructs
sits at height h_pred = h_true / s below the camera. Fitting a plane to the predicted road
(RANSAC, normal constrained near vertical) recovers s = h_true / h_pred - no lidar involved.
"""
import numpy as np
import torch


@torch.no_grad()
def ground_scale(depth: torch.Tensor, K: np.ndarray, R_cam_to_vehicle: np.ndarray, cam_height: float,
                 stride: int = 4, iters: int = 256, max_tilt_deg: float = 15.0, inlier_rel: float = 0.03,
                 min_inliers: int = 200, seed: int = 0):
    """Returns (scale, info) with scale = cam_height / fitted plane height, or (None, info)."""
    dev = depth.device
    d = depth[::stride, ::stride]
    h, w = d.shape
    v, u = torch.meshgrid(torch.arange(h, device=dev) * stride, torch.arange(w, device=dev) * stride,
                          indexing="ij")
    R = torch.as_tensor(R_cam_to_vehicle, dtype=torch.float32, device=dev)
    rays = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(d)], -1)
    rays_v = rays @ R.T                                    # ray directions in vehicle axes
    # candidates: rays pointing clearly downward, valid depth
    cand = (d > 0.5) & (rays_v[..., 2] < -0.05)
    P = (rays_v * d[..., None])[cand]                      # camera-centred points, vehicle axes
    if len(P) < min_inliers:
        return None, {"reason": "too few downward points", "n": int(len(P))}

    g = torch.Generator(device=dev).manual_seed(seed)
    idx = torch.randint(len(P), (iters, 3), device=dev, generator=g)
    a, b, c = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
    n = torch.cross(b - a, c - a, dim=1)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-9)
    n = n * torch.sign(n[:, 2:3]).where(n[:, 2:3] != 0, torch.ones_like(n[:, 2:3]))  # point up
    off = -(n * a).sum(1)                                  # plane: n.p + off = 0; off = height
    ok = (n[:, 2] > np.cos(np.deg2rad(max_tilt_deg))) & (off > 0)
    if not ok.any():
        return None, {"reason": "no near-horizontal plane"}
    dist = (P @ n[ok].T + off[ok]).abs()                   # [N, H]
    inl = dist < inlier_rel * off[ok]
    best = inl.sum(0).argmax()
    mask = inl[:, best]
    if mask.sum() < min_inliers:
        return None, {"reason": "too few inliers", "n": int(mask.sum())}
    # least-squares refit on inliers
    Q = P[mask]
    cen = Q.mean(0)
    _, _, Vt = torch.linalg.svd(Q - cen, full_matrices=False)
    nn = Vt[-1] * torch.sign(Vt[-1, 2])
    height = abs(float((nn * cen).sum()))                  # distance from camera centre to plane
    return cam_height / height, {"height_pred": height, "inliers": int(mask.sum()),
                                 "tilt_deg": float(np.degrees(np.arccos(min(1.0, float(nn[2])))))}
