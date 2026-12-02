"""Live reconstruction: depth source -> pixel-aligned surfels -> rolling world window.

    src = make_source("metric3d-vit-s-fast", ds)     # or "dav2-small", "metric3d-vit-s", "lidar"
    rec = Reconstructor(src)
    for f in player.stream():
        g = rec.step(f)                               # Gaussians for the current window (world)

Depth sources are interchangeable: every one returns per-camera depth images, so the surfel
builder (wlr.gaussians.gaussians_from_depth), window and renderer are shared. "lidar" is the
reference path and uses lidar; every other source is camera-only.
"""
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .color import enhance_clahe, enhance_levels
from .densify import complete_depth, sparse_to_grid
from .gaussians import SplatStyle, concat, gaussians_from_depth


@dataclass
class DepthBatch:
    depth: torch.Tensor     # [B,H,W] metres, 0 = unknown; cameras padded to a common size
    rgb: np.ndarray         # [B,H,W,3] uint8, same grid as depth
    K: np.ndarray           # [B,3,3] for that grid
    T: np.ndarray           # [B,4,4] camera-to-world (OpenCV axes)
    stride: int             # subsampling used when building Gaussians


def _pad_batch(arrs, H, W, dtype):
    out = np.zeros((len(arrs), H, W) + arrs[0].shape[2:], dtype)
    for b, a in enumerate(arrs):
        out[b, :a.shape[0], :a.shape[1]] = a
    return out


class LidarSource:
    """Reference: sparse lidar -> dense depth (wlr.densify) at grid_scale of the loaded image."""

    camera_only = False

    def __init__(self, ds, grid_scale: float = 0.5, stride: int = 2):
        self.name, self.ds, self.grid_scale, self.stride = "lidar", ds, grid_scale, stride

    def __call__(self, f) -> DepthBatch:
        cams = list(f.cams.values())
        sizes = [(int(cv.image.shape[0] * self.grid_scale), int(cv.image.shape[1] * self.grid_scale))
                 for cv in cams]
        H, W = max(s[0] for s in sizes), max(s[1] for s in sizes)
        sparse, rgb, Ks = [], [], []
        for cv, (h, w) in zip(cams, sizes):
            uv, d = self.ds.lidar_depth(f.index, cv.name)
            sparse.append(sparse_to_grid(uv, d, h, w, self.grid_scale))
            rgb.append(cv2.resize(cv.image, (w, h), interpolation=cv2.INTER_AREA))
            K = cv.K.copy()
            K[:2] *= self.grid_scale
            Ks.append(K)
        depth = complete_depth(_pad_batch(sparse, H, W, np.float32))
        return DepthBatch(depth, _pad_batch(rgb, H, W, np.uint8), np.stack(Ks),
                          np.stack([cv.T_cam_to_world for cv in cams]), self.stride)


class MonoSource:
    """Camera-only: a monocular depth model (wlr.depth) on every camera image."""

    camera_only = True

    def __init__(self, model_name: str, stride: int = 4, sky_mask: bool = True):
        from .depth import get_depth_model
        from .sky import SkySegmenter

        self.name, self.stride = model_name, stride
        self.model = get_depth_model(model_name)
        self.sky = SkySegmenter() if sky_mask else None

    def __call__(self, f) -> DepthBatch:
        cams = list(f.cams.values())
        images = [cv.image for cv in cams]
        out = self.model.predict(images, [cv.K for cv in cams])
        skies = self.sky(images) if self.sky is not None else [None] * len(cams)
        H = max(cv.image.shape[0] for cv in cams)
        W = max(cv.image.shape[1] for cv in cams)
        depth = torch.zeros((len(cams), H, W), device=out.depth[0].device)
        for b, (d, sky) in enumerate(zip(out.depth, skies)):
            if sky is not None:
                d = torch.where(sky, torch.zeros_like(d), d)
            depth[b, :d.shape[0], :d.shape[1]] = d
        return DepthBatch(depth, _pad_batch([cv.image for cv in cams], H, W, np.uint8),
                          np.stack([cv.K for cv in cams]), np.stack([cv.T_cam_to_world for cv in cams]),
                          self.stride)


def make_source(name: str, ds=None, **kw):
    return LidarSource(ds) if name == "lidar" else MonoSource(name, **kw)


def edge_mask(depth: torch.Tensor, k: int = 5, max_ratio: float = 1.2) -> torch.Tensor:
    """True where a k x k neighbourhood spans a depth ratio > max_ratio: the soft ramps a depth
    network predicts across object outlines ("flying pixels" strung along camera rays).
    Sloping ground stays below the threshold (about 1.13 at 70 m for 5x5 at 1/2 res)."""
    d = depth[:, None]
    valid = d > 0
    big = torch.full_like(d, 1e6)
    dmax = F.max_pool2d(torch.where(valid, d, torch.zeros_like(d)), k, 1, k // 2)
    dmin = -F.max_pool2d(-torch.where(valid, d, big), k, 1, k // 2)
    return ((dmax / dmin.clamp_min(1e-3)) > max_ratio)[:, 0] & valid[:, 0]


def moving_mask(means: torch.Tensor, boxes, T_vehicle_to_world: np.ndarray, min_speed=0.5, margin=0.5):
    """Gaussians inside labelled boxes of objects moving faster than min_speed (m/s).

    NOTE: uses Waymo's ground-truth 3D labels as a stand-in for a detector/tracker."""
    moving = [b.get("camera_synced_box") or b["box"] for b in boxes if np.hypot(*b["speed"]) >= min_speed]
    mask = torch.zeros(len(means), dtype=torch.bool, device=means.device)
    if not moving or not len(means):
        return mask
    Tinv = torch.as_tensor(np.linalg.inv(T_vehicle_to_world), dtype=torch.float32, device=means.device)
    p = means @ Tinv[:3, :3].T + Tinv[:3, 3]                       # vehicle frame
    B = torch.as_tensor(np.array(moving), dtype=torch.float32, device=means.device)  # [M,7]
    d = p[:, None, :] - B[None, :, :3]                              # [N,M,3]
    c, s = torch.cos(-B[:, 6]), torch.sin(-B[:, 6])
    lx = c * d[..., 0] - s * d[..., 1]
    ly = s * d[..., 0] + c * d[..., 1]
    inside = ((lx.abs() <= B[:, 3] / 2 + margin) & (ly.abs() <= B[:, 4] / 2 + margin)
              & (d[..., 2].abs() <= B[:, 5] / 2 + margin))
    return inside.any(1)


class Reconstructor:
    def __init__(self, source, style: SplatStyle = SplatStyle(), window: int = 10, radius: float = 60.0,
                 max_range: float = 70.0, mask_dynamic: bool = True, edge_ratio: float | None = 1.2,
                 color: str = "levels"):
        """edge_ratio: drop depth-edge pixels (see edge_mask); None disables. Applied to camera-only
        sources (lidar depth is already edge-aware).
        color: "raw" | "levels" (GPU, default) | "clahe" (OpenCV). Cosmetic only."""
        self.source, self.style = source, style
        self.edge_ratio = edge_ratio
        self.color = color
        self.window, self.radius, self.max_range = window, radius, max_range
        self.mask_dynamic = mask_dynamic
        self.frames: deque = deque(maxlen=window)  # static Gaussians per frame
        self.dynamic = None                        # moving objects: current frame only
        self.last_index = None
        self.timing = {}

    def reset(self):
        self.frames.clear()
        self.dynamic, self.last_index = None, None

    @torch.no_grad()
    def step(self, f) -> dict:
        if self.last_index is not None and not (0 < f.index - self.last_index <= self.window):
            self.reset()                            # seek or loop: old frames no longer adjacent
        self.last_index = f.index
        t0 = time.perf_counter()
        batch = self.source(f)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        depth = torch.where(batch.depth > self.max_range, torch.zeros_like(batch.depth), batch.depth)
        if self.edge_ratio and self.source.camera_only:
            depth = torch.where(edge_mask(depth, max_ratio=self.edge_ratio), torch.zeros_like(depth), depth)
        rgb = batch.rgb
        if self.color == "levels":
            rgb = enhance_levels(torch.as_tensor(rgb, device=depth.device).float() / 255.0)
        elif self.color == "clahe":
            rgb = enhance_clahe(rgb)
        g = gaussians_from_depth(depth, rgb, batch.K, batch.T, self.style, stride=batch.stride)
        if self.mask_dynamic:
            dyn = moving_mask(g["means"], f.boxes, f.T_vehicle_to_world)
            self.dynamic = {k: v[dyn] for k, v in g.items()}
            g = {k: v[~dyn] for k, v in g.items()}
        self.frames.append(g)
        out = concat(list(self.frames) + ([self.dynamic] if self.dynamic is not None else []))
        ego = torch.as_tensor(f.T_vehicle_to_world[:3, 3], dtype=torch.float32, device=out["means"].device)
        keep = (out["means"][:, :2] - ego[:2]).norm(dim=1) < self.radius
        out = {k: v[keep] for k, v in out.items()}
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        self.timing = {"depth_ms": (t1 - t0) * 1000, "build_ms": (t2 - t1) * 1000,
                       "n_gaussians": int(keep.sum()), "frame_gaussians": int(len(g["means"]))}
        return out
