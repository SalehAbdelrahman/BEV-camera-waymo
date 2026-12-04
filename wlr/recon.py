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
    sky: torch.Tensor | None = None   # [B,H,W] bool: pixels that see open sky (camera sources)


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
        sky_all = torch.zeros((len(cams), H, W), dtype=torch.bool, device=depth.device)
        for b, (d, sky) in enumerate(zip(out.depth, skies)):
            if sky is not None:
                d = torch.where(sky, torch.zeros_like(d), d)
                sky_all[b, :sky.shape[0], :sky.shape[1]] = sky
            depth[b, :d.shape[0], :d.shape[1]] = d
        return DepthBatch(depth, _pad_batch([cv.image for cv in cams], H, W, np.uint8),
                          np.stack([cv.K for cv in cams]), np.stack([cv.T_cam_to_world for cv in cams]),
                          self.stride, sky_all if self.sky is not None else None)


def make_source(name: str, ds=None, **kw):
    if name == "lidar":
        return LidarSource(ds)
    if name == "anchored":
        from .anchor import AnchoredSource
        return AnchoredSource(**kw)
    if name == "stereo":
        from .stereo import MotionStereo
        return MotionStereo(**kw)
    return MonoSource(name, **kw)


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


def _project(means: torch.Tensor, K: np.ndarray, T: np.ndarray, H: int, W: int):
    """Project world points into B cameras. Yields (b, u, v, z, ok) per camera (pixel indices
    rounded; ok = in front of the camera and inside the H x W grid)."""
    dev = means.device
    Ti = torch.linalg.inv(torch.as_tensor(T, dtype=torch.float32, device=dev))
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
    for b in range(len(Kt)):
        p = means @ Ti[b, :3, :3].T + Ti[b, :3, 3]
        z = p[:, 2]
        zc = z.clamp_min(0.3)
        u = torch.round(Kt[b, 0, 0] * p[:, 0] / zc + Kt[b, 0, 2]).long()
        v = torch.round(Kt[b, 1, 1] * p[:, 1] / zc + Kt[b, 1, 2]).long()
        ok = (z > 0.3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        yield b, u.clamp(0, W - 1), v.clamp(0, H - 1), z, ok


@torch.no_grad()
def carve_mask(means: torch.Tensor, ref: torch.Tensor, K: np.ndarray, T: np.ndarray, tol: float):
    """Classify window Gaussians against the surface the current cameras now observe.

    ref [B,H,W]: depth to compare with (inf = open sky, 0 = unknown: never carve).
    For a Gaussian at z-depth z projecting to a pixel with ref r:
      front:  z < r * (1 - tol)              floats in front of the surface (or in the sky)
      on:     r * (1 - tol) <= z < r*(1+tol)  another copy of the surface the camera sees now
    Gaussians behind the surface (occluded) or outside every view are in neither mask.
    Returns (front, on) bool masks."""
    B, H, W = ref.shape
    front = torch.zeros(len(means), dtype=torch.bool, device=means.device)
    on = torch.zeros_like(front)
    for b, u, v, z, ok in _project(means, K, T, H, W):
        r = ref[b, v, u]
        ok = ok & (r > 0)
        front |= ok & (z < r * (1 - tol))
        on |= ok & (z >= r * (1 - tol)) & (z < r * (1 + tol))
    return front, on & ~front


@torch.no_grad()
def window_scale(means: torch.Tensor, depth: torch.Tensor, K: np.ndarray, T: np.ndarray,
                 lo: float = 0.75, hi: float = 1.33, max_points: int = 200_000):
    """Median of (window point z-depth / new depth) over window points that land on valid new
    depth with a ratio in [lo, hi] (same surface; occluded points mostly fall outside).
    Uses Gaussian centres, which lie on surfaces, so it is unbiased (rendered depth blends
    neighbouring splats and reads ~2% far on grazing ground, which would compound).
    Returns (ratio or None, n)."""
    if len(means) > max_points:
        means = means[torch.randperm(len(means), device=means.device)[:max_points]]
    B, H, W = depth.shape
    ratios = []
    for b, u, v, z, ok in _project(means, K, T, H, W):
        d = depth[b, v, u]
        r = z / d.clamp_min(1e-3)
        ratios.append(r[ok & (d > 0) & (r > lo) & (r < hi)])
    r = torch.cat(ratios)
    return (float(r.median()) if len(r) else None), int(len(r))


class Reconstructor:
    def __init__(self, source, style: SplatStyle = SplatStyle(), window: int = 30, radius: float | None = None,
                 persist: bool = True, max_range: float = 70.0, mask_dynamic: bool = True, edge_ratio: float | None = 1.2,
                 color: str = "levels", fuse: bool = True, carve_tol: float = 0.2, keep_recent: int = 3,
                 align: bool = False, align_strength: float = 0.7, align_clamp=(0.85, 1.18)):
        """window: frames kept individually (the newest keep_recent of them blend on revisits).
        persist: frames leaving the window are merged into a persistent map instead of dropped, like
            the viewer's lidar trail, so everything the cameras have seen stays (the area behind the
            car included). The map is carved like the window: a surface seen again replaces its old
            copy, so revisits don't stack. A seek keeps the map (the static world is still valid).
        radius: only return Gaussians within this distance (m) of the car; None returns everything.
        edge_ratio: drop depth-edge pixels (see edge_mask); None disables. Applied to camera-only
        sources (lidar depth is already edge-aware).
        color: "raw" | "levels" (GPU, default) | "clahe" (OpenCV). Cosmetic only.
        fuse: before adding a frame, carve window Gaussians against the surface the current cameras
            observe (carve_mask): anything floating in front of it is always removed; other copies
            of that surface are removed once they are more than keep_recent frames old. Visible
            surfaces then come from the last few observations (which blend, averaging depth noise
            and softening seams); what has left the view is kept. Stops the window stacking many
            slightly different copies of the same object (trees "fanning out").
        align: rescale each new frame's depth towards the window it lands in (window_scale,
            clamped to align_clamp, applied with exponent align_strength). Camera-only sources.
            Off by default: on both segments it did not reduce per-camera scale variation vs lidar
            (scripts/eval_fusion.py), so the variation is not a frame-global jitter."""
        self.source, self.style = source, style
        self.edge_ratio = edge_ratio
        self.color = color
        self.fuse, self.carve_tol, self.keep_recent = fuse, carve_tol, keep_recent
        self.align, self.align_strength, self.align_clamp = align, align_strength, align_clamp
        self.last_depth = None
        self.window, self.radius, self.max_range = window, radius, max_range
        self.mask_dynamic = mask_dynamic
        self.persist = persist
        self.frames: deque = deque()               # static Gaussians per recent frame, oldest first
        self.map = None                            # persist: everything older than the window, merged
        self.dynamic = None                        # moving objects: current frame only
        self.last_index = None
        self.timing = {}

    def reset(self, keep_map: bool = False):
        """Forget the recent frames (they are no longer adjacent after a seek). With keep_map they are
        folded into the persistent map first."""
        if keep_map and self.persist:
            self._to_map(len(self.frames))
        else:
            self.frames.clear()
            self.map = None
        self.dynamic, self.last_index = None, None

    def _to_map(self, n: int):
        old = [self.frames.popleft() for _ in range(n)]
        if old:
            self.map = concat(([self.map] if self.map is not None else []) + old)

    @torch.no_grad()
    def step(self, f) -> dict:
        if self.last_index is not None and not (0 < f.index - self.last_index <= self.window):
            self.reset(keep_map=True)               # seek or loop: old frames no longer adjacent
        self.last_index = f.index
        t0 = time.perf_counter()
        batch = self.source(f)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        raw = batch.depth
        far = raw > self.max_range
        depth = torch.where(far, torch.zeros_like(raw), raw)
        if self.edge_ratio and self.source.camera_only:
            depth = torch.where(edge_mask(depth, max_ratio=self.edge_ratio), torch.zeros_like(depth), depth)
        B, H, W = depth.shape
        self.frames = deque(g for g in self.frames if len(g["means"]))
        # the map is carved like a frame older than the whole window
        chunks = ([self.map] if self.map is not None and len(self.map["means"]) else []) + list(self.frames)

        scale, n_carved = 1.0, 0
        if self.frames and self.align and self.source.camera_only:
            s_raw, n = window_scale(torch.cat([g["means"] for g in self.frames]), depth, batch.K, batch.T)
            if s_raw is not None and n > 500:            # enough overlap with the window
                scale = min(max(s_raw, self.align_clamp[0]), self.align_clamp[1]) ** self.align_strength
                depth = depth * scale

        if chunks and self.fuse:
            ref = depth.clone()
            ref = torch.where(far & (ref == 0), torch.full_like(ref, self.max_range), ref)
            if batch.sky is not None:
                ref = torch.where(batch.sky, torch.full_like(ref, float("inf")), ref)
            # one pass over the whole window, then split back into frames (oldest first)
            sizes = [len(g["means"]) for g in chunks]
            ages = list(range(len(self.frames), 0, -1))
            if len(chunks) > len(self.frames):
                ages = [max(len(self.frames) + 1, self.keep_recent)] + ages
            age = torch.repeat_interleave(torch.as_tensor(ages, device=depth.device),
                                          torch.as_tensor(sizes, device=depth.device))
            front, on = carve_mask(torch.cat([g["means"] for g in chunks]), ref, batch.K, batch.T,
                                   self.carve_tol)
            keep = ~(front | (on & (age >= self.keep_recent)))
            n_carved = int((~keep).sum())
            kept = [{k: v[kp] for k, v in g.items()} for g, kp in zip(chunks, keep.split(sizes))]
            if len(chunks) > len(self.frames):
                self.map = kept.pop(0)
            self.frames = deque(kept)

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
        if len(self.frames) > self.window:
            if self.persist:
                self._to_map(len(self.frames) - self.window)
            else:
                while len(self.frames) > self.window:
                    self.frames.popleft()
        self.last_depth, self.last_batch = depth, batch
        out = concat(([self.map] if self.map is not None else []) + list(self.frames)
                     + ([self.dynamic] if self.dynamic is not None else []))
        if self.radius is not None:
            ego = torch.as_tensor(f.T_vehicle_to_world[:3, 3], dtype=torch.float32, device=out["means"].device)
            near = (out["means"][:, :2] - ego[:2]).norm(dim=1) < self.radius
            out = {k: v[near] for k, v in out.items()}
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        self.timing = {"depth_ms": (t1 - t0) * 1000, "build_ms": (t2 - t1) * 1000,
                       "n_gaussians": int(len(out["means"])), "frame_gaussians": int(len(g["means"])),
                       "map_gaussians": int(len(self.map["means"])) if self.map is not None else 0,
                       "scale": scale, "carved": n_carved}
        return out
