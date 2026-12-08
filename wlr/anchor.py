"""Stereo-anchored monocular depth: per-camera scale alignment of Metric3D to motion stereo.

Monocular depth is dense but its scale drifts per camera and per frame (on segment B, FRONT
reads ~7% long and the side cameras ~3% short), so neighbouring cameras put the same surface at
different depths and the map shows doubled surfaces in the overlaps. Motion stereo is sparse but
metrically anchored by the vehicle poses. This source runs both and, per camera:

  1. log-scale  l = median(log(stereo / mono)) over pixels where both have depth (2-60 m);
     needs min_px pixels, otherwise the previous estimate is kept.
  2. smoothing: l is blended into a per-camera running estimate (EMA in log space, weight ema),
     so one bad frame cannot jerk the scale; the result is clamped to `clamp`.
  3. output: mono * exp(l), then (fill="field", the default) multiplied by a smooth correction
     field: the residual log(stereo / scaled mono) averaged with a Gaussian (sigma px) wherever
     stereo has depth, fading back to 1 where stereo is sparse. Stereo bends Metric3D's shape
     towards the measured geometry without its pixel noise.

Camera-only: lidar is never touched.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from .recon import DepthBatch, MonoSource


class StereoAnchor:
    """The alignment step alone, given a stereo and a mono DepthBatch of the same frame."""

    def __init__(self, ema: float = 0.3, min_px: int = 300, clamp=(0.7, 1.4), d_range=(2.0, 60.0),
                 fill: str = "none", fill_tol: float = 0.15, sigma: float = 8.0, field_tol: float = 0.3,
                 density: float = 0.05):
        """fill: "none" (scale only) | "pixel" (stereo depth replaces agreeing pixels; noisy: each
        stereo pixel's error tilts its surfel) | "field" (smooth correction field, see _field).
        sigma: field blur in stereo pixels. field_tol: residuals beyond +-field_tol are outliers.
        density: local stereo coverage at which the field is applied at half strength."""
        assert fill in ("none", "pixel", "field"), fill
        self.ema, self.min_px, self.clamp, self.d_range = ema, min_px, clamp, d_range
        self.fill, self.fill_tol = fill, fill_tol
        self.sigma, self.field_tol, self.density = sigma, field_tol, density
        self.log_s = {}            # camera -> smoothed log-scale
        self.last = {}             # camera -> (raw log-scale this frame or None, n pixels)

    def reset(self):
        self.log_s.clear()
        self.last.clear()

    @torch.no_grad()
    def __call__(self, cams, mono: DepthBatch, stereo: DepthBatch) -> torch.Tensor:
        """cams: camera names in batch order. Returns the aligned depth [B,H,W] on mono's grid."""
        out = mono.depth.clone()
        for k, c in enumerate(cams):
            # this camera's valid region on each grid (batches are padded to a common size)
            r = stereo.K[k][0, 0] / mono.K[k][0, 0]
            dm_full = mono.depth[k]
            ds = stereo.depth[k]
            # mono sampled at stereo pixel centres
            hs, ws = ds.shape
            ys = ((torch.arange(hs, device=ds.device) + 0.5) / r - 0.5).round().long().clamp(0, dm_full.shape[0] - 1)
            xs = ((torch.arange(ws, device=ds.device) + 0.5) / r - 0.5).round().long().clamp(0, dm_full.shape[1] - 1)
            dm = dm_full[ys][:, xs]
            ok = (ds > self.d_range[0]) & (ds < self.d_range[1]) & (dm > self.d_range[0]) & (dm < self.d_range[1])
            n = int(ok.sum())
            raw = float(torch.median(torch.log(ds[ok] / dm[ok]))) if n >= self.min_px else None
            self.last[c] = (raw, n)
            if raw is not None:
                prev = self.log_s.get(c)
                self.log_s[c] = raw if prev is None else (1 - self.ema) * prev + self.ema * raw
                lo, hi = np.log(self.clamp[0]), np.log(self.clamp[1])
                self.log_s[c] = float(np.clip(self.log_s[c], lo, hi))
            s = float(np.exp(self.log_s.get(c, 0.0)))
            out[k] = dm_full * s
            if self.fill == "field":
                res = torch.log(ds / (dm * s).clamp_min(1e-3))
                okr = ok & (res.abs() < np.log1p(self.field_tol))
                f = self._field(torch.where(okr, res, torch.zeros_like(res)), okr.float())
                f = F.interpolate(f[None, None], size=dm_full.shape, mode="bilinear", align_corners=False)[0, 0]
                out[k] = out[k] * torch.exp(f)
            elif self.fill == "pixel":
                # stereo onto the mono grid (nearest), keep it where it agrees with the scaled mono
                Hm, Wm = dm_full.shape
                yi = ((torch.arange(Hm, device=ds.device) + 0.5) * r - 0.5).round().long().clamp(0, hs - 1)
                xi = ((torch.arange(Wm, device=ds.device) + 0.5) * r - 0.5).round().long().clamp(0, ws - 1)
                su = ds[yi][:, xi]
                agree = (su > 0) & (out[k] > 0) & ((su / out[k].clamp_min(1e-3) - 1).abs() < self.fill_tol)
                out[k] = torch.where(agree, su, out[k])
        return out

    def _field(self, res: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Normalised convolution: Gaussian-weighted mean of the log residual around each pixel,
        faded towards 0 (scale only) where stereo coverage is thin."""
        r = int(3 * self.sigma)
        x = torch.arange(-r, r + 1, device=res.device, dtype=torch.float32)
        g = torch.exp(-0.5 * (x / self.sigma) ** 2)
        g = g / g.sum()
        st = torch.stack([res * w, w])[:, None]                       # [2,1,H,W]
        st = F.conv2d(st, g.view(1, 1, 1, -1), padding=(0, r))
        st = F.conv2d(st, g.view(1, 1, -1, 1), padding=(r, 0))
        num, den = st[0, 0], st[1, 0]
        return num / den.clamp_min(1e-6) * (den / (den + self.density))

    def scales(self) -> dict:
        return {c: float(np.exp(v)) for c, v in self.log_s.items()}


class AnchoredSource:
    """Depth source "anchored" (viewer / render_recon / record_trial): Metric3D scaled per camera
    to motion stereo. Output grid, stride and sky mask are the mono source's."""

    camera_only = True

    def __init__(self, mono: str = "metric3d-vit-s-fast", fill: str = "field", **anchor_kw):
        from .stereo import MotionStereo
        self.name = "anchored" if mono == "metric3d-vit-s-fast" else f"anchored-{mono.split('-')[0]}"
        self.mono = MonoSource(mono)
        # measured depth only (no hole filling: interpolated pixels would just echo their neighbours);
        # no sky mask: mono's already zeroes the sky, and stereo is only used where mono has depth
        self.stereo = MotionStereo(sky_mask=False, fill_gap=0)
        self.anchor = StereoAnchor(fill=fill, **anchor_kw)
        self.stride = self.mono.stride
        self.last_index = None
        self.timing = {}

    def reset(self):
        self.stereo.reset()
        self.anchor.reset()
        self.last_index = None

    @torch.no_grad()
    def __call__(self, f) -> DepthBatch:
        if self.last_index is not None and not (0 < f.index - self.last_index <= self.stereo.max_gap):
            self.anchor.reset()                       # seek: the running scales belong to another place
        self.last_index = f.index
        t0 = time.perf_counter()
        sb = self.stereo(f)
        t1 = time.perf_counter()
        mb = self.mono(f)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        depth = self.anchor(list(f.cams), mb, sb)
        self.timing = {"stereo_ms": (t1 - t0) * 1000, "mono_ms": (t2 - t1) * 1000,
                       **{f"scale_{c}": s for c, s in self.anchor.scales().items()}}
        return DepthBatch(depth, mb.rgb, mb.K, mb.T, mb.stride, mb.sky)
