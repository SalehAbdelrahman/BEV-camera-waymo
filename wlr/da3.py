"""Depth Anything 3 (ByteDance Seed, 2025): DA3METRIC-LARGE as a monocular metric depth model.

    model = get_depth_model("da3-metric")          # wlr.depth interface
    out = model.predict(images, Ks)                # out.depth[i]: HxW metres (GPU)
    make_source("da3-metric") / make_source("anchored-da3")

DA3METRIC-LARGE predicts depth for a canonical focal length; metres = f * out / 300 with f in
pixels at the network's input resolution (the upstream README's rule). Measured on segment A
(scripts/bench_da3.py -> out/da3_bench.md) it beats Metric3D fast with no calibration: median AbsRel
0.048 vs 0.054, frame-to-frame scale drift 0.028 vs 0.040, at the same ~310 ms for five cameras.

Rejected: the any-view models (DA3-SMALL / BASE / LARGE-1.1) fed the current frame plus two earlier
frames with our poses, scaled to metres by aligning their predicted poses to ours (the upstream
API's Umeyama step). Their scale swings 26-38% from frame to frame (median AbsRel 0.068-0.244), and
LARGE-1.1 takes 1.7 s. Depth expressed in the normalised input-pose units is not metric either.

Pre-processing is ours, not the upstream InputProcessor: that one centre-crops every image of a
batch to the smallest, which cuts the 3:2 front cameras down to the side cameras' 2.2:1. Here every
image is resized to `width` (aspect kept) and the side cameras are padded at the bottom to the
front cameras' height; the padding is cut off again afterwards.

Install (not in the base env): clone github.com/ByteDance-Seed/Depth-Anything-3, then
`pip install --no-deps -e .` plus `einops addict omegaconf scipy` and `pip install --no-deps evo`
(xformers / open3d / moviepy etc. are only needed for its exports and app; the export module is
stubbed at import time). DA3METRIC-LARGE is Apache 2.0.
"""
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

from .depth import IMAGENET_MEAN, IMAGENET_STD, DepthOutput, _to_tensor

PATCH = 14


def _load(repo: str):
    import depth_anything_3.utils  # noqa: F401

    if "depth_anything_3.utils.export" not in sys.modules:       # pulls in moviepy, open3d, ...
        stub = types.ModuleType("depth_anything_3.utils.export")
        stub.export = lambda *a, **k: None
        sys.modules["depth_anything_3.utils.export"] = stub
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3.from_pretrained(f"depth-anything/{repo}").to("cuda").eval()


class DA3Metric:
    def __init__(self, width: int = 504, repo: str = "DA3METRIC-LARGE"):
        self.name = "da3-metric"
        self.net = _load(repo)
        self.width = width

    @torch.no_grad()
    def predict(self, images, Ks) -> DepthOutput:
        sizes, xs, f_px = [], [], []
        for im, K in zip(images, Ks):
            H, W = im.shape[:2]
            s = self.width / W
            h = int(round(H * s))
            sizes.append((h, H, W))
            x = F.interpolate(_to_tensor(im, "cuda"), (h, self.width), mode="bilinear", align_corners=False,
                              antialias=True)
            xs.append((x - IMAGENET_MEAN.cuda()) / IMAGENET_STD.cuda())
            f_px.append(0.5 * (K[0, 0] + K[1, 1]) * s)
        Hp = -(-max(h for h, _, _ in sizes) // PATCH) * PATCH
        x = torch.cat([F.pad(x, (0, 0, 0, Hp - x.shape[2])) for x in xs])[None]      # [1,N,3,Hp,w]
        d = self.net.forward(x, None, None, [])["depth"][0].float()
        if d.dim() == 4:
            d = d.squeeze(-1)
        d = d * torch.as_tensor(np.array(f_px), dtype=torch.float32, device=d.device)[:, None, None] / 300.0
        depth = [F.interpolate(d[k:k + 1, None, :h], (H, W), mode="bilinear", align_corners=False)[0, 0].clamp(0, 300)
                 for k, (h, H, W) in enumerate(sizes)]
        return DepthOutput(depth, None)
