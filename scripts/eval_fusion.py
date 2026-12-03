"""Does fusion (carving) and scale alignment help? Variants on the same depth, scored vs lidar.

Per variant, over frames [0, N) of a segment, all cameras:
  frame AbsRel    depth actually used for the new frame (after alignment) vs lidar
  scale std       std over time of each camera's median(used depth / lidar), averaged ("pulsing")
  window AbsRel   the whole window rendered from the current cameras vs lidar
                  (stacked, inconsistent copies of the same surface make this worse)
  Gaussians, build ms
plus chase-cam renders at a few frames -> out/fusion_<seg>_<model>.jpg

    python scripts/eval_fusion.py --models metric3d-vit-s-fast dav2-small --frames 120
"""
import argparse
import os

import cv2
import numpy as np
import torch

from wlr.dataset import SegmentDataset
from wlr.recon import DepthBatch, MonoSource, Reconstructor
from wlr.render import intrinsics, look_at, render, view_points

VARIANTS = [  # label, window, fuse, keep_recent, align
    ("old (w10)", 10, False, 1, False),
    ("fuse keep1 (w30)", 30, True, 1, False),
    ("fuse keep3 (w30)", 30, True, 3, False),
]


class CachedSource:
    """Runs the depth model once per frame and replays it for every variant (CPU cache)."""

    camera_only = True

    def __init__(self, src):
        self.src, self.name, self.cache = src, src.name, {}

    def __call__(self, f):
        if f.index not in self.cache:
            b = self.src(f)
            self.cache[f.index] = DepthBatch(b.depth.cpu(), b.rgb, b.K, b.T, b.stride,
                                             None if b.sky is None else b.sky.cpu())
        b = self.cache[f.index]
        return DepthBatch(b.depth.cuda(), b.rgb, b.K, b.T, b.stride,
                          None if b.sky is None else b.sky.cuda())


@torch.no_grad()
def window_depth(g, K, T, H, W):
    from gsplat import rasterization
    view = torch.linalg.inv(torch.as_tensor(T, dtype=torch.float32, device="cuda"))
    Ks = torch.as_tensor(K, dtype=torch.float32, device="cuda")
    d, a, _ = rasterization(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                            view, Ks, W, H, render_mode="ED", far_plane=500.0)
    return torch.where(a[..., 0] > 0.5, d[..., 0], torch.zeros_like(d[..., 0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", default=["data/10526338824408452410_5714_660_5734_660",
                                                      "data/10017090168044687777_6380_000_6400_000"])
    ap.add_argument("--models", nargs="+", default=["metric3d-vit-s-fast", "dav2-small"])
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--shots", type=int, nargs="+", default=[60, 100])
    a = ap.parse_args()
    W, H = 480, 270
    Kc = intrinsics(W, H, 60)
    lines = ["| segment | model | variant | frame AbsRel | scale std | window AbsRel | Gaussians | build ms |",
             "|---|---|---|---|---|---|---|---|"]
    for seg in a.segments:
        ds = SegmentDataset(seg)
        tag = os.path.basename(seg)[:6]
        n = min(a.frames, len(ds))
        for model in a.models:
            src = CachedSource(MonoSource(model))
            shots = []
            for label, window, fuse, keep, align in VARIANTS:
                rec = Reconstructor(src, window=window, fuse=fuse, keep_recent=keep, align=align)
                fr_ar, win_ar, ratios, ngs, bms, row = [], [], {}, [], [], []
                for i in range(n):
                    f = ds.frame(i)
                    g = rec.step(f)
                    D, B = rec.last_depth, rec.last_batch
                    Wd = window_depth(g, B.K, B.T, D.shape[1], D.shape[2])
                    for b, c in enumerate(f.cams):
                        uv, d = ds.lidar_depth(i, c)
                        k = (d > 1) & (d < 70)
                        uv, d = uv[k].astype(int), d[k]
                        u, v = torch.as_tensor(uv[:, 0], device="cuda"), torch.as_tensor(uv[:, 1], device="cuda")
                        for arr, src_d in ((fr_ar, D), (win_ar, Wd)):
                            p = src_d[b, v, u].cpu().numpy()
                            ok = p > 0
                            if ok.sum() > 50:
                                arr.append(np.mean(np.abs(p[ok] - d[ok]) / d[ok]))
                                if arr is fr_ar:
                                    ratios.setdefault(c, []).append(np.median(p[ok] / d[ok]))
                    ngs.append(rec.timing["n_gaussians"])
                    bms.append(rec.timing["build_ms"])
                    if i in a.shots:
                        img = render(g, look_at(*view_points(f.T_vehicle_to_world, "chase")), Kc, W, H)
                        cv2.putText(img, f"{label} f{i}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                        row.append(img)
                shots.append(np.concatenate(row, 0))
                std = np.mean([np.std(v) for v in ratios.values()])
                line = (f"| {tag} | {model} | {label} | {np.mean(fr_ar):.3f} | {std:.3f} | {np.mean(win_ar):.3f} | "
                        f"{np.median(ngs) / 1e6:.2f} M | {np.median(bms[1:]):.0f} |")
                lines.append(line)
                print(line, flush=True)
            cv2.imwrite(f"out/fusion_{tag}_{model}.jpg", cv2.cvtColor(np.concatenate(shots, 1), cv2.COLOR_RGB2BGR))
            del src
            torch.cuda.empty_cache()
    open("out/fusion_eval.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
