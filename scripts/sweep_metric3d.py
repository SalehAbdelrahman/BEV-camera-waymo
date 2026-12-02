"""Speed/accuracy sweep for Metric3D v2 ViT-S: input size x refinement iterations x dtype.

    python scripts/sweep_metric3d.py   -> out/metric3d_sweep.md
"""
import time

import numpy as np
import torch

from wlr import CAMERAS
from wlr.dataset import SegmentDataset
from wlr.depth import Metric3DV2

CONFIGS = [  # (input_size, iters, dtype)
    ((616, 1064), 4, torch.bfloat16),
    ((616, 1064), 4, torch.float16),
    ((616, 1064), 2, torch.bfloat16),
    ((616, 1064), 1, torch.bfloat16),
    ((448, 784), 4, torch.bfloat16),
    ((448, 784), 2, torch.bfloat16),
    ((392, 672), 2, torch.bfloat16),
    ((308, 532), 4, torch.bfloat16),
]


def main():
    ds = SegmentDataset("data/10526338824408452410_5714_660_5734_660")
    frames = [ds.frame(i) for i in range(0, 199, 20)]
    gt = {(f.index, c): ds.lidar_depth(f.index, c) for f in frames for c in CAMERAS}
    model = Metric3DV2("vit-s")
    rows = ["| input | iters | dtype | ms / 5 cams | Hz | AbsRel raw | d1 raw |", "|---|---|---|---|---|---|---|"]
    for size, iters, dt in CONFIGS:
        model.INPUT, model.dtype = size, dt
        for m in model.model.modules():
            if hasattr(m, "iters"):
                m.iters = iters
        for f in frames[:2]:
            model.predict([f.cams[c].image for c in CAMERAS], [f.cams[c].K for c in CAMERAS])
        ts, ar, d1 = [], [], []
        for f in frames:
            torch.cuda.synchronize(); t = time.perf_counter()
            out = model.predict([f.cams[c].image for c in CAMERAS], [f.cams[c].K for c in CAMERAS])
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            for i, c in enumerate(CAMERAS):
                uv, d = gt[f.index, c]
                k = (d > 1) & (d < 80)
                uv, d = uv[k].astype(int), d[k]
                p = out.depth[i][uv[:, 1], uv[:, 0]].cpu().numpy()
                ar.append(np.mean(np.abs(p - d) / d))
                d1.append(np.mean(np.maximum(p / d, d / p) < 1.25))
        ms = np.median(ts) * 1000
        row = f"| {size[0]}x{size[1]} | {iters} | {str(dt).split('.')[-1]} | {ms:.0f} | {1000 / ms:.1f} | {np.mean(ar):.3f} | {np.mean(d1):.3f} |"
        rows.append(row)
        print(row, flush=True)
    open("out/metric3d_sweep.md", "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
