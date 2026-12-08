"""Depth Anything 3 metric (wlr/da3.py) against lidar, next to Metric3D fast (the live default).

    python scripts/bench_da3.py --sources metric3d-vit-s-fast da3-metric anchored anchored-da3
    -> out/da3_bench.md

Each source runs over the segment in order (anchored sources need earlier frames) and is scored
every --every frames after --warmup: median / mean AbsRel and d1 on all lidar pixels (1-80 m) per
camera, and the per-image scale pred/lidar (median, and its std across frames = scale drift).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wlr import CAMERAS  # noqa: E402
from wlr.dataset import SegmentDataset  # noqa: E402
from wlr.recon import make_source  # noqa: E402

SEGS = {"A": "data/10526338824408452410_5714_660_5734_660",
        "B": "data/10017090168044687777_6380_000_6400_000"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="A")
    ap.add_argument("--sources", nargs="+", default=["metric3d-vit-s-fast", "da3-metric"])
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="out/da3_bench.md")
    a = ap.parse_args()
    ds = SegmentDataset(SEGS.get(a.segment, a.segment), downscale=2)
    rows = []
    for name in a.sources:
        src = make_source(name, ds)
        err = {c: [] for c in CAMERAS}
        scl = {c: [] for c in CAMERAS}
        ms = []
        for i in range(len(ds)):
            f = ds.frame(i)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            b = src(f)
            torch.cuda.synchronize()
            if i >= 3:
                ms.append((time.perf_counter() - t0) * 1000)
            if i < a.warmup or (i - a.warmup) % a.every:
                continue
            d = b.depth.cpu().numpy()
            for k, c in enumerate(f.cams):
                uv, zl = ds.lidar_depth(i, c)
                keep = (zl > 1) & (zl < 80)
                u = uv[keep, 0].astype(int)
                v = uv[keep, 1].astype(int)
                zp, zl = d[k][v, u], zl[keep]
                ok = zp > 0
                err[c].append(np.stack([zp[ok], zl[ok]], 1))
                scl[c].append(float(np.median(zp[ok] / zl[ok])))
        rel = lambda x: np.abs(x[:, 0] - x[:, 1]) / x[:, 1]
        d1 = lambda x: np.mean(np.maximum(x[:, 0] / x[:, 1], x[:, 1] / x[:, 0]) < 1.25)
        allx = np.concatenate([np.concatenate(err[c]) for c in CAMERAS])
        cells = [f"{np.median(rel(np.concatenate(err[c]))):.3f}" for c in CAMERAS]
        drift = np.mean([np.std(scl[c]) for c in CAMERAS])
        rows.append(f"| {name} | **{np.median(rel(allx)):.3f}** / {rel(allx).mean():.3f} | {d1(allx):.3f} | "
                    + " | ".join(cells) + f" | {np.median([np.median(scl[c]) for c in CAMERAS]):.3f} ± {drift:.3f} "
                    f"| {np.median(ms):.0f} | {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} |")
        print(rows[-1], flush=True)
        del src
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    md = [f"# Depth Anything 3 vs lidar, segment {a.segment}", "",
          f"Scored every {a.every} frames after {a.warmup}; AbsRel on all lidar pixels 1-80 m. "
          "scale = median pred/lidar per image: median over cameras ± mean std across frames (drift).", "",
          "| source | AbsRel median / mean | d1 | " + " | ".join(CAMERAS) + " | scale | ms / frame | peak GB |",
          "|---|---|---|" + "---|" * len(CAMERAS) + "---|---|---|"] + rows
    open(a.out, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
