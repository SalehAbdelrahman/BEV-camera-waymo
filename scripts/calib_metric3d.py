"""Calibrate Metric3D's resolution-dependent scale on one segment, validate on another.

Metric3D v2 is trained at 616x1064. Smaller inputs keep the depth SHAPE but shrink the scale
systematically (~(H/616)^0.55 here). One constant per input size fixes it. Calibrating that
constant uses lidar, so it is fitted on segment A only and checked on held-out segment B.

    python scripts/calib_metric3d.py  -> wlr/metric3d_calib.json, out/metric3d_calib.md
"""
import json
import os
import time

import numpy as np
import torch

from wlr import CAMERAS
from wlr.dataset import SegmentDataset
from wlr.depth import Metric3DV2

CALIB_SEG = "data/10526338824408452410_5714_660_5734_660"
TEST_SEG = "data/10017090168044687777_6380_000_6400_000"
SIZES = [(616, 1064), (532, 924), (448, 784), (392, 672)]
ITERS = 2


def run(model, ds, step):
    """Returns per-image (pred/lidar median ratio), per-image (pred, gt) arrays, and ms/frame."""
    ratios, pairs, ts = [], [], []
    for i in range(0, len(ds), step):
        f = ds.frame(i)
        torch.cuda.synchronize(); t = time.perf_counter()
        out = model.predict([f.cams[c].image for c in CAMERAS], [f.cams[c].K for c in CAMERAS])
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        for k, c in enumerate(CAMERAS):
            uv, d = ds.lidar_depth(i, c)
            m = (d > 1) & (d < 80)
            uv, d = uv[m].astype(int), d[m]
            if len(d) < 50:
                continue
            p = out.depth[k][uv[:, 1], uv[:, 0]].cpu().numpy()
            ratios.append(np.median(p / d))
            pairs.append((p, d))
    return np.array(ratios), pairs, float(np.median(ts[1:]) * 1000)


def score(pairs, s=1.0):
    ar = np.mean([np.mean(np.abs(p * s - d) / d) for p, d in pairs])
    d1 = np.mean([np.mean(np.maximum(p * s / d, d / (p * s)) < 1.25) for p, d in pairs])
    return ar, d1


def main():
    A, B = SegmentDataset(CALIB_SEG), SegmentDataset(TEST_SEG)
    model = Metric3DV2("vit-s", dtype=torch.float16, iters=ITERS)
    calib = {}
    rows = [f"Calibrated on `{os.path.basename(CALIB_SEG)}`, tested on held-out `{os.path.basename(TEST_SEG)}`. "
            f"ViT-S, {ITERS} refinement iters, fp16.", "",
            "| input | ms / 5 cams | Hz | scale factor (from A) | B AbsRel raw | B AbsRel calibrated | "
            "B d1 calibrated | B per-image scale std |", "|---|---|---|---|---|---|---|---|"]
    for size in SIZES:
        model.INPUT = size
        rA, _, _ = run(model, A, 10)
        factor = float(1.0 / np.median(rA))
        calib[f"{size[0]}x{size[1]}"] = factor
        rB, pB, ms = run(model, B, 10)
        ar_raw, _ = score(pB)
        ar_cal, d1_cal = score(pB, factor)
        row = (f"| {size[0]}x{size[1]} | {ms:.0f} | {1000 / ms:.1f} | {factor:.3f} | {ar_raw:.3f} | "
               f"{ar_cal:.3f} | {d1_cal:.3f} | {np.std(rB * factor):.3f} |")
        rows.append(row)
        print(row, flush=True)
    with open("wlr/metric3d_calib.json", "w") as fh:
        json.dump({"model": "metric3d-vit-s", "iters": ITERS, "calibrated_on": os.path.basename(CALIB_SEG),
                   "scale": calib}, fh, indent=1)
    open("out/metric3d_calib.md", "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
