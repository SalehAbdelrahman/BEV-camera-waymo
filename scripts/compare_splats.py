"""Side-by-side of Gaussian styles on the same frames and virtual cameras.

Rows: (frame, view). Columns: fixed 0.07 m isotropic (old) | kNN-sized isotropic | plane-corrected surfels.
    python scripts/compare_splats.py --frames 60 130 --out out/splat_compare.jpg
"""
import argparse
import os
import time

import cv2
import numpy as np

from wlr.dataset import SegmentDataset
from wlr.gaussians import SplatStyle, build_gaussians, concat
from wlr.render import intrinsics, look_at, render, view_points

STYLES = [
    ("fixed 0.07m (old)", SplatStyle(mode="fixed"), False),
    ("kNN-sized + AA", SplatStyle(mode="knn"), True),
    ("plane-corrected surfels + AA", SplatStyle(mode="surfel"), True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="data/10526338824408452410_5714_660_5734_660")
    ap.add_argument("--frames", type=int, nargs="+", default=[60, 130])
    ap.add_argument("--views", nargs="+", default=["chase", "low chase"])
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--out", default="out/splat_compare.jpg")
    a = ap.parse_args()
    W, H = map(int, a.size.split("x"))
    K = intrinsics(W, H, 60)
    ds = SegmentDataset(a.segment, downscale=2)

    rows = []
    for fi in a.frames:
        clouds = [ds.lidar_world(ds.frame(j), max_points=40000, seed=j)
                  for j in range(max(0, fi - a.window + 1), fi + 1)]
        built = {}
        for name, st, _ in STYLES:
            t = time.perf_counter()
            built[name] = concat([build_gaussians(p, c, st) for p, c in clouds])
            dt = (time.perf_counter() - t) / len(clouds) * 1000
            print(f"frame {fi:3d} {name:30s} build {dt:5.1f} ms/frame, {len(built[name]['means'])} gaussians")
        T = ds.T_vehicle_to_world[fi]
        for view in a.views:
            C = look_at(*view_points(T, view))
            tiles = []
            for name, _, aa in STYLES:
                img = render(built[name], C, K, W, H, antialiased=aa)
                cv2.putText(img, f"{name} | f{fi} {view}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 2)
                tiles.append(img)
            rows.append(np.concatenate(tiles, 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cv2.imwrite(a.out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
