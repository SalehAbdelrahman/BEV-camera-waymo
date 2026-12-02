"""Side-by-side of Gaussian styles on the same frames and virtual cameras.

Rows: (frame, view). Columns:
  old: raw lidar points, fixed 0.07 m isotropic, no AA
  dense lidar depth -> footprint-sized isotropic + AA
  dense lidar depth -> plane-corrected surfels + AA
    python scripts/compare_splats.py --frames 60 130 --out out/splat_compare.jpg
"""
import argparse
import os
import time

import cv2
import numpy as np

from wlr.dataset import SegmentDataset
from wlr.densify import lidar_frame_gaussians
from wlr.gaussians import SplatStyle, build_gaussians, concat
from wlr.render import intrinsics, look_at, render, view_points

STYLES = [  # (label, style, antialiased, dense?)
    ("old: points 0.07m", SplatStyle(mode="fixed"), False, False),
    ("dense + footprint + AA", SplatStyle(mode="footprint"), True, True),
    ("dense + surfels + AA", SplatStyle(mode="surfel"), True, True),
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
        frames = [ds.frame(j) for j in range(max(0, fi - a.window + 1), fi + 1)]
        clouds = [ds.lidar_world(fr, max_points=40000, seed=fr.index) for fr in frames]
        built = {}
        for name, st, _, dense in STYLES:
            t = time.perf_counter()
            if dense:
                built[name] = concat([lidar_frame_gaussians(ds, fr, st) for fr in frames])
            else:
                built[name] = concat([build_gaussians(p, c, st) for p, c in clouds])
            dt = (time.perf_counter() - t) / len(clouds) * 1000
            print(f"frame {fi:3d} {name:30s} build {dt:5.1f} ms/frame, {len(built[name]['means'])} gaussians")
        T = ds.T_vehicle_to_world[fi]
        for view in a.views:
            C = look_at(*view_points(T, view))
            tiles = []
            for name, _, aa, _ in STYLES:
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
