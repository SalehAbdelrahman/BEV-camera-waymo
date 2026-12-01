"""Milestone 1 check: does our calibration (OpenCV axes) reproduce Waymo's own lidar->image projection?

1. Projects frame-0 lidar points (vehicle frame) with our K, distortion and T_cam_to_vehicle,
   and compares against Waymo's rolling-shutter-aware camera projections stored in the tfrecord.
2. Writes out/projection_check.jpg: lidar depth (colour) over all 5 undistorted images,
   using the dataset loader's own undistortion + pose chain.
"""
import argparse
import os

import cv2
import matplotlib
import numpy as np

from wlr import CAMERAS
from wlr.dataset import SegmentDataset
from wlr.geometry import inv_T, transform

CAM_ID = {"FRONT": 1, "FRONT_LEFT": 2, "FRONT_RIGHT": 3, "SIDE_LEFT": 4, "SIDE_RIGHT": 5}


def main(seg: str, out: str):
    ds = SegmentDataset(seg, downscale=2)
    chk = np.load(os.path.join(seg, "lidar_frame0_check.npz"))
    pts, cp = chk["points"].astype(np.float64), chk["cp"]

    print("Our projection vs Waymo camera_projection (frame 0, full-res px):")
    for c in CAMERAS:
        m = cp[:, 0] == CAM_ID[c]
        T = inv_T(ds.T_cam_to_vehicle[c])
        p = transform(T, pts[m])
        K = np.array(ds.calib[c]["K"])
        uv, _ = cv2.projectPoints(p, np.zeros(3), np.zeros(3), K, ds.dist[c])
        err = np.linalg.norm(uv[:, 0] - cp[m, 1:3], axis=1)
        print(f"  {c:12s} n={m.sum():6d}  median={np.median(err):5.2f}  p90={np.percentile(err, 90):5.2f}")

    # Overlay using the loader (undistorted images, scaled K, image poses).
    cmap = matplotlib.colormaps["turbo"]
    f = ds.frame(0)
    tiles = []
    for c in CAMERAS:
        img = f.cams[c].image.copy()
        uv, d = ds.lidar_depth(0, c)
        col = (cmap(np.clip(d / 60.0, 0, 1))[:, :3] * 255).astype(np.uint8)
        for (u, v), cc in zip(uv.astype(int), col):
            cv2.circle(img, (u, v), 1, tuple(int(x) for x in cc), -1)
        cv2.putText(img, c, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1]))))
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    order = ["SIDE_LEFT", "FRONT_LEFT", "FRONT", "FRONT_RIGHT", "SIDE_RIGHT"]
    mosaic = np.concatenate([tiles[CAMERAS.index(c)] for c in order], 1)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "projection_check.jpg")
    cv2.imwrite(path, cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR))
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="data/10526338824408452410_5714_660_5734_660")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    main(a.segment, a.out)
