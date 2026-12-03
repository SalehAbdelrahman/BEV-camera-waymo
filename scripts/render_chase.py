"""Headless chase-cam video of a segment (no browser needed).

Replays the segment through SegmentPlayer and renders, with gsplat, a rolling window of
lidar points (coloured from the images) from the same virtual camera the viewer follows.
Milestone 3 swaps the lidar for the camera-only reconstruction.

    python scripts/render_chase.py --mode surfel            # -> out/chase_surfel_chase.mp4
    python scripts/render_chase.py --all                    # one video per style, kept side by side

Styles: points (raw lidar, fixed 0.07 m isotropic, no AA: the original look)
        footprint (dense lidar depth, isotropic, sized by pixel footprint, AA)
        surfel (dense lidar depth, plane-corrected discs, AA)
"""
import argparse
import os
import time
from collections import deque

import cv2
import numpy as np

from wlr.dataset import SegmentDataset
from wlr.densify import lidar_frame_gaussians
from wlr.player import SegmentPlayer
from wlr.gaussians import SplatStyle, build_gaussians, concat
from wlr.ego import wheel_angle, with_ego
from wlr.render import intrinsics, look_at, render, view_points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="data/10526338824408452410_5714_660_5734_660")
    ap.add_argument("--view", default="chase")
    ap.add_argument("--window", type=int, default=10, help="frames of lidar to keep")
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--realtime", action="store_true", help="pace at 10 Hz, drop frames if slow")
    ap.add_argument("--mode", default="surfel", choices=["points", "footprint", "surfel"])
    ap.add_argument("--all", action="store_true", help="render every style, one file each")
    ap.add_argument("--size-scale", type=float, default=SplatStyle.size_scale)
    ap.add_argument("--max-size", type=float, default=SplatStyle.max_size)
    ap.add_argument("--no-aa", action="store_true", help="disable anti-aliased rasterisation")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--no-ego", action="store_true", help="hide the ego vehicle model")
    ap.add_argument("--ego-model", default=None, help="mesh file (glb/obj/...) instead of the procedural car")
    a = ap.parse_args()
    for mode in (["points", "footprint", "surfel"] if a.all else [a.mode]):
        run(a, mode)


def run(a, mode):
    W, H = map(int, a.size.split("x"))
    dense = mode != "points"
    style = SplatStyle(mode="fixed" if mode == "points" else mode, size_scale=a.size_scale,
                       max_size=a.max_size)
    aa = dense and not a.no_aa
    K = intrinsics(W, H, fov_y_deg=60)
    out = os.path.join(a.out_dir, f"chase_{mode}_{a.view.replace(' ', '-')}.mp4")

    ds = SegmentDataset(a.segment, downscale=2)
    player = SegmentPlayer(ds, loop=False)
    os.makedirs(a.out_dir, exist_ok=True)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    window = deque(maxlen=a.window)
    sheet, seen, t_start = [], [], time.perf_counter()
    lat = []
    for f in player.stream(realtime=a.realtime):
        t0 = time.perf_counter()
        # Gaussians are built once per frame (points are static in world) and cached in the window.
        if dense:
            window.append(lidar_frame_gaussians(ds, f, style))
        else:
            window.append(build_gaussians(*ds.lidar_world(f, max_points=40000, seed=f.index), style))
        eye, target = view_points(f.T_vehicle_to_world, a.view)
        g = concat(list(window))
        if not a.no_ego:
            g = with_ego(g, f.T_vehicle_to_world, a.ego_model,
                             wheel_rad=wheel_angle(ds.T_vehicle_to_world, f.index))
        img = render(g, look_at(eye, target), K, W, H, antialiased=aa)
        lat.append(time.perf_counter() - t0)
        cv2.putText(img, f"{mode}  frame {f.index}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        seen.append(f.index)
        if f.index % 50 == 0:
            sheet.append(cv2.resize(img, (W // 2, H // 2)))
    vw.release()
    player.close()
    wall = time.perf_counter() - t_start
    sheet_img = np.concatenate([np.concatenate(sheet[i:i + 2], 1) for i in range(0, len(sheet) - 1, 2)], 0)
    sheet_path = out.rsplit(".", 1)[0] + "_sheet.jpg"
    cv2.imwrite(sheet_path, cv2.cvtColor(sheet_img, cv2.COLOR_RGB2BGR))
    print(f"[{mode}] frames shown {len(seen)}/{len(ds)} in {wall:.1f} s "
          f"(segment is {len(ds) / 10:.1f} s); per-frame build+render median {np.median(lat) * 1000:.0f} ms")
    print("wrote", out, "and", sheet_path)


if __name__ == "__main__":
    main()
