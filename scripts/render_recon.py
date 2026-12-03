"""Chase-cam videos of the live reconstruction for several depth sources, in lockstep.

    python scripts/render_recon.py --sources lidar dav2-small metric3d-vit-s-fast
      -> out/recon_<source>_<view>.mp4 per source
         out/recon_compare_<view>.mp4 side by side (+ _sheet.jpg)
         out/recon_timing.md
    python scripts/render_recon.py --cameras FRONT FRONT_LEFT FRONT_RIGHT   # front 3 only (tag _front3)

Every frame is processed (no drops) so the sources are comparable; the timing table says how
fast each would run live.
"""
import argparse
import os

import cv2
import numpy as np
import torch

from wlr import CAMERAS
from wlr.dataset import SegmentDataset
from wlr.gaussians import SplatStyle
from wlr.recon import Reconstructor, make_source
from wlr.ego import wheel_angle, with_ego
from wlr.render import intrinsics, look_at, render, view_points


def label(img, text):
    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="data/10526338824408452410_5714_660_5734_660")
    ap.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=CAMERAS)
    ap.add_argument("--sources", nargs="+", default=["lidar", "dav2-small", "metric3d-vit-s-fast"])
    ap.add_argument("--view", default="chase")
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--max-range", type=float, default=70.0)
    ap.add_argument("--no-dynamic-mask", action="store_true")
    ap.add_argument("--frames", default=None, help="start:stop, e.g. 0:80")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--no-ego", action="store_true", help="hide the ego vehicle model")
    ap.add_argument("--ego-model", default=None, help="mesh file (glb/obj/...) instead of the procedural car")
    a = ap.parse_args()
    W, H = map(int, a.size.split("x"))
    K = intrinsics(W, H, 60)
    ds = SegmentDataset(a.segment, downscale=2, cameras=a.cameras)
    seg_tag = os.path.basename(a.segment).split("_")[0][:6]
    if set(a.cameras) == {"FRONT", "FRONT_LEFT", "FRONT_RIGHT"}:
        seg_tag += "_front3"
    elif set(a.cameras) != set(CAMERAS):
        seg_tag += "_" + "-".join(c.lower() for c in a.cameras)
    view_tag = a.view.replace(" ", "-")

    recs = {s: Reconstructor(make_source(s, ds), SplatStyle(), window=a.window, max_range=a.max_range,
                             mask_dynamic=not a.no_dynamic_mask) for s in a.sources}
    os.makedirs(a.out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writers = {s: cv2.VideoWriter(os.path.join(a.out_dir, f"recon_{s}_{seg_tag}_{view_tag}.mp4"), fourcc, 10, (W, H))
               for s in a.sources}
    cmp_path = os.path.join(a.out_dir, f"recon_compare_{seg_tag}_{view_tag}.mp4")
    cmp = cv2.VideoWriter(cmp_path, fourcc, 10, (W * len(a.sources), H))

    start, stop = (map(int, a.frames.split(":")) if a.frames else (0, len(ds)))
    stats = {s: {"depth_ms": [], "build_ms": [], "render_ms": [], "n": []} for s in a.sources}
    sheet = []
    for i in range(start, stop):
        f = ds.frame(i)
        C = look_at(*view_points(f.T_vehicle_to_world, a.view))
        tiles = []
        for s, rec in recs.items():
            g = rec.step(f)
            if not a.no_ego:
                g = with_ego(g, f.T_vehicle_to_world, a.ego_model,
                             wheel_rad=wheel_angle(ds.T_vehicle_to_world, f.index))
            ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev[0].record()
            img = render(g, C, K, W, H)
            ev[1].record()
            torch.cuda.synchronize()
            for k in ("depth_ms", "build_ms"):
                stats[s][k].append(rec.timing[k])
            stats[s]["render_ms"].append(ev[0].elapsed_time(ev[1]))
            stats[s]["n"].append(rec.timing["n_gaussians"])
            img = label(img, f"{s}  f{i}")
            writers[s].write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            tiles.append(img)
        row = np.concatenate(tiles, 1)
        cmp.write(cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
        if (i - start) % 50 == 0:
            sheet.append(row)
        if i % 20 == 0:
            print(f"frame {i}", flush=True)
    for w in list(writers.values()) + [cmp]:
        w.release()
    cv2.imwrite(cmp_path.replace(".mp4", "_sheet.jpg"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR))

    lines = ["| source | camera-only | depth ms | build ms | render ms | total ms | live Hz | Gaussians in window |",
             "|---|---|---|---|---|---|---|---|"]
    for s, st in stats.items():
        med = {k: float(np.median(v[1:])) for k, v in st.items()}   # skip warm-up frame
        tot = med["depth_ms"] + med["build_ms"] + med["render_ms"]
        lines.append(f"| {s} | {'yes' if recs[s].source.camera_only else 'no'} | {med['depth_ms']:.0f} | "
                     f"{med['build_ms']:.0f} | {med['render_ms']:.1f} | {tot:.0f} | {1000 / tot:.1f} | {med['n'] / 1e6:.2f} M |")
    table = "\n".join(lines)
    open(os.path.join(a.out_dir, f"recon_timing_{seg_tag}.md"), "w").write(table + "\n")
    print(table)
    print("wrote", cmp_path)


if __name__ == "__main__":
    main()
