"""Milestone 6: every method scored the same way on the held-out frames of one segment.

    python scripts/eval_final.py                                  # segment A, all methods
    python scripts/eval_final.py --splat base rs --sources mvs anchored
    -> out/final_eval_<tag>.md, out/final_eval_<tag>.json, out/final_views_<tag>.jpg

Held-out frames: wlr.splat.held_out_frames (every 10th, offset 5), never used to train the 3DGS and
never fed to the live reconstructor.
  live sources   the Reconstructor steps through every other frame as it would live (colour
                 "raw", no cosmetic levels). At a held-out frame i its map, built from frames < i
                 only, is rendered into frame i's five cameras: next-frame view synthesis.
  3DGS           the trained per-scene model (out/splat/<tag>/<name>/model.pt) rendered into the
                 same cameras. Offline: it has seen frames on both sides of i.
Scores, on static non-sky pixels (moving-object boxes and the SegFormer sky mask excluded):
  PSNR / SSIM    against the photo; pixels the map leaves empty show the grey background and count
  depth          rendered expected depth vs lidar returns in the image (1-80 m), where the render
                 is opaque (alpha > 0.5); coverage = share of lidar pixels that are
  speed          live: depth + build ms per frame (Hz); 3DGS: training minutes, render ms per view
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wlr.dataset import SegmentDataset  # noqa: E402
from wlr.evaluate import depth_scores, image_scores, keep_mask, summarise_depth  # noqa: E402
from wlr.recon import Reconstructor, make_source  # noqa: E402
from wlr.render import render  # noqa: E402
from wlr.splat import SplatModel, prepare  # noqa: E402

SEGS = {"A": "data/10526338824408452410_5714_660_5734_660",
        "B": "data/10017090168044687777_6380_000_6400_000"}
BG = (0.5, 0.5, 0.5)
VIEW_FRAME_CAMS = ("FRONT", "SIDE_LEFT")
LABEL = {"lidar": "lidar (reference, not camera-only)", "mvs": "MVS (camera-only)",
         "anchored": "anchored Metric3D (camera-only)", "metric3d-vit-s-fast": "Metric3D fast (camera-only)",
         "dav2-small": "DAv2-small (camera-only)", "da3-metric": "Depth Anything 3 metric (camera-only)",
         "anchored-da3": "anchored DA3 metric (camera-only)"}


class Scorer:
    def __init__(self, ds, data):
        self.ds, self.data = ds, data
        self.rows, self.pairs, self.cov, self.views = [], [], [], {}

    def sky(self, i, k):
        j = self.data.frames.index(i) + k
        ps = self.data.prior_step
        return self.data.sky[j].cuda().repeat_interleave(ps, 0).repeat_interleave(ps, 1)

    def add(self, f, k, cv, rgb, depth, alpha):
        """rgb [H,W,3] float GPU 0..1; depth, alpha HxW numpy."""
        gt = torch.as_tensor(cv.image, device="cuda").float() / 255
        s = image_scores(rgb, gt, keep_mask(f, cv, self.sky(f.index, k)))
        pr, cov = depth_scores(self.ds, f.index, cv.name, depth, alpha)
        self.rows.append({"frame": f.index, "cam": cv.name, **s, "coverage": cov})
        self.pairs.append(pr)
        self.cov.append(cov)
        if f.index == self.data.test[len(self.data.test) // 2] and cv.name in VIEW_FRAME_CAMS:
            self.views[cv.name] = (rgb.clamp(0, 1) * 255).byte().cpu().numpy()

    def result(self):
        d = summarise_depth(np.concatenate(self.pairs))
        r = {"psnr": float(np.mean([x["psnr"] for x in self.rows])),
             "ssim": float(np.mean([x["ssim"] for x in self.rows])), **d,
             "coverage": float(np.nanmean(self.cov))}
        for c in self.ds.cameras:
            r[f"psnr_{c}"] = float(np.mean([x["psnr"] for x in self.rows if x["cam"] == c]))
        return r


@torch.no_grad()
def eval_live(ds, data, name, max_range=70.0):
    src = make_source(name, ds)
    rec = Reconstructor(src, color="raw", max_range=max_range)
    sc = Scorer(ds, data)
    test = set(data.test)
    ms, g = [], None
    for i in range(len(ds)):
        f = ds.frame(i)
        if i in test:
            if g is None:
                continue
            for k, (c, cv) in enumerate(f.cams.items()):
                h, w = cv.image.shape[:2]
                img, depth, alpha = render(g, cv.T_cam_to_world, cv.K, w, h, background=BG, return_depth=True)
                sc.add(f, k, cv, torch.as_tensor(img, device="cuda").float() / 255, depth, alpha)
            continue
        g = rec.step(f)
        if i >= 5:
            ms.append(rec.timing["depth_ms"] + rec.timing["build_ms"])
    r = sc.result()
    r.update(frame_ms=float(np.median(ms)), hz=1000 / float(np.median(ms)), n_gaussians=int(len(g["means"])))
    del rec, src
    torch.cuda.empty_cache()
    return r, sc.views


@torch.no_grad()
def eval_splat(ds, data, name):
    out = os.path.join("out/splat", data.tag, name)
    model = SplatModel.load(os.path.join(out, "model.pt"))
    cfg = json.load(open(os.path.join(out, "test.json")))["config"]
    sc = Scorer(ds, data)
    ms = []
    for i in data.test:
        f = ds.frame(i)
        for k, (c, cv) in enumerate(f.cams.items()):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rgb, depth, alpha, _ = model.render(cv, rolling_shutter=cfg["rolling_shutter"], background=BG)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000)
            sc.add(f, k, cv, rgb, depth.cpu().numpy(), alpha.cpu().numpy())
    r = sc.result()
    r.update(render_ms=float(np.median(ms)), train_minutes=cfg.get("train_minutes"),
             n_gaussians=cfg.get("n_gaussians"))
    del model
    torch.cuda.empty_cache()
    return r, sc.views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="A")
    ap.add_argument("--sources", nargs="*", default=["lidar", "mvs", "anchored", "metric3d-vit-s-fast", "dav2-small"])
    ap.add_argument("--max-range", type=float, default=70.0, help="live map depth cut (m); 70 is the live default")
    ap.add_argument("--tag", default="", help="suffix for result keys, e.g. @120")
    ap.add_argument("--splat", nargs="*", default=["base"], help="trained model names under out/splat/<tag>/")
    a = ap.parse_args()
    ds = SegmentDataset(SEGS.get(a.segment, a.segment), downscale=2)
    data = prepare(ds)
    jpath = f"out/final_eval_{data.tag}.json"
    res = json.load(open(jpath)) if os.path.exists(jpath) else {}
    views = {}
    for name in a.splat:
        t0 = time.perf_counter()
        res[f"3dgs-{name}"], views[f"3DGS {name}"] = eval_splat(ds, data, name)
        print(f"3dgs-{name}: {res[f'3dgs-{name}']['psnr']:.2f} dB ({time.perf_counter() - t0:.0f} s)", flush=True)
    for name in a.sources:
        t0 = time.perf_counter()
        key = name + a.tag
        res[key], views[key] = eval_live(ds, data, name, a.max_range)
        print(f"{key}: {res[key]['psnr']:.2f} dB ({time.perf_counter() - t0:.0f} s)", flush=True)
        json.dump(res, open(jpath, "w"), indent=1)
    json.dump(res, open(jpath, "w"), indent=1)

    order = sorted(res, key=lambda k: (not k.startswith("3dgs"), k != "lidar", -res[k]["psnr"]))
    md = [f"# Final evaluation, segment {a.segment} ({data.tag}): {len(data.test)} held-out frames x 5 cameras", "",
          "PSNR / SSIM on static non-sky pixels; depth = rendered depth vs lidar where the render is opaque. "
          "Live sources render their map built from earlier frames only into the held-out cameras.", "",
          "| method | PSNR dB | SSIM | depth AbsRel median / mean | d1 | lidar coverage | speed | Gaussians |",
          "|---|---|---|---|---|---|---|---|"]
    for k in order:
        r = res[k]
        if k.startswith("3dgs"):
            speed = f"offline: {r['train_minutes']:.0f} min training, {r['render_ms']:.0f} ms / view"
            label = f"per-scene 3DGS `{k[5:]}` (camera-only)"
        else:
            speed = f"live: {r['frame_ms']:.0f} ms / frame ({r['hz']:.1f} Hz)"
            label = LABEL.get(k, k)
        md.append(f"| {label} | {r['psnr']:.2f} | {r['ssim']:.3f} | {r['absrel_median']:.3f} / {r['absrel_mean']:.3f} "
                  f"| {r['d1']:.3f} | {r['coverage']:.0%} | {speed} | {r['n_gaussians'] / 1e6:.2f} M |")
    md += ["", "PSNR per camera:", "", "| method | " + " | ".join(ds.cameras) + " |", "|---|" + "---|" * len(ds.cameras)]
    for k in order:
        md.append(f"| {k} | " + " | ".join(f"{res[k][f'psnr_{c}']:.2f}" for c in ds.cameras) + " |")
    open(f"out/final_eval_{data.tag}.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    # picture: the middle held-out frame, photo then every method evaluated in this run
    if views:
        i = data.test[len(data.test) // 2]
        f = ds.frame(i)
        cols = [("photo (held out)", {c: f.cams[c].image for c in VIEW_FRAME_CAMS})] + list(views.items())
        tiles = []
        for name, v in cols:
            col = []
            for c in VIEW_FRAME_CAMS:
                im = cv2.resize(v[c], (480, int(480 * v[c].shape[0] / v[c].shape[1])))
                im = np.ascontiguousarray(im)
                cv2.putText(im, f"{name}  {c}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                col.append(im)
            tiles.append(np.concatenate(col, 0))
        cv2.imwrite(f"out/final_views_{data.tag}.jpg", cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
