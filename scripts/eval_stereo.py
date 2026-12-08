"""Motion stereo vs lidar, per camera, next to Metric3D on the same pixels.

    python scripts/eval_stereo.py        -> out/stereo_eval.md (+ out/stereo_depth_<seg>.jpg)

For each evaluated frame the stereo source first sees the `warmup` preceding frames, as it would
live. Metrics on lidar pixels (1-80 m):
  coverage   fraction of lidar pixels where stereo returns a depth
  AbsRel     median |pred - lidar| / lidar on those pixels (median: robust to the few gross
             mismatches); mean AbsRel and d1 (max ratio < 1.25) also reported
  metric3d   the live mono preset on the SAME pixels, and on all pixels
"""
import argparse
import inspect
import os
import time

import cv2
import numpy as np

from wlr import CAMERAS
from wlr.dataset import SegmentDataset
from wlr.recon import MonoSource
from wlr.stereo import MotionStereo

SEGS = {"A": "data/10526338824408452410_5714_660_5734_660",
        "B": "data/10017090168044687777_6380_000_6400_000"}


def sample(depth: np.ndarray, uv: np.ndarray, s: float):
    h, w = depth.shape
    ui = np.clip(np.round(uv[:, 0] * s).astype(int), 0, w - 1)
    vi = np.clip(np.round(uv[:, 1] * s).astype(int), 0, h - 1)
    return depth[vi, ui]


def colorize(d, vmax=60.0):
    x = np.clip(d / vmax, 0, 1)
    c = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)
    c[d <= 0] = 0
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", default=["A", "B"])
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--out", default="out/stereo_eval.md")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="MotionStereo overrides, e.g. max_cost=0.5 uniqueness=0.95 (threshold sweeps)")
    ap.add_argument("--no-mono", action="store_true", help="skip the Metric3D columns (faster sweeps)")
    ap.add_argument("--no-vis", action="store_true", help="don't write the depth picture")
    a = ap.parse_args()
    defaults = {k: p.default for k, p in inspect.signature(MotionStereo).parameters.items()}
    kw = {k: (v.lower() in ("1", "true") if isinstance(defaults[k], bool) else type(defaults[k])(v))
          for k, v in (x.split("=", 1) for x in a.set)}
    stereo = MotionStereo(**kw)
    mono = None if a.no_mono else MonoSource("metric3d-vit-s-fast")
    md = ["| segment | camera | coverage | stereo AbsRel (median / mean) | stereo d1 | metric3d AbsRel same px (median / mean) | metric3d d1 same px | metric3d AbsRel all px (median) |",
          "|---|---|---|---|---|---|---|---|"]
    for seg in a.segments:
        ds = SegmentDataset(SEGS.get(seg, seg), downscale=2)
        tag = os.path.basename(ds.root).split("_")[0][:6]
        frames = np.linspace(a.warmup + 1, len(ds) - 2, a.frames).astype(int)
        acc = {c: {"n": 0, "cov": 0, "s": [], "m_same": [], "m_all": []} for c in CAMERAS}
        ms, vis = [], None
        for fi in frames:
            stereo.reset()
            for j in range(fi - a.warmup, fi):
                stereo(ds.frame(j))
            f = ds.frame(fi)
            t = time.perf_counter()
            sb = stereo(f)
            ms.append((time.perf_counter() - t) * 1000)
            mb = mono(f) if mono is not None else sb
            sd, md_ = sb.depth.cpu().numpy(), mb.depth.cpu().numpy()
            for k, c in enumerate(f.cams):
                uv, zl = ds.lidar_depth(fi, c)
                keep = (zl > 1) & (zl < 80)
                uv, zl = uv[keep], zl[keep]
                zs = sample(sd[k], uv, sb.K[k][0, 0] / ds.K[c][0, 0])
                zm = sample(md_[k], uv, mb.K[k][0, 0] / ds.K[c][0, 0])
                cov = zs > 0
                acc[c]["n"] += len(zl)
                acc[c]["cov"] += int(cov.sum())
                acc[c]["s"].append(np.stack([zs[cov], zl[cov]], 1))
                okm = cov & (zm > 0)
                acc[c]["m_same"].append(np.stack([zm[okm], zl[okm]], 1))
                acc[c]["m_all"].append(np.stack([zm[zm > 0], zl[zm > 0]], 1))
            if vis is None and not a.no_vis and fi >= frames[len(frames) // 3] and (sd > 0).mean() > 0.15:
                rows = []
                for k, c in enumerate(f.cams):
                    h, w = (np.array(f.cams[c].image.shape[:2]) * 0.5).astype(int)
                    img = cv2.resize(cv2.cvtColor(f.cams[c].image, cv2.COLOR_RGB2BGR), (w, h))
                    s_c = colorize(sd[k][:h, :w])
                    m_c = cv2.resize(colorize(md_[k]), (w, h), interpolation=cv2.INTER_NEAREST)[:h, :w]
                    row = np.concatenate([img, s_c, m_c], 1)
                    cv2.putText(row, f"{c}: image | stereo | metric3d (turbo, 0-60 m; black = no depth)",
                                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                    rows.append(cv2.copyMakeBorder(row, 0, 4, 0, 3 * 480 - row.shape[1], cv2.BORDER_CONSTANT))
                vis = np.concatenate(rows, 0)
                cv2.imwrite(f"out/stereo_depth_{tag}.jpg", vis)
        for c in CAMERAS:
            s = np.concatenate(acc[c]["s"])
            m = np.concatenate(acc[c]["m_same"])
            mall = np.concatenate(acc[c]["m_all"])
            rel = lambda x: np.abs(x[:, 0] - x[:, 1]) / x[:, 1]
            d1 = lambda x: np.mean(np.maximum(x[:, 0] / x[:, 1], x[:, 1] / x[:, 0]) < 1.25)
            md.append(f"| {tag} | {c} | {acc[c]['cov'] / max(acc[c]['n'], 1):.1%} | "
                      f"{np.median(rel(s)):.3f} / {rel(s).mean():.3f} | {d1(s):.3f} | "
                      f"{np.median(rel(m)):.3f} / {rel(m).mean():.3f} | {d1(m):.3f} | {np.median(rel(mall)):.3f} |")
        md.append(f"| {tag} | stereo time | {np.median(ms):.0f} ms / frame (5 cams, incl. sky mask) | | | | | |")
        print("\n".join(md[-6:]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(md) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
