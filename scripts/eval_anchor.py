"""Per-camera scale alignment of Metric3D to motion stereo (wlr.anchor), scored against lidar.

    python scripts/eval_anchor.py           -> out/anchor_eval.md

One sequential pass over each segment, as live (the running scales need consecutive frames).
Stereo and Metric3D run once per frame; every variant is derived from the same outputs:
  mono        Metric3D as predicted (the live preset)
  per-frame   scaled to this frame's stereo median only (ema = 1)
  ema         running per-camera scale (ema = 0.3)            <- AnchoredSource default
  ema+fill    ema, plus stereo depth wherever it agrees within 15%
  oracle      each image scaled by its own lidar median ratio (upper bound for any global scale)
Scored every `--every` frames after warm-up:
  per camera   median / mean AbsRel and d1 on all lidar pixels (1-80 m); scale = pred/lidar median,
               its median and std over frames (std = the frame-to-frame scale drift)
  per pair     neighbour disagreement in the overlap (scripts/check_alignment.py mono_stats): what
               shows up as doubled surfaces in the map
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_alignment import PAIRS, mono_stats  # noqa: E402

from wlr import CAMERAS  # noqa: E402
from wlr.anchor import StereoAnchor  # noqa: E402
from wlr.dataset import SegmentDataset  # noqa: E402
from wlr.recon import DepthBatch, MonoSource  # noqa: E402
from wlr.stereo import MotionStereo  # noqa: E402

SEGS = {"A": "data/10526338824408452410_5714_660_5734_660",
        "B": "data/10017090168044687777_6380_000_6400_000"}
VARIANTS = ("mono", "per-frame", "ema", "ema+fill", "oracle")


class Cached:
    """A 'source' that replays stored batches (for check_alignment.mono_stats)."""
    camera_only = True

    def __init__(self, batches):
        self.batches = batches

    def __call__(self, f):
        b = self.batches[f.index]
        return DepthBatch(b.depth.cuda(), b.rgb, b.K, b.T, b.stride, None if b.sky is None else b.sky.cuda())


def lidar_px(ds, i, c, depth_k, K_k):
    s = K_k[0, 0] / ds.K[c][0, 0]
    uv, zl = ds.lidar_depth(i, c)
    keep = (zl > 1) & (zl < 80)
    uv, zl = uv[keep], zl[keep]
    h, w = depth_k.shape
    ui = np.clip(np.round(uv[:, 0] * s).astype(int), 0, w - 1)
    vi = np.clip(np.round(uv[:, 1] * s).astype(int), 0, h - 1)
    return depth_k[vi, ui], zl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", default=["A", "B"])
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--ema", type=float, default=0.3)
    ap.add_argument("--out", default="out/anchor_eval.md")
    a = ap.parse_args()
    stereo, mono = MotionStereo(), MonoSource("metric3d-vit-s-fast")
    md = ["# Metric3D scaled per camera to motion stereo (wlr.anchor), scored against lidar", "",
          f"Sequential pass, scored every {a.every} frames after {a.warmup} warm-up frames. "
          "AbsRel = |pred - lidar| / lidar on all lidar pixels 1-80 m. scale = median pred/lidar per image.", ""]
    for seg in a.segments:
        ds = SegmentDataset(SEGS.get(seg, seg), downscale=2)
        tag = os.path.basename(ds.root).split("_")[0][:6]
        stereo.reset()
        anchors = {"per-frame": StereoAnchor(ema=1.0), "ema": StereoAnchor(ema=a.ema),
                   "ema+fill": StereoAnchor(ema=a.ema, fill=True)}
        acc = {v: {c: {"err": [], "scale": []} for c in CAMERAS} for v in VARIANTS}
        cache = {v: {} for v in VARIANTS}
        trace = {c: [] for c in CAMERAS}           # (frame, raw stereo/mono, ema, lidar) scales
        t0 = time.perf_counter()
        for i in range(len(ds)):
            f = ds.frame(i)
            sb, mb = stereo(f), mono(f)
            cams = list(f.cams)
            outs = {"mono": mb.depth}
            for v, an in anchors.items():
                outs[v] = an(cams, mb, sb)
            scored = i >= a.warmup and (i - a.warmup) % a.every == 0
            if not scored:
                continue
            # oracle: each image scaled by its own lidar ratio
            orc = mb.depth.clone()
            dm = mb.depth.cpu().numpy()
            for k, c in enumerate(cams):
                zp, zl = lidar_px(ds, i, c, dm[k], mb.K[k])
                ok = zp > 0
                orc[k] = mb.depth[k] / float(np.median(zp[ok] / zl[ok]))
            outs["oracle"] = orc
            for v in VARIANTS:
                d = outs[v].cpu().numpy()
                for k, c in enumerate(cams):
                    zp, zl = lidar_px(ds, i, c, d[k], mb.K[k])
                    ok = zp > 0
                    acc[v][c]["err"].append(np.stack([zp[ok], zl[ok]], 1))
                    acc[v][c]["scale"].append(float(np.median(zp[ok] / zl[ok])))
                cache[v][i] = DepthBatch(outs[v].cpu(), mb.rgb, mb.K, mb.T, mb.stride,
                                         None if mb.sky is None else mb.sky.cpu())
            for k, c in enumerate(cams):
                raw = anchors["per-frame"].last.get(c, (None, 0))[0]
                trace[c].append((i, np.exp(raw) if raw is not None else np.nan,
                                 anchors["ema"].scales().get(c, np.nan), acc["mono"][c]["scale"][-1]))
        print(f"[{tag}] pass {time.perf_counter() - t0:.0f} s", flush=True)

        frames = sorted(cache["mono"])
        md += [f"## Segment {seg} ({tag}), {len(frames)} scored frames", "",
               "### Depth error vs lidar per camera: median AbsRel / mean AbsRel / d1", "",
               "| camera | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        rel = lambda x: np.abs(x[:, 0] - x[:, 1]) / x[:, 1]
        d1 = lambda x: np.mean(np.maximum(x[:, 0] / x[:, 1], x[:, 1] / x[:, 0]) < 1.25)
        allc = {v: [] for v in VARIANTS}
        for c in CAMERAS:
            cells = []
            for v in VARIANTS:
                e = np.concatenate(acc[v][c]["err"])
                allc[v].append(e)
                cells.append(f"{np.median(rel(e)):.3f} / {rel(e).mean():.3f} / {d1(e):.3f}")
            md.append(f"| {c} | " + " | ".join(cells) + " |")
        cells = []
        for v in VARIANTS:
            e = np.concatenate(allc[v])
            cells.append(f"**{np.median(rel(e)):.3f} / {rel(e).mean():.3f} / {d1(e):.3f}**")
        md.append("| **all** | " + " | ".join(cells) + " |")
        md += ["", "### Scale (pred / lidar) per camera: median over frames ± std across frames", "",
               "| camera | " + " | ".join(VARIANTS[:-1]) + " |", "|---|" + "---|" * (len(VARIANTS) - 1)]
        for c in CAMERAS:
            md.append(f"| {c} | " + " | ".join(
                f"{np.median(acc[v][c]['scale']):.3f} ± {np.std(acc[v][c]['scale']):.3f}" for v in VARIANTS[:-1]) + " |")
        md += ["", "### Neighbour disagreement in the overlap (relative depth): median signed / median abs", "",
               "| pair | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        dis = {}
        for v in VARIANTS:
            _, raw, _ = mono_stats(ds, Cached(cache[v]), frames)
            dis[v] = raw
        for p in PAIRS:
            md.append(f"| {p[0]} → {p[1]} | " + " | ".join(
                f"{np.median(dis[v][p]):+.3f} / {np.median(np.abs(dis[v][p])):.3f}" for v in VARIANTS) + " |")
        md.append("| **all** | " + " | ".join(
            f"**{np.median(np.abs(np.concatenate(list(dis[v].values())))):.3f}**" for v in VARIANTS) + " |")
        md += ["", "### Scale trace (every 4th scored frame): stereo/mono this frame → running (ema) vs lidar/mono truth", "",
               "| frame | " + " | ".join(CAMERAS) + " |", "|---|" + "---|" * len(CAMERAS)]
        for j in range(0, len(frames), 4):
            md.append(f"| {trace[CAMERAS[0]][j][0]} | " + " | ".join(
                f"{trace[c][j][1]:.2f} → {trace[c][j][2]:.2f} ({1 / trace[c][j][3]:.2f})" for c in CAMERAS) + " |")
        md.append("")
        print("\n".join(md[-45:]), flush=True)
        del cache
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(md) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
