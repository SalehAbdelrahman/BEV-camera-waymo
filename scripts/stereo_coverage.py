"""Where does motion stereo give depth, and why not elsewhere?

    python scripts/stereo_coverage.py      -> out/stereo_coverage.md, out/stereo_reasons_<seg>.jpg

Every pixel of the 1/4-resolution grid is a depth candidate (dense matching, no feature
extraction). Each rejected pixel is attributed to the FIRST test it fails (wlr.stereo.REASONS),
so the shares add up to 100%. Then the reconstruction's own steps (depth-edge filter, 70 m cut,
2x2 block pooling) turn the surviving pixels into Gaussians.
"""
import argparse
import os

import cv2
import numpy as np
import torch

from wlr import CAMERAS
from wlr.dataset import SegmentDataset
from wlr.gaussians import SplatStyle, gaussians_from_depth
from wlr.recon import edge_mask
from wlr.stereo import REASONS, MotionStereo
from wlr.video import outlined_text

SEGS = {"A": "data/10526338824408452410_5714_660_5734_660",
        "B": "data/10017090168044687777_6380_000_6400_000"}
COLOURS = {"valid": (40, 40, 40), "no parallax": (230, 80, 220), "textureless": (80, 160, 255),
           "weak match": (255, 200, 40), "ambiguous": (255, 120, 40), "range end": (160, 100, 60),
           "inconsistent": (230, 40, 40), "speckle": (140, 230, 80), "sky": (200, 230, 255),
           "no baseline": (120, 120, 120)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", default=["A", "B"])
    ap.add_argument("--frames", type=int, default=10)
    a = ap.parse_args()
    st = MotionStereo()
    md = []
    for seg in a.segments:
        ds = SegmentDataset(SEGS.get(seg, seg), downscale=2)
        tag = os.path.basename(ds.root).split("_")[0][:6]
        frames = np.linspace(8, len(ds) - 2, a.frames).astype(int)
        counts = {c: np.zeros(len(REASONS)) for c in CAMERAS}
        npx = {c: 0 for c in CAMERAS}
        ngauss = {c: [] for c in CAMERAS}
        vis = None
        for fi in frames:
            st.reset()
            for j in range(fi - 4, fi):
                st(ds.frame(j))
            f = ds.frame(fi)
            b = st(f)
            d_edge = torch.where(edge_mask(b.depth, max_ratio=1.2), torch.zeros_like(b.depth), b.depth)
            d_edge = torch.where(d_edge > 70, torch.zeros_like(d_edge), d_edge)
            for k, c in enumerate(f.cams):
                r = st.reasons[c].cpu().numpy()
                counts[c] += np.bincount(r.ravel(), minlength=len(REASONS))
                npx[c] += r.size
                g = gaussians_from_depth(d_edge[k:k + 1], b.rgb[k:k + 1], b.K[k:k + 1], b.T[k:k + 1], SplatStyle(),
                                         stride=b.stride)
                ngauss[c].append(len(g["means"]))
            if vis is None and fi >= frames[len(frames) // 3]:
                rows = []
                for k, c in enumerate(f.cams):
                    r = st.reasons[c].cpu().numpy()
                    h, w = r.shape
                    img = cv2.resize(f.cams[c].image, (w, h), interpolation=cv2.INTER_AREA)
                    col = np.zeros((h, w, 3), np.uint8)
                    for code, name in enumerate(REASONS):
                        col[r == code] = COLOURS[name]
                    col = np.where((r == 0)[..., None], img, (0.35 * img + 0.65 * col).astype(np.uint8))
                    dep = b.depth[k, :h, :w].cpu().numpy()
                    dc = cv2.applyColorMap((255 * (1 - np.clip(dep / 60, 0, 1))).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
                    dc[dep <= 0] = 0
                    row = np.concatenate([img, col, dc], 1)
                    outlined_text(row, f"{c}  image | rejection reason (valid = original colours) | stereo depth", (8, 20), 0.5)
                    rows.append(cv2.copyMakeBorder(row, 0, 3, 0, 3 * 480 - row.shape[1], cv2.BORDER_CONSTANT))
                legend = np.full((34, 3 * 480, 3), 255, np.uint8)
                x = 8
                for name, colr in COLOURS.items():
                    cv2.rectangle(legend, (x, 8), (x + 18, 26), colr, -1)
                    cv2.putText(legend, name, (x + 22, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
                    x += 142
                vis = np.concatenate(rows + [legend], 0)
                cv2.imwrite(f"out/stereo_reasons_{tag}.jpg", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        md += [f"### Segment {seg} ({tag}): share of pixels by first failed test, {a.frames} frames", "",
               "| camera | pixels / frame | " + " | ".join(REASONS) + " | Gaussians / frame |",
               "|---|---|" + "---|" * len(REASONS) + "---|"]
        for c in CAMERAS:
            sh = counts[c] / counts[c].sum()
            md.append(f"| {c} | {npx[c] // len(frames):,} | " + " | ".join(f"{x:.0%}" for x in sh)
                      + f" | {int(np.median(ngauss[c])):,} |")
        tot = sum(counts.values())
        md.append(f"| **all** | {sum(npx.values()) // len(frames):,} | " + " | ".join(f"{x:.0%}" for x in tot / tot.sum())
                  + f" | {int(sum(np.median(v) for v in ngauss.values())):,} |")
        md.append("")
        print("\n".join(md[-10:]), flush=True)
    open("out/stereo_coverage.md", "w").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
