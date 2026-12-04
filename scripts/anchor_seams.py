"""Before/after picture of stereo anchoring: one frame's surfels from above, tinted by camera.

    python scripts/anchor_seams.py                     # segment B, frames 60 70 110
    python scripts/anchor_seams.py --segment A --frames 50 100
    -> out/anchor_seams_<seg>.jpg   rows = frames; columns = Metric3D as predicted | anchored

Where neighbouring cameras' colours overlap as two separate layers, the same surface was placed
at two depths (a doubled surface in the map). Each frame is a single frame, no fusion. The
anchored source sees every preceding frame first, as it would live, so its running scales and
stereo history are realistic.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_alignment import SEGS, seam_render  # noqa: E402

from wlr.anchor import AnchoredSource  # noqa: E402
from wlr.dataset import SegmentDataset  # noqa: E402
from wlr.recon import DepthBatch  # noqa: E402


class Fixed:
    """A 'source' returning one precomputed batch (seam_render calls source(f))."""
    camera_only = True

    def __init__(self, batch):
        self.batch = batch

    def __call__(self, f):
        return self.batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="B")
    ap.add_argument("--frames", type=int, nargs="+", default=[60, 70, 110])
    a = ap.parse_args()
    ds = SegmentDataset(SEGS.get(a.segment, a.segment), downscale=2)
    tag = os.path.basename(ds.root).split("_")[0][:6]
    src = AnchoredSource()
    rows = []
    for i in range(max(a.frames) + 1):
        f = ds.frame(i)
        sb, mb = src.stereo(f), src.mono(f)
        depth = src.anchor(list(f.cams), mb, sb)
        if i not in a.frames:
            continue
        tiles = []
        for name, b in (("Metric3D as predicted", mb),
                        ("anchored to stereo", DepthBatch(depth, mb.rgb, mb.K, mb.T, mb.stride, mb.sky))):
            img = seam_render(ds, Fixed(b), i).copy()
            cv2.putText(img, f"{name}  f{i}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
            tiles.append(img)
        txt = "scale vs stereo: " + "  ".join(f"{c} x{s:.2f}" for c, s in src.anchor.scales().items())
        cv2.putText(tiles[1], txt, (12, tiles[1].shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                    cv2.LINE_AA)
        rows.append(np.concatenate(tiles, 1))
    out = f"out/anchor_seams_{tag}.jpg"
    cv2.imwrite(out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    print("wrote", out)


if __name__ == "__main__":
    main()
