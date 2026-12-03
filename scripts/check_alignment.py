"""Cross-camera alignment check: do neighbouring cameras put the same surface in the same place?

    python scripts/check_alignment.py                  # both segments, 20 frames each
    -> out/alignment/alignment.md      tables below
       out/alignment/seams_<seg>.jpg   renders tinted by source camera, lidar vs camera-only

1. Lidar, pose variants. Each camera's lidar depth is lifted to world with
     image : that camera's capture-time vehicle pose (what the pipeline uses)
     frame : the frame (lidar) pose
     zfix  : capture-time pose, depth corrected for the camera's motion along its optical axis
             between frame time and capture time
   then A's points are projected into neighbour B and compared with B's own lidar depth at the
   same pixel. Same surface, so a perfect pipeline gives dz = 0.

2. Camera-only. Per camera: median scale pred/lidar (what each camera gets wrong on its own).
   Per neighbour pair: A's predicted points projected into B vs B's prediction (what shows as a
   seam/double surface in the overlap), and the same with each camera's oracle scale removed
   (what is left after fixing the per-camera scale: shape + pose/rolling shutter).
"""
import argparse
import os

import cv2
import numpy as np
import torch

from wlr import CAMERAS
from wlr.dataset import SegmentDataset
from wlr.gaussians import SplatStyle, gaussians_from_depth
from wlr.recon import LidarSource, MonoSource, edge_mask
from wlr.render import intrinsics, look_at, render, view_points

PAIRS = [("FRONT", "FRONT_LEFT"), ("FRONT", "FRONT_RIGHT"), ("FRONT_LEFT", "SIDE_LEFT"),
         ("FRONT_RIGHT", "SIDE_RIGHT")]
TINT = {"FRONT": (230, 60, 60), "FRONT_LEFT": (240, 170, 40), "FRONT_RIGHT": (60, 200, 80),
        "SIDE_LEFT": (60, 120, 230), "SIDE_RIGHT": (190, 80, 220)}
SEGS = {"A": "data/10526338824408452410_5714_660_5734_660",
        "B": "data/10017090168044687777_6380_000_6400_000"}


def lift(uv, z, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z, (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def to_world(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def project(X, T, K, w, h):
    Ti = np.linalg.inv(T)
    p = X @ Ti[:3, :3].T + Ti[:3, 3]
    z = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2]
    ok = (z > 0.5) & (u >= 0) & (u < w - 0.5) & (v >= 0) & (v < h - 0.5)
    return u, v, z, ok


def grid(uv, z, w, h):
    g = np.zeros((h, w), np.float32)
    ui, vi = np.round(uv[:, 0]).astype(int).clip(0, w - 1), np.round(uv[:, 1]).astype(int).clip(0, h - 1)
    order = np.argsort(-z)                         # nearest wins
    g[vi[order], ui[order]] = z[order]
    return g


def lidar_poses(ds, i, c, variant):
    Tc = ds.T_cam_to_vehicle[c]
    if variant == "frame":
        return ds.T_vehicle_to_world[i] @ Tc
    return ds.image_poses[c][i] @ Tc


def lidar_dz(ds, frames, variant, max_dz=1.0):
    """Per pair: B's lidar depth minus A's lidar point depth seen from B (m), same surface only."""
    out = {p: [] for p in PAIRS}
    for i in frames:
        pts = {}
        for c in CAMERAS:
            uv, z = ds.lidar_depth(i, c)
            K, (w, h) = ds.K[c], ds.size[c]
            Tw = lidar_poses(ds, i, c, variant)
            if variant == "zfix":                  # depth was measured at frame time: shift to capture
                Tf = ds.T_vehicle_to_world[i] @ ds.T_cam_to_vehicle[c]
                d = Tw[:3, 3] - Tf[:3, 3]           # camera displacement frame -> capture time
                z = z - d @ Tw[:3, 2]
            pts[c] = (to_world(lift(uv, z, K), Tw), Tw, K, w, h, grid(uv, z, w, h))
        for a, b in PAIRS:
            Xa = pts[a][0]
            _, Tb, Kb, wb, hb, gb = pts[b]
            u, v, z, ok = project(Xa, Tb, Kb, wb, hb)
            zb = gb[np.round(v[ok]).astype(int), np.round(u[ok]).astype(int)]
            m = zb > 0
            dz = zb[m] - z[ok][m]
            out[(a, b)].append(dz[np.abs(dz) < max_dz])
    return {p: np.concatenate(v) for p, v in out.items()}


def mono_stats(ds, src, frames, max_rel=0.3):
    """Per camera: pred/lidar scale per image. Per pair: relative depth disagreement in overlap,
    raw and with each image's oracle scale removed."""
    scale = {c: [] for c in CAMERAS}
    raw, fixed = {p: [] for p in PAIRS}, {p: [] for p in PAIRS}
    for i in frames:
        f = ds.frame(i)
        b = src(f)
        depth = b.depth
        depth = torch.where(edge_mask(depth, max_ratio=1.2), torch.zeros_like(depth), depth)
        if b.sky is not None:
            depth = torch.where(b.sky, torch.zeros_like(depth), depth)
        depth = depth.cpu().numpy()
        cams = list(f.cams)
        per = {}
        for k, c in enumerate(cams):
            K, T = b.K[k], b.T[k]
            s = K[0, 0] / ds.K[c][0, 0]                  # depth grid relative to the loaded image
            ww, hh = int(round(ds.size[c][0] * s)), int(round(ds.size[c][1] * s))
            d = depth[k, :hh, :ww]
            uv, zl = ds.lidar_depth(i, c)
            ui, vi = np.clip((uv[:, 0] * s).astype(int), 0, ww - 1), np.clip((uv[:, 1] * s).astype(int), 0, hh - 1)
            zp = d[vi, ui]
            ok = (zp > 0) & (zl > 1) & (zl < 80)
            sc = float(np.median(zp[ok] / zl[ok])) if ok.sum() > 100 else np.nan
            scale[c].append(sc)
            vv, uu = np.nonzero(d > 0)
            vv, uu = vv[::7], uu[::7]
            z = d[vv, uu]
            per[c] = (to_world(lift(np.stack([uu, vv], 1).astype(float), z, K), T), T, K, ww, hh, d, sc)
        for a, bb in PAIRS:
            Xa, _, _, _, _, _, sa = per[a]
            _, Tb, Kb, wb, hb, db, sb = per[bb]
            u, v, z, ok = project(Xa, Tb, Kb, wb, hb)
            zb = db[np.round(v[ok]).astype(int), np.round(u[ok]).astype(int)]
            m = zb > 0
            rel = (zb[m] - z[ok][m]) / zb[m]
            raw[(a, bb)].append(rel[np.abs(rel) < max_rel])
            if np.isfinite(sa) and np.isfinite(sb):
                Xa_fix = per[a][1][:3, 3] + (Xa - per[a][1][:3, 3]) / sa    # scale about camera centre
                u, v, z, ok = project(Xa_fix, Tb, Kb, wb, hb)
                zb = db[np.round(v[ok]).astype(int), np.round(u[ok]).astype(int)] / sb
                m = zb > 0
                rel = (zb[m] - z[ok][m]) / zb[m]
                fixed[(a, bb)].append(rel[np.abs(rel) < max_rel])
    cat = lambda d: {p: np.concatenate(v) if v else np.zeros(0) for p, v in d.items()}
    return {c: np.array(v) for c, v in scale.items()}, cat(raw), cat(fixed)


@torch.no_grad()
def seam_render(ds, src, i, view="top-down", tinted=True, size=(960, 540)):
    """Render one frame's surfels from all cameras, each camera's Gaussians tinted by camera."""
    f = ds.frame(i)
    b = src(f)
    depth = b.depth
    if src.camera_only:
        depth = torch.where(edge_mask(depth, max_ratio=1.2), torch.zeros_like(depth), depth)
        if b.sky is not None:
            depth = torch.where(b.sky, torch.zeros_like(depth), depth)
    depth = torch.where(depth > 40, torch.zeros_like(depth), depth)
    gs = []
    for k, c in enumerate(f.cams):
        rgb = np.asarray(b.rgb[k:k + 1]) if not torch.is_tensor(b.rgb) else b.rgb[k:k + 1]
        g = gaussians_from_depth(depth[k:k + 1], rgb, b.K[k:k + 1], b.T[k:k + 1], SplatStyle(), stride=b.stride)
        if tinted:
            t = torch.tensor(TINT[c], device=g["colors"].device, dtype=torch.float32) / 255
            g["colors"] = 0.45 * g["colors"] + 0.55 * t
        gs.append(g)
    g = {k: torch.cat([x[k] for x in gs]) for k in gs[0]}
    W, H = size
    return render(g, look_at(*view_points(f.T_vehicle_to_world, view)), intrinsics(W, H, 60), W, H,
                  background=(1, 1, 1))


def fmt(x, unit=""):
    return f"{np.median(x):+.3f}{unit} / {np.median(np.abs(x)):.3f}{unit}" if len(x) else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", default=["A", "B"])
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--models", nargs="+", default=["metric3d-vit-s-fast", "dav2-small"])
    ap.add_argument("--out-dir", default="out/alignment")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    md = []
    for seg in a.segments:
        ds = SegmentDataset(SEGS.get(seg, seg), downscale=2)
        tag = os.path.basename(ds.root).split("_")[0][:6]
        frames = np.linspace(5, len(ds) - 5, a.frames).astype(int)
        md += [f"## Segment {seg} ({tag}), {a.frames} frames", "",
               "### Lidar: neighbour depth difference in the overlap (m), median signed / median abs", "",
               "| pair | " + " | ".join(("image pose (current)", "frame pose", "image pose + z fix")) + " | n |",
               "|---|---|---|---|---|"]
        res = {v: lidar_dz(ds, frames, v) for v in ("image", "frame", "zfix")}
        for p in PAIRS:
            md.append(f"| {p[0]} → {p[1]} | " + " | ".join(fmt(res[v][p]) for v in res) + f" | {len(res['image'][p])} |")
        md.append("")
        print("\n".join(md[-8:]), flush=True)

        tiles = [("lidar", seam_render(ds, LidarSource(ds), frames[len(frames) // 3]))]
        for model in a.models:
            src = MonoSource(model)
            scale, raw, fixed = mono_stats(ds, src, frames)
            md += [f"### {model}: per-camera scale (pred / lidar, median over frames; std across frames)", "",
                   "| camera | scale | std |", "|---|---|---|"]
            for c in CAMERAS:
                md.append(f"| {c} | {np.nanmedian(scale[c]):.3f} | {np.nanstd(scale[c]):.3f} |")
            md += ["", f"### {model}: neighbour disagreement in the overlap (relative depth), "
                       "median signed / median abs", "",
                   "| pair | as predicted | per-camera scale removed | n |", "|---|---|---|---|"]
            for p in PAIRS:
                md.append(f"| {p[0]} → {p[1]} | {fmt(raw[p])} | {fmt(fixed[p])} | {len(raw[p])} |")
            md.append("")
            print("\n".join(md[-18:]), flush=True)
            tiles.append((model, seam_render(ds, src, frames[len(frames) // 3])))
            del src
            torch.cuda.empty_cache()
        row = []
        for name, img in tiles:
            img = img.copy()
            cv2.putText(img, f"{name}  f{frames[len(frames) // 3]}  (tint = source camera)", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            row.append(img)
        legend = np.full((40, row[0].shape[1] * len(row), 3), 255, np.uint8)
        x = 12
        for c, col in TINT.items():
            cv2.rectangle(legend, (x, 10), (x + 22, 30), col, -1)
            cv2.putText(legend, c, (x + 28, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            x += 200
        sheet = np.concatenate([np.concatenate(row, 1), legend], 0)
        cv2.imwrite(os.path.join(a.out_dir, f"seams_{tag}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    open(os.path.join(a.out_dir, "alignment.md"), "w").write("\n".join(md) + "\n")
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()
