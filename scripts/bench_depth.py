"""Benchmark monocular depth models against Waymo lidar on one segment.

For each model, on N frames x 5 cameras:
  depth accuracy vs projected lidar (1-80 m): AbsRel, RMSE, delta<1.25
    raw          model output as-is
    ground/cam   camera-only scale fix: ground-plane height per camera (wlr.scale)
    ground/frame same, one shared scale per frame (median over cameras)
    oracle       per-image median lidar scale (EVAL ONLY: isolates shape error from scale error)
  scale stability: mean/std of the ground-plane scale over frames (std ~ flicker)
  ground normals: angle between surface normals and true "up" on lidar ground points,
                  from the model's own normal head (if any) and from finite differences of depth
  speed: ms for all 5 cameras of one frame (fp16/bf16), peak VRAM

    python scripts/bench_depth.py --models dav2-small dav2-base metric3d-vit-s metric3d-vit-l
"""
import argparse
import json
import os
import time

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

from wlr import CAMERAS
from wlr.dataset import SegmentDataset
from wlr.depth import get_depth_model
from wlr.scale import ground_scale

VARIANTS = ("raw", "ground/cam", "ground/frame", "oracle")


def metrics(pred, gt):
    r = np.maximum(pred / gt, gt / pred)
    return dict(absrel=float(np.mean(np.abs(pred - gt) / gt)),
                rmse=float(np.sqrt(np.mean((pred - gt) ** 2))),
                d1=float(np.mean(r < 1.25)))


def depth_normals(depth: torch.Tensor, K: np.ndarray, stride: int = 2) -> torch.Tensor:
    """Camera-frame normals from finite differences of back-projected depth (central diffs)."""
    h, w = depth.shape
    v, u = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device),
                          indexing="ij")
    P = torch.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    s = stride
    dx = torch.zeros_like(P)
    dy = torch.zeros_like(P)
    dx[:, s:-s] = P[:, 2 * s:] - P[:, :-2 * s]
    dy[s:-s] = P[2 * s:] - P[:-2 * s]
    return F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="data/10526338824408452410_5714_660_5734_660")
    ap.add_argument("--models", nargs="+",
                    default=["dav2-small", "dav2-base", "metric3d-vit-s", "metric3d-vit-l"])
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--vis-frame", type=int, default=60)
    ap.add_argument("--out", default="out/depth_bench")
    a = ap.parse_args()

    ds = SegmentDataset(a.segment, downscale=2)
    frame_ids = np.linspace(0, len(ds) - 1, a.frames).round().astype(int).tolist()
    frames = [ds.frame(i) for i in frame_ids]
    if a.vis_frame not in frame_ids:
        frames.append(ds.frame(a.vis_frame))

    # Lidar ground truth per (frame, cam): pixel coords, depth, and a ground mask (vehicle z < 0.25 m)
    gt = {}
    for f in frames:
        for c in CAMERAS:
            uv, d = ds.lidar_depth(f.index, c)
            keep = (d > 1) & (d < 80)
            uv, d = uv[keep], d[keep]
            K, T = ds.K[c], ds.T_cam_to_vehicle[c]
            pc = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * d, (uv[:, 1] - K[1, 2]) / K[1, 1] * d, d], 1)
            zv = pc @ T[2, :3] + T[2, 3]
            gt[f.index, c] = (uv.astype(int), d, (zv < 0.25) & (d < 30))

    results, vis = {}, {}
    for name in a.models:
        print(f"\n=== {name}", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = get_depth_model(name)
        for f in frames[:2]:                                   # warm-up (cuDNN autotune, allocs)
            model.predict([cv.image for cv in f.cams.values()], [cv.K for cv in f.cams.values()])
        acc = {v: [] for v in VARIANTS}
        times, scales, fails = [], {c: [] for c in CAMERAS}, 0
        nerr = {"head": [], "depth-diff": []}
        for f in frames:
            ims = [f.cams[c].image for c in CAMERAS]
            Ks = [f.cams[c].K for c in CAMERAS]
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = model.predict(ims, Ks)
            torch.cuda.synchronize()
            if f.index in frame_ids:
                times.append(time.perf_counter() - t)

            s_cam = {}
            for i, c in enumerate(CAMERAS):
                R = ds.T_cam_to_vehicle[c][:3, :3]
                s, _ = ground_scale(out.depth[i], Ks[i], R, ds.T_cam_to_vehicle[c][2, 3])
                s_cam[c] = s
                if s is None:
                    fails += 1
                else:
                    scales[c].append(s)
            s_frame = float(np.median([s for s in s_cam.values() if s is not None] or [1.0]))

            for i, c in enumerate(CAMERAS):
                uv, d, ground = gt[f.index, c]
                if len(d) < 50:
                    continue
                p = out.depth[i][uv[:, 1], uv[:, 0]].cpu().numpy()
                ok = p > 0
                p, dd = p[ok], d[ok]
                if f.index in frame_ids:
                    acc["raw"].append(metrics(p, dd))
                    acc["ground/cam"].append(metrics(p * (s_cam[c] or 1.0), dd))
                    acc["ground/frame"].append(metrics(p * s_frame, dd))
                    acc["oracle"].append(metrics(p * np.median(dd / p), dd))
                    # ground normals vs true up (camera frame)
                    up = ds.T_cam_to_vehicle[c][:3, :3].T @ np.array([0.0, 0.0, 1.0])
                    g_uv = uv[ok][ground[ok]]
                    if len(g_uv) > 30:
                        srcs = {"depth-diff": depth_normals(out.depth[i], Ks[i])}
                        if out.normal is not None:
                            srcs["head"] = out.normal[i]
                        for k, N in srcs.items():
                            n = N[g_uv[:, 1], g_uv[:, 0]].cpu().numpy()
                            cos = np.abs(n @ up) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)
                            nerr[k].append(np.degrees(np.arccos(np.clip(cos, 0, 1))))
            if f.index == a.vis_frame:
                vis[name] = {c: (out.depth[i] * s_frame).cpu().numpy() for i, c in enumerate(CAMERAS)}

        all_s = np.concatenate([np.array(v) for v in scales.values() if v]) if fails < len(frames) * 5 else np.array([1.0])
        res = {
            "ms_per_frame_5cams": float(np.median(times) * 1000),
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
            "ground_fit_fail_rate": fails / (len(frames) * len(CAMERAS)),
            "ground_scale_mean": float(all_s.mean()),
            "ground_scale_std_per_cam_over_time": float(np.mean([np.std(v) for v in scales.values() if len(v) > 1])),
            "ground_normal_err_deg_median": {k: float(np.median(np.concatenate(v))) for k, v in nerr.items() if v},
        }
        for v in VARIANTS:
            res[v] = {k: float(np.mean([m[k] for m in acc[v]])) for k in ("absrel", "rmse", "d1")}
        results[name] = res
        print(json.dumps(res, indent=1), flush=True)
        del model
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".json", "w") as fh:
        json.dump({"segment": os.path.basename(a.segment), "frames": frame_ids, "results": results}, fh, indent=1)

    # Markdown table
    lines = ["| model | ms / 5 cams | VRAM GB | AbsRel raw | AbsRel ground/cam | AbsRel ground/frame | "
             "AbsRel oracle | d1 ground/frame | RMSE ground/frame | scale mean | scale std | "
             "ground-fit fail | normal err (head / depth-diff) |",
             "|" + "---|" * 14]
    for n, r in results.items():
        ne = r["ground_normal_err_deg_median"]
        lines.append(
            f"| {n} | {r['ms_per_frame_5cams']:.0f} | {r['peak_vram_gb']:.1f} | {r['raw']['absrel']:.3f} | "
            f"{r['ground/cam']['absrel']:.3f} | {r['ground/frame']['absrel']:.3f} | {r['oracle']['absrel']:.3f} | "
            f"{r['ground/frame']['d1']:.3f} | {r['ground/frame']['rmse']:.2f} | {r['ground_scale_mean']:.3f} | "
            f"{r['ground_scale_std_per_cam_over_time']:.3f} | {r['ground_fit_fail_rate']:.0%} | "
            f"{ne.get('head', float('nan')):.1f} / {ne.get('depth-diff', float('nan')):.1f} |")
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # Visual: image | lidar | each model (ground/frame scaled), FRONT and SIDE_LEFT
    cmap = matplotlib.colormaps["turbo"]
    col = lambda d: (cmap(np.clip(1 - np.log(np.maximum(d, 1)) / np.log(80), 0, 1))[..., :3] * 255).astype(np.uint8)
    fv = next(f for f in frames if f.index == a.vis_frame)
    rows = []
    for c in ("FRONT", "SIDE_LEFT"):
        img = fv.cams[c].image
        lid = np.zeros_like(img)
        uv, d, _ = gt[fv.index, c]
        lid[uv[:, 1], uv[:, 0]] = col(d)
        lid = cv2.dilate(lid, np.ones((3, 3), np.uint8))
        tiles = [img, lid] + [np.where(vis[n][c][..., None] > 0, col(vis[n][c]), 0).astype(np.uint8)
                              for n in results]
        labels = ["image", "lidar"] + list(results)
        tiles = [cv2.putText(cv2.resize(t, (480, int(480 * t.shape[0] / t.shape[1]))), f"{c} {l}", (8, 22),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2) for t, l in zip(tiles, labels)]
        rows.append(np.concatenate(tiles, 1))
    w = max(r.shape[1] for r in rows)
    img = np.concatenate([cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows], 0)
    cv2.imwrite(a.out + ".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("wrote", a.out + ".{json,md,jpg}")


if __name__ == "__main__":
    main()
