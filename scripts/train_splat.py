"""Train the offline per-scene 3DGS (wlr.splat) and score it on the held-out frames.

    python scripts/train_splat.py                          # segment A, 30k iterations
    python scripts/train_splat.py --name rs --rs           # with rolling-shutter projection
    python scripts/train_splat.py --iters 3000 --name smoke
    -> out/splat/<tag>/<name>/{model.pt, train.log, test.json, test_views.jpg}
"""
import argparse
import json
import os
import sys
import time
from dataclasses import fields

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wlr.dataset import SegmentDataset  # noqa: E402
from wlr.evaluate import depth_scores, image_scores, keep_mask, summarise_depth  # noqa: E402
from wlr.splat import SplatModel, TrainConfig, prepare, train  # noqa: E402

SEGS = {"A": "data/10526338824408452410_5714_660_5734_660",
        "B": "data/10017090168044687777_6380_000_6400_000"}


@torch.no_grad()
def score(ds, data, model, rolling_shutter, out_dir, log=print):
    """Held-out views over a grey background (as eval_final): PSNR/SSIM on static non-sky pixels,
    depth vs lidar, render time."""
    rows, pairs, covs, tiles, ms = [], [], [], [], []
    for i in data.test:
        f = ds.frame(i)
        for c, cv in f.cams.items():
            j = data.frames.index(i) + list(f.cams).index(c)
            ps = data.prior_step
            sky = data.sky[j].cuda().repeat_interleave(ps, 0).repeat_interleave(ps, 1)
            gt = torch.as_tensor(cv.image, device="cuda").float() / 255
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rgb, depth, alpha, _ = model.render(cv, rolling_shutter=rolling_shutter, background=(0.5, 0.5, 0.5))
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000)
            s = image_scores(rgb, gt, keep_mask(f, cv, sky))
            pr, cov = depth_scores(ds, i, c, depth.cpu().numpy(), alpha.cpu().numpy())
            pairs.append(pr)
            covs.append(cov)
            rows.append({"frame": i, "cam": c, **s, "coverage": cov})
            if i in data.test[len(data.test) // 2:len(data.test) // 2 + 1]:
                tiles.append(np.concatenate([cv.image, (rgb.clamp(0, 1) * 255).byte().cpu().numpy()], 0))
    d = summarise_depth(np.concatenate(pairs))
    res = {"psnr": float(np.mean([r["psnr"] for r in rows])), "ssim": float(np.mean([r["ssim"] for r in rows])),
           **d, "coverage": float(np.nanmean(covs)), "render_ms": float(np.median(ms)), "per_image": rows}
    for c in ds.cameras:
        res[f"psnr_{c}"] = float(np.mean([r["psnr"] for r in rows if r["cam"] == c]))
    log(f"test: PSNR {res['psnr']:.2f}  SSIM {res['ssim']:.3f}  depth AbsRel {d['absrel_median']:.3f} "
        f"(mean {d['absrel_mean']:.3f}, d1 {d['d1']:.3f})  coverage {res['coverage']:.1%}  "
        f"render {res['render_ms']:.1f} ms  " + "  ".join(f"{c} {res[f'psnr_{c}']:.2f}" for c in ds.cameras))
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
    cv2.imwrite(os.path.join(out_dir, "test_views.jpg"),
                cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR)[::2, ::2])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="A")
    ap.add_argument("--name", default="base")
    ap.add_argument("--rs", action="store_true", help="rolling-shutter projection (3DGUT)")
    ap.add_argument("--eval-only", action="store_true")
    for fl in fields(TrainConfig):
        if fl.name == "random_bg":
            ap.add_argument("--black-bg", action="store_true", help="train over black (old behaviour)")
        elif fl.name != "rolling_shutter":
            ap.add_argument("--" + fl.name.replace("_", "-"), type=type(fl.default), default=fl.default)
    a = ap.parse_args()
    ds = SegmentDataset(SEGS.get(a.segment, a.segment), downscale=2)
    data = prepare(ds)
    out = os.path.join("out/splat", data.tag, a.name)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train.log"), "a")

    def log(*x, **_):
        msg = " ".join(map(str, x))
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    if a.eval_only:
        model = SplatModel.load(os.path.join(out, "model.pt"))
        cfg = json.load(open(os.path.join(out, "test.json")))["config"]
    else:
        cfg = TrainConfig(**{fl.name: getattr(a, fl.name) for fl in fields(TrainConfig) if fl.name not in ("rolling_shutter", "random_bg")},
                          rolling_shutter=a.rs, random_bg=not a.black_bg)
        log(f"config {cfg}")
        model = train(ds, data, cfg, log=log)
        torch.save(model.state_dict(), os.path.join(out, "model.pt"))
        log(f"trained in {model.train_seconds / 60:.1f} min, {len(model.params['means'])} Gaussians")
        cfg = cfg.__dict__ | {"train_minutes": model.train_seconds / 60,
                              "n_gaussians": len(model.params["means"])}
    res = score(ds, data, model, cfg["rolling_shutter"], out, log)
    json.dump({"config": cfg, **res}, open(os.path.join(out, "test.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
