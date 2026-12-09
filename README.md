# waymo_live_recon

**Rebuilding a self-driving car's surroundings in 3D, live, from its cameras alone.**

Five surround cameras from the [Waymo Open Dataset](https://waymo.com/open) go in; a 3D Gaussian Splatting map of the street comes out, rendered from a virtual chase camera behind the car. It runs on a single RTX 3060. LiDAR is never used to build anything; it is only the ground truth the results are scored against.

![Camera-only chase view](docs/img/chase_view.jpg)

## How it works

```
5 cameras ─► depth per pixel ─► 3D Gaussians ─► persistent map ─► chase-camera render
              (neural depth, corrected by multi-view stereo)
```

1. **Depth.** A neural depth model (Metric3D v2 or Depth Anything 3) guesses how far away every pixel is. Its scale wobbles from frame to frame, so a **multi-view stereo** matcher, which measures depth geometrically from the car's own motion, corrects it on the fly.
2. **Gaussians.** Every pixel becomes a small flat disc in 3D, oriented to the surface it sits on, so roads and walls render as smooth sheets.
3. **Map.** New frames are fused into a persistent map, so the road behind the car stays filled after the cameras have driven past it.
4. **Render.** gsplat draws the map from any viewpoint in ~10 ms.

An **offline** 3D Gaussian Splatting model, trained for about an hour per drive, serves as the quality ceiling to compare the live system against.

## Results (Waymo segment A)

| | Live, camera-only | Offline 3DGS | LiDAR map |
|---|---|---|---|
| Image quality on unseen views (PSNR) | 23.4 dB | **28.1 dB** | 20.1 dB |
| Depth error vs LiDAR (median) | 3.7% | 3.4% | 1.0% |
| Speed | 1.6 updates/s | ~1 h training | 8.7 updates/s |

- **The live map's geometry is almost as good as the offline model's.** The quality gap is in appearance, not shape.
- **Stereo correction nearly halves the depth model's error** (5.4% → 3.0%), better than rescaling it with LiDAR itself.
- **Depth Anything 3** beats Metric3D out of the box (4.8% vs 5.4% error, 30% less scale drift, same speed); once stereo-corrected, the two are equal.
- **Offline isn't better everywhere:** from the elevated chase camera the offline model's road looks streaky, while the live flat discs hold up.

![Held-out views](docs/img/held_out_views.jpg)
*A frame the methods never saw (left) against the offline 3DGS, the live camera-only map and the LiDAR map.*

## Try it

```bash
source scripts/env.sh                               # activates the venv
python -m wlr.viewer                                # browser viewer at http://localhost:8080
python scripts/record_trial.py --name my-change     # side-by-side chase videos of every depth source
python scripts/train_splat.py --name rs --rs        # offline 3DGS (~1 h)
python scripts/eval_final.py                        # score every method on held-out frames
python -m pytest tests
```

Setup (two Python environments, data extraction) is in [docs/TECHNICAL.md](docs/TECHNICAL.md#setup).

## More detail

[docs/TECHNICAL.md](docs/TECHNICAL.md) has the full engineering log: every benchmark table, design decision and rejected idea, from calibration and the depth-model benchmark through stereo, rolling-shutter compensation, the offline 3DGS and the Depth Anything 3 evaluation.

Built with PyTorch, gsplat, Triton, Metric3D v2, Depth Anything 3, SegFormer and viser. Waymo data is used under its non-commercial license.
