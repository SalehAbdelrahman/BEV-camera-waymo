# waymo_live_recon: technical notes

Full engineering log: every measurement, design decision and rejected idea behind the [README](../README.md) summary.

The live path runs per frame:
1. A pretrained monocular metric-depth model estimates depth for each camera image.
2. Each pixel's depth becomes a Gaussian in world space ("pixel-aligned Gaussians").
3. A rolling window keeps the recent Gaussians around the car.
4. gsplat renders them from a chase camera.

Two references sit beside it:
- **Multi-view stereo (MVS)** is a classical baseline.
- **Per-scene 3DGS** is the offline quality reference.

Lidar is used **only for evaluation**.

## Status

| Milestone | State |
|---|---|
| 1. Extractor + calibration check | done |
| 2. Segment player + viser viewer | done |
| 3. Live mono-depth → Gaussians | done (dav2-small and metric3d-vit-s-fast, pluggable) |
| 4. Multi-view stereo (MVS) baseline | done (`mvs` source; side cameras 2–4× more accurate than Metric3D where it returns depth) |
| 5. Offline per-scene 3DGS | done (`anchored` source; camera-only per-scene 3DGS with rolling-shutter projection, 28.1 dB on held-out views) |
| 6. Evaluation (depth vs lidar, PSNR, Hz) | done (`scripts/eval_final.py`, every method on the same held-out views) |

## Setup

There are two environments. TensorFlow/Waymo code only ever touches the tfrecord once.

| venv | Python | Used for |
|---|---|---|
| `../.venv-waymo` | 3.10, TF 2.13 CPU, `waymo-open-dataset-tf-2-12-0==1.6.7` | `extract/` only |
| `.venv` | 3.10, torch 2.4.1+cu124, gsplat 1.5.3 (prebuilt `pt24cu124` wheel), viser, transformers, OpenCV | everything else |

The main venv uses **torch 2.4 on Python 3.10** because gsplat only publishes prebuilt CUDA wheels for that combination. The pip `nvidia-cuda-nvcc-cu12` wheels don't include `nvcc`, so a JIT build on newer torch isn't possible without a system CUDA toolkit.

```bash
UVPY=~/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/bin/python3.10
$UVPY -m venv .venv
.venv/bin/pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install "gsplat==1.5.3+pt24cu124" --index-url https://docs.gsplat.studio/whl/pt24cu124 --extra-index-url https://pypi.org/simple
.venv/bin/pip install "numpy<2" opencv-python-headless pillow pytest viser transformers matplotlib

source scripts/env.sh   # every terminal: unsets ROS's PYTHONPATH, activates .venv
```

## Data

```bash
# ~3 min, ~540 MB per 20 s segment
../.venv-waymo/bin/python extract/extract_segment.py \
  ../waymo_data/individual_files_training_segment-10526338824408452410_5714_660_5734_660_with_camera_labels.tfrecord \
  --out data
python scripts/check_projection.py   # -> out/projection_check.jpg + reprojection error table
```

`data/<segment>/` contains:

| Path | Contents |
|---|---|
| `images/{frame:03d}_{CAM}.jpg` | Original JPEG bytes, not re-encoded |
| `calib.json` | K, distortion, and `T_cam_to_vehicle` in **OpenCV camera axes** (Waymo cameras are x-forward/y-left/z-up; the extractor converts them) |
| `poses.npz` | Vehicle poses re-anchored so frame 0 is the identity, plus each image's own capture-time vehicle pose |
| `lidar_depth/` | Per-camera sparse depth `(u, v, z)`, using Waymo's rolling-shutter-aware pixel coordinates. Eval only |
| `boxes.json` | 3D labels with speed, for masking moving objects |

`wlr.dataset.SegmentDataset` decodes images lazily with JPEG DCT downscaling (1/2, 1/4 or 1/8), then undistorts them. The `K` it returns is a plain pinhole matrix for that size. Camera poses use each image's own capture-time vehicle pose.

## Replay and view

The segment is replayed as a live sensor stream. `wlr.player.SegmentPlayer`:
- runs a 10 Hz clock with play/pause, seek, speed and loop
- decodes upcoming frames in a background thread
- drops frames when the consumer falls behind, the way a live feed would

```bash
python -m wlr.viewer                  # open http://localhost:8080 (WSL forwards localhost to Windows)
python scripts/render_chase.py --realtime   # headless: out/chase.mp4 + out/chase_sheet.jpg
```

**Viewer** controls:
- play/pause, frame slider, speed (0.25x–max), loop
- follow camera: `chase`, `low chase`, `top-down` or `free`
- layers:
  - camera frusta with the live images
  - ego car and driven path
  - labelled boxes (moving ones red)
  - lidar coloured from the images (debug only), optionally kept as a trail

**Measured on the RTX 3060:**

| | Time |
|---|---|
| Viewer scene update, lidar on | 55 ms (16 ms without), inside the 100 ms frame budget |
| `render_chase` (rolling window of 10 lidar frames rendered with gsplat) | ~59 ms per frame |

`render_chase` in real-time mode played the 19.9 s segment in 20.8 s and showed 181 of 199 frames.

**Blind spot:** the area behind and beside the car stays empty, because the five cameras cover only ~230°, all facing forward. The chase view sits in that gap, and the camera-only reconstruction will have it too.

## Gaussian size and plane correction

Every depth source arrives as per-camera depth images: dense lidar now, monocular depth in milestone 3. [wlr/gaussians.py](../wlr/gaussians.py) `gaussians_from_depth` turns them into Gaussians, batched over the 5 cameras on the GPU. Three styles:

| Style | What it does | Where it falls short |
|---|---|---|
| `points` | Raw lidar returns, fixed 0.07 m isotropic, no anti-aliasing. The original look | Noisy; ring gaps and stray returns show |
| `footprint` | Dense depth; isotropic, sized from the pixel footprint `depth × stride / f` | Discs face the camera, so ground seen at grazing angles from the chase view shows dotted rows |
| `surfel` (default) | Dense depth with **plane correction** (below) | |

How `surfel` works:
- Each Gaussian is a disc spanning the vectors to its neighbouring pixels, flattened along their normal.
- Road, walls and kerbs become continuous sheets from any viewpoint.
- Size follows the actual sample spacing: big where sparse, small where dense.
- At depth edges, a pixel falls back to a camera-facing disc, so foreground never smears into background. Same-surface tests use inverse depth, which is linear in pixel coordinates on any plane.

Rendering uses gsplat's anti-aliased mode, so splats smaller than a pixel fade instead of sparkling.

**Block averaging** (`pool=True`, default): with stride > 1, each sample is the edge-aware average of its stride×stride block, not a single pixel.
- Inverse depth is averaged at the centroid of the valid pixels, which is exact on planes.
- Colour is averaged over the same pixels.
- A block that doesn't fit a plane to within 8% keeps its centre pixel, so depth edges are never blended.

Measured as road-surfel normal tilt over 20 frames, it helps densified lidar: the median drops 3.1°→2.7° (A) and 5.2°→4.4° (B), and surfels tilted more than 10° on B drop from 23% to 16%. Camera-only depth is already smooth (Metric3D 1.8° on A), so its geometry doesn't change. Colour is less aliased for every source. It costs ~4 ms per frame. Comparison: `out/alignment/pooling_compare.jpg`.

**Densifying lidar** ([wlr/densify.py](../wlr/densify.py)):
- Gaps between rings are filled by linear interpolation of **inverse depth**, which is exact on planes.
- Fills only happen between returns on the same surface, at most 31 px apart.
- Isolated returns are dropped.
- An earlier copy-based fill (IP-Basic-style dilation) turned the ground into a staircase of flat steps, which rendered as stripes.

**Timings** (one frame, 5 cameras, batched on GPU):

| | Time |
|---|---|
| Build | ~54 ms (about half is reading the lidar file) |
| Chase-video frame (build + render of a 10-frame window) | ~74 ms median |
| Viewer update, `surfel` style | ~76 ms |

The real-time chase video now plays the 19.9 s segment in 19.9 s.

```bash
python scripts/compare_splats.py --frames 60 130            # out/splat_compare.jpg: styles side by side
python scripts/render_chase.py --all --realtime             # out/chase_{points,footprint,surfel}_chase.mp4
python scripts/render_chase.py --mode surfel --view "low chase"
```

The viewer's *Gaussians* panel switches style live, with sliders for size scale, max size, thickness and stride. Stride limits browser bandwidth.

**Earlier chase videos are kept for comparison:**

| File | Version |
|---|---|
| `out/chase_v0_points-fixed.mp4` | Original |
| `out/chase_v1_points.mp4` | Points, rerun |
| `out/chase_v1_{footprint,surfel}-dilationfill.mp4` | First densify attempt (staircase artefacts) |

## Depth model benchmark (milestone 3, step 1)

```bash
python scripts/bench_depth.py      # out/depth_bench.{md,json,jpg}: 4 models, 20 frames x 5 cams vs lidar
python scripts/sweep_metric3d.py   # Metric3D speed/accuracy: input size, refinement iters, dtype
python scripts/calib_metric3d.py   # resolution scale: calibrate on segment A, validate on held-out B
```

### Four models on segment `10526338824408452410`

Scored on 20 frames, lidar depth 1–80 m. Scale columns:
- **raw:** model output as-is.
- **ground/cam, ground/frame:** the camera-only ground-plane scale fix, per camera or shared across the frame.
- **oracle:** per-image median lidar scale. Eval only; it isolates shape error from scale error.
- **normal err:** median angle to true "up" on lidar ground points.

| model | ms / 5 cams | VRAM GB | AbsRel raw | AbsRel ground/cam | AbsRel ground/frame | AbsRel oracle | d1 ground/frame | RMSE ground/frame | scale mean | scale std | ground-fit fail | normal err (head / depth-diff) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dav2-small | 112 | 0.8 | 0.227 | 0.402 | 0.290 | 0.164 | 0.567 | 8.61 | 1.217 | 0.047 | 0% | nan / 4.3 |
| dav2-base | 270 | 1.6 | 0.247 | 0.444 | 0.319 | 0.167 | 0.513 | 9.24 | 1.205 | 0.043 | 0% | nan / 3.7 |
| metric3d-vit-s | 812 | 3.8 | 0.075 | 0.106 | 0.091 | 0.063 | 0.921 | 4.35 | 0.939 | 0.046 | 0% | 3.1 / 3.3 |
| metric3d-vit-l | 15775 | 11.7 | 0.051 | 0.102 | 0.085 | 0.047 | 0.957 | 3.36 | 0.922 | 0.048 | 0% | 2.8 / 3.1 |

**Findings:**

- **Metric3D v2 is about 3× more accurate than Depth Anything V2.** Raw AbsRel is 0.075 (ViT-S) vs 0.227 (DAv2-S). Even with perfect scale (oracle) DAv2 stays at 0.164, so its errors are in shape, not just scale: far structure blurs and the sky is pinned at its 80 m cap. This matches the concern that its metric head only ever saw Virtual KITTI's camera. DAv2-Base is no better than Small.
- **Metric3D's raw output is already metric.** Raw 0.075 vs oracle 0.063.
- **The ground-plane scale fix makes every model worse,** so it is not used. On *lidar* depth the same fit puts the camera at 2.17–2.52 m instead of 2.12 m. The road under the car isn't one plane: camber, gutters, driveways sloping down, raised lawns. The side cameras never see the road under the wheels at all.
- **Metric3D's normal head:** ground normals within 3.1° (ViT-S), slightly better than normals from depth differences (3.3°). A candidate for orienting surfels later.
- **ViT-L** (11.7 GB peak) is at the 12 GB limit and takes 15.8 s per frame under WSL. Reference only.

### Making Metric3D ViT-S fast enough

All runs use the 5 cameras at 1/2 resolution:

| Change | Effect |
|---|---|
| fp16 instead of bf16 | ~12% faster, same accuracy |
| Refinement iterations 4 → 2 | Costs 0.002 AbsRel |
| Smaller inputs | Keep the depth **shape** (oracle AbsRel 0.065 at 532×924, 0.069 at 448×784) but shrink the **scale** systematically, roughly (H/616)^0.55 |

One constant per input size fixes the scale shrink. That constant comes from lidar, so it is fitted on segment A and tested on the untouched segment B:

Calibrated on `10526338824408452410_5714_660_5734_660`, tested on held-out `10017090168044687777_6380_000_6400_000`. ViT-S, 2 refinement iters, fp16.

| input | ms / 5 cams | Hz | scale factor (from A) | B AbsRel raw | B AbsRel calibrated | B d1 calibrated | B per-image scale std |
|---|---|---|---|---|---|---|---|
| 616x1064 | 662 | 1.5 | 1.021 | 0.129 | 0.129 | 0.856 | 0.128 |
| 532x924 | 448 | 2.2 | 1.109 | 0.151 | 0.133 | 0.854 | 0.131 |
| 448x784 | 278 | 3.6 | 1.221 | 0.200 | 0.140 | 0.844 | 0.142 |
| 392x672 | 213 | 4.7 | 1.313 | 0.243 | 0.146 | 0.829 | 0.139 |

### Decision

| Preset | Settings | Use |
|---|---|---|
| `metric3d-vit-s-fast` (**live default**) | 448×784, 2 iterations, fp16, calibrated | ~3.6 Hz for 5 cameras; held-out AbsRel 0.140 vs 0.129 at native resolution |
| `metric3d-vit-s` | Native 616×1064, raw | Offline quality runs |

The calibration lives in [wlr/metric3d_calib.json](../wlr/metric3d_calib.json), along with the segment it was fitted on.

**Caveats:**
- I couldn't confirm whether Metric3D v2 was trained on Waymo.
- Segment B is harder than A: native AbsRel 0.129 vs 0.075. Its per-image scale also varies about ±13% from frame to frame, which will show as flicker and is a problem for the live window.

**Setup notes:**
- `transformers==4.46.3` is pinned (5.x needs torch ≥ 2.6).
- Metric3D needs `mmengine` and `timm`.
- [wlr/_shims/mmcv](../wlr/_shims/mmcv) stands in for the one `mmcv` import Metric3D only uses for environment logging; real mmcv needs a CUDA compiler.
- Metric3D weights come from the torch hub cache that the `CV` project already populated.

## Live camera-only reconstruction (milestone 3)

Each frame goes through:
```
5 camera images ─► depth model (pluggable) ─► sky mask + edge filter + 70 m cut ─► surfels (gaussians_from_depth)
             └─► moving-object mask ─► rolling window (10 frames, 60 m radius) ─► gsplat render (chase cam / viewer)
```

| Source (`make_source`) | Type | |
|---|---|---|
| `metric3d-vit-s-fast` | Camera-only, default | |
| `da3-metric` | Camera-only | Depth Anything 3 metric, optional install ([below](#depth-anything-3-after-milestone-6)) |
| `dav2-small` | Camera-only | |
| `metric3d-vit-s` | Camera-only | Native resolution, slower |
| `lidar` | Reference | Not camera-only |

All sources share the surfel builder, window and renderer ([wlr/recon.py](../wlr/recon.py)).

```bash
python scripts/render_recon.py                                   # lidar | dav2-small | metric3d side by side
python scripts/render_recon.py --segment data/10017090168044687777_6380_000_6400_000
python -m wlr.viewer                                             # Reconstruction panel -> Depth source
```

**In the viewer,** the window is rendered on the server with gsplat from each browser's own camera. It is sent as the scene background *with depth*, so frusta and boxes occlude correctly, and orbiting while paused re-renders. A client render takes about 17 ms at 960 px wide.

**Timing per frame (RTX 3060, WSL2),** with every frame processed:

Segment A (`10526338824408452410`):

| source | camera-only | depth ms | build ms | render ms | total ms | live Hz | Gaussians in window |
|---|---|---|---|---|---|---|---|
| lidar | no | 37 | 16 | 8.5 | 62 | 16.2 | 1.05 M |
| dav2-small | yes | 150 | 20 | 8.9 | 178 | 5.6 | 1.33 M |
| metric3d-vit-s-fast | yes | 311 | 19 | 9.0 | 340 | 2.9 | 1.39 M |

Held-out segment B (`10017090168044687777`):

| source | camera-only | depth ms | build ms | render ms | total ms | live Hz | Gaussians in window |
|---|---|---|---|---|---|---|---|
| lidar | no | 38 | 15 | 11.3 | 63 | 15.8 | 1.06 M |
| dav2-small | yes | 149 | 18 | 12.3 | 179 | 5.6 | 1.51 M |
| metric3d-vit-s-fast | yes | 310 | 18 | 11.8 | 340 | 2.9 | 1.52 M |

"depth ms" includes the sky mask (~30 ms).

**What fixed the first camera-only renders:**

- **Sky mask** ([wlr/sky.py](../wlr/sky.py)): SegFormer-B0 trained on ADE20K, all 5 cameras in one batch at 256×448, about 30 ms. Depth Anything V2 puts the sky at 24–64 m, *closer* than real distant structure (34–76 m), so no depth cutoff can remove it.
- **Edge filter** (`edge_mask`): drops pixels whose 5×5 neighbourhood spans a depth ratio above 1.2. These are the soft depth ramps networks predict across object outlines, and they rendered as spray along camera rays around trees. Sloping ground stays under the threshold out to ~100 m at f ≈ 1030 px.
- **Pixel-centre fix:** `gaussians_from_depth` used to place stride-subsampled samples half a stride off, up to 1.5 px at stride 4.

**Persistent map (default):** frames that leave the 30-frame window are merged into a map instead of being dropped, the same idea as the viewer's lidar trail. The area behind and beside the car, which the forward-facing cameras never see live, stays filled with what they saw earlier. The map is carved like the window: when the cameras see a surface again, its old copy is removed. A seek keeps the map, because the static world is still valid. `Reconstructor(persist=False, radius=60)` restores the old rolling window.

Over segment A with `metric3d-vit-s-fast`, the map grows to 2.9 M Gaussians (4.2 M with the window) by the last frame. Build time rises from 70 to 101 ms per frame, a 960×540 render stays at ~7 ms, and peak VRAM is 1.7 GB. Carving removes ~110 k stale copies per frame.

Known artefact: thin sky-coloured slivers at kerb and roof edges now persist until the area is seen again, where the old window dropped them after 30 frames.

**Things that didn't work:**

- **Padding the side cameras** to the front size so Depth Anything V2 runs one batch saved ~25 ms but nearly doubled their AbsRel (0.19 → 0.34).
- **Upsampling all 150 SegFormer classes** to full resolution cost ~80 ms. Deciding sky at low resolution first fixed it.

**Limitations:**

- **Moving objects** are masked out of the window using **Waymo's ground-truth boxes**, a stand-in for a detector. It can be turned off with `--no-dynamic-mask` or in the viewer.
- **Trees fan out and some façades lean,** worse on segment B. Each frame's depth of the same object differs a little, and the 10-frame window keeps every copy. Fixing it needs consistency checks or fusion across frames, not better single-frame depth.
- **Overcast sky** on segment B is sometimes missed by the sky mask, leaving white sheets with dav2-small.
- **Earlier renders kept for comparison:** `out/recon_*_105263_*_v1.*` were made before the faster sky mask; they look the same. The very first render, before the sky and edge fixes, was overwritten.

## Multi-view stereo, MVS (milestone 4)

[wlr/stereo.py](../wlr/stereo.py) `MotionStereo` is a classical, deterministic camera-only depth source. Each camera is matched against its own previous frames, using the vehicle poses for the baseline. It is selected as source `mvs` in the viewer, `render_recon` and `record_trial`. It is multi-view stereo (MVS): one camera matched against its own two earlier frames (also called motion stereo), not a simultaneous two-camera rig. The code and older trial folders still say "stereo" (`wlr/stereo.py`, `out/trials/*/stereo/`).

**How it works:**
- **Earlier frames:** up to 2 previous frames of the same camera whose centre moved 0.3–2.0 m. When the car stops there's no baseline, so no depth.
- **Matching:** a plane sweep over 128 depths, uniform in inverse depth from 1.5 to 80 m, at 1/4 resolution. The cost is 1 − ZNCC over 9×9 windows.
- **Semi-global matching (SGM, default):** the cost volume is aggregated along 4 paths (left↔right, up↔down) with penalties P1 = 0.2 for a one-plane step and P2 = 2.0 for a larger jump. Textureless pixels get a flat cost, so they vote for nothing and the paths carry depth in from textured neighbours. All five cameras run through one batched scan, replayed as a CUDA graph with no per-path data reshuffling: ~40 ms for 5 cameras.
- **Picking a depth:** winner-take-all on the aggregated cost, then a parabola fit between neighbouring depths.
- **Rejected pixels:** ambiguous matches; too little parallax (the front camera's centre, where motion is along the optical axis); sky; small isolated speckles. Textured pixels must also match well on their own (raw cost ≤ 0.55) and agree between the two earlier frames (within 2 depths). `sgm=False` gives the old local matcher, which also rejects textureless patches.
- **Hole filling (default):** rejected pixels lying between measured ones on the same surface get inverse depth interpolated from the nearest measured pixel on each side, along rows, then columns, then rows (`wlr.densify.fill_holes`, gaps up to 16 px). Inverse depth is linear on a plane, so filled pixels lie on the surface. "Same surface" is slope-aware: the far side must land within 10% of the near side extended along its local gradient, so sloped road and walls fill while depth edges don't. Sky, image borders and depth edges are never bridged. `MotionStereo.filled` marks the interpolated pixels; the anchored source uses measured depth only (`fill_gap=0`).

**Rolling shutter.** Waymo's cameras read out *columns* over 44 ms: right to left on segment A, left to right on B. For the side cameras that is along the direction of travel, so at 6 m/s the camera centre moves ~0.26 m across one image, against a ~0.6 m baseline. Without correction, the left and right side cameras had opposite depth biases (−3.5% / +2.6%).

[extract/extract_timing.py](../extract/extract_timing.py) writes each image's trigger, shutter and readout times to `data/<segment>/image_timing.npz`. `SegmentDataset` attaches each image's velocity and readout timing to its `CamView` (`rs_velocity`, `rs_dt0`, `rs_dt1`). The sweep turns them into a camera-centre offset per column, for both the current and earlier frames.

Median AbsRel improvements from the correction:

| Camera | A | B |
|---|---|---|
| SIDE_LEFT | 0.052 → 0.034 | 0.056 → 0.030 |
| SIDE_RIGHT | 0.036 → 0.020 | |
| FRONT_LEFT | | 0.036 → 0.026 |

**Speed:** `torch.compile` fuses the memory-bound cost-volume passes, taking 500 → 205 ms for 5 cameras. With the sky mask it's ~235 ms, against ~300 ms for Metric3D.

**Evaluated against lidar** (`python scripts/eval_stereo.py`, 20 frames per segment, each after 4 warm-up frames). Errors are AbsRel (median / mean):

| segment | camera | coverage | stereo AbsRel (median / mean) | stereo d1 | metric3d AbsRel same px (median / mean) | metric3d d1 same px | metric3d AbsRel all px (median) |
|---|---|---|---|---|---|---|---|
| 105263 | FRONT | 48.2% | 0.047 / 0.097 | 0.891 | 0.056 / 0.089 | 0.895 | 0.053 |
| 105263 | FRONT_LEFT | 42.0% | 0.030 / 0.073 | 0.928 | 0.051 / 0.078 | 0.934 | 0.053 |
| 105263 | FRONT_RIGHT | 42.4% | 0.025 / 0.084 | 0.922 | 0.051 / 0.079 | 0.939 | 0.050 |
| 105263 | SIDE_LEFT | 27.9% | 0.027 / 0.111 | 0.884 | 0.042 / 0.074 | 0.933 | 0.050 |
| 105263 | SIDE_RIGHT | 34.9% | 0.020 / 0.090 | 0.923 | 0.063 / 0.093 | 0.919 | 0.069 |
| 105263 | stereo time | 235 ms / frame (5 cams, incl. sky mask) | | | | | |
| 100170 | FRONT | 26.7% | 0.048 / 0.106 | 0.864 | 0.102 / 0.145 | 0.817 | 0.093 |
| 100170 | FRONT_LEFT | 22.8% | 0.027 / 0.112 | 0.909 | 0.068 / 0.091 | 0.921 | 0.074 |
| 100170 | FRONT_RIGHT | 36.2% | 0.021 / 0.067 | 0.930 | 0.064 / 0.104 | 0.903 | 0.071 |
| 100170 | SIDE_LEFT | 24.8% | 0.031 / 0.103 | 0.910 | 0.078 / 0.160 | 0.796 | 0.092 |
| 100170 | SIDE_RIGHT | 31.5% | 0.023 / 0.088 | 0.917 | 0.092 / 0.129 | 0.845 | 0.101 |
| 100170 | stereo time | 235 ms / frame (5 cams, incl. sky mask) | | | | | |

**Findings:**
- **Accuracy:** where stereo returns depth, its median error is 2–4× lower than Metric3D on the same pixels. On segment B's side cameras, the share within 25% of lidar is 0.91–0.92, against 0.80–0.85 for Metric3D.
- **Coverage:** 23–48% of lidar pixels. Textureless road and walls, the front camera's centre, raindrops on segment B's lenses, and a stopped car all leave holes. Metric3D covers everything.
- **Remaining outliers (7–11%):** about half are at object edges in the lidar, where the lidar itself is unreliable. Moving objects cause almost none.
- **Next step:** stereo is accurate but sparse, and Metric3D is dense but its scale drifts per camera. [Stereo-anchored Metric3D](#stereo-anchored-metric3d-milestone-5-step-1) combines the two.
- **Depth maps:** `out/stereo_depth_<seg>.jpg`.
- **Why pixels are rejected:** `python scripts/stereo_coverage.py` → `out/stereo_coverage.md` (share of pixels per failed test, per camera) and `out/stereo_reasons_<seg>.jpg` (image, rejection reason, depth).

**Threshold sweep** (`python scripts/eval_stereo.py --segments A --no-mono --set max_cost=0.55`, one change per run; segment A, 20 frames; coverage = share of lidar pixels with stereo depth, outliers = error > 25%):

| change | coverage | median AbsRel | outliers |
|---|---|---|---|
| old defaults (max_cost 0.35) | 47.2% | 0.029 | 8.8% |
| min_texture 0.01 → 0 (texture test off) | 48.1% | 0.030 | 9.1% |
| **max_cost 0.35 → 0.55 (new default)** | **50.9%** | **0.030** | **9.2%** |
| uniqueness 0.9 → 1.0 (test off) | 48.3% | 0.030 | 9.7% |
| consistency 2 → 4 planes | 47.8% | 0.030 | 9.1% |
| speckle filter off | 50.4% | 0.031 | 12.1% |
| all loosened (texture 0.005, cost 0.45, uniqueness 0.95, consistency 3) | 52.1% | 0.031 | 10.1% |
| 2× resolution (1/2 full res) | 32.5% | 0.027 | 9.6% (727 ms) |

**Why local stereo was patchy:** the thresholds aren't the limit. With every test loosened, coverage rises only ~5 points. Each pixel is matched on its own 9×9 window (winner-take-all, no smoothness between neighbours), so a window with no detail has no right answer to find: plain road, blank walls, wet tarmac, moving foliage. Higher resolution makes it worse (32% vs 47%), because a fixed window then covers less detail. Filling those regions needs a method that propagates depth from textured neighbours, such as semi-global matching (what OpenCV's SGBM does) or the anchored source's correction field.

**Semi-global matching** (same evaluation; `sgm=True` is now the default):

| config | coverage | median AbsRel | outliers | stereo ms / frame |
|---|---|---|---|---|
| local matching (max_cost 0.55) | 50.9% | 0.030 | 9.2% | 233 |
| SGM P1 0.02, P2 0.3 | 66.3% | 0.030 | 9.4% | |
| SGM P1 0.05, P2 0.5 | 66.8% | 0.030 | 9.1% | |
| SGM P1 0.1, P2 1.0 | 67.1% | 0.030 | 8.8% | |
| **SGM P1 0.2, P2 2.0 (default)** | **67.2%** | **0.030** | **8.5%** | **280** |

Coverage of lidar pixels rises 51% → 67% at the same accuracy, and outliers drop. Over all pixels (`scripts/stereo_coverage.py`, segment A), valid depth goes 41% → 57%, "textureless" rejections 12% → 0%, and Gaussians per frame 72k → 107k. What remains is mostly sky (14%), the stop at the start of the segment (no baseline, 9%), and textured pixels where the two earlier frames disagree (7%: tree edges, kerbs). In the chase trial (`out/trials/2026-12-08_0155_sgm`, segment A) stereo now fills road, lawns and sidewalks and runs at 2.6 Hz end to end (285 ms depth). SGM costs +47 ms per frame after batching all cameras into one CUDA-graph scan (it was +165 ms camera by camera, and most of that was rearranging data, not the scan).

**Hole filling** (same evaluation, on top of SGM):

| fill | coverage | median AbsRel | outliers |
|---|---|---|---|
| none | 67.2% | 0.030 | 8.5% |
| 8 px gaps | 72.7% | 0.030 | 8.8% |
| **16 px gaps, 10% (default)** | **76.0%** | **0.030** | **9.0%** |
| 32 px gaps | 78.6% | 0.031 | 9.3% |
| 16 px, 5% | 74.2% | 0.030 | 8.8% |
| 16 px, 20% | 77.4% | 0.031 | 9.3% |

By difference from the no-fill run, ~13% of the newly filled pixels are outliers (the measured ones: 8.5%). Batched over all cameras it costs ~9 ms per frame: MVS runs at 2.6 Hz end to end (`out/trials/2026-12-08_0212_mvs-fill`).

**The remaining pale-blue specks are holes, not sky.** Rendering the same frame with a magenta background turns every one of them magenta (`out/background_check_105263.jpg`), for MVS and for Metric3D alike: they are places where the map has no Gaussians and the light-blue render background shows through, mostly kerb lines, shadow edges, lawns and the gaps between trees.

**Rejected tuning** (`scripts/eval_stereo.py` variants):
- fp16 cost volumes: no faster, and lost coverage.
- 96 depths: +outliers.
- 1 earlier frame instead of 2: 2× faster, but more outliers on B.
- 5×5 or 7×7 windows: less coverage and more outliers than 9×9.

## Stereo-anchored Metric3D (milestone 5, step 1)

[wlr/anchor.py](../wlr/anchor.py) `AnchoredSource` (source `anchored`) runs Metric3D and motion stereo on every frame and uses stereo to correct Metric3D. Per camera:
1. **Scale this frame:** median of log(stereo / Metric3D) over pixels where both have depth (2–60 m). It needs at least 300 such pixels; otherwise the previous estimate stands (for example, when the car stops and stereo has no baseline).
2. **Smoothing:** a running estimate in log space (EMA weight 0.3), clamped to 0.7–1.4, so one bad frame can't jerk the scale. It resets on a seek.
3. **Correction field:** the leftover per-pixel residual log(stereo / scaled Metric3D), outliers beyond ±30% dropped, is averaged with a Gaussian (σ = 8 stereo pixels) by normalised convolution. It fades back to 1 where stereo is sparse. Metric3D is multiplied by it, so stereo bends Metric3D's shape towards the measured geometry while Metric3D keeps its smoothness.

Lidar is not used. The output keeps Metric3D's grid, stride and sky mask, so it's dense like Metric3D. The viewer's reconstruction panel shows the per-camera scales live.

**Evaluated against lidar** (`python scripts/eval_anchor.py` → `out/anchor_eval.md`). One sequential pass per segment, scored on 38 frames. *Oracle* rescales each image by its own lidar median: the best any single scale per image can do.

| | A: AbsRel median / mean | A: overlap disagreement | B: AbsRel median / mean | B: overlap disagreement |
|---|---|---|---|---|
| Metric3D as predicted | 0.054 / 0.087 | 0.065 | 0.087 / 0.133 | 0.115 |
| scale only | 0.046 / 0.080 | 0.054 | 0.067 / 0.104 | 0.090 |
| scale + stereo pixels pasted in (rejected) | 0.037 / 0.075 | 0.044 | 0.056 / 0.098 | 0.085 |
| **scale + correction field, σ 8 (default)** | **0.030 / 0.065** | **0.032** | **0.044 / 0.085** | **0.061** |
| oracle lidar scale | 0.041 / 0.076 | 0.051 | 0.047 / 0.085 | 0.080 |

Overlap disagreement is the median relative depth difference where neighbouring cameras see the same surface (`check_alignment.mono_stats`), i.e. the doubled surfaces in the map. σ 4 and 16 score within 0.001–0.007 of σ 8.

**Findings:**
- **Error:** down 44% on A and 49% on B, better than the lidar-oracle scale on both: the field corrects shape, not just scale.
- **Seams:** down 51% on A and 47% on B.
- **Why not paste stereo pixels in:** stereo's per-pixel noise tilts each surfel (normals come from neighbouring depths), which renders as pockmarks, and the steps between stereo and Metric3D pixels trip the depth-edge filter (+0.6–0.9 points of pixels removed). The field adds no edge loss.
- **Scale drift is real:** the lidar truth itself swings 0.65–1.18 frame to frame on B's side cameras. Per-frame and EMA 0.3 score about the same; the EMA guards against single-frame stereo failures.
- **Picture:** `python scripts/anchor_seams.py` → `out/anchor_seams_<seg>.jpg`, one frame from above, tinted by camera, Metric3D vs anchored.
- **Cost:** stereo and Metric3D run one after the other: 537 ms depth, **1.5 Hz** end to end on segment B, against 2.3 Hz for Metric3D alone (`out/trials/2026-12-04_0017_anchored-field`). Stereo here skips its own sky mask (Metric3D's already removes the sky; saves ~25 ms).
- **Visibility in chase videos:** a 5–15% depth correction moves surfaces 0.5–2 m. That is clear from above (`anchor_seams`) but modest from the chase camera: trees and parked cars hold together better, while the most visible camera-only artefacts, pale sky-coloured streaks on foliage and walls, are a separate problem that anchoring doesn't touch.

## Offline per-scene 3DGS (milestone 5, step 2)

[wlr/splat.py](../wlr/splat.py) trains a 3D Gaussian Splatting model of a whole segment with gsplat, as the quality reference the live path is measured against. It is **camera-only** like the live path:

- **Initial points and depth prior** come from the live `anchored` source (one sequential pass, cached in `out/splat/<tag>/prior.pt`): every training frame's depth, unprojected, voxel-thinned to 800 k points, sized from the pixel footprint. A log-depth L1 against the same depth (weight 0.1 → 0.01) keeps forward-driving footage from collapsing into view-dependent billboards.
- **Densification:** gsplat's MCMC strategy, capped at 2 M Gaussians (fits the 12 GB card at 4.5 GB). SH degree 3.
- **Not in the photometric loss:** sky (SegFormer mask; rendered opacity there is pushed to 0) and moving objects (projected 3D boxes of labelled objects faster than 0.5 m/s, the same stand-in for a detector as the live `moving_mask`).
- **Per-camera colour:** a learned 3×4 transform per camera, not per image, so it applies unchanged to held-out frames.
- **Rolling shutter** (`--rs`): gsplat's 3DGUT projection with the pose at the first and last column read of each image (wlr.dataset's readout model). The direction convention was checked on a synthetic scene (`tests/test_splat.py` pins the pose order).
- **Held out:** every 10th frame (offset 5), 20 frames × 5 cameras, never trained on.

```bash
python scripts/train_splat.py --name base          # ~45 min, RTX 3060
python scripts/train_splat.py --name rs --rs       # ~55 min
# -> out/splat/<tag>/<name>/{model.pt, train.log, test.json, test_views.jpg}
python scripts/render_recon.py --sources 3dgs-rs anchored   # chase video of the trained model
```

Two things that went wrong first:
- **MCMC noise in metres:** gsplat's position noise is `lr_means × noise_lr × covariance`. With the learning rate scaled by the 70 m scene and the covariance in m², the default noise grows with scale³ and shook the model apart (loss rising after 1 k iterations). `noise_lr` is now divided by scale².
- **Leaning on the background:** trained over black, ~10% of static pixels stayed partly transparent and the model darkened their colour to match: 26.4 dB over black but 22.0 dB over grey, with halos along the sky line. Each step now composites over a random colour, so opacity has to be real: 27.2 dB over grey.

| segment A, held-out views | PSNR dB | SSIM | depth AbsRel median | train | render / view |
|---|---|---|---|---|---|
| `base` (global shutter) | 27.22 | 0.797 | 0.036 | 45 min | 10 ms |
| **`rs` (rolling-shutter projection)** | **28.12** | **0.821** | **0.034** | 55 min | 23 ms |

Rolling-shutter projection gains 0.9 dB, on every camera (+0.6 to +1.3 dB); the side cameras move ~0.26 m during a readout.

## Evaluation (milestone 6)

`python scripts/eval_final.py` scores every method the same way on segment A's held-out frames → `out/final_eval_105263.md`, `out/final_views_105263.jpg`.

- **Live sources** step through every other frame as they would live (raw colour, no cosmetic levels). At a held-out frame their map, built **only from earlier frames**, is rendered into that frame's five cameras: next-frame view synthesis.
- **3DGS** renders the same cameras. It is offline: it has seen the frames on both sides.
- **PSNR / SSIM** on static non-sky pixels (moving-object boxes and the sky mask excluded); pixels a map leaves empty show the grey background and count against it.
- **Depth:** rendered depth vs the lidar returns in the image (1–80 m) where the render is opaque.
- **Speed:** live = depth + build per frame (render adds ~10 ms at 1280×720); 3DGS = training time and render per view.

| method | PSNR dB | SSIM | depth AbsRel median / mean | d1 | speed |
|---|---|---|---|---|---|
| **3DGS `rs`** (offline, camera-only) | **28.12** | **0.821** | 0.034 / 0.083 | 0.928 | 55 min training, 23 ms / view |
| 3DGS `base` (offline, camera-only) | 27.22 | 0.797 | 0.036 / 0.087 | 0.924 | 45 min training, 10 ms / view |
| **anchored Metric3D** (live) | **23.36** | 0.657 | 0.037 / 0.075 | 0.918 | 640 ms / frame (1.6 Hz) |
| Metric3D fast (live) | 23.09 | 0.651 | 0.056 / 0.093 | 0.898 | 381 ms (2.6 Hz) |
| MVS (live) | 22.56 | 0.642 | 0.039 / 0.094 | 0.887 | 347 ms (2.9 Hz) |
| DAv2-small (live) | 21.98 | 0.629 | 0.126 / 0.208 | 0.696 | 223 ms (4.5 Hz) |
| lidar (live, reference, not camera-only) | 20.05 | 0.602 | **0.010 / 0.032** | **0.966** | 115 ms (8.7 Hz) |

**Findings:**
- **Offline vs live:** the per-scene 3DGS is ~4.8 dB above the best live source. Its depth is about as good as `anchored` (0.034 vs 0.037 median), so the gap is appearance: the live surfels carry one frame's colour each and can't model view-dependent effects or sub-pixel detail, while the optimised model fits every view jointly.
- **Anchoring pays off in the map, not just per frame:** `anchored` has the best live depth (0.037, vs 0.056 for Metric3D) and the best live PSNR. MVS's depth is as accurate where it has it, but its holes lower its PSNR.
- **Lidar has the best geometry and the worst PSNR:** the top lidar beam points only a few degrees above horizontal, so its returns cover the lower part of each image and nearby trees, roofs and the upper image stay empty. Accurate geometry alone doesn't make good views.
- **Depth model choice matters most for geometry:** DAv2 is 3.4× worse than anchored on depth but only 1.4 dB lower on PSNR: a next-frame view is forgiving of depth error, a map seen from the chase camera is not.
- **But not from the chase camera** (`out/trials/2026-12-08_0622_final-3dgs`): the 3DGS is fitted to the five camera views, and the chase camera sits above and behind them. The cameras see the road at grazing angles, so its Gaussians stretch along the viewing rays and look streaky from above, and space behind the start of the drive, which no camera saw, holds large dark Gaussians. The live surfels are flattened onto the measured surface (plane correction) and hold up better from above. A held-out *camera* view rewards the 3DGS; a view far from every camera doesn't. Its per-camera colour transforms are baked into the SH coefficients for virtual views (`SplatModel.gaussians`); without that the chase view was washed out.
- **Speed:** every camera-only live source runs at 1.6–4.5 Hz end to end on the RTX 3060; the 3DGS needs ~1 h per 20 s segment and renders at 40–100 views/s once trained.

## Depth Anything 3 (after milestone 6)

[wlr/da3.py](../wlr/da3.py) adds Depth Anything 3 (ByteDance Seed, Nov 2025) as two sources: `da3-metric` (DA3METRIC-LARGE through the usual `MonoSource`) and `anchored-da3` (the same, scaled and corrected by MVS like `anchored`). It is an optional install (see the module docstring: `pip install --no-deps` from a clone plus five small packages; the upstream package pulls xformers/open3d/moviepy otherwise). Our own pre-processing replaces the upstream one, which centre-crops a mixed-size batch to the smallest image and cut the front cameras' top and bottom off.

**Per-frame depth vs lidar** (`python scripts/bench_da3.py` → `out/da3_bench.md`, segment A, every 10th frame):

| source | AbsRel median / mean | d1 | scale ± frame-to-frame drift | ms / frame |
|---|---|---|---|---|
| Metric3D fast (live default) | 0.054 / 0.086 | 0.921 | 0.998 ± 0.040 | 297 |
| **DA3 metric** (no calibration) | **0.048** / 0.090 | **0.938** | 1.013 ± **0.028** | 308 |
| anchored (Metric3D + MVS) | 0.030 / 0.065 | 0.938 | 0.991 ± 0.019 | 552 |
| **anchored DA3** | **0.029** / 0.071 | **0.947** | 0.993 ± **0.017** | 561 |
| DA3-LARGE-1.1, posed (rejected) | 0.068 / 0.188 | 0.781 | 0.992 ± 0.260 | 1727 |
| DA3-BASE, posed (rejected) | 0.103 / 0.223 | 0.702 | 0.993 ± 0.285 | 717 |
| DA3-SMALL, posed (rejected) | 0.244 / 0.333 | 0.490 | 1.149 ± 0.376 | 341 |

**Held-out views** (`eval_final.py`, as in milestone 6):

| source | PSNR dB | depth AbsRel median | d1 |
|---|---|---|---|
| Metric3D fast | 23.09 | 0.056 | 0.898 |
| DA3 metric | 22.73 | **0.045** | **0.937** |
| anchored | 23.36 | 0.037 | 0.918 |
| anchored DA3 | 22.89 | 0.037 | **0.944** |
| anchored, 120 m range | 23.50 | 0.037 | 0.918 |
| anchored DA3, 120 m range | 23.38 | 0.037 | 0.944 |

**Findings:**
- **Better monocular depth out of the box:** DA3 metric beats Metric3D fast on median error (−11%), d1 and scale drift (−30%) at the same speed, with no per-resolution calibration. Its mean error is slightly higher (more large outliers), and it is worse on the FRONT camera (0.064 vs 0.052) while better on the four others.
- **Anchoring levels the field:** with the MVS correction field both land at ~0.03 median AbsRel. Stereo fixes most of what separates the monocular models, so the anchored default doesn't need DA3; DA3 is the better choice wherever stereo is unavailable (car stopped, no baseline).
- **The PSNR dip is the 70 m range cut, not worse geometry:** on three sampled frames DA3 places 0.4–3.2 points more of the FRONT image beyond 70 m (the far end of the street), which the live map drops and the evaluation counts as grey background. With a 120 m cut anchored DA3 gains 0.5 dB (Metric3D 0.1 dB) and the two are within 0.12 dB.
- **Posed multi-view DA3 isn't viable live:** fed the current frame plus two earlier ones with our poses, the any-view models' depth is consistent across views but its scale only comes from aligning their predicted poses to ours, which swings 26–38% frame to frame on a forward-driving car. Depth in the normalised input-pose units isn't metric either. LARGE-1.1 also takes 1.7 s per frame.
- **Visible in the chase view** (`out/trials/2026-12-08_1532_da3`): unanchored Metric3D fast leaves long pale streaks along lawn and kerb edges (stretched depth-edge surfels); DA3 metric's edges are cleaner. Anchored and anchored DA3 look alike, as the numbers say. Speed is the same: 2.5 Hz unanchored, 1.5 Hz anchored, end to end.

## Recording trials

```bash
python scripts/record_trial.py --name my-change            # segment A, chase view
python scripts/record_trial.py --name quick --segments A --frames 0:60
python scripts/record_trial.py --name views --views chase "low chase"
```

This writes `out/trials/<date>_<time>_<name>/` with these subfolders:

| Folder | Contents |
|---|---|
| `compare/` | Side-by-side video of all sources, plus a contact sheet |
| `lidar/`, `mvs/`, `anchored/`, `dav2-small/`, `metric3d-vit-s-fast/`, `3dgs-<name>/` | Individual videos (`--sources 3dgs-rs ...` adds a trained 3DGS) |
| `timing/` | Timing tables |

The folder also gets `trial.md` (commit, settings, encoder, timings, file list) and `run.log`.

Each source is rendered once at 1280×720 for its own video. The comparison tiles are area-downsampled from those frames to 640×360. Videos are H.264 (CRF 17 individual, 20 compare) when `imageio-ffmpeg` is installed; otherwise they fall back to OpenCV's lower-quality `mp4v`:

```bash
pip install imageio-ffmpeg     # recommended for trial videos
```

## Ego vehicle model

[wlr/ego.py](../wlr/ego.py) builds a procedural Waymo-style Jaguar I-PACE in code, using reference renders for its shapes and colours. The 2019 dataset was recorded with Chrysler Pacificas, so this is a stand-in for the look, not the recording vehicle.

- **Body:** lofted cross-sections, about 4.65 m long with a 2.99 m wheelbase, a fastback roof and closed wheel wells.
- **Details:** dark glasshouse, white C-pillar, door stripe, grille, lights, spoked wheels that roll with distance driven, and mirrors.
- **Sensors:** roof platform with the lidar dome over the dataset's camera mounts (z ≈ 2.1 m), plus perimeter pods.
- **Viewer:** shown as meshes under one moving frame; *Layers → Ego vehicle model*. The old box is *Ego bounding box*.
- **Videos:** turned into ~430 k flat surfels with car-relative shading baked into their colours, rendered by gsplat together with the scene so occlusion is correct. Costs ~7 ms per frame to move into place.
- **Your own model:** `--ego-model file.glb` (also gltf/obj/ply/stl/off) in the viewer, `render_recon` and `render_chase`. The file is scaled to the same footprint. `--no-ego` hides the car.

**Viewer sync:** each update runs the reconstruction step first. Then the car, frusta, boxes and follow camera move in one batch, and the background is rendered from the new camera. Before this, the car ran ahead of a stale reconstruction for the whole depth+build step.

## Notes from the Waymo tooling

- The camera-only tutorial ([tutorial_camera_only.ipynb](../../tutorial_camera_only.ipynb)) is about **3D detection**: camera-synced boxes, projected 2D boxes and LET-mAP metrics. It has no depth, reconstruction or rendering code.
- What we reuse:
  - frame parsing (`dataset_pb2.Frame`)
  - `frame_utils.convert_range_image_to_point_cloud` for lidar points and their camera projections
  - the box labels
- **Packaging bug:** `frame_utils.parse_range_image_and_camera_projection` crashes with protobuf 4.25 (`expected bytes, bytearray found`). The extractor uses its own zlib-based replacement.
- **Calibration check** on segment `10526338824408452410`, frame 0, at full resolution:
  - Far points (>40 m): our pinhole + distortion model matches Waymo's projection within **1.6–2.9 px**.
  - Close range: errors up to ~20 px. This is rolling shutter, and it's largest on the side cameras, which see sideways motion.
  - Effect on reconstruction: side-camera points would be misplaced by ~0.2–0.3 m. MVS gives each image column its own camera centre, and the 3DGS uses gsplat's rolling-shutter projection (+0.9 dB).
- **Player busy-spin (fixed):** at the end of a non-looping segment the prefetch thread used to spin without waiting, starving the render loop. Real-time runs took 23 s for a 20 s segment until this was fixed.
- **gsplat 1.5.3 bug:** `rasterization(..., backgrounds=...)` fails a shape assertion in its default packed mode. `wlr.render.render` composites the background from the returned alpha instead.

## Tests

```bash
python -m pytest tests
```
