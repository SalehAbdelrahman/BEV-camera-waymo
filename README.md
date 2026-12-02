# waymo_live_recon

Live, camera-only 3D reconstruction of a Waymo Open Dataset segment, in the spirit of Tesla FSD v15 "Reality View".

The live path runs per frame:
1. A pretrained monocular metric-depth model estimates depth for each camera image.
2. Each pixel's depth becomes a Gaussian in world space ("pixel-aligned Gaussians").
3. A rolling window keeps the recent Gaussians around the car.
4. gsplat renders them from a chase camera.

Two references sit beside it:
- **Motion stereo** is a classical baseline.
- **Per-scene 3DGS** is the offline quality reference.

Lidar is used **only for evaluation**.

## Status

| Milestone | State |
|---|---|
| 1. Extractor + calibration check | done |
| 2. Segment player + viser viewer | done |
| 3. Live mono-depth → Gaussians | next |
| 4. Motion-stereo baseline | |
| 5. Offline per-scene 3DGS | |
| 6. Evaluation (depth vs lidar, PSNR, Hz) | |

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

Every depth source arrives as per-camera depth images: dense lidar now, monocular depth in milestone 3. [wlr/gaussians.py](wlr/gaussians.py) `gaussians_from_depth` turns them into Gaussians, batched over the 5 cameras on the GPU. Three styles:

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

**Densifying lidar** ([wlr/densify.py](wlr/densify.py)):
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

## Notes from the Waymo tooling

- The camera-only tutorial ([tutorial_camera_only.ipynb](../tutorial_camera_only.ipynb)) is about **3D detection**: camera-synced boxes, projected 2D boxes and LET-mAP metrics. It has no depth, reconstruction or rendering code.
- What we reuse:
  - frame parsing (`dataset_pb2.Frame`)
  - `frame_utils.convert_range_image_to_point_cloud` for lidar points and their camera projections
  - the box labels
- **Packaging bug:** `frame_utils.parse_range_image_and_camera_projection` crashes with protobuf 4.25 (`expected bytes, bytearray found`). The extractor uses its own zlib-based replacement.
- **Calibration check** on segment `10526338824408452410`, frame 0, at full resolution:
  - Far points (>40 m): our pinhole + distortion model matches Waymo's projection within **1.6–2.9 px**.
  - Close range: errors up to ~20 px. This is rolling shutter, and it's largest on the side cameras, which see sideways motion.
  - Effect on reconstruction: side-camera points may be misplaced by ~0.2–0.3 m until per-row pose interpolation is added.
- **Player busy-spin (fixed):** at the end of a non-looping segment the prefetch thread used to spin without waiting, starving the render loop. Real-time runs took 23 s for a 20 s segment until this was fixed.
- **gsplat 1.5.3 bug:** `rasterization(..., backgrounds=...)` fails a shape assertion in its default packed mode. `wlr.render.render` composites the background from the returned alpha instead.

## Tests

```bash
python -m pytest tests
```
