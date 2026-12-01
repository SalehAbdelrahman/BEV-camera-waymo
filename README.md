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
| 2. Segment player + viser viewer | next |
| 3. Live mono-depth → Gaussians | |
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

## Tests

```bash
python -m pytest tests
```
