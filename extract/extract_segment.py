"""Convert a Waymo v1 perception tfrecord into a plain folder the torch side can read.

Runs in /home/saleh/projects/.venv-waymo (Python 3.10 + TensorFlow + waymo-open-dataset).
Everything downstream (wlr/*) only reads the output folder, so TF is touched exactly once.

Output layout (data/<segment>/):
  images/{frame:03d}_{CAM}.jpg   original JPEG bytes, distorted, not re-encoded
  calib.json                     per camera: K, distortion, T_cam_to_vehicle (OpenCV axes), size
  poses.npz                      T_vehicle_to_world per frame (anchored so frame 0 = identity),
                                 per-image vehicle poses, timestamps
  lidar_depth/{frame:03d}.npz    per camera: u, v (distorted px), depth (m along optical axis)
                                 EVAL ONLY - never fed to camera-only reconstruction
  boxes.json                     per frame: labelled objects (lidar box + camera-synced box, speed)

Coordinate conventions:
  Waymo camera frame is x-forward, y-left, z-up. We store OpenCV camera axes
  (x-right, y-down, z-forward), so downstream code can use the standard pinhole model.

Usage:
  .venv-waymo/bin/python extract/extract_segment.py <file.tfrecord> --out data/
"""
import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import zlib

import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2 as wod
from waymo_open_dataset.utils import frame_utils

CAM_NAMES = {v: k for k, v in wod.CameraName.Name.items()}  # int -> "FRONT", ...

# p_waymo_cam = R_WAYMO_FROM_CV @ p_cv_cam
R_WAYMO_FROM_CV = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)


def cv_cam_to_vehicle(extrinsic_waymo: np.ndarray) -> np.ndarray:
    """Waymo cam->vehicle extrinsic (Waymo cam axes) -> cam->vehicle with OpenCV cam axes."""
    fix = np.eye(4)
    fix[:3, :3] = R_WAYMO_FROM_CV
    return extrinsic_waymo @ fix


def parse_range_images(frame):
    """First-return range images + camera projections + top pose.

    Same output as frame_utils.parse_range_image_and_camera_projection, but uses zlib
    directly: the packaged version passes a bytearray into protobuf 4.25, which raises.
    """
    range_images, camera_projections = {}, {}
    top_pose = wod.MatrixFloat()
    for laser in frame.lasers:
        r = laser.ri_return1
        if not r.range_image_compressed:
            continue
        ri = wod.MatrixFloat()
        ri.ParseFromString(zlib.decompress(r.range_image_compressed))
        range_images[laser.name] = [ri]
        cp = wod.MatrixInt32()
        cp.ParseFromString(zlib.decompress(r.camera_projection_compressed))
        camera_projections[laser.name] = [cp]
        if laser.name == wod.LaserName.TOP:
            top_pose.ParseFromString(zlib.decompress(r.range_image_pose_compressed))
    return range_images, camera_projections, top_pose


def box_dict(b) -> list:
    return [b.center_x, b.center_y, b.center_z, b.length, b.width, b.height, b.heading]


def segment_name(path: str) -> str:
    base = os.path.basename(path)
    for prefix in ("individual_files_", "training_", "validation_", "segment-"):
        if base.startswith(prefix):
            base = base[len(prefix):]
    return base.replace("_with_camera_labels.tfrecord", "").replace(".tfrecord", "")


def extract(tfrecord: str, out_root: str, max_frames: int | None = None) -> str:
    seg = segment_name(tfrecord)
    out = os.path.join(out_root, seg)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "lidar_depth"), exist_ok=True)

    calib = None
    T_cv_to_veh = {}
    T0_inv = None
    frame_poses, frame_ts, image_poses, boxes = [], [], {}, []

    ds = tf.data.TFRecordDataset(tfrecord, compression_type="")
    for i, data in enumerate(ds.as_numpy_iterator()):
        if max_frames is not None and i >= max_frames:
            break
        frame = wod.Frame()
        frame.ParseFromString(data)

        if calib is None:
            calib = {"segment": frame.context.name, "cameras": {}}
            for cc in frame.context.camera_calibrations:
                name = CAM_NAMES[cc.name]
                fu, fv, cu, cv, k1, k2, p1, p2, k3 = cc.intrinsic
                T = cv_cam_to_vehicle(np.array(cc.extrinsic.transform).reshape(4, 4))
                T_cv_to_veh[name] = T
                calib["cameras"][name] = {
                    "width": cc.width,
                    "height": cc.height,
                    "K": [[fu, 0, cu], [0, fv, cv], [0, 0, 1]],
                    "dist": [k1, k2, p1, p2, k3],  # OpenCV order
                    "T_cam_to_vehicle": T.tolist(),
                    "rolling_shutter_direction": int(cc.rolling_shutter_direction),
                }

        T_world = np.array(frame.pose.transform).reshape(4, 4)
        if T0_inv is None:
            T0_inv = np.linalg.inv(T_world)
        frame_poses.append(T0_inv @ T_world)
        frame_ts.append(frame.timestamp_micros)

        # Images (original bytes) + the vehicle pose at each image's capture time.
        for img in frame.images:
            name = CAM_NAMES[img.name]
            with open(os.path.join(out, "images", f"{i:03d}_{name}.jpg"), "wb") as f:
                f.write(img.image)
            image_poses.setdefault(name, []).append(
                T0_inv @ np.array(img.pose.transform).reshape(4, 4))

        # Lidar -> sparse per-camera depth (all 5 lidars, first return).
        range_images, camera_projections, range_image_top_pose = parse_range_images(frame)
        points, cp_points = frame_utils.convert_range_image_to_point_cloud(
            frame, range_images, camera_projections, range_image_top_pose)
        points = np.concatenate(points, axis=0)  # [N,3] vehicle frame
        cp = np.concatenate(cp_points, axis=0)  # [N,6] (cam, u, v, cam2, u2, v2)
        depth_out = {}
        for cc_name, T in T_cv_to_veh.items():
            cam_id = wod.CameraName.Name.Value(cc_name)
            T_veh_to_cam = np.linalg.inv(T)
            us, vs, ds_ = [], [], []
            for col in (0, 3):  # a point can project into up to two cameras
                m = cp[:, col] == cam_id
                if not m.any():
                    continue
                p_cam = points[m] @ T_veh_to_cam[:3, :3].T + T_veh_to_cam[:3, 3]
                us.append(cp[m, col + 1])
                vs.append(cp[m, col + 2])
                ds_.append(p_cam[:, 2])
            if us:
                u, v, d = (np.concatenate(a).astype(np.float32) for a in (us, vs, ds_))
                keep = d > 0.5
                depth_out[f"{cc_name}_uvd"] = np.stack([u[keep], v[keep], d[keep]], 1)
        np.savez_compressed(os.path.join(out, "lidar_depth", f"{i:03d}.npz"), **depth_out)
        if i == 0:
            np.savez_compressed(os.path.join(out, "lidar_frame0_check.npz"),
                                points=points.astype(np.float32), cp=cp.astype(np.float32))

        boxes.append([
            {
                "id": lbl.id,
                "type": int(lbl.type),
                "box": box_dict(lbl.box),
                "camera_synced_box": box_dict(lbl.camera_synced_box)
                if lbl.camera_synced_box.ByteSize() else None,
                "speed": [lbl.metadata.speed_x, lbl.metadata.speed_y],
                "num_lidar_points": lbl.num_lidar_points_in_box,
            }
            for lbl in frame.laser_labels
        ])

        if i % 20 == 0:
            print(f"frame {i:3d}  ts={frame.timestamp_micros}  boxes={len(boxes[-1])}", flush=True)

    with open(os.path.join(out, "calib.json"), "w") as f:
        json.dump(calib, f, indent=1)
    with open(os.path.join(out, "boxes.json"), "w") as f:
        json.dump(boxes, f)
    np.savez(
        os.path.join(out, "poses.npz"),
        T_vehicle_to_world=np.stack(frame_poses),
        timestamps_us=np.array(frame_ts, dtype=np.int64),
        **{f"image_pose_{k}": np.stack(v) for k, v in image_poses.items()},
    )
    print(f"wrote {len(frame_poses)} frames to {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tfrecord")
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    extract(a.tfrecord, a.out, a.max_frames)
