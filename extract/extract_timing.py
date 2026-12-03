"""Per-image exposure timing and velocity, for rolling-shutter correction (run in ../.venv-waymo).

    ../.venv-waymo/bin/python extract/extract_timing.py <segment.tfrecord> --out data

-> data/<segment>/image_timing.npz, per camera name C (arrays over frames):
     C_pose_timestamp      s, time of CameraImage.pose (the image pose already used)
     C_shutter             s, exposure duration
     C_trigger             s, camera_trigger_time
     C_readout_done        s, camera_readout_done_time
     C_velocity            [n,6] CameraImage.velocity (v_x, v_y, v_z m/s; w_x, w_y, w_z rad/s)
   plus rolling_shutter_direction per camera (calibration enum: 4 = RIGHT_TO_LEFT columns).
Images are not decoded, so this is quick.
"""
import argparse
import os

import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2 as wod

CAM_NAMES = {wod.CameraName.FRONT: "FRONT", wod.CameraName.FRONT_LEFT: "FRONT_LEFT",
             wod.CameraName.FRONT_RIGHT: "FRONT_RIGHT", wod.CameraName.SIDE_LEFT: "SIDE_LEFT",
             wod.CameraName.SIDE_RIGHT: "SIDE_RIGHT"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tfrecord")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    seg = os.path.basename(a.tfrecord).split("segment-")[1].split("_with_camera_labels")[0]
    out = os.path.join(a.out, seg)
    assert os.path.isdir(out), f"run extract_segment.py first ({out} missing)"
    rec = {}
    rs_dir = {}
    for i, raw in enumerate(tf.data.TFRecordDataset(a.tfrecord, compression_type="")):
        frame = wod.Frame()
        frame.ParseFromString(bytes(raw.numpy()))
        if i == 0:
            for cc in frame.context.camera_calibrations:
                rs_dir[CAM_NAMES[cc.name]] = int(cc.rolling_shutter_direction)
        for img in frame.images:
            n = CAM_NAMES[img.name]
            v = img.velocity
            r = rec.setdefault(n, {"pose_timestamp": [], "shutter": [], "trigger": [], "readout_done": [],
                                   "velocity": []})
            r["pose_timestamp"].append(img.pose_timestamp)
            r["shutter"].append(img.shutter)
            r["trigger"].append(img.camera_trigger_time)
            r["readout_done"].append(img.camera_readout_done_time)
            r["velocity"].append([v.v_x, v.v_y, v.v_z, v.w_x, v.w_y, v.w_z])
    arrays = {f"{n}_{k}": np.array(v, dtype=np.float64) for n, r in rec.items() for k, v in r.items()}
    arrays.update({f"{n}_rolling_shutter_direction": np.array(d) for n, d in rs_dir.items()})
    np.savez(os.path.join(out, "image_timing.npz"), **arrays)
    for n, r in rec.items():
        ro = np.array(r["readout_done"]) - np.array(r["trigger"]) - np.array(r["shutter"])
        print(f"{n:12s} shutter {np.median(r['shutter']) * 1e3:.2f} ms  trigger->readout_done "
              f"{np.median(np.array(r['readout_done']) - np.array(r['trigger'])) * 1e3:.1f} ms  "
              f"(readout ~{np.median(ro) * 1e3:.1f} ms)  pose_ts - trigger "
              f"{np.median(np.array(r['pose_timestamp']) - np.array(r['trigger'])) * 1e3:+.1f} ms")
    print("wrote", os.path.join(out, "image_timing.npz"))


if __name__ == "__main__":
    main()
