"""Read a segment folder written by extract/extract_segment.py.

Images are decoded lazily (JPEG DCT downscaling for 1/2, 1/4, 1/8) and undistorted, so the
returned K is a plain pinhole matrix for the returned image size.
"""
import json
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import CAMERAS

_REDUCED = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
            4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


@dataclass
class CamView:
    name: str
    image: np.ndarray            # HxWx3 uint8 RGB, undistorted
    K: np.ndarray                # 3x3 for this image size
    T_cam_to_world: np.ndarray   # 4x4, OpenCV camera axes (vehicle pose at the image pose time)
    # Rolling shutter (None if the segment has no image_timing.npz): the camera centre for image
    # column fraction x in [0,1] is T_cam_to_world[:3,3] + rs_velocity * (rs_dt0 + rs_dt1 * x).
    rs_velocity: np.ndarray | None = None   # [3] world m/s
    rs_dt0: float = 0.0
    rs_dt1: float = 0.0

    def centre_offset(self, x):
        """World offset of the camera centre for column fraction(s) x (rolling shutter)."""
        if self.rs_velocity is None:
            return np.zeros(np.shape(x) + (3,))
        return np.multiply.outer(self.rs_dt0 + self.rs_dt1 * np.asarray(x, float), self.rs_velocity)

    @property
    def hw(self):
        return self.image.shape[:2]


@dataclass
class Frame:
    index: int
    timestamp_us: int
    T_vehicle_to_world: np.ndarray
    cams: dict = field(default_factory=dict)   # name -> CamView
    boxes: list = field(default_factory=list)  # labelled objects (vehicle frame)


class SegmentDataset:
    def __init__(self, root: str, downscale: int = 2, cameras=CAMERAS):
        assert downscale in _REDUCED, "downscale must be 1, 2, 4 or 8"
        self.root = root
        self.ds = downscale
        self.cameras = tuple(cameras)
        with open(os.path.join(root, "calib.json")) as f:
            self.calib = json.load(f)["cameras"]
        poses = np.load(os.path.join(root, "poses.npz"))
        self.T_vehicle_to_world = poses["T_vehicle_to_world"]
        self.timestamps_us = poses["timestamps_us"]
        self.image_poses = {c: poses[f"image_pose_{c}"] for c in self.cameras}
        with open(os.path.join(root, "boxes.json")) as f:
            self.boxes = json.load(f)

        self.K, self.dist, self.T_cam_to_vehicle, self.size, self._maps = {}, {}, {}, {}, {}
        for c in self.cameras:
            cc = self.calib[c]
            K = np.array(cc["K"], dtype=np.float64)
            S = np.diag([1 / downscale, 1 / downscale, 1.0])
            # cv2 reduced decode rounds sizes up
            w, h = -(-cc["width"] // downscale), -(-cc["height"] // downscale)
            Ks = S @ K
            dist = np.array(cc["dist"], dtype=np.float64)
            self.K[c], self.dist[c], self.size[c] = Ks, dist, (w, h)
            self.T_cam_to_vehicle[c] = np.array(cc["T_cam_to_vehicle"], dtype=np.float64)
            self._maps[c] = cv2.initUndistortRectifyMap(Ks, dist, None, Ks, (w, h), cv2.CV_32FC1)
        self._load_timing()

    def _load_timing(self):
        """Rolling-shutter model from image_timing.npz (extract/extract_timing.py), if present.
        Columns are read out over `readout` s: RIGHT_TO_LEFT (segment A) exposes column fraction x
        (0 = left) at trigger + shutter/2 + (1 - x) * readout, LEFT_TO_RIGHT (segment B) at
        trigger + shutter/2 + x * readout. Velocity: backward difference of the image poses
        (live-valid; forward difference for frame 0)."""
        self.rs = None
        path = os.path.join(self.root, "image_timing.npz")
        if not os.path.exists(path):
            return
        t = np.load(path)
        self.rs = {}
        for c in self.cameras:
            direction = int(t[f"{c}_rolling_shutter_direction"])
            assert direction in (2, 4), f"{c}: rolling shutter direction {direction} not modelled"
            ts = t[f"{c}_pose_timestamp"]
            readout = t[f"{c}_readout_done"] - t[f"{c}_trigger"] - t[f"{c}_shutter"]
            start = t[f"{c}_trigger"] + t[f"{c}_shutter"] / 2 - ts                # first column read
            if direction == 4:          # RIGHT_TO_LEFT: x = 1 first, x = 0 last
                dt0, dt1 = start + readout, -readout
            else:                       # LEFT_TO_RIGHT: x = 0 first
                dt0, dt1 = start, readout
            C = self.image_poses[c][:, :3, 3]
            v = np.zeros_like(C)
            v[1:] = (C[1:] - C[:-1]) / np.diff(ts)[:, None]
            v[0] = v[1] if len(v) > 1 else 0
            self.rs[c] = (v, dt0, dt1)

    def __len__(self):
        return len(self.T_vehicle_to_world)

    def image(self, i: int, cam: str) -> np.ndarray:
        path = os.path.join(self.root, "images", f"{i:03d}_{cam}.jpg")
        bgr = cv2.imread(path, _REDUCED[self.ds])
        mx, my = self._maps[cam]
        bgr = cv2.remap(bgr, mx, my, cv2.INTER_LINEAR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def T_cam_to_world(self, i: int, cam: str) -> np.ndarray:
        # Vehicle pose at this camera's capture time (closer than the frame pose).
        return self.image_poses[cam][i] @ self.T_cam_to_vehicle[cam]

    def frame(self, i: int, load_images: bool = True) -> Frame:
        f = Frame(i, int(self.timestamps_us[i]), self.T_vehicle_to_world[i], boxes=self.boxes[i])
        for c in self.cameras:
            img = self.image(i, c) if load_images else None
            cv = CamView(c, img, self.K[c], self.T_cam_to_world(i, c))
            if self.rs is not None:
                v, dt0, dt1 = self.rs[c]
                cv.rs_velocity, cv.rs_dt0, cv.rs_dt1 = v[i], float(dt0[i]), float(dt1[i])
            f.cams[c] = cv
        return f

    def lidar_depth(self, i: int, cam: str):
        """Sparse lidar depth for evaluation: (uv [N,2] undistorted at this scale, depth [N])."""
        if getattr(self, "_lidar_cache", (None,))[0] != i:
            with np.load(os.path.join(self.root, "lidar_depth", f"{i:03d}.npz")) as z:
                self._lidar_cache = (i, {k: z[k] for k in z.files})
        d = self._lidar_cache[1]
        key = f"{cam}_uvd"
        if key not in d:
            return np.zeros((0, 2)), np.zeros(0)
        uvd = d[key].astype(np.float64)
        cc = self.calib[cam]
        K = np.array(cc["K"])
        uv = cv2.undistortPoints(uvd[:, None, :2], K, self.dist[cam], P=K)[:, 0] / self.ds
        w, h = self.size[cam]
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return uv[ok], uvd[ok, 2]

    def lidar_world(self, f: Frame, max_points: int | None = None, seed: int = 0):
        """Lidar points seen by the cameras, in world frame, coloured from the images.
        Debug/eval only. Returns (pts [N,3], rgb [N,3] uint8)."""
        pts, rgb = [], []
        for c, cv in f.cams.items():
            uv, d = self.lidar_depth(f.index, c)
            if not len(d):
                continue
            K = cv.K
            x = (uv[:, 0] - K[0, 2]) / K[0, 0] * d
            y = (uv[:, 1] - K[1, 2]) / K[1, 1] * d
            p = np.stack([x, y, d], -1)
            T = cv.T_cam_to_world
            pts.append(p @ T[:3, :3].T + T[:3, 3])
            if cv.image is not None:
                rgb.append(cv.image[uv[:, 1].astype(int), uv[:, 0].astype(int)])
            else:
                rgb.append(np.full((len(d), 3), 200, np.uint8))
        if not pts:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        pts, rgb = np.concatenate(pts), np.concatenate(rgb)
        if max_points and len(pts) > max_points:
            idx = np.random.default_rng(seed).choice(len(pts), max_points, replace=False)
            pts, rgb = pts[idx], rgb[idx]
        return pts, rgb

    def dynamic_boxes(self, i: int, min_speed: float = 0.5):
        """Lidar-synced boxes (vehicle frame) of objects moving faster than min_speed m/s."""
        return [b["box"] for b in self.boxes[i] if np.hypot(*b["speed"]) >= min_speed]
