"""Camera geometry. All cameras use OpenCV axes (x right, y down, z forward)."""
import numpy as np


def inv_T(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid 4x4 transform."""
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4, dtype=T.dtype)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4x4 transform to [N,3] points."""
    return pts @ T[:3, :3].T + T[:3, 3]


def project(pts_world: np.ndarray, K: np.ndarray, T_cam_to_world: np.ndarray):
    """Pinhole projection (undistorted). Returns uv [N,2], depth [N]."""
    p = transform(inv_T(T_cam_to_world), pts_world)
    z = p[:, 2]
    uv = (p[:, :2] / np.maximum(z, 1e-6)[:, None]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z


def pixel_grid(h: int, w: int, stride: int = 1) -> np.ndarray:
    """Pixel centres [h//s, w//s, 2] as (u, v)."""
    v, u = np.mgrid[stride / 2:h:stride, stride / 2:w:stride]
    return np.stack([u, v], -1)


def backproject(depth: np.ndarray, K: np.ndarray, T_cam_to_world: np.ndarray,
                stride: int = 1):
    """Depth map (z along optical axis) -> world points.

    Returns (pts_world [M,3], uv [M,2], valid mask over the strided grid [h', w']).
    """
    h, w = depth.shape
    uv = pixel_grid(h, w, stride)
    d = depth[uv[..., 1].astype(int), uv[..., 0].astype(int)]
    valid = np.isfinite(d) & (d > 0)
    uv_v, d_v = uv[valid], d[valid]
    x = (uv_v[:, 0] - K[0, 2]) / K[0, 0] * d_v
    y = (uv_v[:, 1] - K[1, 2]) / K[1, 1] * d_v
    pts_cam = np.stack([x, y, d_v], -1)
    return transform(T_cam_to_world, pts_cam), uv_v, valid


def box_corners(box) -> np.ndarray:
    """[cx, cy, cz, length, width, height, heading] -> [8,3] corners (Waymo box convention)."""
    cx, cy, cz, l, w, h, yaw = box
    x = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * l / 2
    y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    z = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * h / 2
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y, cz + z], -1)


def points_in_box(pts: np.ndarray, box, margin: float = 0.0) -> np.ndarray:
    """Mask of [N,3] points (same frame as box) inside a 7-dof box, with a margin in metres."""
    cx, cy, cz, l, w, h, yaw = box
    d = pts - [cx, cy, cz]
    c, s = np.cos(-yaw), np.sin(-yaw)
    lx = c * d[:, 0] - s * d[:, 1]
    ly = s * d[:, 0] + c * d[:, 1]
    return ((np.abs(lx) <= l / 2 + margin) & (np.abs(ly) <= w / 2 + margin)
            & (np.abs(d[:, 2]) <= h / 2 + margin))
