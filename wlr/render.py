"""Virtual cameras (chase / top-down) and gsplat rendering helpers."""
import numpy as np
import torch

from .geometry import inv_T

# Offsets in the vehicle frame (x forward, y left, z up; origin on the ground at the rear axle).
VIEWS = {
    "chase": dict(eye=(-13.0, 0.0, 9.5), target=(10.0, 0.0, 0.0)),   # ~22 deg down
    "low chase": dict(eye=(-8.0, 0.0, 3.0), target=(15.0, 0.0, 1.0)),
    "top-down": dict(eye=(6.0, 0.0, 55.0), target=(8.0, 0.0, 0.0)),
}


def view_points(T_vehicle_to_world: np.ndarray, view: str = "chase"):
    """World-space (eye, target) for a named virtual camera attached to the car."""
    v = VIEWS[view]
    R, t = T_vehicle_to_world[:3, :3], T_vehicle_to_world[:3, 3]
    return R @ np.array(v["eye"]) + t, R @ np.array(v["target"]) + t


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """OpenCV-convention camera-to-world (x right, y down, z forward)."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:  # looking straight down: pick any right vector
        x = np.cross(z, (1.0, 0.0, 0.0))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def intrinsics(width: int, height: int, fov_y_deg: float = 60.0) -> np.ndarray:
    f = 0.5 * height / np.tan(np.deg2rad(fov_y_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


@torch.no_grad()
def render(g: dict, T_cam_to_world: np.ndarray, K: np.ndarray, width: int, height: int,
           background=(0.53, 0.70, 0.90), antialiased: bool = True, return_depth: bool = False):
    """Rasterise Gaussians with gsplat. Returns HxWx3 uint8, or (image, depth, alpha) with
    return_depth (expected z-depth in metres, float32 HxW; alpha HxW).

    antialiased=True uses gsplat's Mip-Splatting-style opacity compensation, so splats that
    shrink below a pixel fade instead of flickering (the main source of distant 'sparkle').
    colors: [N,3] RGB, or [N,K,3] spherical-harmonic coefficients (the offline 3DGS)."""
    from gsplat import rasterization

    if len(g["means"]) == 0:      # gsplat divides by zero (SIGFPE, kills the process) on an empty set
        img = np.empty((height, width, 3), np.uint8)
        img[:] = (np.asarray(background) * 255).round().astype(np.uint8)
        if not return_depth:
            return img
        return img, np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
    dev = g["means"].device
    viewmat = torch.as_tensor(inv_T(T_cam_to_world), dtype=torch.float32, device=dev)[None]
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)[None]
    bg = torch.tensor(background, dtype=torch.float32, device=dev)
    # Composite the background ourselves: gsplat 1.5.3 asserts the wrong `backgrounds` shape in
    # its default packed mode.
    out, alpha, _ = rasterization(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                                  viewmat, Kt, width, height, far_plane=1000.0,
                                  sh_degree=int(g["colors"].shape[1] ** 0.5) - 1 if g["colors"].ndim == 3 else None,
                                  rasterize_mode="antialiased" if antialiased else "classic",
                                  render_mode="RGB+ED" if return_depth else "RGB")
    img = out[0, ..., :3] + (1 - alpha[0]) * bg
    img = (img.clamp(0, 1) * 255).byte().cpu().numpy()
    if not return_depth:
        return img
    return img, out[0, ..., 3].float().cpu().numpy(), alpha[0, ..., 0].float().cpu().numpy()
