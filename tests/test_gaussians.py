import numpy as np
import pytest
import torch

from wlr.densify import complete_depth
from wlr.gaussians import SplatStyle, covariances, gaussians_from_depth, rotmat_to_quat

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

K = np.array([[200.0, 0, 160], [0, 200.0, 60], [0, 0, 1]])
H, W = 120, 320


def ground_depth(cam_height=2.0):
    """Depth image of a flat ground plane seen by a level camera (OpenCV axes, y down).
    Pixels at or above the horizon get 0."""
    v = np.arange(H)[:, None] + 0.0 * np.arange(W)[None]
    ray_y = (v - K[1, 2]) / K[1, 1]
    with np.errstate(divide="ignore"):
        d = np.where(ray_y > 1e-3, cam_height / ray_y, 0.0)
    return d.astype(np.float32)


def test_rotmat_to_quat_roundtrip_including_180deg():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(500, 4))
    q[:4] = [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]]  # 180deg + identity
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    g = {"quats": torch.tensor(q, dtype=torch.float32, device="cuda"),
         "scales": torch.ones(500, 3, device="cuda")}
    w, x, y, z = g["quats"].unbind(1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
    q2 = rotmat_to_quat(R).cpu().numpy()
    dots = np.abs((q2 * q).sum(1))  # q and -q are the same rotation
    assert np.all(dots > 1 - 1e-5)


def test_interpolated_fill_lies_on_plane():
    dense = ground_depth()
    sparse = np.zeros_like(dense)
    rows = np.arange(70, H, 12)                       # sparse "rings", 12 px apart
    sparse[rows] = dense[rows]
    out = complete_depth(sparse).cpu().numpy()
    filled = (out > 0) & (sparse == 0)
    assert filled.sum() > 1000
    rel = np.abs(out[filled] - dense[filled]) / dense[filled]
    assert rel.max() < 1e-3                           # linear in inverse depth = exact on a plane
    assert (out[:60] == 0).all()                      # nothing above the horizon / first ring


def test_fill_does_not_bridge_depth_discontinuity():
    sparse = np.zeros((H, W), np.float32)
    sparse[40] = 5.0                                   # near object edge
    sparse[60] = 30.0                                  # far background 20 px below in the image
    out = complete_depth(sparse).cpu().numpy()
    assert (out[41:60] == 0).all()


def test_surfels_on_ground_are_flat_and_upright():
    T = np.eye(4)                                      # camera frame = world frame (y down)
    g = gaussians_from_depth(ground_depth(), np.full((H, W, 3), 128, np.uint8), K, T,
                             SplatStyle(mode="surfel"), stride=2)
    cov = covariances(g)
    evals, evecs = np.linalg.eigh(cov)
    normal = evecs[:, :, 0]                            # smallest-variance axis
    upright = np.abs(normal[:, 1])                     # world "up/down" is camera y here
    s = g["scales"].cpu().numpy()
    interior = s[:, 2] < 0.5 * s[:, :2].min(1)         # not a fallback disc
    assert interior.mean() > 0.9
    assert np.median(upright[interior]) > 0.999
    # neighbouring surfels overlap: in-plane sigma ~ size_scale x spacing (no gaps)
    assert np.all(s[interior, :2] >= SplatStyle.min_size)


def test_footprint_mode_is_isotropic_and_grows_with_depth():
    d = ground_depth()
    g = gaussians_from_depth(d, np.zeros((H, W, 3), np.uint8), K, np.eye(4),
                             SplatStyle(mode="footprint", max_size=100), stride=1)
    s = g["scales"].cpu().numpy()
    assert np.allclose(s[:, 0], s[:, 1]) and np.allclose(s[:, 0], s[:, 2])
    z = g["means"][:, 2].cpu().numpy()
    assert np.corrcoef(z, s[:, 0])[0, 1] > 0.99
