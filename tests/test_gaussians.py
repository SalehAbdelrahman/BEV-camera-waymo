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


# ---- block pooling ---------------------------------------------------------------------------
def _ground(H=96, W=128, f=100.0, h_cam=2.0, noise=0.0, seed=0):
    """Camera looking horizontally (OpenCV axes) at a flat ground 2 m below: depth per pixel."""
    K = np.array([[f, 0, W / 2], [0, f, -20.0], [0, 0, 1.0]])         # horizon 20 px above the image
    v = np.arange(H)[:, None] + np.zeros((1, W))
    D = h_cam * f / (v - K[1, 2])                                     # ray hits y = +h_cam
    rng = np.random.default_rng(seed)
    D = D * (1 + noise * rng.standard_normal(D.shape))
    return D.astype(np.float32), K


def _normals_up_angle(g):
    import torch
    R = torch.zeros(len(g["quats"]), 3, 3, device=g["quats"].device)
    w, x, y, z = g["quats"].T
    nz = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)   # 3rd column
    cosang = nz[:, 1].abs()                                          # ground normal = camera y axis
    return torch.rad2deg(torch.acos(cosang.clamp(max=1))).cpu().numpy()


def test_pooling_keeps_planes_exact():
    D, K = _ground()
    rgb = np.full(D.shape + (3,), 128, np.uint8)
    g = gaussians_from_depth(D, rgb, K, np.eye(4), SplatStyle(), stride=4, pool=True)
    assert np.abs(g["means"][:, 1].cpu().numpy() - 2.0).max() < 1e-3      # every sample on the ground


def test_pooling_straightens_noisy_surfel_normals():
    D, K = _ground(noise=0.02)
    rgb = np.full(D.shape + (3,), 128, np.uint8)
    raw = gaussians_from_depth(D, rgb, K, np.eye(4), SplatStyle(), stride=4, pool=False)
    pooled = gaussians_from_depth(D, rgb, K, np.eye(4), SplatStyle(), stride=4, pool=True)
    a_raw, a_pool = np.median(_normals_up_angle(raw)), np.median(_normals_up_angle(pooled))
    assert a_pool < 0.5 * a_raw, (a_raw, a_pool)


def test_pooling_does_not_blend_across_a_depth_edge():
    D = np.full((32, 32), 10.0, np.float32)
    D[:, 14:] = 20.0                                                  # edge inside a 4x4 block column
    K = np.array([[50.0, 0, 16], [0, 50.0, 16], [0, 0, 1]])
    rgb = np.full(D.shape + (3,), 128, np.uint8)
    g = gaussians_from_depth(D, rgb, K, np.eye(4), SplatStyle(), stride=4, pool=True)
    z = g["means"][:, 2].cpu().numpy()
    assert np.all((np.abs(z - 10) < 1e-3) | (np.abs(z - 20) < 1e-3))   # no in-between depths
