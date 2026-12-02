import numpy as np
import pytest
import torch

from wlr.scale import ground_scale

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

K = np.array([[300.0, 0, 240], [0, 300.0, 160], [0, 0, 1]])
H, W = 320, 480
# Waymo FRONT-like mounting: OpenCV camera looking along vehicle +x, image-down = vehicle -z
R_CAM_TO_VEH = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)


def scene_depth(cam_h=2.12, wall_at=None):
    v = np.arange(H)[:, None] + 0.0 * np.arange(W)[None]
    ray_y = (v - K[1, 2]) / K[1, 1]
    with np.errstate(divide="ignore"):
        d = np.where(ray_y > 0.02, cam_h / ray_y, 0.0)
    if wall_at is not None:                      # a fronto-parallel wall occluding part of the road
        d[:, : W // 3] = np.where((d[:, : W // 3] == 0) | (d[:, : W // 3] > wall_at), wall_at, d[:, : W // 3])
    return torch.tensor(d, dtype=torch.float32, device="cuda")


@pytest.mark.parametrize("true_scale", [0.6, 1.0, 1.7])
def test_recovers_scale_from_ground(true_scale):
    d = scene_depth() * true_scale                # model got the scale wrong by this factor
    s, info = ground_scale(d, K, R_CAM_TO_VEH, cam_height=2.12)
    assert s is not None, info
    assert abs(s * true_scale - 1) < 0.01
    assert info["tilt_deg"] < 1


def test_ignores_vertical_wall():
    d = scene_depth(wall_at=6.0) * 0.8
    s, info = ground_scale(d, K, R_CAM_TO_VEH, cam_height=2.12)
    assert s is not None and abs(s * 0.8 - 1) < 0.01


def test_no_ground_returns_none():
    d = torch.full((H, W), 10.0, device="cuda")   # pure wall: no near-horizontal plane
    s, info = ground_scale(d, K, R_CAM_TO_VEH, cam_height=2.12)
    assert s is None
