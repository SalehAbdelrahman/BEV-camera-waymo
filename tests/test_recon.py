import numpy as np
import pytest
import torch

from wlr.dataset import CamView, Frame
from wlr.recon import DepthBatch, Reconstructor, edge_mask, moving_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

K = np.array([[200.0, 0, 160], [0, 200.0, 60], [0, 0, 1]])
H, W = 120, 320


def ground(cam_h=2.12, K=K, H=H, W=W):
    v = np.arange(H)[:, None] + 0.0 * np.arange(W)[None]
    ry = (v - K[1, 2]) / K[1, 1]
    with np.errstate(divide="ignore"):
        return np.where(ry > 1e-3, cam_h / ry, 0.0).astype(np.float32)


def test_edge_mask_keeps_ground_drops_depth_steps():
    # Realistic camera: Waymo at 1/2 res has f ~ 1030 px (the filter's ground margin assumes it)
    Kr = np.array([[1000.0, 0, 240], [0, 1000.0, 30], [0, 0, 1]])
    d = ground(K=Kr, H=320, W=480)
    d[d > 70] = 0
    d = torch.tensor(d, device="cuda")[None]
    assert edge_mask(d).sum() == 0                     # sloping ground up to 70 m is never an "edge"
    step = d.clone()
    step[0, 200:, 100:140] = 4.0                       # a near object in front of the road
    m = edge_mask(step)[0].cpu().numpy()
    assert m[200:, 98:102].any() and m[200:, 138:142].any()  # its left/right outline is flagged
    assert not m[230:, 115:125].any()                  # but not its flat interior


def test_moving_mask_only_moving_boxes():
    T = np.eye(4)
    T[:3, 3] = [100, 50, 0]                            # vehicle pose in world
    pts = torch.tensor([[110, 50, 1], [120, 55, 1], [130, 50, 1]], dtype=torch.float32, device="cuda")
    boxes = [
        {"box": [10, 0, 1, 4, 2, 1.6, 0], "camera_synced_box": None, "speed": [5, 0]},   # moving car
        {"box": [20, 5, 1, 4, 2, 1.6, 0], "camera_synced_box": None, "speed": [0, 0]},   # parked car
    ]
    assert moving_mask(pts, boxes, T).tolist() == [True, False, False]


class FakeSource:
    camera_only = True
    name = "fake"

    def __call__(self, f):
        T = f.cams["FRONT"].T_cam_to_world
        return DepthBatch(torch.tensor(ground(), device="cuda")[None],
                          np.full((1, H, W, 3), 128, np.uint8), K[None], T[None], stride=4)


def make_frame(i, x=0.0):
    Tv = np.eye(4)
    Tv[0, 3] = x
    Tc = np.eye(4)                                     # camera at the vehicle origin, OpenCV axes
    Tc[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    Tc[:3, 3] = [x, 0, 2.12]
    return Frame(i, i * 100000, Tv, {"FRONT": CamView("FRONT", None, K, Tc)}, boxes=[])


def test_window_eviction_reset_and_radius():
    rec = Reconstructor(FakeSource(), window=3, radius=1e9, max_range=70.0)
    sizes = [len(rec.step(make_frame(i))["means"]) for i in range(5)]
    assert sizes[1] == 2 * sizes[0] and sizes[2] == 3 * sizes[0]
    assert sizes[3] == sizes[4] == 3 * sizes[0]        # capped at the window size
    rec.step(make_frame(1))                            # seek backwards -> window resets
    assert len(rec.frames) == 1
    near = Reconstructor(FakeSource(), window=3, radius=10.0)
    g = near.step(make_frame(0))
    ego = torch.zeros(2, device="cuda")
    assert (g["means"][:, :2] - ego).norm(dim=1).max() < 10.0
    assert g["means"][:, 2].abs().max() < 0.05         # ground ends up at z = 0 in world
