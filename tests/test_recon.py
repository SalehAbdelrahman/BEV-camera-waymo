import numpy as np
import pytest
import torch

from wlr.dataset import CamView, Frame
from wlr.recon import DepthBatch, Reconstructor, carve_mask, edge_mask, moving_mask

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
    rec = Reconstructor(FakeSource(), window=3, radius=1e9, max_range=70.0, fuse=False, align=False,
                        persist=False)
    sizes = [len(rec.step(make_frame(i))["means"]) for i in range(5)]
    assert sizes[1] == 2 * sizes[0] and sizes[2] == 3 * sizes[0]
    assert sizes[3] == sizes[4] == 3 * sizes[0]        # capped at the window size
    rec.step(make_frame(1))                            # seek backwards -> window resets
    assert len(rec.frames) == 1
    near = Reconstructor(FakeSource(), window=3, radius=10.0, fuse=False, align=False)
    g = near.step(make_frame(0))
    ego = torch.zeros(2, device="cuda")
    assert (g["means"][:, :2] - ego).norm(dim=1).max() < 10.0
    assert g["means"][:, 2].abs().max() < 0.05         # ground ends up at z = 0 in world



def test_persistent_map_keeps_what_left_the_window_and_survives_seeks():
    rec = Reconstructor(FakeSource(), window=3, fuse=False)
    sizes = [len(rec.step(make_frame(i, x=5.0 * i))["means"]) for i in range(5)]
    n1 = sizes[0]
    assert sizes == [n1 * (i + 1) for i in range(5)]           # nothing dropped
    assert len(rec.frames) == 3 and len(rec.map["means"]) == 2 * n1
    assert len(rec.step(make_frame(1, x=5.0))["means"]) == 6 * n1   # seek: map kept, frames folded in
    assert len(rec.frames) == 1


def test_persistent_map_does_not_stack_a_revisited_surface():
    rec = Reconstructor(FakeSource(), window=3, keep_recent=2)
    sizes = [len(rec.step(make_frame(i))["means"]) for i in range(8)]   # same pose every frame
    assert sizes[-1] == sizes[-2] == 2 * sizes[0]               # old copies carved, map included


KR = np.array([[1000.0, 0, 240], [0, 1000.0, 30], [0, 0, 1]])   # realistic focal (Waymo 1/2 res)


class ScaledSource(FakeSource):
    """Ground seen by a realistic camera; the depth of frame i is multiplied by scales[i]
    (a model's frame-to-frame scale jitter)."""

    def __init__(self, scales):
        self.scales = scales

    def __call__(self, f):
        d = ground(K=KR, H=320, W=480)
        d[d > 60] = 0
        T = f.cams["FRONT"].T_cam_to_world
        return DepthBatch(torch.tensor(d * self.scales[f.index], device="cuda")[None],
                          np.full((1, 320, 480, 3), 128, np.uint8), KR[None], T[None], stride=4)


def test_fusion_keeps_only_recent_copies_of_a_revisited_surface():
    rec = Reconstructor(FakeSource(), window=10, radius=1e9, keep_recent=3)
    sizes = [len(rec.step(make_frame(i))["means"]) for i in range(6)]   # same pose, same surface
    n1 = sizes[0]
    assert sizes[:3] == [n1, 2 * n1, 3 * n1]            # the last 3 observations blend
    assert sizes[3:] == [3 * n1] * 3                    # older copies are carved
    rec1 = Reconstructor(FakeSource(), window=10, radius=1e9, keep_recent=1)
    assert [len(rec1.step(make_frame(i))["means"]) for i in range(3)] == [n1] * 3


def test_carve_keeps_occluded_and_out_of_view_drops_floaters_and_sky():
    T = make_frame(0).cams["FRONT"].T_cam_to_world[None]
    ref = torch.full((1, H, W), 10.0, device="cuda")    # camera sees a surface 10 m ahead everywhere
    ref[:, :20] = float("inf")                          # top rows: open sky
    cam = lambda x, y, z: T[0, :3, :3] @ np.array([x, y, z]) + T[0, :3, 3]  # camera -> world
    pts = torch.tensor(np.stack([
        cam(0, 0, 5.0),        # floater in front of the surface      -> carve
        cam(0, 0, 10.5),       # stale copy on the surface (within 20%) -> carve
        cam(0, 0, 20.0),       # behind the surface (occluded)          -> keep
        cam(-0.6, -0.4, 1.0),  # outside the image                     -> keep
        cam(0, -0.25 * 50, 50.0),  # projects into the sky rows        -> carve
    ]), dtype=torch.float32, device="cuda")
    front, on = carve_mask(pts, ref, K[None], T, tol=0.2)
    assert front.tolist() == [True, False, False, False, True]    # floater, sky
    assert on.tolist() == [False, True, False, False, False]      # stale copy of the surface


def test_scale_alignment_pulls_a_jittered_frame_towards_the_window():
    rec = Reconstructor(ScaledSource([1.0, 1.1]), window=10, radius=1e9, fuse=False, align=True,
                        align_strength=0.7)
    rec.step(make_frame(0))
    rec.step(make_frame(1))                             # this frame's depth is 10% too far
    assert abs(rec.timing["scale"] - (1 / 1.1) ** 0.7) < 0.01


def test_render_of_nothing_is_background_not_a_crash():
    from wlr.render import render
    empty = {k: torch.zeros((0,) + s, device="cuda") for k, s in
             (("means", (3,)), ("quats", (4,)), ("scales", (3,)), ("opacities", ()), ("colors", (3,)))}
    img, depth, alpha = render(empty, np.eye(4), np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]]), 64, 48,
                               background=(0, 0.5, 1), return_depth=True)
    assert img.shape == (48, 64, 3) and tuple(img[0, 0]) == (0, 128, 255) and alpha.max() == 0
