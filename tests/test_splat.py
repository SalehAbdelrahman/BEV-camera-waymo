import numpy as np
import pytest
import torch

from wlr.dataset import CamView, Frame
from wlr.splat import _ssim_map, box_mask, rs_poses, held_out_frames


def _cam(rs_dt0=0.0, rs_dt1=0.0, v=(1.0, 0, 0)):
    K = np.array([[100.0, 0, 50], [0, 100, 40], [0, 0, 1]])
    # camera looking along vehicle +x (OpenCV: z forward = vehicle x, x right = -y, y down = -z)
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    return CamView("FRONT", np.zeros((80, 100, 3), np.uint8), K, T, np.array(v), rs_dt0, rs_dt1)


def test_box_mask_covers_moving_box_only():
    cv = _cam()
    moving = {"box": [10, 0, 0, 2, 2, 2, 0], "speed": [5, 0]}
    parked = {"box": [10, 3, 0, 2, 2, 2, 0], "speed": [0, 0]}
    m = box_mask(Frame(0, 0, np.eye(4), boxes=[moving, parked]), cv, margin=0)
    # moving box spans x 9..11, y -1..1, z -1..1 -> u = 50 +- 100*1/9 at the near face
    assert m[40, 50] and m[40, 40] and not m[40, 5]
    assert m.sum() < 0.2 * m.size


def test_rs_poses_order():
    from gsplat.cuda._wrapper import RollingShutterType as R

    # left-to-right: first read (x=0) at dt0, last at dt0 + dt1
    T0, T1, kind = rs_poses(_cam(rs_dt0=-0.02, rs_dt1=0.04))
    assert kind == R.ROLLING_LEFT_TO_RIGHT
    assert T0[0, 3] == pytest.approx(-0.02) and T1[0, 3] == pytest.approx(0.02)
    # right-to-left: x=1 is read first, at dt0 + dt1
    T0, T1, kind = rs_poses(_cam(rs_dt0=0.02, rs_dt1=-0.04))
    assert kind == R.ROLLING_RIGHT_TO_LEFT
    assert T0[0, 3] == pytest.approx(-0.02) and T1[0, 3] == pytest.approx(0.02)


def test_ssim_identity_and_test_split():
    x = torch.rand(1, 3, 32, 32)
    assert _ssim_map(x, x).mean() == pytest.approx(1.0, abs=1e-4)
    assert _ssim_map(x, torch.rand(1, 3, 32, 32)).mean() < 0.5
    assert held_out_frames(30, 10) == [5, 15, 25]


def test_baked_colour_matches_transform_after_render():
    """gaussians(cam) bakes the camera colour transform into SH: rendering the baked model equals
    rendering raw and applying the transform (with alpha-weighted offset)."""
    from wlr.render import render  # noqa: F401  (gsplat import check)
    from wlr.splat import SplatModel
    torch.manual_seed(0)
    n = 200
    m = SplatModel(torch.randn(n, 3) + torch.tensor([0, 0, 8.0]), 0.3 + 0.4 * torch.rand(n, 3), torch.full((n,), 0.3), ["FRONT"])
    m.params["shN"].data.normal_(0, 0.01)
    m.color.data = torch.tensor([[[0.7, 0.1, 0.0, 0.05], [0.0, 0.8, -0.1, 0.1], [0.05, 0.0, 0.9, -0.02]]], device="cuda")
    cv = _cam()
    cv.T_cam_to_world = np.eye(4)
    with torch.no_grad():
        rgb, _, alpha, _ = m.render(cv)                       # raw render + transform (on alpha-weighted colour)
        g = m.gaussians("FRONT")
        from gsplat import rasterization
        K = torch.as_tensor(cv.K, dtype=torch.float32, device="cuda")[None]
        out, a2, _ = rasterization(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                                   torch.eye(4, device="cuda")[None], K, 100, 80, sh_degree=3, packed=False)
    A = m.color[0]
    # render() applies A to the alpha-premultiplied colour, so its offset is b, the baked one b * alpha
    expect = rgb - A[:, 3] + A[:, 3] * alpha[..., None]
    assert (out[0] - expect).abs().max() < 2e-3, float((out[0] - expect).abs().max())
