import numpy as np
import torch

from wlr.ego import build_ipace, ego_gaussians


def test_procedural_model_footprint():
    V = np.concatenate([p.mesh.vertices for p in build_ipace()])
    lo, hi = V.min(0), V.max(0)
    assert abs(lo[2]) < 1e-6                         # wheels touch the ground
    assert 4.5 < hi[0] - lo[0] < 4.8                 # I-PACE length (+ sensor pods)
    assert 1.95 < hi[1] - lo[1] < 2.25               # body width incl. mirrors
    assert 2.0 < hi[2] < 2.2                         # top of the lidar cap ~ camera mount height
    assert -1.0 < lo[0] < -0.9                       # origin at the rear axle


def test_ego_gaussians_follow_the_vehicle_pose():
    T = np.eye(4)
    yaw = np.pi / 2
    T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    T[:3, 3] = [10, 5, 0.3]
    g0, g1 = ego_gaussians(np.eye(4)), ego_gaussians(T)
    R = torch.as_tensor(T[:3, :3], dtype=torch.float32, device="cuda")
    exp = g0["means"] @ R.T + torch.tensor([10, 5, 0.3], device="cuda")
    assert torch.allclose(g1["means"], exp, atol=1e-4)
    assert torch.allclose(g1["quats"].norm(dim=1), torch.ones(len(g1["quats"]), device="cuda"), atol=1e-4)
