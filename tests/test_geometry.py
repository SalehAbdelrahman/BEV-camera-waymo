import json
import os

import numpy as np
import pytest

from wlr.geometry import backproject, box_corners, inv_T, points_in_box, project

ROOT = os.path.dirname(os.path.dirname(__file__))


def _rand_T(rng):
    a = rng.normal(size=3)
    th = np.linalg.norm(a)
    k = a / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, rng.normal(size=3) * 10
    return T


def test_inv_T():
    T = _rand_T(np.random.default_rng(0))
    assert np.allclose(inv_T(T) @ T, np.eye(4))


def test_backproject_project_roundtrip():
    rng = np.random.default_rng(1)
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    T = _rand_T(rng)
    depth = rng.uniform(2, 80, size=(480, 640))
    pts, uv, _ = backproject(depth, K, T, stride=4)
    uv2, z = project(pts, K, T)
    assert np.allclose(uv, uv2, atol=1e-6)
    assert (z > 0).all()


SEG = os.path.join(ROOT, "data", "10526338824408452410_5714_660_5734_660")


@pytest.mark.skipif(not os.path.exists(SEG), reason="segment not extracted")
def test_extracted_camera_axes_are_opencv():
    # Optical axis (OpenCV +z) of FRONT should point along vehicle +x, SIDE_LEFT along +y,
    # and image "down" (OpenCV +y) should point to vehicle -z for every camera.
    calib = json.load(open(os.path.join(SEG, "calib.json")))["cameras"]
    R = {c: np.array(v["T_cam_to_vehicle"])[:3, :3] for c, v in calib.items()}
    assert R["FRONT"][:, 2] @ [1, 0, 0] > 0.95
    assert R["SIDE_LEFT"][:, 2] @ [0, 1, 0] > 0.8
    assert R["SIDE_RIGHT"][:, 2] @ [0, -1, 0] > 0.8
    for c, r in R.items():
        assert r[:, 1] @ [0, 0, -1] > 0.95, c
        assert np.isclose(np.linalg.det(r), 1.0, atol=1e-4), c


def test_points_in_box():
    box = [10, 5, 1, 4, 2, 1.5, np.pi / 2]  # rotated 90deg: length along y
    corners = box_corners(box)
    assert points_in_box(corners * 0.999 + np.array(box[:3]) * 0.001, box).all()
    assert points_in_box(np.array([[10, 6.9, 1]]), box)[0]      # inside along length (y)
    assert not points_in_box(np.array([[11.5, 5, 1]]), box)[0]  # outside along width (x)
