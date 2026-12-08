import numpy as np
import torch

from wlr.stereo import MotionStereo


def _scene(Z=10.0, f=300.0, b=0.5, H=120, W=200, seed=0):
    """Textured fronto-parallel wall at depth Z. Source camera sits b metres to the LEFT of the
    reference (as a side camera that drove past), so the wall appears shifted by f b / Z pixels."""
    rng = np.random.default_rng(seed)
    tex = rng.random((H + 20, W + 200)).astype(np.float32)
    k = np.ones(5) / 5                                   # smooth a little: matchable texture
    tex = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, tex)
    tex = np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, tex)
    d = int(round(f * b / Z))
    ox = 100
    ref = tex[10:10 + H, ox:ox + W]
    src = tex[10:10 + H, ox - d:ox - d + W]              # camera moved left -> scene moves right
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
    T_ref = np.eye(4)
    T_src = np.eye(4)
    T_src[0, 3] = -b
    t = lambda a: torch.as_tensor(a, device="cuda")
    return t(ref), t(src), K, T_ref, T_src


def test_recovers_wall_depth_from_lateral_motion():
    ref, src, K, T_ref, T_src = _scene()
    st = MotionStereo(sky_mask=False, compile_=False, speckle_size=0, n_src=1, d_min=2.0, d_max=60.0)
    D = st.depth_one(ref, K, T_ref, [(src, K, T_src, None)]).cpu().numpy()
    inner = D[15:-15, 30:-30]                            # away from the borders the window clips
    assert (inner > 0).mean() > 0.9
    assert abs(np.median(inner[inner > 0]) - 10.0) < 0.2


def test_no_baseline_no_depth():
    ref, _, K, T_ref, _ = _scene()
    st = MotionStereo(sky_mask=False, compile_=False)
    assert st._sources("FRONT", T_ref) == []             # no history at all
    D = st.depth_one(ref, K, T_ref, [(ref, K, T_ref, None)]).cpu().numpy()
    assert (D > 0).mean() < 0.01                          # zero parallax: every pixel rejected


def test_sgm_fills_a_blank_band_that_local_matching_rejects():
    """A wall with a 40 px textureless band (e.g. plain paint): local winner-take-all has nothing to
    match there and rejects it; SGM carries the depth in from the textured sides."""
    Z, f, b, H, W = 10.0, 300.0, 0.5, 120, 200
    rng = np.random.default_rng(0)
    tex = rng.random((H + 20, W + 200)).astype(np.float32)
    k = np.ones(5) / 5
    tex = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, tex)
    tex = np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, tex)
    ox, d = 100, int(round(f * b / Z))
    tex[:, ox + 80:ox + 120] = 0.5                       # the blank band, fixed on the wall
    ref = tex[10:10 + H, ox:ox + W]
    src = tex[10:10 + H, ox - d:ox - d + W]
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
    T_src = np.eye(4)
    T_src[0, 3] = -b
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device="cuda")
    band = (slice(15, -15), slice(88, 112))              # the band's interior (beyond the 9x9 window)
    kw = dict(sky_mask=False, compile_=False, speckle_size=0, n_src=1, d_min=2.0, d_max=60.0)
    local = MotionStereo(sgm=False, **kw).depth_one(t(ref), K, np.eye(4), [(t(src), K, T_src, None)]).cpu().numpy()
    semi = MotionStereo(sgm=True, **kw).depth_one(t(ref), K, np.eye(4), [(t(src), K, T_src, None)]).cpu().numpy()
    assert (local[band] > 0).mean() < 0.1
    assert (semi[band] > 0).mean() > 0.8
    assert abs(np.median(semi[band][semi[band] > 0]) - Z) < 0.3
