import numpy as np
import torch

from wlr.anchor import StereoAnchor
from wlr.recon import DepthBatch


def _batches(true_scale=1.1, Hm=80, Wm=120, cover=0.3, seed=0):
    """Mono on a 2x finer grid than stereo; stereo = truth on a random subset of its pixels,
    mono = truth / true_scale everywhere (the scale error to recover)."""
    rng = np.random.default_rng(seed)
    coarse = torch.as_tensor(rng.uniform(4, 40, (Hm // 2, Wm // 2)), dtype=torch.float32, device="cuda")
    truth = coarse.repeat_interleave(2, 0).repeat_interleave(2, 1)   # constant per stereo pixel
    Km = np.array([[100.0, 0, Wm / 2], [0, 100.0, Hm / 2], [0, 0, 1]])
    Ks = Km.copy()
    Ks[:2] *= 0.5
    st = truth[::2, ::2].clone()
    st[torch.as_tensor(rng.random(st.shape) > cover, device="cuda")] = 0
    mono = DepthBatch((truth / true_scale)[None], np.zeros((1, Hm, Wm, 3), np.uint8), Km[None], np.eye(4)[None], 4)
    stereo = DepthBatch(st[None], np.zeros((1, Hm // 2, Wm // 2, 3), np.uint8), Ks[None], np.eye(4)[None], 2)
    return truth, mono, stereo


def test_recovers_per_camera_scale():
    truth, mono, stereo = _batches(1.1)
    out = StereoAnchor(ema=1.0, min_px=50)(["FRONT"], mono, stereo)
    assert abs(float((out[0] / truth).median()) - 1) < 1e-3


def test_ema_smooths_and_keeps_scale_without_stereo():
    truth, mono, stereo = _batches(1.2)
    an = StereoAnchor(ema=0.5, min_px=50)
    an(["FRONT"], mono, stereo)
    assert abs(an.scales()["FRONT"] - 1.2) < 1e-3          # first estimate is taken as is
    _, mono2, stereo2 = _batches(1.0, seed=1)
    an(["FRONT"], mono2, stereo2)
    assert 1.05 < an.scales()["FRONT"] < 1.15                # halfway in log space
    stereo2.depth.zero_()                                   # no stereo: keep the last estimate
    s = an.scales()["FRONT"]
    an(["FRONT"], mono2, stereo2)
    assert an.scales()["FRONT"] == s


def test_fill_uses_agreeing_stereo_only():
    truth, mono, stereo = _batches(1.0)
    stereo.depth[0, 0, 0] = truth[0, 0] * 2                 # one gross stereo outlier
    out = StereoAnchor(ema=1.0, min_px=50, fill="pixel")(["FRONT"], mono, stereo)
    assert torch.isclose(out[0, 0, 0], truth[0, 0])         # outlier rejected, mono kept
    assert torch.allclose(out[0], truth, rtol=1e-4)


def test_field_corrects_smooth_shape_error_without_noise():
    """Mono bends 20% across the image (a shape error no single scale fixes); the field removes
    most of it and, unlike pixel fill, leaves no step between neighbouring pixels."""
    truth, mono, stereo = _batches(1.0, cover=0.3)
    ramp = torch.linspace(0.9, 1.1, truth.shape[1], device="cuda")[None]
    mono.depth[0] = truth / ramp
    scale = StereoAnchor(ema=1.0, min_px=50)(["FRONT"], mono, stereo)[0]
    field = StereoAnchor(ema=1.0, min_px=50, fill="field", sigma=4)(["FRONT"], mono, stereo)[0]
    err = lambda d: float(((d / truth - 1).abs())[:, 12:-12].median())    # away from the borders
    assert err(field) < 0.3 * err(scale)
    ratio = field / mono.depth[0]                                           # the applied correction
    assert float((ratio[:, 1:] / ratio[:, :-1] - 1).abs().max()) < 0.01   # smooth: no per-pixel steps
