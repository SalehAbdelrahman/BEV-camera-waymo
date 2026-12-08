"""Monocular depth models behind one interface.

    model = get_depth_model("metric3d-vit-s")
    out = model.predict(images, Ks)   # images: list of HxWx3 uint8, Ks: list of 3x3 for those images
    out.depth[i]   -> HxW torch tensor (metres, z along the optical axis), on GPU
    out.normal[i]  -> HxWx3 camera-frame unit normals (OpenCV axes) or None

Cameras can differ in size (Waymo front 960x640, sides 960x443 at 1/2 res).
"""
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class DepthOutput:
    depth: list            # [HxW tensor] per image
    normal: list | None    # [HxWx3 tensor] per image, or None


def _to_tensor(img: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).to(device).permute(2, 0, 1)[None].float() / 255.0


class DepthAnythingV2Metric:
    """Depth Anything V2, metric head fine-tuned on Virtual KITTI 2 (outdoor, max 80 m).
    Has no notion of camera intrinsics: scale is learned for vKITTI's camera."""

    HF = {"small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
          "base": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
          "large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"}

    def __init__(self, size="small", short_side=518, device="cuda", dtype=torch.float16):
        # Cameras of different sizes run as separate batches. Padding the side cameras to the
        # front size for one batch saved ~25 ms but nearly doubled their AbsRel (0.19 -> 0.34).
        from transformers import AutoModelForDepthEstimation

        self.name = f"dav2-{size}"
        self.model = AutoModelForDepthEstimation.from_pretrained(self.HF[size]).to(device).eval()
        self.short, self.device, self.dtype = short_side, device, dtype

    @torch.no_grad()
    def predict(self, images, Ks) -> DepthOutput:
        groups = {}
        for i, im in enumerate(images):
            groups.setdefault(im.shape[:2], []).append(i)
        depth = [None] * len(images)
        for (h, w), idx in groups.items():
            s = self.short / min(h, w)
            nh, nw = (int(round(h * s / 14)) * 14, int(round(w * s / 14)) * 14)
            x = torch.cat([_to_tensor(images[i], self.device) for i in idx])
            x = F.interpolate(x, (nh, nw), mode="bilinear", align_corners=False)
            x = (x - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
            with torch.autocast("cuda", dtype=self.dtype):
                d = self.model(pixel_values=x).predicted_depth          # [B, nh, nw] metres
            d = F.interpolate(d[:, None].float(), (h, w), mode="bilinear", align_corners=False)[:, 0]
            for j, i in enumerate(idx):
                depth[i] = d[j]
        return DepthOutput(depth, None)



class Metric3DV2:
    """Metric3D v2: predicts depth in a canonical camera (f = 1000 px) and rescales by the real
    focal length, so it uses our intrinsics. Also predicts surface normals."""

    HUB = {"vit-s": "metric3d_vit_small", "vit-l": "metric3d_vit_large"}
    INPUT = (616, 1064)                        # (h, w) for the ViT models
    MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

    def __init__(self, variant="vit-s", device="cuda", dtype=torch.bfloat16,
                 input_size=(616, 1064), iters=None, calibrated=False):
        """input_size: (h, w), both multiples of 28 (trained at 616x1064).
        iters: RAFT refinement iterations in the decoder (trained with 4).
        calibrated: multiply by the per-input-size scale in metric3d_calib.json. Smaller inputs
        keep the depth shape but shrink the scale; that constant was fitted against lidar on ONE
        segment (see scripts/calib_metric3d.py) and validated on a held-out one."""
        import os
        import sys

        self.name = f"metric3d-{variant}"
        shim = os.path.join(os.path.dirname(__file__), "_shims")   # see _shims/mmcv/__init__.py
        if "mmcv" not in sys.modules:
            sys.path.insert(0, shim)
        self.model = torch.hub.load("yvanyin/metric3d", self.HUB[variant], pretrain=True,
                                    trust_repo=True, verbose=False).to(device).eval()
        self.device, self.dtype = device, dtype
        assert input_size[0] % 28 == 0 and input_size[1] % 28 == 0, input_size
        self.INPUT = tuple(input_size)
        if iters is not None:
            for m in self.model.modules():
                if hasattr(m, "iters"):
                    m.iters = iters
        self.scale_factor = 1.0
        if calibrated:
            import json

            with open(os.path.join(os.path.dirname(__file__), "metric3d_calib.json")) as fh:
                table = json.load(fh)["scale"]
            key = f"{input_size[0]}x{input_size[1]}"
            if key not in table:
                raise KeyError(f"no calibration for {key}; run scripts/calib_metric3d.py")
            self.scale_factor = table[key]

    @torch.no_grad()
    def predict(self, images, Ks) -> DepthOutput:
        H, W = self.INPUT
        batch, meta = [], []
        for im, K in zip(images, Ks):
            h, w = im.shape[:2]
            s = min(H / h, W / w)
            nh, nw = int(h * s), int(w * s)
            x = F.interpolate(_to_tensor(im, self.device) * 255.0, (nh, nw), mode="bilinear",
                              align_corners=False)
            ph, pw = H - nh, W - nw
            pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
            x = (x - self.MEAN.to(x)) / self.STD.to(x)
            x = F.pad(x, pad, value=0.0)        # 0 after normalisation == mean colour, as upstream
            batch.append(x)
            meta.append((h, w, nh, nw, pad, K[0, 0] * s))
        x = torch.cat(batch)
        with torch.autocast("cuda", dtype=self.dtype):
            d, _, out = self.model.inference({"input": x})
        d = d.float()
        nrm = out.get("prediction_normal")
        depth, normal = [], []
        for i, (h, w, nh, nw, (l, r, t, b), f_scaled) in enumerate(meta):
            di = d[i:i + 1, :, t:H - b, l:W - r]
            di = F.interpolate(di, (h, w), mode="bilinear", align_corners=False)[0, 0]
            depth.append((di * (f_scaled / 1000.0) * self.scale_factor).clamp(0, 300))  # de-canonicalise
            if nrm is not None:
                ni = nrm[i:i + 1, :3, t:H - b, l:W - r].float()
                ni = F.interpolate(ni, (h, w), mode="bilinear", align_corners=False)[0]
                normal.append(F.normalize(ni, dim=0).permute(1, 2, 0))
        return DepthOutput(depth, normal if nrm is not None else None)


MODELS = {
    "dav2-small": lambda: DepthAnythingV2Metric("small"),
    "dav2-base": lambda: DepthAnythingV2Metric("base"),
    "metric3d-vit-s": lambda: Metric3DV2("vit-s"),                      # native 616x1064, raw
    # live default: 448x784, 2 iters, fp16, resolution scale calibrated -> ~3.6 Hz for 5 cameras
    "metric3d-vit-s-fast": lambda: Metric3DV2("vit-s", dtype=torch.float16, input_size=(448, 784),
                                              iters=2, calibrated=True),
    "metric3d-vit-l": lambda: Metric3DV2("vit-l"),
    # Depth Anything 3 metric (wlr/da3.py; optional install): better than Metric3D fast, same speed
    "da3-metric": lambda: __import__("wlr.da3", fromlist=["DA3Metric"]).DA3Metric(),
}


def get_depth_model(name: str):
    return MODELS[name]()
