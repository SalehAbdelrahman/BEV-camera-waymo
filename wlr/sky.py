"""Sky segmentation (camera-only).

Monocular depth models put the sky at a finite distance; Depth Anything V2 even puts it closer
(median ~38 m on our segment) than real distant structure (~61 m), so no depth cutoff can remove
it. SegFormer-B0 trained on ADE20K has a 'sky' class and is small (3.7M params).
"""
import torch
import torch.nn.functional as F

from .depth import IMAGENET_MEAN, IMAGENET_STD, _to_tensor


class SkySegmenter:
    def __init__(self, model_id="nvidia/segformer-b0-finetuned-ade-512-512", input_size=(256, 448),
                 device="cuda", dtype=torch.float16):
        """input_size: every camera is resized to this (h, w) so all 5 run as ONE batch; per-call
        overhead dominates on WSL2, and sky boundaries are smooth enough that resolution and the
        side cameras' aspect change hardly matter (>99% pixel agreement with 384-short-side)."""
        from transformers import SegformerForSemanticSegmentation

        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.sky = labels["sky"]
        self.input, self.device, self.dtype = tuple(input_size), device, dtype

    @torch.no_grad()
    def __call__(self, images) -> list:
        """images: list of HxWx3 uint8 -> list of HxW bool sky masks (GPU)."""
        x = torch.cat([F.interpolate(_to_tensor(im, self.device), self.input, mode="bilinear",
                                     align_corners=False) for im in images])
        x = (x - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
        with torch.autocast("cuda", dtype=self.dtype):
            logits = self.model(pixel_values=x).logits              # [B, C, h/4, w/4]
        # Decide sky at low resolution, then upsample only that one channel: upsampling all 150
        # class logits to full resolution cost ~80 ms for 5 cameras.
        low = (logits.argmax(1, keepdim=True) == self.sky).half()
        return [F.interpolate(low[i:i + 1], im.shape[:2], mode="bilinear", align_corners=False)[0, 0] > 0.5
                for i, im in enumerate(images)]
