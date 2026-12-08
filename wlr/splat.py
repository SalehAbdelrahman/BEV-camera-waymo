"""Offline per-scene 3D Gaussian Splatting (milestone 5): the quality reference.

    data = prepare(ds)                      # anchored depth prior + sky masks, cached in out/splat/
    model = train(ds, data, iters=30000)    # gsplat + MCMC densification
    g = model.gaussians()                   # dict for wlr.render.render (SH colours)

Camera-only, like the live path: no lidar anywhere. The live `anchored` source (Metric3D scaled
to motion stereo) provides
  - the initial points: every frame's depth, unprojected and voxel-thinned, and
  - a weak depth prior during training (log-depth L1), which keeps forward-motion driving
    footage from collapsing into view-dependent "billboards".
Every image is used, at the training resolution (dataset downscale 2), except held-out test
frames (every `test_every`-th, offset test_every // 2), which evaluation scores (milestone 6).

Pixels that cannot be explained by a static scene are left out of the photometric loss:
  sky     SegFormer mask; the loss there pushes rendered opacity to 0 instead
  moving  projected 3D boxes of labelled objects faster than 0.5 m/s (Waymo labels stand in for
          a detector, as in the live path's moving_mask)
Each step composites the render over a random background colour, so the model can't use a
fixed background to stand in for missing opacity (trained over black, 10% of static pixels
stayed partly transparent and scored 4 dB lower over grey).
Each camera gets a learned 3x4 colour transform (exposure / white balance differ per camera);
it is per camera, not per image, so it applies unchanged to held-out frames.

Rolling shutter (rolling_shutter=True): gsplat's 3DGUT projection with the start and end pose of
each image's column readout (wlr.dataset's model), instead of one pose per image.
"""
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import inv_T

SKY, MOVING = 1, 2


def held_out_frames(n: int, every: int = 10) -> list:
    return list(range(every // 2, n, every))


def box_mask(f, cv, min_speed: float = 0.5, margin: float = 0.3) -> np.ndarray:
    """HxW bool: pixels covered by labelled objects moving faster than min_speed (m/s), as the
    filled convex hull of each projected (margin-grown) box."""
    import cv2

    h, w = cv.image.shape[:2]
    m = np.zeros((h, w), np.uint8)
    T = inv_T(cv.T_cam_to_world) @ f.T_vehicle_to_world        # vehicle -> camera
    for b in f.boxes:
        if np.hypot(*b["speed"]) < min_speed:
            continue
        cx, cy, cz, l, wd, ht, yaw = b.get("camera_synced_box") or b["box"]
        sx, sy, sz = np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")
        loc = np.stack([sx.ravel() * (l / 2 + margin), sy.ravel() * (wd / 2 + margin),
                        sz.ravel() * (ht / 2 + margin)], 1)
        c, s = np.cos(yaw), np.sin(yaw)
        p = loc @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [cx, cy, cz]
        p = p @ T[:3, :3].T + T[:3, 3]
        if (p[:, 2] > 0.1).sum() == 0:
            continue
        p[:, 2] = np.maximum(p[:, 2], 0.1)                    # corners behind: push to the image edge
        uv = p[:, :2] / p[:, 2:] * [cv.K[0, 0], cv.K[1, 1]] + cv.K[:2, 2]
        uv = np.clip(uv, -4 * w, 5 * w).astype(np.int32)
        cv2.fillConvexPoly(m, cv2.convexHull(uv), 1)
    return m.astype(bool)


@dataclass
class SceneData:
    """Per-image tensors for training/eval. Index j runs over (frame, camera) pairs."""
    tag: str
    frames: list                 # frame index of each image
    cams: list                   # camera name of each image
    prior: torch.Tensor          # [N,h,w] fp16 anchored depth at 1/prior_step res (0 = none)
    sky: torch.Tensor            # [N,h,w] bool, same grid
    prior_step: int
    init_means: torch.Tensor     # [M,3]
    init_rgb: torch.Tensor       # [M,3] 0..1
    init_size: torch.Tensor      # [M] metres
    test: list = field(default_factory=list)


@torch.no_grad()
def prepare(ds, test_every: int = 10, prior_step: int = 4, init_step: int = 2, voxel: float = 0.15,
            max_depth: float = 150.0, max_init: int = 800_000, cache_dir: str = "out/splat") -> SceneData:
    """One sequential pass of the live `anchored` source over the whole segment (its running scale
    needs consecutive frames). Cached per segment."""
    from .anchor import AnchoredSource

    tag = os.path.basename(ds.root.rstrip("/")).split("_")[0][:6]
    path = os.path.join(cache_dir, tag, "prior.pt")
    if os.path.exists(path):
        return SceneData(**torch.load(path))
    src = AnchoredSource()
    test = set(held_out_frames(len(ds), test_every))
    frames, cams, prior, sky, pts, rgb, size = [], [], [], [], [], [], []
    h0 = w0 = None
    t0 = time.perf_counter()
    for i in range(len(ds)):
        f = ds.frame(i)
        b = src(f)
        for k, c in enumerate(f.cams):
            cv = f.cams[c]
            h, w = cv.image.shape[:2]
            if h0 is None:
                h0, w0 = b.depth.shape[1:]
            d = b.depth[k, prior_step // 2::prior_step, prior_step // 2::prior_step]
            s = b.sky[k, prior_step // 2::prior_step, prior_step // 2::prior_step]
            frames.append(i)
            cams.append(c)
            prior.append(d.half())
            sky.append(s)
            if i in test:
                continue
            # init points: every init_step-th prior pixel, static and not sky
            st = prior_step * init_step
            dd = b.depth[k, st // 2:h:st, st // 2:w:st]
            v, u = torch.meshgrid(torch.arange(dd.shape[0], device=dd.device) * st + st // 2,
                                  torch.arange(dd.shape[1], device=dd.device) * st + st // 2, indexing="ij")
            mov = torch.as_tensor(box_mask(f, cv), device=dd.device)[v, u]
            ok = (dd > 0) & (dd < max_depth) & ~mov
            z, u, v = dd[ok], u[ok].float(), v[ok].float()
            K = torch.as_tensor(cv.K, dtype=torch.float32, device=z.device)
            T = torch.as_tensor(cv.T_cam_to_world, dtype=torch.float32, device=z.device)
            p = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
            pts.append(p @ T[:3, :3].T + T[:3, 3])
            rgb.append(torch.as_tensor(cv.image, device=z.device)[v.long(), u.long()].float() / 255)
            size.append(z * st / K[0, 0])
        if i % 20 == 0:
            print(f"prepare {i}/{len(ds)}  {time.perf_counter() - t0:.0f} s", flush=True)
    pts, rgb, size = torch.cat(pts), torch.cat(rgb), torch.cat(size)
    # voxel-thin, scaled with distance from the camera (far points are larger anyway): keep one per cell
    key = torch.floor(pts / torch.maximum(torch.full_like(size, voxel), size / 2)[:, None]).long()
    key = key[:, 0] * 73856093 ^ key[:, 1] * 19349663 ^ key[:, 2] * 83492791
    _, first = np.unique(key.cpu().numpy(), return_index=True)
    first = torch.as_tensor(first, device=pts.device)
    if len(first) > max_init:
        first = first[torch.randperm(len(first), device=pts.device)[:max_init]]
    hp = max(x.shape[0] for x in prior)
    wp = max(x.shape[1] for x in prior)
    P = torch.zeros((len(prior), hp, wp), dtype=torch.float16, device="cuda")
    S = torch.zeros((len(prior), hp, wp), dtype=torch.bool, device="cuda")
    for j, (d, s) in enumerate(zip(prior, sky)):
        P[j, :d.shape[0], :d.shape[1]] = d
        S[j, :s.shape[0], :s.shape[1]] = s
    data = dict(tag=tag, frames=frames, cams=cams, prior=P.cpu(), sky=S.cpu(), prior_step=prior_step,
                init_means=pts[first].cpu(), init_rgb=rgb[first].cpu(), init_size=size[first].cpu(),
                test=sorted(test))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(data, path)
    print(f"prepared {len(frames)} images, {len(first)} initial points ({len(pts)} before thinning)")
    del src
    torch.cuda.empty_cache()
    return SceneData(**data)


def _ssim_map(x, y, win: int = 11, sigma: float = 1.5):
    """x, y: [1,3,H,W] in 0..1 -> per-pixel SSIM [1,3,H,W] (Gaussian window, valid padding by reflection)."""
    g = torch.exp(-((torch.arange(win, device=x.device) - win // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    k = (g[:, None] * g[None]).expand(3, 1, win, win).contiguous()
    pad = lambda t: F.pad(t, [win // 2] * 4, mode="reflect")
    mu_x, mu_y = F.conv2d(pad(x), k, groups=3), F.conv2d(pad(y), k, groups=3)
    sxx = F.conv2d(pad(x * x), k, groups=3) - mu_x ** 2
    syy = F.conv2d(pad(y * y), k, groups=3) - mu_y ** 2
    sxy = F.conv2d(pad(x * y), k, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))


def rs_poses(cv):
    """(T at the first column read, T at the last) for a CamView with a rolling-shutter model, and
    the gsplat RollingShutterType: left-to-right or right-to-left column readout."""
    from gsplat.cuda._wrapper import RollingShutterType

    T0, T1 = cv.T_cam_to_world.copy(), cv.T_cam_to_world.copy()
    if cv.rs_dt1 >= 0:      # column x = 0 read first
        T0[:3, 3] += cv.rs_velocity * cv.rs_dt0
        T1[:3, 3] += cv.rs_velocity * (cv.rs_dt0 + cv.rs_dt1)
        return T0, T1, RollingShutterType.ROLLING_LEFT_TO_RIGHT
    T0[:3, 3] += cv.rs_velocity * (cv.rs_dt0 + cv.rs_dt1)   # x = 1 first
    T1[:3, 3] += cv.rs_velocity * cv.rs_dt0
    return T0, T1, RollingShutterType.ROLLING_RIGHT_TO_LEFT


class SplatModel:
    """Trainable Gaussians + per-camera colour transforms."""

    def __init__(self, means, rgb, size, cameras, sh_degree: int = 3, device="cuda"):
        n = len(means)
        C0 = 0.28209479177387814
        sh0 = ((rgb.clamp(0.01, 0.99) - 0.5) / C0)[:, None]
        self.params = torch.nn.ParameterDict({
            "means": means.float(),
            "scales": torch.log(size.float().clamp(0.01, 2.0))[:, None].repeat(1, 3),
            "quats": F.normalize(torch.randn(n, 4), dim=-1),
            "opacities": torch.logit(torch.full((n,), 0.5)),
            "sh0": sh0.float(),
            "shN": torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3),
        }).to(device)
        self.cameras = list(cameras)
        eye = torch.cat([torch.eye(3), torch.zeros(3, 1)], 1)
        self.color = torch.nn.Parameter(eye[None].repeat(len(self.cameras), 1, 1).to(device))
        self.sh_degree = sh_degree

    def apply_color(self, img, cam):
        A = self.color[self.cameras.index(cam)]
        return img @ A[:, :3].T + A[:, 3]

    @torch.no_grad()
    def gaussians(self, cam: str | None = "mean") -> dict:
        """Gaussians for wlr.render.render (SH colours).

        cam: bake that camera's colour transform into the SH coefficients ("mean" = the average of
        all cameras, for virtual views such as the chase camera; None = raw). Exact (up to gsplat's
        clamp of negative per-Gaussian colours), because the
        rendered colour is linear in the coefficients: A (sum_k Y_k c_k + 0.5) + b alpha
        = sum_k Y_k (A c_k) + (A 0.5 + b) alpha. Without it the chase view is washed out (the
        learned transforms scale colour by ~0.7)."""
        p = self.params
        sh = torch.cat([p["sh0"], p["shN"]], 1).clone()
        if cam is not None:
            A = self.color.mean(0) if cam == "mean" else self.color[self.cameras.index(cam)]
            sh = sh @ A[:, :3].T
            sh[:, 0] += (A[:, :3] @ torch.full((3,), 0.5, device=sh.device) + A[:, 3] - 0.5) / 0.28209479177387814
        return {"means": p["means"].detach(), "quats": F.normalize(p["quats"].detach(), dim=-1),
                "scales": torch.exp(p["scales"].detach()), "opacities": torch.sigmoid(p["opacities"].detach()),
                "colors": sh.detach()}

    def state_dict(self):
        return {"params": {k: v.detach().cpu() for k, v in self.params.items()},
                "color": self.color.detach().cpu(), "cameras": self.cameras, "sh_degree": self.sh_degree}

    @classmethod
    def load(cls, path, device="cuda"):
        s = torch.load(path)
        m = cls.__new__(cls)
        m.params = torch.nn.ParameterDict({k: v for k, v in s["params"].items()}).to(device)
        m.color = torch.nn.Parameter(s["color"].to(device))
        m.cameras, m.sh_degree = s["cameras"], s["sh_degree"]
        return m

    def render(self, cv, sh_degree=None, rolling_shutter: bool = False, background=None, colour=True):
        """Render CamView cv -> (rgb [H,W,3], depth [H,W] expected z, alpha [H,W]), differentiable."""
        from gsplat import rasterization

        p = self.params
        h, w = cv.image.shape[:2]
        dev = p["means"].device
        kw = {}
        if rolling_shutter and cv.rs_velocity is not None:
            T0, T1, kind = rs_poses(cv)
            view = torch.as_tensor(inv_T(T0), dtype=torch.float32, device=dev)[None]
            kw = dict(with_ut=True, with_eval3d=True, rolling_shutter=kind,
                      viewmats_rs=torch.as_tensor(inv_T(T1), dtype=torch.float32, device=dev)[None])
        else:
            view = torch.as_tensor(inv_T(cv.T_cam_to_world), dtype=torch.float32, device=dev)[None]
        K = torch.as_tensor(cv.K, dtype=torch.float32, device=dev)[None]
        colors = torch.cat([p["sh0"], p["shN"]], 1)
        out, alpha, info = rasterization(
            p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
            colors, view, K, w, h, sh_degree=self.sh_degree if sh_degree is None else sh_degree,
            near_plane=0.3, far_plane=1000.0, render_mode="RGB+ED", packed=False, **kw)
        rgb, depth, alpha = out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]
        if colour:
            rgb = self.apply_color(rgb, cv.name)
        if background is not None:
            rgb = rgb + (1 - alpha[..., None]) * torch.as_tensor(background, device=dev)
        return rgb, depth, alpha, info


@dataclass
class TrainConfig:
    iters: int = 30_000
    cap_max: int = 2_000_000
    sh_degree: int = 3
    ssim_weight: float = 0.2
    sky_weight: float = 0.05         # mean rendered opacity over sky pixels
    depth_weight: float = 0.1        # log-depth L1 against the anchored prior, decays to depth_final
    depth_final: float = 0.01
    opacity_reg: float = 0.01        # MCMC regularisers
    scale_reg: float = 0.01
    rolling_shutter: bool = False
    random_bg: bool = True
    lr_means: float = 1.6e-4         # times scene scale, decays x0.01
    noise_lr: float = 5e5            # MCMC position noise, divided by scene scale^2
    log_every: int = 500
    seed: int = 0


def scene_scale(ds) -> float:
    C = np.stack([ds.T_cam_to_world(i, c)[:3, 3] for i in range(len(ds)) for c in ds.cameras])
    return float(1.1 * np.linalg.norm(C - C.mean(0), axis=1).max())


def train(ds, data: SceneData, cfg: TrainConfig = TrainConfig(), log=print) -> SplatModel:
    from gsplat.strategy import MCMCStrategy

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = "cuda"
    model = SplatModel(data.init_means, data.init_rgb, data.init_size, ds.cameras, cfg.sh_degree)
    scale = scene_scale(ds)
    p = model.params
    lrs = {"means": cfg.lr_means * scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = {k: torch.optim.Adam([{"params": p[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    opt_color = torch.optim.Adam([model.color], lr=1e-3)
    # MCMC position noise is lr_means * noise_lr * covariance: with lr in scene units and covariance in
    # scene units squared it grows with scale^3. gsplat's default (5e5) assumes ~unit scenes; in
    # metres (scale ~70) it shook the Gaussians apart (loss rose after 1k iterations). Keep it scale-free.
    strategy = MCMCStrategy(cap_max=cfg.cap_max, refine_stop_iter=int(cfg.iters * 0.8),
                            noise_lr=cfg.noise_lr / scale ** 2)
    strategy.check_sanity(p, opt)
    state = strategy.initialize_state()

    test = set(data.test)
    train_idx = [j for j, fr in enumerate(data.frames) if fr not in test]
    # images on the GPU as uint8 (~1.6 GB for a 20 s segment at downscale 2); CamViews keep poses
    t0 = time.perf_counter()
    views, images, masks = {}, {}, {}
    for j in train_idx:
        fr, c = data.frames[j], data.cams[j]
        if fr not in views:
            views[fr] = ds.frame(fr)
        cv = views[fr].cams[c]
        images[j] = torch.as_tensor(cv.image, device=dev)
        masks[j] = torch.as_tensor(box_mask(views[fr], cv), device=dev)
        cv.image = None
    log(f"loaded {len(train_idx)} training images in {time.perf_counter() - t0:.0f} s; "
        f"{len(data.init_means)} initial Gaussians; scene scale {scale:.0f} m")
    prior, sky, ps = data.prior.to(dev), data.sky.to(dev), data.prior_step

    hist = []
    t0 = time.perf_counter()
    order = []
    for it in range(cfg.iters):
        if not order:
            order = list(rng.permutation(train_idx))
        j = order.pop()
        fr, c = data.frames[j], data.cams[j]
        cv = views[fr].cams[c]
        gt = images[j].float() / 255
        h, w = gt.shape[:2]
        cv.image = gt                                   # render() reads the size from it
        # random background each step: partly transparent surfaces can't lean on a fixed (black)
        # background, so the model is opaque wherever the photo has content and renders correctly
        # over any background (scored on grey, chase videos on light blue)
        rgb, depth, alpha, info = model.render(cv, sh_degree=min(it // 1000, cfg.sh_degree),
                                               rolling_shutter=cfg.rolling_shutter,
                                               background=torch.rand(3, device=dev) if cfg.random_bg else None)
        cv.image = None
        # sky (from the prior grid, upsampled nearest) and moving objects are not photometric targets
        sk = sky[j, :math.ceil(h / ps), :math.ceil(w / ps)].repeat_interleave(ps, 0).repeat_interleave(ps, 1)[:h, :w]
        keep = ~(sk | masks[j])
        km = keep[..., None].float()
        l1 = ((rgb - gt).abs() * km).sum() / (3 * km.sum()).clamp_min(1)
        x = torch.where(keep[..., None], rgb, gt).permute(2, 0, 1)[None]
        ssim = _ssim_map(x, gt.permute(2, 0, 1)[None])
        ssim = (ssim[0].mean(0) * keep).sum() / keep.sum().clamp_min(1)
        loss = (1 - cfg.ssim_weight) * l1 + cfg.ssim_weight * (1 - ssim)
        if cfg.sky_weight and sk.any():
            loss = loss + cfg.sky_weight * alpha[sk].mean()
        dw = cfg.depth_weight + (cfg.depth_final - cfg.depth_weight) * it / cfg.iters
        dp = prior[j, :math.ceil(h / ps), :math.ceil(w / ps)].float()
        dr = depth[ps // 2::ps, ps // 2::ps][:dp.shape[0], :dp.shape[1]]
        dm = (dp > 0) & (dr > 0.1) & keep[ps // 2::ps, ps // 2::ps][:dp.shape[0], :dp.shape[1]]
        ld = (torch.log(dr[dm]) - torch.log(dp[dm])).abs().mean() if dm.any() else depth.sum() * 0
        loss = loss + dw * ld
        loss = loss + cfg.opacity_reg * torch.sigmoid(p["opacities"]).mean() + cfg.scale_reg * torch.exp(p["scales"]).mean()
        loss.backward()
        lr_now = lrs["means"] * 0.01 ** (it / cfg.iters)
        for o in opt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        opt["means"].param_groups[0]["lr"] = lr_now
        if it > 1000:                               # colour transforms only after geometry settles
            opt_color.step()
        opt_color.zero_grad(set_to_none=True)
        strategy.step_post_backward(p, opt, state, it, info, lr=lr_now)
        hist.append((float(l1), float(ssim), float(ld)))
        if (it + 1) % cfg.log_every == 0:
            a = np.mean(hist[-cfg.log_every:], 0)
            el = time.perf_counter() - t0
            log(f"it {it + 1:6d}  l1 {a[0]:.4f}  ssim {a[1]:.3f}  logdepth {a[2]:.3f}  "
                f"n {len(p['means']) / 1e6:.2f}M  {el / (it + 1) * 1000:.0f} ms/it  "
                f"eta {el / (it + 1) * (cfg.iters - it - 1) / 60:.0f} min  "
                f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
    model.train_seconds = time.perf_counter() - t0
    return model
