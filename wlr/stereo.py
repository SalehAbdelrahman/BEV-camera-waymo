"""Motion stereo: classical multi-view depth from each camera's own previous frames (milestone 4).

Camera-only and deterministic: the vehicle poses give each camera a baseline between frames
(~0.6 m at 6 m/s, 10 Hz). Side cameras move perpendicular to their optical axis, a clean
lateral stereo pair; the front camera moves along its axis, so depth is unresolvable near the
focus of expansion and is masked there.

Per camera and frame (GPU, batched over depth planes):
  1. Sources: the most recent previous frames of the same camera whose centre moved
     min_baseline..max_baseline metres (up to n_src of them). None -> no depth.
  2. Plane sweep: n_planes depths uniform in inverse depth over [d_min, d_max]. For a reference
     pixel ray r and plane depth d, the source pixel is K_s (d R r + t) / z: linear in d, so all
     planes come from two per-pixel vectors.
  3. Cost: 1 - ZNCC over a win x win window (box filters), averaged over the sources that see
     the pixel. ZNCC tolerates exposure changes between frames.
  4. Semi-global matching (sgm=True): the cost volume is aggregated along 4 paths with penalties
     p1 (one-plane step) and p2 (larger jump). Textureless pixels (std < min_texture) get a flat
     cost, so the paths fill them from textured neighbours. All cameras share one batched scan,
     replayed as a CUDA graph (sgm_aggregate_many).
  5. Winner-take-all + parabola sub-plane refinement in inverse depth.
  6. Rejected (depth 0): ambiguous (another minimum more than 2 planes away within uniqueness of
     the best), too little parallax (the sweep moves the pixel < min_sweep px in every source),
     range end, sky, speckles (connected islands < speckle_size px that differ from their
     surroundings), and, for textured pixels, weak raw match (cost > max_cost) and inconsistent
     (a source that sees the whole sweep picks a plane more than `consistency` away from the
     joint winner; with a single source the cost threshold is stricter instead). With sgm=False
     every pixel takes every test, textureless ones are rejected.
  7. Hole filling (fill_gap > 0): rejected pixels between measured ones on the same surface get
     inverse depth interpolated from them along rows and columns (wlr.densify.fill_holes); open
     regions (sky, image borders, depth edges) are never bridged. self.filled marks them.

Rolling shutter: Waymo's cameras read out COLUMNS right to left over ~44 ms. For the side
cameras that is along the direction of travel, so at 6 m/s the camera centre moves ~0.26 m
across one image, against a ~0.6 m stereo baseline. With image_timing.npz
(extract/extract_timing.py) each column gets its own camera centre in the sweep, for the
reference and the sources (rolling_shutter=True).
"""
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .recon import DepthBatch, _pad_batch

_PROJECT = _COST = _SGM_STEP = None


def _kernels(compile_: bool):
    """torch.compile fuses the ~10 memory-bound elementwise passes over the [D,H,W] cost volume.
    Falls back to eager PyTorch if compilation is unavailable."""
    global _PROJECT, _COST, _SGM_STEP
    if _PROJECT is not None:
        return
    _PROJECT, _COST, _SGM_STEP = _project, _cost, _sgm_step
    if compile_:
        try:
            import torch._inductor.config as inductor_config
            # compile in-process: inductor's default worker pool forks, which crashed (SIGFPE) in the
            # viewer, a process that already runs viser's server threads
            inductor_config.compile_threads = 1
            _PROJECT = torch.compile(_project, dynamic=False)
            _COST = torch.compile(_cost, dynamic=False)
            _SGM_STEP = torch.compile(_sgm_step, dynamic=False)
        except Exception as e:      # noqa: BLE001
            print(f"[stereo] torch.compile unavailable ({e}); running eager")


def _gray(img: np.ndarray, scale: float, device) -> torch.Tensor:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if scale != 1:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return torch.as_tensor(g, device=device).float() / 255.0


REASONS = ("valid", "no parallax", "textureless", "weak match", "ambiguous", "range end",
           "inconsistent", "speckle", "sky", "no baseline")


def _rs(cv):
    return None if getattr(cv, "rs_velocity", None) is None else (cv.rs_velocity, cv.rs_dt0, cv.rs_dt1)


def _project(depths, A, b, k0, s0, ks, ss, Ws: int, Hs: int):
    """Source pixel of every (plane, reference pixel). P = d K_s R r + K_s t, plus the rolling-
    shutter centre offsets: + s0(u) k0 for the reference column, - ss(us) ks for the source column
    (one fixed-point step, ss(x) = ss[0] + ss[1] x; a tensor so per-frame values don't trigger
    recompiles). Returns us, vs [D,H,W] and inside."""
    dd = depths[:, None, None]
    Pz = dd * A[..., 2] + b[2] + s0 * k0[2]
    Pu = dd * A[..., 0] + b[0] + s0 * k0[0]
    Pv = dd * A[..., 1] + b[1] + s0 * k0[1]
    us = Pu / Pz.clamp_min(1e-6)
    sx = ss[0] + ss[1] * (us / (Ws - 1)).clamp(0, 1)
    z = Pz - sx * ks[2]
    us = (Pu - sx * ks[0]) / z.clamp_min(1e-6)
    vs = (Pv - sx * ks[1]) / z.clamp_min(1e-6)
    inside = (z > 0.1) & (us >= 0) & (us <= Ws - 1) & (vs >= 0) & (vs <= Hs - 1)
    return us, vs, inside


def _cost(warped, r, mu_r, sd_r, win: int):
    """1 - ZNCC over win x win windows, [D,1,H,W] warped source vs [1,1,H,W] reference -> [D,H,W]."""
    mu_w = _box(warped, win)
    sd_w = (_box(warped * warped, win) - mu_w ** 2).clamp_min(0).sqrt()
    cov = _box(warped * r, win) - mu_w * mu_r
    zncc = cov / (sd_w * sd_r).clamp_min(1e-4)
    return (1 - zncc[:, 0].float()).clamp(0, 2)


def _sgm_step(prev, c, p1, p2):
    """One step along every SGM path at once. prev, c: [P,D,N] (paths, planes, pixels across the
    scan). L(p,d) = C(p,d) + min(L(p-r,d), L(p-r,d+-1) + P1, min_k L(p-r,k) + P2) - min_k L(p-r,k)."""
    m = prev.amin(1, keepdim=True)
    big = torch.full_like(prev[:, :1], 1e4)
    nb = torch.minimum(torch.cat([prev[:, 1:], big], 1), torch.cat([big, prev[:, :-1]], 1))
    return c + torch.minimum(torch.minimum(prev, nb + p1), m + p2) - m


class _SGMScan:
    """SGM for B cost volumes [B,D,H,W] (zero-padded to a common H x W), captured once as a CUDA
    graph and replayed: the scan is ~500 dependent steps, and launched one by one their CPU
    overhead would dwarf the GPU work. Copy costs into .cost, call run(), read .S.

    No data is rearranged per path: the vertical paths step over rows of the volume as it is, the
    horizontal ones over rows of one transposed copy, and the reversed directions index from the
    far end. Zero padding is harmless wherever a path meets it first: a flat cost adds no
    preference, so the path effectively starts at the first real pixel. Path costs are stored in
    fp16 (they stay below ~flat + P2, well within its resolution)."""

    def __init__(self, B, D, H, W, device, p1: float, p2: float, dtype=torch.float16):
        z = lambda *shape: torch.zeros(shape, device=device, dtype=dtype)
        self.cost = z(B, D, H, W)
        self.cost_t = z(B, D, W, H)
        self.Lv = [z(B, D, H, W), z(B, D, H, W)]          # top->bottom, bottom->top
        self.Lh = [z(B, D, W, H), z(B, D, W, H)]          # left->right, right->left (transposed)
        self.S = torch.zeros((B, D, H, W), device=device)
        self.p1 = torch.tensor(p1, device=device, dtype=dtype)
        self.p2 = torch.tensor(p2, device=device, dtype=dtype)
        self.graph = None
        if str(device).startswith("cuda"):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):                   # warm-up (compilation) outside the capture
                    self._scan()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._scan()

    def _scan(self):
        step = _SGM_STEP or _sgm_step
        self.cost_t.copy_(self.cost.transpose(2, 3))
        for vol, (La, Lb) in ((self.cost, self.Lv), (self.cost_t, self.Lh)):
            n = vol.shape[2]
            La[:, :, 0].copy_(vol[:, :, 0])
            Lb[:, :, n - 1].copy_(vol[:, :, n - 1])
            for x in range(1, n):
                La[:, :, x].copy_(step(La[:, :, x - 1], vol[:, :, x], self.p1, self.p2))
                y = n - 1 - x
                Lb[:, :, y].copy_(step(Lb[:, :, y + 1], vol[:, :, y], self.p1, self.p2))
        self.S.copy_(self.Lv[0].float() + self.Lv[1] + (self.Lh[0].float() + self.Lh[1]).transpose(2, 3))

    def run(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            self._scan()


_SCANS = {}


def sgm_aggregate_many(costs, p1: float, p2: float, slots: int | None = None):
    """Semi-global matching over 4 paths (left->right, right->left, top->bottom, bottom->top) for
    several cost volumes at once. costs: list of [D,H_b,W_b] -> list of summed path costs.
    slots: batch size the graph is built for (unused slots stay zero), so a frame where some camera
    has no baseline reuses the same graph instead of capturing (and allocating) another."""
    D = costs[0].shape[0]
    H = max(c.shape[1] for c in costs)
    W = max(c.shape[2] for c in costs)
    B = max(slots or 0, len(costs))
    key = (B, D, H, W, str(costs[0].device), p1, p2)
    if key not in _SCANS:
        _SCANS[key] = _SGMScan(B, D, H, W, costs[0].device, p1, p2)
    sc = _SCANS[key]
    sc.cost.zero_()
    for i, c in enumerate(costs):
        sc.cost[i, :, :c.shape[1], :c.shape[2]] = c
    sc.run()
    return [sc.S[i, :, :c.shape[1], :c.shape[2]] for i, c in enumerate(costs)]


def sgm_aggregate(cost: torch.Tensor, p1: float, p2: float) -> torch.Tensor:
    """sgm_aggregate_many for a single cost volume [D,H,W]."""
    return sgm_aggregate_many([cost], p1, p2)[0]


def _box(x: torch.Tensor, k: int) -> torch.Tensor:
    """k x k mean, separable (two 1-D passes: 2k instead of k^2 reads per pixel). Border windows
    average only the pixels inside the image, exactly like the 2-D version."""
    x = F.avg_pool2d(x, (1, k), stride=1, padding=(0, k // 2), count_include_pad=False)
    return F.avg_pool2d(x, (k, 1), stride=1, padding=(k // 2, 0), count_include_pad=False)


class MotionStereo:
    camera_only = True

    def __init__(self, scale: float = 0.5, stride: int = 2, n_planes: int = 128, d_min: float = 1.5,
                 d_max: float = 80.0, win: int = 9, n_src: int = 2, min_baseline: float = 0.3,
                 max_baseline: float = 2.0, max_gap: int = 8, max_cost: float = 0.55,
                 uniqueness: float = 0.9, min_texture: float = 0.01, min_sweep: float = 12.0,
                 consistency: int = 2, single_max_cost: float = 0.2, rolling_shutter: bool = True,
                 speckle_size: int = 100, speckle_diff: int = 16, sgm: bool = True, p1: float = 0.2,
                 p2: float = 2.0, flat_cost: float = 0.0, fill_gap: int = 16, fill_same_surface: float = 0.1,
                 compile_: bool = True,
                 sky_mask: bool = True, device: str = "cuda"):
        """scale: working resolution relative to the loaded images (0.5 of 1/2-res = 1/4 full res).
        stride: Gaussian subsampling of the working grid (2 -> 1/8 full res like the other sources)."""
        self.name = "mvs"
        self.scale, self.stride, self.device = scale, stride, device
        self.n_planes, self.d_min, self.d_max, self.win = n_planes, d_min, d_max, win
        self.n_src, self.min_baseline, self.max_baseline, self.max_gap = n_src, min_baseline, max_baseline, max_gap
        self.max_cost, self.uniqueness, self.min_texture, self.min_sweep = max_cost, uniqueness, min_texture, min_sweep
        self.consistency, self.single_max_cost = consistency, single_max_cost
        self.rolling_shutter = rolling_shutter
        self.speckle_size, self.speckle_diff = speckle_size, speckle_diff
        self.sgm, self.p1, self.p2, self.flat_cost = sgm, p1, p2, flat_cost
        self.fill_gap, self.fill_same_surface = fill_gap, fill_same_surface
        _kernels(compile_)
        self.hist = {}                     # camera -> deque of (frame index, gray, K, T)
        self.last_index = None
        self.timing = {}
        if sky_mask:
            from .sky import SkySegmenter
            self.sky = SkySegmenter()
        else:
            self.sky = None

    def reset(self):
        self.hist.clear()
        self.last_index = None

    def _sources(self, cam, T):
        out = []
        for idx, g, K, Ts, rs in reversed(self.hist.get(cam, ())):
            b = np.linalg.norm(Ts[:3, 3] - T[:3, 3])
            if self.min_baseline <= b <= self.max_baseline:
                out.append((g, K, Ts, rs if self.rolling_shutter else None))
                if len(out) == self.n_src:
                    break
        return out

    @torch.no_grad()
    def depth_one(self, ref: torch.Tensor, K: np.ndarray, T: np.ndarray, sources, rs=None) -> torch.Tensor:
        """Reference gray [H,W], K, T (cam->world); sources [(gray, K, T, rs)] -> depth [H,W] (0 = none).
        rs: rolling shutter (velocity [3], dt0, dt1) or None: the camera centre for column fraction x
        is offset by velocity * (dt0 + dt1 x), for the reference and for every source.
        (__call__ runs _match for every camera, one batched SGM, then _decide.)"""
        m = self._match(ref, K, T, sources, rs)
        if m is None:
            return self._no_depth(ref.shape)
        agg = sgm_aggregate(m["sgm_in"], self.p1, self.p2) if self.sgm else m["raw"]
        return self._decide(m, agg)

    def _no_depth(self, shape):
        self.last_reason = torch.full(shape, REASONS.index("no baseline"), dtype=torch.uint8, device=self.device)
        return torch.zeros(shape, device=self.device)

    def _match(self, ref, K, T, sources, rs=None):
        """Plane sweep + ZNCC cost volume for one camera; None without sources."""
        dev = self.device
        H, W = ref.shape
        if not sources:
            return None
        inv = torch.linspace(1 / self.d_max, 1 / self.d_min, self.n_planes, device=dev)   # [D]
        depths = 1 / inv
        v, u = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(),
                              indexing="ij")
        Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
        rays = torch.stack([(u - Kt[0, 2]) / Kt[0, 0], (v - Kt[1, 2]) / Kt[1, 1], torch.ones_like(u)], -1)

        m0 = ref.float().mean()
        r = (ref.float() - m0)[None, None]                                  # centred: well-conditioned variances
        mu_r = _box(r, self.win)
        sd_r = (_box(r * r, self.win) - mu_r ** 2).clamp_min(0).sqrt()
        cost_sum = torch.zeros((self.n_planes, H, W), device=dev)
        n_seen = torch.zeros((self.n_planes, H, W), device=dev)
        sweep = torch.zeros((H, W), device=dev)
        k_src, ok_src = [], []                                              # per-source winners
        for g, Ks, Ts, rs_s in sources:
            Hs, Ws = g.shape
            Trel = np.linalg.inv(Ts) @ T                                     # ref cam -> src cam
            R = torch.as_tensor(Trel[:3, :3], dtype=torch.float32, device=dev)
            t = torch.as_tensor(Trel[:3, 3], dtype=torch.float32, device=dev)
            Kst = torch.as_tensor(Ks, dtype=torch.float32, device=dev)
            A = rays @ R.T @ Kst.T                                          # [H,W,3]: K_s R r
            b = Kst @ t                                                     # [3]:     K_s t
            Rws = torch.as_tensor(np.linalg.inv(Ts)[:3, :3], dtype=torch.float32, device=dev)
            zero3 = torch.zeros(3, device=dev)
            k0 = Kst @ Rws @ torch.as_tensor(rs[0], dtype=torch.float32, device=dev) if rs is not None else zero3
            s0 = rs[1] + rs[2] * (u[0] / max(W - 1, 1)) if rs is not None else torch.zeros(W, device=dev)
            ks = Kst @ Rws @ torch.as_tensor(rs_s[0], dtype=torch.float32, device=dev) if rs_s is not None else zero3
            ss = torch.tensor([rs_s[1], rs_s[2]] if rs_s is not None else [0.0, 0.0], device=dev)
            us, vs, inside = _PROJECT(depths, A, b, k0, s0, ks, ss, Ws, Hs)
            sweep = torch.maximum(sweep, torch.hypot(us[0] - us[-1], vs[0] - vs[-1]))
            grid = torch.stack([us / (Ws - 1) * 2 - 1, vs / (Hs - 1) * 2 - 1], -1)
            warped = F.grid_sample((g.float() - m0)[None, None].expand(self.n_planes, 1, Hs, Ws), grid,
                                   mode="bilinear", padding_mode="border", align_corners=True)   # [D,1,H,W]
            c = _COST(warped, r, mu_r, sd_r, self.win)
            del warped, grid, us, vs
            cost_sum += torch.where(inside, c, torch.zeros_like(c))
            n_seen += inside.float()
            k_src.append(torch.where(inside, c, torch.full_like(c, 9.0)).argmin(0))
            ok_src.append(inside.all(0))
        cost = torch.where(n_seen > 0, cost_sum / n_seen.clamp_min(1), torch.full_like(cost_sum, 2.0))
        textured = sd_r[0, 0] >= self.min_texture
        # SGM input: a flat patch's ZNCC is noise, so it gets no preference (flat_cost on every
        # plane) and the paths carry depth in from textured neighbours instead
        sgm_in = torch.where(textured, cost, torch.full_like(cost, self.flat_cost)) if self.sgm else None
        return dict(raw=cost, sgm_in=sgm_in, textured=textured, sweep=sweep, k_src=k_src, ok_src=ok_src,
                    inv=inv, n_sources=len(sources))

    def _decide(self, m, cost):
        """Winner-take-all on cost (the SGM sum, or the raw volume), refinement, rejection tests."""
        dev = self.device
        raw, textured, sweep, k_src, ok_src, inv = (m[k] for k in ("raw", "textured", "sweep", "k_src", "ok_src", "inv"))
        best, k = cost.min(0)                                               # [H,W]
        # sub-plane refinement (parabola through the neighbours) in inverse depth
        kc = k.clamp(1, self.n_planes - 2)
        c0 = cost.gather(0, (kc - 1)[None])[0]
        c1 = cost.gather(0, kc[None])[0]
        c2 = cost.gather(0, (kc + 1)[None])[0]
        den = c0 - 2 * c1 + c2
        off = torch.where(den > 1e-6, 0.5 * (c0 - c2) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
        step = inv[1] - inv[0]
        inv_best = inv[kc] + off * step
        # uniqueness: best cost outside +-2 planes of the winner
        far = (torch.arange(self.n_planes, device=dev)[:, None, None] - k[None]).abs() > 2
        second = torch.where(far, cost, torch.full_like(cost, 9.0)).min(0).values
        # rejection tests, in the order REASONS lists them; reason = first test a pixel fails
        consistent = torch.ones_like(best, dtype=torch.bool)
        for ks, oks in zip(k_src, ok_src):  # every source that sees the whole sweep picks ~the same plane
            consistent &= ~oks | ((ks - k).abs() <= self.consistency)
        max_cost = self.single_max_cost if m["n_sources"] == 1 else self.max_cost
        if self.sgm:
            # SGM fills textureless pixels from their neighbours; the per-pixel tests (texture,
            # raw match quality at the chosen plane, per-source agreement) apply where there is
            # texture to test
            raw_best = raw.gather(0, k[None])[0]
            tests = [sweep >= self.min_sweep,
                     torch.ones_like(textured),
                     ~textured | (raw_best <= max_cost),
                     best <= self.uniqueness * second,
                     (k > 0) & (k < self.n_planes - 1),
                     ~textured | consistent]
        else:
            tests = [sweep >= self.min_sweep,                               # parallax
                     textured,                                              # texture
                     best <= max_cost,                                      # match quality
                     best <= self.uniqueness * second,                      # unambiguous
                     (k > 0) & (k < self.n_planes - 1),                     # not pinned to the range ends
                     consistent]
        reason = torch.zeros_like(k, dtype=torch.uint8)
        for code, t in enumerate(tests, start=1):
            reason = torch.where((reason == 0) & ~t, torch.full_like(reason, code), reason)
        ok = reason == 0
        depth = torch.where(ok, 1 / inv_best, torch.zeros_like(inv_best))
        if self.speckle_size:
            # drop small islands that disagree with their surroundings (cv2.filterSpeckles on
            # inverse depth quantised so speckle_diff ~ 2 plane steps)
            q = (torch.where(ok, inv_best, torch.zeros_like(inv_best)) / step * 8).round().short().cpu().numpy()
            cv2.filterSpeckles(q, 0, self.speckle_size, self.speckle_diff)
            kept = torch.as_tensor(q, device=dev) > 0
            reason = torch.where(ok & ~kept, torch.full_like(reason, len(tests) + 1), reason)
            depth = torch.where(kept, depth, torch.zeros_like(depth))
        self.last_reason = reason
        return depth

    @torch.no_grad()
    def __call__(self, f) -> DepthBatch:
        import time
        if self.last_index is not None and not (0 < f.index - self.last_index <= self.max_gap):
            self.reset()                                                    # seek: history invalid
        self.last_index = f.index
        cams = list(f.cams.values())
        t0 = time.perf_counter()
        depths, rgbs, Ks, grays, reasons, matches = [], [], [], [], [], []
        for cv in cams:
            g = _gray(cv.image, self.scale, self.device)
            K = cv.K.copy()
            K[:2] *= self.scale
            rs = _rs(cv) if self.rolling_shutter else None
            matches.append(self._match(g, K, cv.T_cam_to_world, self._sources(cv.name, cv.T_cam_to_world), rs))
            grays.append(g)
            Ks.append(K)
            h, w = g.shape
            rgbs.append(cv2.resize(cv.image, (w, h), interpolation=cv2.INTER_AREA))
        # one SGM scan for every camera that has a cost volume (graph sized for all cameras)
        have = [m for m in matches if m is not None]
        aggs = iter(sgm_aggregate_many([m["sgm_in"] for m in have], self.p1, self.p2, slots=len(cams))
                    if self.sgm and have else [m["raw"] for m in have])
        for g, m in zip(grays, matches):
            depths.append(self._no_depth(g.shape) if m is None else self._decide(m, next(aggs)))
            reasons.append(self.last_reason)
        del matches, have, aggs
        measured = [d > 0 for d in depths]
        if self.fill_gap:
            # holes left after matching: interpolate from the nearest measured pixels on the same
            # surface (wlr.densify.fill_holes); before the sky mask, which clears the sky again
            from .densify import fill_holes
            Hm, Wm = max(d.shape[0] for d in depths), max(d.shape[1] for d in depths)
            pad = torch.zeros((len(depths), Hm, Wm), device=self.device)   # one batched call; the zero
            for b, d in enumerate(depths):                                # padding is an open border,
                pad[b, :d.shape[0], :d.shape[1]] = d                      # never filled from
            pad = fill_holes(pad, self.fill_gap, self.fill_same_surface)
            depths = [pad[b, :d.shape[0], :d.shape[1]] for b, d in enumerate(depths)]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        sky_all = None
        if self.sky is not None:
            skies = self.sky([cv.image for cv in cams])
            sky_all = []
            for d, s in zip(depths, skies):
                s = F.interpolate(s[None, None].float(), d.shape, mode="nearest")[0, 0] > 0.5
                sky_all.append(s)
            depths = [torch.where(s, torch.zeros_like(d), d) for d, s in zip(depths, sky_all)]
            reasons = [torch.where(s, torch.full_like(r, REASONS.index("sky")), r) for r, s in zip(reasons, sky_all)]
        self.reasons = {cv.name: r for cv, r in zip(cams, reasons)}     # per-pixel rejection reason (REASONS)
        self.filled = {cv.name: (d > 0) & ~m for cv, d, m in zip(cams, depths, measured)}   # interpolated pixels
        for cv, g, K in zip(cams, grays, Ks):
            q = self.hist.setdefault(cv.name, deque(maxlen=self.max_gap))
            q.append((f.index, g, K, cv.T_cam_to_world, _rs(cv)))
        H = max(d.shape[0] for d in depths)
        W = max(d.shape[1] for d in depths)
        D = torch.zeros((len(cams), H, W), device=self.device)
        S = torch.zeros((len(cams), H, W), dtype=torch.bool, device=self.device)
        for b, d in enumerate(depths):
            D[b, :d.shape[0], :d.shape[1]] = d
            if sky_all is not None:
                S[b, :d.shape[0], :d.shape[1]] = sky_all[b]
        self.timing = {"stereo_ms": (t1 - t0) * 1000}
        return DepthBatch(D, _pad_batch(rgbs, H, W, np.uint8), np.stack(Ks),
                          np.stack([cv.T_cam_to_world for cv in cams]), self.stride,
                          S if sky_all is not None else None)
