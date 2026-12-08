"""Ego vehicle model: a procedural Waymo-style Jaguar I-PACE with its roof sensor suite.

Built in the vehicle frame (x forward, y left, z up; origin on the ground at the rear axle).
Proportions were read off a side-view reference render (~67 px/m): 4.65 m long, 2.0 m wide,
1.6 m roof, 2.99 m wheelbase, fastback roof down to a rear spoiler. The roof lidar dome is
centred over the dataset's camera mounts (x ~1.5 m, z ~2.1 m) so the frusta sit on it.

Note: the 2019 Waymo Open Dataset was recorded with Chrysler Pacificas; this model is a
stylised stand-in, not the recording vehicle.

The model is a list of parts, each one trimesh mesh with one flat colour, so it renders the
same in viser (add_mesh_simple per part) and in gsplat videos (ego_gaussians: area-sampled
flat surfels with baked car-relative lighting, so the car occludes and is occluded correctly
in the same rasteriser as the reconstruction).

    python -m wlr.ego out/ego.glb        # export for inspection in any glTF viewer
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import trimesh

from .gaussians import rotmat_to_quat

WHITE = (232, 232, 228)
GLASS = (22, 26, 32)
TRIM = (38, 38, 40)
TAIL = (190, 25, 30)
LIGHT = (55, 57, 62)
TYRE = (24, 24, 26)
RIM = (200, 202, 206)
SENSOR = (215, 216, 218)
LIDAR = (60, 62, 66)
BLUE = (35, 60, 210)
AMBER = (175, 120, 40)

WHEELBASE, TRACK, TYRE_R, TYRE_W = 2.99, 1.66, 0.37, 0.24
X_REAR, X_FRONT = -0.95, 3.70
ARCH_R = 0.45
DIMS = (X_FRONT - X_REAR, 2.0, 2.12)    # bounding box incl. sensor dome, for --ego-model files


@dataclass
class Part:
    name: str
    mesh: trimesh.Trimesh
    color: tuple
    pivot: tuple | None = None      # wheel centre: the part spins about the y axis through it


# ---- body: lofted cross-sections along x ----------------------------------------------------
_TOP = np.array([(-0.95, 1.00), (-0.92, 1.20), (-0.75, 1.36), (-0.48, 1.45), (-0.20, 1.52),
                 (0.12, 1.60), (0.80, 1.61), (1.32, 1.57), (2.00, 1.40), (2.51, 1.20), (3.00, 1.08),
                 (3.40, 1.00), (3.62, 0.92), (3.70, 0.80)])
_BOT = np.array([(-0.95, 0.45), (-0.80, 0.32), (-0.50, 0.28), (3.40, 0.28), (3.62, 0.38), (3.70, 0.45)])
_BELT = np.array([(-0.95, 1.14), (0.0, 1.12), (2.5, 1.09), (3.7, 1.09)])


def _smooth(x, y, sigma):
    k = np.exp(-0.5 * (np.arange(-30, 31) * (x[1] - x[0]) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(y, 30, mode="edge"), k, mode="valid")


def profiles(xs: np.ndarray):
    """Side-profile curves at stations xs: top, floor, side bottom (raised by the wheel arches),
    belt, half widths."""
    fine = np.linspace(X_REAR, X_FRONT, 1000)
    zt = np.interp(xs, fine, _smooth(fine, np.interp(fine, *_TOP.T), 0.06))
    zb = np.interp(xs, *_BOT.T)
    zl = zb.copy()
    for xw in (0.0, WHEELBASE):
        d = np.abs(xs - xw)
        arch = TYRE_R + np.sqrt(np.clip(ARCH_R ** 2 - d ** 2, 0, None))
        zl = np.where(d < ARCH_R, np.maximum(zl, arch), zl)
    belt = np.minimum(np.interp(xs, *_BELT.T), zt - 0.08)
    u = np.abs((xs - (X_REAR + X_FRONT) / 2) / ((X_FRONT - X_REAR) / 2))
    w = np.maximum(1.0 * (1 - np.clip(u, 0, 1) ** 6) ** (1 / 6), 0.80)
    h = np.clip((zt - belt) / 0.45, 0, 1)
    wt = w * (0.90 - 0.24 * h)
    return zt, zb, zl, belt, w, wt


WELL = 0.36     # wheel-well depth in from the body side


def _chaikin(p: np.ndarray, n: int = 2) -> np.ndarray:
    for _ in range(n):
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.concatenate([p[:1], np.stack([q, r], 1).reshape(-1, 2), p[-1:]])
    return p


def _resample(p: np.ndarray, n: int) -> np.ndarray:
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def _section(zt, zb, zl, belt, w, wt, n: int):
    """Closed cross-section (y, z) ring: bottom centre -> right side -> roof -> left side.
    Over a wheel the outer WELL metres of the floor step up to the arch height zl, leaving a
    closed wheel well instead of a tunnel through the car."""
    zs = max(belt, zl + 0.17)
    zt = max(zt, zs + 0.06)
    wi = w - WELL
    half = np.array([(0, zb), (wi, zb), (wi, zl), (w - 0.10, zl), (w - 0.02, zl + 0.06), (w, zl + 0.16), (w, zs - 0.04),
                     (w - 0.015, zs), (wt + 0.05, zt - 0.08), (wt - 0.12, zt - 0.01), (0, zt)])
    half = _chaikin(half, 1)
    full = np.concatenate([half, half[-2::-1] * [-1, 1]])      # right side up, left side down
    return _resample(full, n + 1)[:-1]                          # drop the duplicated start


def _body_mesh(n_x: int = 140, n_ring: int = 96) -> trimesh.Trimesh:
    t = np.linspace(0, 1, n_x)
    xs = X_REAR + (X_FRONT - X_REAR) * (0.5 - 0.5 * np.cos(np.pi * t))   # denser at the ends
    rings = []
    for x, *p in zip(xs, *profiles(xs)):
        yz = _section(*p, n_ring)
        rings.append(np.column_stack([np.full(n_ring, x), yz[:, 0], yz[:, 1]]))
    V = np.concatenate(rings)
    F = []
    for i in range(n_x - 1):
        a, b = i * n_ring, (i + 1) * n_ring
        for j in range(n_ring):
            j2 = (j + 1) % n_ring
            F += [(a + j, b + j, b + j2), (a + j, b + j2, a + j2)]
    for i, flip in ((0, True), (n_x - 1, False)):                       # end caps
        c = len(V)
        V = np.vstack([V, rings[i].mean(0)])
        for j in range(n_ring):
            f = (c, i * n_ring + j, i * n_ring + (j + 1) % n_ring)
            F.append(f[::-1] if flip else f)
    m = trimesh.Trimesh(V, np.array(F), process=False)
    if m.volume < 0:                                  # rings run the other way round: flip winding
        m.invert()
    return m


def _body_colour(c: np.ndarray, n: np.ndarray) -> list:
    x, y, z = c.T
    ay, ny = np.abs(y), np.abs(n[:, 1])
    zt, zb, zl, belt, w, wt = profiles(x)
    col = np.full(len(c), "white", dtype=object)
    col[z < zb + 0.06] = "trim"
    for xw in (0.0, WHEELBASE):
        col[(np.hypot(x - xw, z - TYRE_R) < ARCH_R + 0.05) & ((ny > 0.3) | (n[:, 2] < -0.5))] = "trim"
    col[(ny > 0.6) & (z > 0.38) & (z < 0.45) & (x > 0.45) & (x < 2.55)] = "trim"      # door stripe
    col[(x > 3.55) & (ay < 0.42) & (z > 0.42) & (z < 0.74)] = "trim"                  # grille
    col[(x > 3.38) & (ay > 0.30) & (ay < 0.90) & (z > 0.74) & (z < 0.86) & (n[:, 0] > 0.35)] = "light"
    col[(x < -0.78) & (z > 1.02) & (z < 1.09) & ((n[:, 0] < -0.3) | (ay > 0.6))] = "tail"
    glass = (z > belt + 0.015) & (x > -0.82) & (x < 2.52)
    glass &= ~((x < -0.25) & (ny > 0.5))                                              # white C-pillar
    col[glass] = "glass"
    return col


# ---- other parts --------------------------------------------------------------------------
def _box(center, size, color, name):
    return Part(name, trimesh.creation.box(extents=size, transform=trimesh.transformations.translation_matrix(center)), color)


def _cyl_z(center, r, h, color, name, sections=40):
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    m.apply_translation(center)
    return Part(name, m, color)


def _rounded_slab(center, lx, ly, h, color, name, p=4.0, n=64):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    xy = np.stack([np.sign(c) * np.abs(c) ** (2 / p) * lx / 2, np.sign(s) * np.abs(s) ** (2 / p) * ly / 2], 1)
    return Part(name, _prism(xy + center[:2], center[2], center[2] + h), color)


def _prism(xy: np.ndarray, z0: float, z1: float) -> trimesh.Trimesh:
    """Closed prism over a convex counter-clockwise polygon (no shapely / triangulation needed)."""
    n = len(xy)
    V = np.concatenate([np.column_stack([xy, np.full(n, z0)]), np.column_stack([xy, np.full(n, z1)]),
                        [[*xy.mean(0), z0], [*xy.mean(0), z1]]])
    F = []
    for j in range(n):
        k = (j + 1) % n
        F += [(j, k, n + k), (j, n + k, n + j), (2 * n, k, j), (2 * n + 1, n + j, n + k)]
    return trimesh.Trimesh(V, F, process=False)


def _wheel(xw, side):
    y = side * TRACK / 2
    R = trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0))
    tyre = trimesh.creation.cylinder(radius=TYRE_R, height=TYRE_W, sections=48, transform=R)
    tyre.apply_translation((xw, y, TYRE_R))
    # rim face: polar grid on the outer side, split into 5 spokes and the gaps between them
    na, nr = 60, 5
    a = np.linspace(0, 2 * np.pi, na, endpoint=False)
    r = np.linspace(0.06, 0.28, nr)
    yo = y + side * (TYRE_W / 2 + 0.003)
    V = np.array([(xw + ri * np.cos(ai), yo, TYRE_R + ri * np.sin(ai)) for ri in r for ai in a])
    spokes, gaps = [], []
    for i in range(nr - 1):
        for j in range(na):
            q = (i * na + j, (i + 1) * na + j, (i + 1) * na + (j + 1) % na, i * na + (j + 1) % na)
            tris = [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            if side > 0:                                    # face outwards (+y on the left side)
                tris = [t[::-1] for t in tris]
            spoke = (j % 12) < 5 or i == nr - 2                 # 5 spokes + outer rim lip
            (spokes if spoke else gaps).extend(tris)
    hub = trimesh.creation.cylinder(radius=0.07, height=0.02, sections=24, transform=R)
    hub.apply_translation((xw, yo, TYRE_R))
    c = (xw, y, TYRE_R)
    return [Part("tyre", tyre, TYRE, c), Part("rim", trimesh.Trimesh(V, spokes, process=False), RIM, c),
            Part("rim_gap", trimesh.Trimesh(V, gaps, process=False), TRIM, c), Part("hub", hub, RIM, c)]


def build_ipace() -> list:
    """All parts of the procedural ego model, in the vehicle frame."""
    body = _body_mesh()
    v, f = trimesh.remesh.subdivide_to_size(body.vertices, body.faces, max_edge=0.03)
    body = trimesh.Trimesh(v, f, process=False)       # fine faces: crisp colour borders
    labels = _body_colour(body.triangles_center, body.face_normals)
    palette = dict(white=WHITE, glass=GLASS, trim=TRIM, light=LIGHT, tail=TAIL)
    parts = []
    for k, rgb in palette.items():
        idx = np.flatnonzero(labels == k)
        if len(idx):
            sub = body.submesh([idx], append=True)
            parts.append(Part(f"body_{k}", sub, rgb))
    for xw in (0.0, WHEELBASE):
        for side in (1, -1):
            parts += _wheel(xw, side)
    for side in (1, -1):
        s = side
        parts += [
            _box((2.33, s * 1.03, 1.15), (0.18, 0.14, 0.10), WHITE, "mirror"),
            _box((2.33, s * 0.975, 1.13), (0.06, 0.04, 0.04), TRIM, "mirror_arm"),
            # perimeter sensor pods: hood corners, front-wheel-arch panels, rear corners
            _box((3.28, s * 0.78, 1.07), (0.26, 0.14, 0.12), WHITE, "pod_hood"),
            _box((3.42, s * 0.78, 1.07), (0.03, 0.12, 0.09), TRIM, "pod_hood_lens"),
            _box((3.15, s * 0.99, 0.93), (0.36, 0.06, 0.14), TRIM, "pod_fender"),
            _box((-0.93, s * 0.80, 0.98), (0.10, 0.18, 0.10), WHITE, "pod_rear"),
            # roof rack legs
            _box((0.75, s * 0.55, 1.63), (0.12, 0.10, 0.10), TRIM, "rack_leg"),
            _box((1.95, s * 0.55, 1.50), (0.12, 0.10, 0.34), TRIM, "rack_leg"),
        ]
    parts += [
        _box((0.75, 0, 1.69), (0.10, 1.20, 0.04), TRIM, "rack_bar"),
        _box((1.95, 0, 1.69), (0.10, 1.20, 0.04), TRIM, "rack_bar"),
        _rounded_slab((1.35, 0, 1.71), 1.45, 1.15, 0.10, SENSOR, "platform"),
        _box((2.06, 0, 1.76), (0.05, 0.75, 0.06), AMBER, "platform_cams"),
        _cyl_z((1.50, 0, 1.84), 0.24, 0.06, SENSOR, "lidar_base"),
        _cyl_z((1.50, 0, 1.94), 0.18, 0.14, LIDAR, "lidar"),
        _cyl_z((1.50, 0, 2.06), 0.13, 0.11, BLUE, "lidar_cap"),
    ]
    return parts


def load_parts(path: str | None = None) -> list:
    """Procedural model, or a mesh file (glb/gltf/obj/ply/stl/off) fitted into the same footprint.
    A file is assumed y-up/z-forward if its tallest axis is y (glTF convention), and is scaled so
    its length matches DIMS[0], placed on the ground with the rear axle at the origin."""
    if path is None:
        return build_ipace()
    scene = trimesh.load(path, force="scene")
    mesh = scene.to_mesh() if hasattr(scene, "to_mesh") else scene.dump(concatenate=True)
    ext = mesh.extents
    if ext[1] < ext[2] and ext[1] < ext[0]:      # y is the short (up) axis? then it's y-up
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    ext = mesh.extents
    if ext[1] > ext[0]:                          # length along y: turn to face +x
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 0, 1)))
    lo, hi = mesh.bounds
    mesh.apply_scale(DIMS[0] / (hi[0] - lo[0]))
    lo, hi = mesh.bounds
    mesh.apply_translation((X_REAR - lo[0], -(lo[1] + hi[1]) / 2, -lo[2]))
    fc = np.asarray(mesh.visual.to_color().face_colors)[:, :3] // 16 * 16 + 8     # quantise
    keys, inv = np.unique(fc, axis=0, return_inverse=True)
    return [Part(f"file_{i}", mesh.submesh([np.flatnonzero(inv.ravel() == i)], append=True), tuple(int(v) for v in k))
            for i, k in enumerate(keys)]


# ---- Gaussians for the gsplat renders -------------------------------------------------------
LIGHT_DIR = np.array([-0.4, 0.5, 0.8]) / np.linalg.norm([-0.4, 0.5, 0.8])


@lru_cache(maxsize=4)
def _local_gaussians(path: str | None, spacing: float, device: str = "cuda"):
    """Area-sampled flat surfels in the vehicle frame (means, R, scales, colours, opacities)."""
    P, N, C, S, PV = [], [], [], [], []
    for part in load_parts(path):
        v, f = trimesh.remesh.subdivide_to_size(part.mesh.vertices, part.mesh.faces, max_edge=spacing)
        m = trimesh.Trimesh(v, f, process=False)
        keep = m.area_faces > 1e-9
        P.append(m.triangles_center[keep])
        N.append(m.face_normals[keep])
        S.append(np.sqrt(m.area_faces[keep]))
        C.append(np.tile(np.array(part.color, float) / 255, (int(keep.sum()), 1)))
        PV.append(np.tile(part.pivot if part.pivot else (np.nan,) * 3, (int(keep.sum()), 1)))
    P, N, C, S, PV = (np.concatenate(a) for a in (P, N, C, S, PV))
    shade = 0.55 + 0.30 * np.clip(N @ LIGHT_DIR, 0, None) + 0.15 * np.clip(N[:, 2], 0, None)
    C = np.clip(C * shade[:, None], 0, 1)
    # rotation with the normal as the local z axis
    t = np.cross(N, np.where(np.abs(N[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    R = np.stack([t, np.cross(N, t), N], 2)
    s = np.clip(S * 0.8, 0.002, spacing * 0.5)      # sigma ~ face size: even coverage, crisp edges
    scales = np.stack([s, s, s * 0.1], 1)
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    wheel = ~np.isnan(PV[:, 0])
    return dict(means=f(P), R=f(R), scales=f(scales), colors=f(C),
                opacities=torch.ones(len(P), device=device),
                wheel=torch.as_tensor(wheel, device=device), pivot=f(np.nan_to_num(PV)))


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def wheel_angle(T_vehicle_to_world: np.ndarray, index: int) -> float:
    """Rolling angle (rad) of the wheels at frame `index`: distance driven so far / tyre radius.
    Positive = rolling forward (top of the wheel moves towards +x)."""
    d = np.linalg.norm(np.diff(T_vehicle_to_world[: index + 1, :3, 3], axis=0), axis=1)
    fwd = np.einsum("ij,ij->i", np.diff(T_vehicle_to_world[: index + 1, :3, 3], axis=0),
                    T_vehicle_to_world[:index, :3, 0])
    return float(np.sum(np.sign(fwd) * d) / TYRE_R)


@torch.no_grad()
def ego_gaussians(T_vehicle_to_world: np.ndarray, path: str | None = None, spacing: float = 0.03,
                  device: str = "cuda", wheel_rad: float = 0.0) -> dict:
    """The ego model as Gaussians in world space (same keys as gaussians_from_depth), with the
    wheels rolled by wheel_rad (see wheel_angle)."""
    g = _local_gaussians(path, spacing, device)
    means, R = g["means"], g["R"]
    if wheel_rad and bool(g["wheel"].any()):
        Ry = torch.as_tensor(_rot_y(wheel_rad), dtype=torch.float32, device=device)
        w = g["wheel"]
        means = means.clone()
        R = R.clone()
        means[w] = (means[w] - g["pivot"][w]) @ Ry.T + g["pivot"][w]
        R[w] = Ry @ R[w]
    T = torch.as_tensor(T_vehicle_to_world, dtype=torch.float32, device=device)
    return dict(means=means @ T[:3, :3].T + T[:3, 3], quats=rotmat_to_quat(T[:3, :3] @ R),
                scales=g["scales"], opacities=g["opacities"], colors=g["colors"])


def with_ego(g: dict, T_vehicle_to_world: np.ndarray, path: str | None = None, wheel_rad: float = 0.0) -> dict:
    e = ego_gaussians(T_vehicle_to_world, path, device=g["means"].device, wheel_rad=wheel_rad)
    if g["colors"].ndim == 3:       # spherical-harmonic colours (offline 3DGS): RGB -> DC term
        sh = torch.zeros((len(e["colors"]),) + g["colors"].shape[1:], device=g["means"].device)
        sh[:, 0] = (e["colors"] - 0.5) / 0.28209479177387814
        e = {**e, "colors": sh}
    return {k: torch.cat([g[k], e[k]]) for k in e}


def to_scene(parts: list) -> trimesh.Scene:
    s = trimesh.Scene()
    for i, p in enumerate(parts):
        m = p.mesh.copy()
        mat = trimesh.visual.material.PBRMaterial(baseColorFactor=[*p.color, 255], metallicFactor=0.0,
                                                  roughnessFactor=0.5)
        m.visual = trimesh.visual.TextureVisuals(material=mat)
        s.add_geometry(m, geom_name=f"{p.name}_{i}")
    return s


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "out/ego.glb"
    parts = build_ipace()
    to_scene(parts).export(out)
    n = sum(len(p.mesh.faces) for p in parts)
    print(f"{len(parts)} parts, {n} faces -> {out}")
