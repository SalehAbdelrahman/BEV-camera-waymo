"""Browser viewer: replays a segment and shows the car moving through the scene.

    python -m wlr.viewer --segment data/<segment>      # then open http://localhost:8080

Layers: camera frusta with live images, ego vehicle model (procedural Waymo I-PACE, wlr/ego.py), driven path, labelled boxes (moving = red),
lidar (debug only; coloured from the images). Milestone 3 adds the reconstruction layer.
"""
import argparse
import threading
import time

import numpy as np
import viser
import viser.transforms as vtf

from . import CAMERAS
from .dataset import SegmentDataset
from .densify import lidar_frame_gaussians
from .ego import _rot_y, load_parts, wheel_angle
from .gaussians import SplatStyle, covariances
from .geometry import box_corners, transform
from .player import SegmentPlayer
from .recon import Reconstructor, make_source
from .render import VIEWS, render, view_points

RECON_SOURCES = ("off", "metric3d-vit-s-fast", "anchored", "anchored-da3", "da3-metric", "mvs", "dav2-small",
                 "metric3d-vit-s", "lidar")

BOX_EDGES = np.array([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                      (0, 4), (1, 5), (2, 6), (3, 7)])
EGO_BOX = [1.4, 0.0, 0.85, 4.9, 2.1, 1.7, 0.0]  # Waymo Pacifica, vehicle frame (origin: rear axle, ground)
CAM_COLORS = {"FRONT": (230, 60, 60), "FRONT_LEFT": (240, 160, 40), "FRONT_RIGHT": (240, 160, 40),
              "SIDE_LEFT": (60, 120, 230), "SIDE_RIGHT": (60, 120, 230)}


def wxyz(R: np.ndarray) -> np.ndarray:
    return vtf.SO3.from_matrix(R).wxyz


def box_segments(boxes, T: np.ndarray) -> np.ndarray:
    """Boxes in vehicle frame -> [M*12, 2, 3] world line segments."""
    if not boxes:
        return np.zeros((0, 2, 3))
    segs = [transform(T, box_corners(b))[BOX_EDGES] for b in boxes]
    return np.concatenate(segs)


class Viewer:
    def __init__(self, ds: SegmentDataset, port: int = 8080, thumb_width: int = 320, ego_model: str | None = None):
        self.ds = ds
        self.player = SegmentPlayer(ds)
        self.thumb_w = thumb_width
        self.server = viser.ViserServer(port=port)
        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid("/ground", width=400, height=400, cell_size=5, section_size=25,
                                   position=(0, 0, -0.05))
        self._dirty = True
        self._last_tick = time.perf_counter()
        self._fps = 0.0
        self._recs = {}                    # source name -> Reconstructor (lazy: models load on first use)
        self._recon = None                 # (source, frame index, Gaussians) currently shown
        self._render_lock = threading.Lock()
        self._last_client_render = {}
        self._build_gui()

        @self.server.on_client_connect
        def _(client):
            @client.camera.on_update
            def _(_cam):
                # Re-render the reconstruction when the user orbits while paused (playback renders anyway).
                now = time.perf_counter()
                if self._recon is not None and now - self._last_client_render.get(client.client_id, 0) > 0.05:
                    self._render_client(client)

        # Ego vehicle: mesh parts sent once under one frame; each update only moves the frame (and
        # spins the wheel sub-frames).
        self.ego = self.server.scene.add_frame("/ego_model", show_axes=False)
        self.ego_wheels = {}
        for i, part in enumerate(load_parts(ego_model)):
            parent, V = "/ego_model", part.mesh.vertices
            if part.pivot is not None:
                if part.pivot not in self.ego_wheels:
                    self.ego_wheels[part.pivot] = self.server.scene.add_frame(
                        f"/ego_model/wheel{len(self.ego_wheels)}", show_axes=False, position=part.pivot)
                parent, V = self.ego_wheels[part.pivot].name, V - np.array(part.pivot)
            self.server.scene.add_mesh_simple(f"{parent}/{i:02d}_{part.name}", V.astype(np.float32),
                                              part.mesh.faces.astype(np.uint32), color=part.color,
                                              flat_shading=False, side="double")  # end caps are fans

        # Full driven path, drawn once.
        path = ds.T_vehicle_to_world[:, :3, 3] + [0, 0, 0.05]
        self.server.scene.add_line_segments("/path", np.stack([path[:-1], path[1:]], 1),
                                            colors=(120, 120, 120), thickness=0.15)

    # ---- GUI -------------------------------------------------------------------------
    def _build_gui(self):
        gui = self.server.gui
        n = len(self.ds)
        with gui.add_folder("Playback"):
            self.btn_play = gui.add_button("Play / Pause", icon=viser.Icon.PLAYER_PLAY)
            self.sl_frame = gui.add_slider("Frame", 0, n - 1, 1, 0)
            self.dd_rate = gui.add_dropdown("Speed", ("0.25x", "0.5x", "1x", "2x", "max"), initial_value="1x")
            self.cb_loop = gui.add_checkbox("Loop", True)
        with gui.add_folder("Camera"):
            self.dd_view = gui.add_dropdown("Follow", (*VIEWS.keys(), "free"), initial_value="chase")
        with gui.add_folder("Layers"):
            self.cb_ego = gui.add_checkbox("Ego vehicle model", True)
            self.cb_egobox = gui.add_checkbox("Ego bounding box", False)
            self.cb_frusta = gui.add_checkbox("Camera frusta + images", True)
            self.cb_lidar = gui.add_checkbox("Lidar (debug)", True)
            self.cb_boxes = gui.add_checkbox("Labelled boxes", True)
            self.cb_trail = gui.add_checkbox("Keep lidar trail", False)
        with gui.add_folder("Gaussians"):
            self.dd_style = gui.add_dropdown("Lidar style", ("points", "footprint", "surfel"),
                                             initial_value="surfel",
                                             hint="points: raw returns | footprint: dense depth, "
                                                  "isotropic | surfel: dense depth, plane-corrected")
            self.sl_scale = gui.add_slider("Size scale", 0.2, 1.5, 0.05, SplatStyle.size_scale,
                                           hint="sigma = scale x spacing to neighbouring samples")
            self.sl_max = gui.add_slider("Max size (m)", 0.1, 2.0, 0.05, SplatStyle.max_size)
            self.sl_thick = gui.add_slider("Thickness", 0.02, 1.0, 0.02, SplatStyle.thickness,
                                           hint="normal-axis sigma as a fraction of the in-plane sigma")
            self.sl_stride = gui.add_slider("Stride", 1, 8, 1, 4,
                                            hint="subsample the 1/4-res depth grid (browser bandwidth)")
        with gui.add_folder("Reconstruction"):
            self.dd_recon = gui.add_dropdown("Depth source", RECON_SOURCES, initial_value="off",
                                             hint="camera-only models, or lidar for reference")
            self.sl_rw = gui.add_slider("Render width", 480, 1600, 160, 960)
            self.cb_dyn = gui.add_checkbox("Mask moving objects", True,
                                           hint="uses Waymo's ground-truth boxes (stand-in for a detector)")
            self.md_recon = gui.add_markdown("")
        self.md = gui.add_markdown("")

        @self.btn_play.on_click
        def _(_):
            self.player.playing = not self.player.playing

        @self.sl_frame.on_update
        def _(_):
            if self.sl_frame.value != self.player.index:
                self.player.seek(self.sl_frame.value)
                self._dirty = True

        @self.dd_rate.on_update
        def _(_):
            r = self.dd_rate.value
            self.player.rate = -1 if r == "max" else float(r[:-1])

        @self.cb_loop.on_update
        def _(_):
            self.player.loop = self.cb_loop.value

        for cb in (self.dd_recon, self.sl_rw, self.cb_dyn, self.cb_ego, self.cb_egobox,
                   self.cb_frusta, self.cb_lidar, self.cb_boxes, self.cb_trail, self.dd_view,
                   self.dd_style, self.sl_scale, self.sl_max, self.sl_thick, self.sl_stride):
            cb.on_update(lambda _: setattr(self, "_dirty", True))

    # ---- scene -----------------------------------------------------------------------
    def _update_scene(self):
        f = self.player.frame()
        # The reconstruction step (depth model + surfels, 50-350 ms) runs BEFORE anything moves, then
        # the car, frusta, boxes and follow camera change in one atomic batch and the background is
        # rendered from the new camera right after. Moving the car first left it running ahead of a
        # stale reconstruction for the whole step.
        self._step_recon(f)
        with self.server.atomic():
            self._update_objects(f)
            self._follow(f.T_vehicle_to_world)
        self._show_recon()
        if self.sl_frame.value != f.index:
            self.sl_frame.value = f.index

    def _update_objects(self, f):
        scene = self.server.scene
        T = f.T_vehicle_to_world

        for c, cv in f.cams.items():
            h, w = cv.hw
            fov_y = 2 * np.arctan(0.5 * h / cv.K[1, 1])
            thumb = cv.image[:: max(1, w // self.thumb_w), :: max(1, w // self.thumb_w)]
            scene.add_camera_frustum(
                f"/ego/cams/{c}", fov=fov_y, aspect=w / h, scale=1.2, color=CAM_COLORS[c],
                image=thumb if self.cb_frusta.value else None, format="jpeg", jpeg_quality=70,
                wxyz=wxyz(cv.T_cam_to_world[:3, :3]), position=cv.T_cam_to_world[:3, 3],
                visible=self.cb_frusta.value)

        self.ego.position, self.ego.wxyz, self.ego.visible = T[:3, 3], wxyz(T[:3, :3]), self.cb_ego.value
        q = wxyz(_rot_y(wheel_angle(self.ds.T_vehicle_to_world, f.index)))
        for h in self.ego_wheels.values():
            h.wxyz = q
        if self.cb_egobox.value:
            scene.add_line_segments("/ego/body", box_segments([EGO_BOX], T), colors=(255, 255, 255), thickness=0.08)
        else:
            scene.remove_by_name("/ego/body")

        if self.cb_boxes.value:
            moving = [b["box"] for b in f.boxes if np.hypot(*b["speed"]) >= 0.5]
            static = [b["box"] for b in f.boxes if np.hypot(*b["speed"]) < 0.5]
            scene.add_line_segments("/boxes/moving", box_segments(moving, T), colors=(255, 40, 40),
                                    thickness=0.06)
            scene.add_line_segments("/boxes/static", box_segments(static, T), colors=(170, 170, 170),
                                    thickness=0.04)
        else:
            scene.remove_by_name("/boxes/moving")
            scene.remove_by_name("/boxes/static")

        if self.cb_lidar.value:
            name = f"/lidar/trail/{f.index:03d}" if self.cb_trail.value else "/lidar/current"
            if self.dd_style.value == "points":
                pts, rgb = self.ds.lidar_world(f, max_points=60000, seed=f.index)
                scene.add_point_cloud(name, pts.astype(np.float32), rgb, point_size=0.12)
            else:
                style = SplatStyle(mode=self.dd_style.value, size_scale=self.sl_scale.value,
                                   max_size=self.sl_max.value, thickness=self.sl_thick.value)
                g = lidar_frame_gaussians(self.ds, f, style, stride=int(self.sl_stride.value))
                scene.add_gaussian_splats(
                    name, centers=g["means"].cpu().numpy(), covariances=covariances(g),
                    rgbs=g["colors"].cpu().numpy(), opacities=g["opacities"][:, None].cpu().numpy())
            if not self.cb_trail.value:
                scene.remove_by_name("/lidar/trail")
        else:
            scene.remove_by_name("/lidar")

        speed = np.linalg.norm(self.ds.T_vehicle_to_world[min(f.index + 1, len(self.ds) - 1), :3, 3]
                               - T[:3, 3]) / 0.1
        self.md.content = (f"**frame** {f.index}/{len(self.ds) - 1} &nbsp; "
                           f"**t** {(f.timestamp_us - self.ds.timestamps_us[0]) / 1e6:5.1f} s  \n"
                           f"**ego speed** {speed:4.1f} m/s &nbsp; **viewer** {self._fps:4.1f} Hz  \n"
                           f"**objects** {len(f.boxes)}")

    # ---- reconstruction (rendered server-side with gsplat, shown as the scene background) ----
    def _step_recon(self, f):
        name = self.dd_recon.value
        if name == "off":
            return
        if name not in self._recs:
            self.md_recon.content = f"loading **{name}** ..."
            self._recs[name] = Reconstructor(make_source(name, self.ds))
        rec = self._recs[name]
        rec.mask_dynamic = self.cb_dyn.value
        if self._recon is None or self._recon[:2] != (name, f.index):
            self._recon = (name, f.index, rec.step(f))
            t = rec.timing
            self.md_recon.content = (f"**{name}** depth {t['depth_ms']:.0f} ms, build {t['build_ms']:.0f} ms  \n"
                                     f"{t['n_gaussians'] / 1e6:.2f} M Gaussians in window "
                                     f"({t['frame_gaussians'] / 1e3:.0f} k this frame)")
            anchor = getattr(rec.source, "anchor", None)
            if anchor is not None:                       # anchored: Metric3D scale per camera, from stereo
                sc = anchor.scales()
                self.md_recon.content += "  \nscale vs stereo: " + (", ".join(
                    f"{c.replace('FRONT', 'F').replace('SIDE', 'S').replace('_LEFT', 'L').replace('_RIGHT', 'R')} "
                    f"×{v:.2f}" for c, v in sc.items()) if sc else "waiting for stereo baseline")

    def _show_recon(self):
        if self.dd_recon.value == "off":
            if self._recon is not None:
                self._recon = None
                for client in self.server.get_clients().values():
                    client.scene.set_background_image(None)
                self.md_recon.content = ""
            return
        for client in self.server.get_clients().values():
            self._render_client(client)

    def _render_client(self, client):
        if self._recon is None:
            return
        cam = client.camera
        W = int(self.sl_rw.value)
        H = max(16, int(round(W / cam.aspect)))
        fy = 0.5 * H / np.tan(cam.fov / 2)
        K = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = vtf.SO3(np.asarray(cam.wxyz)).as_matrix()
        T[:3, 3] = cam.position
        with self._render_lock:
            img, depth, alpha = render(self._recon[2], T, K, W, H, return_depth=True)
        depth = np.where(alpha > 0.5, depth, 1e3).astype(np.float32)  # empty pixels: far behind everything
        client.scene.set_background_image(img, format="jpeg", jpeg_quality=85, depth=depth)
        self._last_client_render[client.client_id] = time.perf_counter()

    def _follow(self, T: np.ndarray):
        view = self.dd_view.value
        if view == "free":
            return
        eye, target = view_points(T, view)
        for client in self.server.get_clients().values():
            with client.atomic():
                client.camera.up_direction = (0.0, 0.0, 1.0)
                client.camera.position = eye
                client.camera.look_at = target

    # ---- main loop -------------------------------------------------------------------
    def run(self, max_seconds: float | None = None, autoplay: bool = False):
        self.player.playing = autoplay
        t_end = None if max_seconds is None else time.perf_counter() + max_seconds
        try:
            while t_end is None or time.perf_counter() < t_end:
                if self.player.tick() or self._dirty:
                    t0 = time.perf_counter()
                    self._update_scene()
                    self._dirty = False
                    dt = t0 - self._last_tick
                    self._last_tick = t0
                    self._fps = 0.8 * self._fps + 0.2 / max(dt, 1e-3)
                time.sleep(0.005)
        except KeyboardInterrupt:
            pass
        finally:
            self.player.close()
            self.server.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="data/10526338824408452410_5714_660_5734_660")
    ap.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=CAMERAS)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--autoplay", action="store_true")
    ap.add_argument("--ego-model", default=None, help="mesh file (glb/gltf/obj/ply/stl) instead of the procedural car")
    ap.add_argument("--max-seconds", type=float, default=None, help="exit after N s (smoke tests)")
    a = ap.parse_args()
    v = Viewer(SegmentDataset(a.segment, downscale=a.downscale, cameras=a.cameras), port=a.port,
               ego_model=a.ego_model)
    print(f"viewer at http://localhost:{a.port}")
    v.run(a.max_seconds, autoplay=a.autoplay)


if __name__ == "__main__":
    main()
