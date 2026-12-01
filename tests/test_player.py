import time

import numpy as np

from wlr.dataset import Frame
from wlr.player import FRAME_DT, SegmentPlayer
from wlr.render import look_at, view_points


class FakeDS:
    def __init__(self, n=30, decode_s=0.0):
        self.n, self.decode_s = n, decode_s

    def __len__(self):
        return self.n

    def frame(self, i):
        time.sleep(self.decode_s)
        return Frame(i, i * 100_000, np.eye(4))


def test_stream_fast_yields_every_frame_in_order():
    p = SegmentPlayer(FakeDS(25), loop=False)
    assert [f.index for f in p.stream(realtime=False)] == list(range(25))
    p.close()


def test_stream_realtime_paces_and_drops_when_slow():
    p = SegmentPlayer(FakeDS(20), loop=False)
    t = time.perf_counter()
    shown = []
    for f in p.stream(realtime=True):
        shown.append(f.index)
        if f.index == 5:
            time.sleep(0.35)  # slow consumer: the playhead should skip ahead, like a live feed
    wall = time.perf_counter() - t
    assert abs(wall - 20 * FRAME_DT) < 0.15
    assert shown == sorted(shown) and shown[0] == 0 and len(shown) < 20
    p.close()


def test_tick_and_loop():
    p = SegmentPlayer(FakeDS(5), loop=True)
    p.playing = True
    p._t_last -= 3.05 * FRAME_DT   # pretend 3 frame periods passed
    assert p.tick() and p.index == 3
    p._t_last -= 3.05 * FRAME_DT
    p.tick()
    assert p.index == 0           # wrapped around (3 + 3 >= 5)
    p.close()


def test_chase_camera_looks_forward_and_down():
    T = np.eye(4)
    T[:3, 3] = [100, 50, 0]
    eye, target = view_points(T, "chase")
    C = look_at(eye, target)
    assert eye[0] < 100 and eye[2] > 0                     # behind and above the car
    assert C[0, 2] > 0.9 and C[2, 2] < 0                   # optical axis: forward, slightly down
    assert np.allclose(C[:3, :3] @ C[:3, :3].T, np.eye(3))
    assert np.isclose(np.linalg.det(C[:3, :3]), 1.0)       # right-handed OpenCV frame
