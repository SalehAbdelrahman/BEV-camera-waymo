"""Replay a segment as if it were a live sensor stream.

SegmentPlayer owns a playback clock (index, playing, rate) and a background thread that
decodes upcoming frames ahead of time, so a consumer polling at 10 Hz never waits on JPEG
decoding (~65 ms/frame for 5 cameras at 1/2 resolution).
"""
import threading
import time
from collections import OrderedDict

from .dataset import Frame, SegmentDataset

FRAME_DT = 0.1  # Waymo perception runs at 10 Hz


class SegmentPlayer:
    def __init__(self, ds: SegmentDataset, prefetch: int = 6, cache: int = 24, loop: bool = True):
        self.ds = ds
        self.prefetch = prefetch
        self.loop = loop
        self.rate = 1.0          # playback speed multiplier; <=0 means "as fast as possible"
        self.playing = False
        self._index = 0
        self._cache: OrderedDict[int, Frame] = OrderedDict()
        self._cache_size = cache
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._t_last = time.perf_counter()
        self._worker = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._worker.start()

    # ---- clock -----------------------------------------------------------------------
    @property
    def index(self) -> int:
        return self._index

    def seek(self, i: int):
        self._index = max(0, min(len(self.ds) - 1, int(i)))
        self._t_last = time.perf_counter()
        self._wake.set()

    def step(self, n: int = 1) -> bool:
        """Advance n frames. Returns False when the end is reached and loop is off."""
        j = self._index + n
        if j >= len(self.ds):
            if not self.loop:
                self.playing = False
                return False
            j = 0
        self.seek(j)
        return True

    def tick(self) -> bool:
        """Advance according to wall-clock time if playing. Returns True if the index changed."""
        if not self.playing:
            self._t_last = time.perf_counter()
            return False
        if self.rate <= 0:
            return self.step()
        now = time.perf_counter()
        n = int((now - self._t_last) * self.rate / FRAME_DT)
        if n <= 0:
            return False
        before = self._index
        t_next = self._t_last + n * FRAME_DT / self.rate
        self.step(n)  # drops frames if the consumer is slower than real time, like a live feed
        self._t_last = t_next  # step() -> seek() resets the clock; keep the playback phase
        return self._index != before

    # ---- data ------------------------------------------------------------------------
    def frame(self, i: int | None = None) -> Frame:
        i = self._index if i is None else i
        with self._lock:
            f = self._cache.get(i)
            if f is not None:
                self._cache.move_to_end(i)
                return f
        f = self.ds.frame(i)
        self._put(i, f)
        return f

    def _put(self, i: int, f: Frame):
        with self._lock:
            self._cache[i] = f
            self._cache.move_to_end(i)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def _prefetch_loop(self):
        while not self._stop:
            base = self._index
            for k in range(1, self.prefetch + 1):
                j = base + k
                if j >= len(self.ds):
                    if not self.loop:
                        break  # end of segment: nothing more to fetch
                    j %= len(self.ds)
                with self._lock:
                    have = j in self._cache
                if not have:
                    self._put(j, self.ds.frame(j))
                if self._index != base:
                    break  # playhead moved; restart from the new position
            if self._index == base:
                # Nothing left to do until the playhead moves. Always wait here: without it the
                # thread busy-spins at the end of a non-looping segment and starves the consumer
                # of the GIL.
                self._wake.wait(0.05)
                self._wake.clear()

    def close(self):
        """Stop the prefetch thread. Joining matters: a daemon thread killed mid-OpenCV-decode
        at interpreter exit aborts the process."""
        self._stop = True
        self._wake.set()
        self._worker.join(timeout=2.0)

    # ---- headless use ----------------------------------------------------------------
    def stream(self, realtime: bool = True, start: int = 0, stop: int | None = None):
        """Yield frames in order. realtime=True paces at 10 Hz and drops frames if the
        consumer falls behind; realtime=False yields every frame as fast as possible."""
        stop = len(self.ds) if stop is None else stop
        self.seek(start)
        if not realtime:
            for i in range(start, stop):
                self.seek(i)
                yield self.frame(i)
            return
        t0 = time.perf_counter()
        i = start
        while i < stop:
            self.seek(i)
            yield self.frame(i)
            due = int((time.perf_counter() - t0) / FRAME_DT) + start
            if due <= i:
                time.sleep(t0 + (i + 1 - start) * FRAME_DT - time.perf_counter())
                i += 1
            else:
                i = due
