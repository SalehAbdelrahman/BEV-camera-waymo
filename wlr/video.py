"""MP4 writing: H.264 via imageio-ffmpeg when installed (CRF quality control, plays in browsers),
otherwise OpenCV's MPEG-4 Part 2 ('mp4v', the only encoder in the pip OpenCV build).

    pip install imageio-ffmpeg      # recommended: much better quality per MB
"""
import cv2
import numpy as np

try:
    import imageio_ffmpeg
except ImportError:            # optional dependency
    imageio_ffmpeg = None


def h264_available() -> bool:
    return imageio_ffmpeg is not None


class VideoWriter:
    """write(rgb uint8 HxWx3); close(). crf: H.264 quality (lower = better; 17 ~ visually lossless)."""

    def __init__(self, path: str, width: int, height: int, fps: float = 10, crf: int = 18,
                 preset: str = "slow"):
        self.path, self.size = path, (width, height)
        if imageio_ffmpeg is not None:
            self.backend = "h264"
            self._w = imageio_ffmpeg.write_frames(
                path, (width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                output_params=["-crf", str(crf), "-preset", preset, "-movflags", "+faststart"],
                macro_block_size=2)
            self._w.send(None)
        else:
            self.backend = "mp4v"
            self._w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    def write(self, rgb: np.ndarray):
        assert rgb.shape[1::-1] == self.size, (rgb.shape, self.size)
        if self.backend == "h264":
            self._w.send(np.ascontiguousarray(rgb))
        else:
            self._w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.backend == "h264":
            self._w.close()
        else:
            self._w.release()


def outlined_text(img: np.ndarray, text: str, org, scale: float, thickness: int = 1,
                  colour=(255, 255, 255), outline=(0, 0, 0), width: int = 2) -> np.ndarray:
    """White text with a dark outline, legible on any background.
    The outline is the same text stamped at offsets around `org` with the SAME thickness: in
    OpenCV 5's text renderer glyph advance grows with thickness, so drawing a thick dark copy
    under a thin bright one (the usual trick) leaves the two misaligned."""
    for dx in range(-width, width + 1):
        for dy in range(-width, width + 1):
            if dx or dy:
                cv2.putText(img, text, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale,
                            outline, thickness, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)
    return img
