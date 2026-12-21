import time

import cv2
import numpy as np

from .base_source import BaseFrameSource


class OpenCVSource(BaseFrameSource):
    """OpenCV frame source supporting live webcams and recorded video files."""

    def __init__(self, source=0, target_fps=30.0, width=640, height=480):
        self.source = self._parse_source(source)
        self.is_live = isinstance(self.source, int)
        self.target_fps = float(target_fps)
        self.width = int(width)
        self.height = int(height)

        self._cap = None
        self._fps = self.target_fps
        self._frame_idx = 0

    @staticmethod
    def _parse_source(src):
        if isinstance(src, int):
            return src
        try:
            return int(str(src))
        except ValueError:
            return str(src)

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")

        if self.is_live:
            self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        detected_fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = float(detected_fps) if (np.isfinite(detected_fps) and detected_fps > 1.0) else self.target_fps
        self._frame_idx = 0

    def read(self):
        if self._cap is None:
            raise RuntimeError("Source must be opened before calling read().")
        ret, frame = self._cap.read()
        if not ret:
            return False, None, 0.0

        ts = time.perf_counter() if self.is_live else (self._frame_idx / self._fps)
        self._frame_idx += 1
        return True, frame, ts

    @property
    def fps(self) -> float:
        return self._fps

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None