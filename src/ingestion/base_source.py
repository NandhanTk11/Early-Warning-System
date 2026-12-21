from abc import ABC, abstractmethod


class BaseFrameSource(ABC):
    """Abstract interface for video/camera ingestion (OpenCV now, GStreamer later)."""

    @abstractmethod
    def open(self) -> None:
        pass

    @abstractmethod
    def read(self):
        """Returns (ok: bool, frame: np.ndarray | None, timestamp: float)."""
        pass

    @property
    @abstractmethod
    def fps(self) -> float:
        pass

    @abstractmethod
    def release(self) -> None:
        pass