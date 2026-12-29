"""
IBVAP Video Source Abstraction
Supports MP4 file, webcam, and RTSP with a latest-frame approach.
"""

import abc
import cv2
import os
import socket
import threading
import time
from typing import Optional, Tuple
from urllib.parse import urlparse
import numpy as np


class VideoSource(abc.ABC):
    """Abstract base class for all video sources."""

    @abc.abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the latest frame. Returns (success, frame)."""
        pass

    @abc.abstractmethod
    def release(self) -> None:
        """Release the video source."""
        pass

    @abc.abstractmethod
    def is_opened(self) -> bool:
        """Check if the source is still open."""
        pass

    @abc.abstractmethod
    def get_fps(self) -> float:
        """Get the native FPS of the source."""
        pass

    @abc.abstractmethod
    def get_frame_size(self) -> Tuple[int, int]:
        """Get (width, height) of frames."""
        pass

    @abc.abstractmethod
    def get_total_frames(self) -> int:
        """Get total frame count (-1 if unknown/live)."""
        pass

    def get_metrics(self) -> dict:
        """Acquisition metrics; implementations without a reader queue return zeros."""
        return {"captured_frames": 0, "delivered_frames": 0, "dropped_frames": 0, "queue_size": 0}


class _ThreadedCapture:
    """
    Threaded frame grabber that always holds the latest frame.
    Prevents latency buildup by continuously reading and discarding old frames.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ret: bool = False
        self._captured_frames = 0
        self._delivered_frames = 0
        self._dropped_frames = 0
        self._sequence = 0
        self._last_capture_at = time.monotonic()
        self._last_delivered_sequence = 0
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self._running:
            ret, frame = self._cap.read()
            with self._lock:
                self._ret = ret
                self._frame = frame
                if ret:
                    self._last_capture_at = time.monotonic()
                    self._captured_frames += 1
                    self._sequence += 1
            if not ret:
                break
            # Small sleep to prevent CPU spinning on file sources
            time.sleep(0.001)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if self._ret and self._sequence > self._last_delivered_sequence:
                skipped = max(0, self._sequence - self._last_delivered_sequence - 1)
                self._dropped_frames += skipped
                self._delivered_frames += 1
                self._last_delivered_sequence = self._sequence
            return self._ret, self._frame.copy() if self._frame is not None else None

    def metrics(self) -> dict:
        with self._lock:
            return {"captured_frames": self._captured_frames, "delivered_frames": self._delivered_frames,
                    "dropped_frames": self._dropped_frames, "queue_size": int(self._sequence > self._last_delivered_sequence),
                    "frame_age_seconds": time.monotonic() - self._last_capture_at}

    def release(self):
        self._running = False
        self._thread.join(timeout=2.0)
        self._cap.release()

    def is_opened(self) -> bool:
        return self._cap.isOpened() and self._running


class FileSource(VideoSource):
    """MP4 / video file source with latest-frame approach."""

    def __init__(self, path: str, use_threading: bool = False):
        """
        Args:
            path: Path to the video file.
            use_threading: If True, uses threaded capture for latest-frame.
                          For file processing (non-real-time), set to False
                          to process every frame sequentially.
        """
        self._path = path
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Cannot open video file: {path}")

        self._use_threading = use_threading
        self._threaded: Optional[_ThreadedCapture] = None

        if use_threading:
            self._threaded = _ThreadedCapture(self._cap)

        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.realtime = False
        self._playback_started = None
        self._next_frame = 0
        self._skipped_frames = 0

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._use_threading and self._threaded:
            return self._threaded.read()
        if self.realtime:
            if self._playback_started is None:
                self._playback_started = time.monotonic()
            target = int((time.monotonic() - self._playback_started) * self._fps)
            skipped = max(0, target - self._next_frame)
            if skipped > 30:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            else:
                for _ in range(skipped):
                    if not self._cap.grab():
                        return False, None
            self._skipped_frames += skipped
            self._next_frame = max(target, self._next_frame)
        result = self._cap.read()
        self._next_frame += 1
        return result

    def synchronize_playback(self) -> None:
        """Exclude model cold-start time from recorded-video playback time.

        The first inference initializes several GPU models.  If that startup
        delay is charged to the media clock, the next read skips the opening
        seconds and can jump over a short incident entirely.
        """
        if self.realtime:
            self._playback_started = time.monotonic() - (self._next_frame / max(self._fps, 1.0))

    def release(self) -> None:
        if self._use_threading and self._threaded:
            self._threaded.release()
        else:
            self._cap.release()

    def is_opened(self) -> bool:
        if self._use_threading and self._threaded:
            return self._threaded.is_opened()
        return self._cap.isOpened()

    def get_fps(self) -> float:
        return self._fps

    def get_frame_size(self) -> Tuple[int, int]:
        return self._width, self._height

    def get_total_frames(self) -> int:
        return self._total_frames

    def get_metrics(self) -> dict:
        if self._threaded:
            return self._threaded.metrics()
        return {**super().get_metrics(), "dropped_frames": self._skipped_frames,
                "playback_seconds": self._next_frame / self._fps}


class WebcamSource(VideoSource):
    """Webcam source with threaded latest-frame capture."""

    def __init__(self, device_id: int = 0):
        self._cap = cv2.VideoCapture(device_id)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open webcam device: {device_id}")
        self._threaded = _ThreadedCapture(self._cap)
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return self._threaded.read()

    def release(self) -> None:
        self._threaded.release()

    def is_opened(self) -> bool:
        return self._threaded.is_opened()

    def get_fps(self) -> float:
        return self._fps

    def get_frame_size(self) -> Tuple[int, int]:
        return self._width, self._height

    def get_total_frames(self) -> int:
        return -1  # Live source, no total

    def get_metrics(self) -> dict:
        return self._threaded.metrics()


class RTSPSource(VideoSource):
    """RTSP or MJPEG phone stream with bounded, latest-frame capture."""

    def __init__(self, url: str):
        parsed = urlparse(url)
        if parsed.scheme not in {"rtsp", "rtsps", "http", "https"} or not parsed.hostname:
            raise RuntimeError("Phone stream URL must include a host, for example rtsp://192.168.1.25:8554/live")
        port = parsed.port or ({"rtsp": 554, "rtsps": 322, "http": 80, "https": 443}[parsed.scheme])
        try:
            with socket.create_connection((parsed.hostname, port), timeout=3):
                pass
        except OSError as error:
            raise RuntimeError(f"Cannot reach phone stream at {parsed.hostname}:{port}. Confirm the phone app exposes this port on the local Wi-Fi. ({error})") from error
        if url.lower().startswith(("rtsp://", "rtsps://")):
            # Prefer TCP: phone Wi-Fi commonly drops UDP RTSP packets. Timeouts
            # keep a bad address from freezing a camera worker indefinitely.
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")
        self._cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not self._cap.isOpened():
            self._cap.release()
            # Some OpenCV Windows builds do not expose FFmpeg explicitly but
            # still support the phone stream through their default backend.
            self._cap = cv2.VideoCapture(url)
        if not self._cap.isOpened():
            raise RuntimeError("Cannot open phone stream. Check that the phone is streaming, both devices use the same Wi-Fi, and the URL is correct.")
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._threaded = _ThreadedCapture(self._cap)
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return self._threaded.read()

    def release(self) -> None:
        self._threaded.release()

    def is_opened(self) -> bool:
        return self._threaded.is_opened()

    def get_fps(self) -> float:
        return self._fps

    def get_frame_size(self) -> Tuple[int, int]:
        return self._width, self._height

    def get_total_frames(self) -> int:
        return -1  # Live source

    def get_metrics(self) -> dict:
        return self._threaded.metrics()


def create_source(source_type: str, uri: str) -> VideoSource:
    """
    Factory function to create the appropriate video source.
    
    Args:
        source_type: One of 'file', 'webcam', 'rtsp'
        uri: File path, device ID (as string), RTSP URL, or MJPEG HTTP URL
    
    Returns:
        VideoSource instance
    """
    source_type = source_type.lower().strip()
    if source_type == "file":
        return FileSource(uri, use_threading=False)
    elif source_type == "webcam":
        device_id = int(uri) if uri.isdigit() else 0
        return WebcamSource(device_id)
    elif source_type == "rtsp":
        return RTSPSource(uri)
    else:
        raise ValueError(f"Unknown source type: {source_type}. Use 'file', 'webcam', or 'rtsp'.")
