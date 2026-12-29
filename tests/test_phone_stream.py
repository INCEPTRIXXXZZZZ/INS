import numpy as np
import pytest

from backend.app.camera_manager import CameraManager


def test_phone_stream_url_validation_accepts_rtsp_and_mjpeg_urls():
    CameraManager._validate_source("rtsp", "rtsp://192.168.1.5:8554/live")
    CameraManager._validate_source("rtsp", "http://192.168.1.5:8080/video")
    with pytest.raises(ValueError, match="must start"):
        CameraManager._validate_source("rtsp", "192.168.1.5:8554/live")


def test_phone_stream_probe_waits_for_and_reports_a_frame(tmp_path, monkeypatch):
    class FakeSource:
        def __init__(self):
            self.calls = 0
            self.released = False

        def read(self):
            self.calls += 1
            return (self.calls >= 2, np.zeros((480, 640, 3), dtype=np.uint8) if self.calls >= 2 else None)

        def get_fps(self):
            return 30.0

        def release(self):
            self.released = True

    source = FakeSource()
    monkeypatch.setattr("backend.app.camera_manager.create_source", lambda *_: source)
    manager = CameraManager.__new__(CameraManager)
    manager.project_root = tmp_path
    result = manager.test_source("rtsp", "rtsp://192.168.1.5:8554/live", timeout_seconds=1)
    assert result == {"ok": True, "resolution": "640x480", "fps": 30.0}
    assert source.released is True
