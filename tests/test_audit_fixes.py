"""Regression tests for audit fixes and facial recognition hardening."""

import threading
import numpy as np
import pytest

from ai.face_recognition import OpenCVSFaceBackend
from backend.app.camera_manager import CameraManager
from backend.app.database import Database
from backend.app.models import IntrusionEventSchema, PlateWatchlistEntry


class _FakeDetector:
    def __init__(self, faces):
        self._faces = faces

    def setScoreThreshold(self, value):
        pass

    def setInputSize(self, size):
        pass

    def detect(self, image):
        return 1, self._faces


def test_enrollment_rejects_multiple_faces():
    backend = OpenCVSFaceBackend.__new__(OpenCVSFaceBackend)
    backend.detector = _FakeDetector(
        np.array([
            [10, 10, 60, 60, 25, 30, 50, 30, 38, 45, 28, 55, 48, 55, 0.92],
            [100, 10, 60, 60, 115, 30, 140, 30, 128, 45, 118, 55, 138, 55, 0.90],
        ], dtype=np.float32)
    )
    backend.recognizer = None
    backend.detection_threshold = 0.85
    backend.enrollment_detection_threshold = 0.60
    backend.min_face_size = 48
    backend.min_sharpness = 35.0
    backend.min_brightness = 35.0
    backend.max_brightness = 225.0
    backend.min_eye_distance = 14.0
    backend._lock = threading.Lock()

    img = np.full((120, 200, 3), 128, dtype=np.uint8)
    obs = backend.analyze_enrollment(img)
    assert obs.embedding is None
    assert "Multiple faces detected (2)" in obs.reason


def test_validate_source_blocks_traversal_and_metadata_ssrf():
    with pytest.raises(ValueError):
        CameraManager._validate_source("file", "../etc/passwd")
    with pytest.raises(ValueError):
        CameraManager._validate_source("file", "/etc/passwd")
    with pytest.raises(ValueError):
        CameraManager._validate_source("rtsp", "http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        CameraManager._validate_source("rtsp", "http://metadata.google.internal/computeMetadata/v1/")
    CameraManager._validate_source("file", "data/videos/demo.mp4")
    CameraManager._validate_source("rtsp", "rtsp://192.168.1.10:554/stream")


def test_plate_watchlist_severity_normalization():
    assert PlateWatchlistEntry(plate="AB12CD3456", label="Test", severity="warning").severity == "MEDIUM"
    assert PlateWatchlistEntry(plate="AB12CD3456", label="Test", severity="low").severity == "LOW"
    assert PlateWatchlistEntry(plate="AB12CD3456", label="Test", severity="critical").severity == "CRITICAL"


@pytest.mark.asyncio
async def test_incident_workflow_blocks_reopen_from_resolved(tmp_path):
    db = Database(str(tmp_path / "events.db"))
    await db.init()
    try:
        ev = IntrusionEventSchema(
            event_id="ev-1",
            event_type="restricted_zone_entry",
            timestamp_utc="2026-12-30T10:00:00Z",
            camera_id="north_gate",
            track_id=1,
            object_type="person",
            confidence=0.9,
            zone_id="z1",
            severity="HIGH",
            explanation="Test intrusion",
            metadata={"incident_id": "inc-1"},
        )
        await db.insert_event(ev)
        resolved = await db.update_incident_workflow("inc-1", "RESOLVED", "2026-12-30T10:01:00Z", "Done")
        assert resolved["status"] == "RESOLVED"
        reattempted = await db.update_incident_workflow("inc-1", "ACKNOWLEDGED", "2026-12-30T10:02:00Z", "Undo?")
        assert reattempted["status"] == "RESOLVED"
    finally:
        await db.close()
