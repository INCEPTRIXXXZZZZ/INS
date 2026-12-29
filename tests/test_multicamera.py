import time

import numpy as np

from ai.pipeline.detector import Detection, Detector
from ai.sources.video_source import _ThreadedCapture
from backend.app.camera_manager import partition_camera_workloads


def test_priority_partition_keeps_high_priority_feeds_on_ai_workers():
    cameras = [
        {"camera_id": "normal", "priority": "NORMAL"},
        {"camera_id": "preview", "priority": "PREVIEW_ONLY"},
        {"camera_id": "high", "priority": "HIGH"},
        {"camera_id": "normal_2", "priority": "NORMAL"},
    ]
    active, previews = partition_camera_workloads(cameras, max_ai_cameras=2)
    assert [item["camera_id"] for item in active] == ["high", "normal"]
    assert {item["camera_id"] for item in previews} == {"normal_2", "preview"}


def test_latest_frame_capture_counts_discarded_frames_without_a_queue_backlog():
    class FakeCapture:
        def __init__(self):
            self.frames = [np.full((3, 3, 3), value, dtype=np.uint8) for value in (1, 2, 3)]

        def read(self):
            if self.frames:
                self.last = self.frames.pop(0)
            return True, self.last

        def isOpened(self):
            return True

        def release(self):
            pass

    capture = _ThreadedCapture(FakeCapture())
    time.sleep(0.03)
    ok, frame = capture.read()
    metrics = capture.metrics()
    capture.release()
    assert ok is True
    assert int(frame[0, 0, 0]) == 3
    assert metrics["queue_size"] in (0, 1)  # only an unread latest frame is queued
    assert metrics["dropped_frames"] >= 2


def test_cached_detector_batch_is_explicitly_not_fresh_tracking():
    detector = Detector.__new__(Detector)
    detector._last_detections = [Detection(12, "person", 0.9, (1, 1, 3, 4), (2, 4))]
    batch = detector.cached_batch()
    assert batch.inferred is False
    assert batch.detections[0].track_id == 12
