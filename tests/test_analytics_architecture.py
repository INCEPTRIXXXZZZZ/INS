"""Regression tests for the shared analytics and unified event seam."""

import asyncio
import json
import sqlite3
import time

import numpy as np
import torch

from ai.analytics import AnalyticsCoordinator, AnalyticsResult, AnalyticsSettings, TrackStateStore
from ai.pipeline.detector import Detection, Detector, PipelineMetrics
from backend.app.database import SyncDatabase
from backend.app.event_pipeline import UnifiedEventPipeline
from backend.app.websocket import ConnectionManager


def detection(track_id=7, class_name="person", point=(100, 120)):
    return Detection(track_id, class_name, 0.9, (80, 60, 120, 120), point)


def raw_event(event_id="event-1"):
    return {
        "event_id": event_id,
        "event_type": "restricted_zone_entry",
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "camera_id": "cam-1",
        "track_id": 7,
        "object_type": "person",
        "confidence": 0.9,
        "zone_id": "restricted-1",
        "severity": "high",
        "explanation": "Person entered the restricted zone",
        "score": 70,
    }


def test_track_state_enriches_bytetrack_ids_without_retracking():
    store = TrackStateStore("cam-1", history_size=3)
    states = store.update([detection(point=(100, 120))], fresh=True)
    states = store.update([detection(point=(110, 125))], fresh=True)
    store.update([detection(point=(110, 125))], fresh=False)

    state = states[7]
    assert state.camera_id == "cam-1"
    assert state.object_type == "person"
    assert list(state.centroid_history) == [(100, 120), (110, 125)]
    assert state.first_seen <= state.last_seen


def test_nested_and_legacy_optional_flags_are_supported():
    nested = AnalyticsSettings.from_config({
        "face_recognition": {"enabled": False},
        "anpr": {"enabled": False},
        "behavior": {"enabled": True},
        "night_mode": {"enabled": False},
    })
    legacy = AnalyticsSettings.from_config({"anpr_enabled": True, "face_detection_enabled": True})
    assert nested.behavior_enabled is True
    assert nested.face_recognition_enabled is False
    assert nested.night_mode_enabled is False
    assert legacy.anpr_enabled is True
    assert legacy.face_detection_enabled is True


def test_optional_module_failure_does_not_stop_other_analytics(tmp_path):
    class DatabaseStub:
        def get_watchlist_plate(self, plate):
            return None

    class FailingModule:
        name, enabled, status = "failing", True, "ready"

        def process(self, frame, detections, track_states, fresh):
            raise RuntimeError("optional model failure")

    class HealthyModule:
        name, enabled, status = "healthy", True, "ready"

        def process(self, frame, detections, track_states, fresh):
            return AnalyticsResult(overlays={"healthy": True})

    coordinator = AnalyticsCoordinator(
        tmp_path,
        "cam-1",
        {"behavior": {"enabled": False}, "anpr": {"enabled": False}},
        DatabaseStub(),
    )
    coordinator.register(FailingModule())
    coordinator.register(HealthyModule())
    result = coordinator.process_tracks(np.zeros((32, 32, 3), dtype=np.uint8), [detection()], True)

    assert result.overlays["healthy"] is True
    assert coordinator.status["failing"].startswith("error:")
    assert 7 in result.track_states


def test_unified_event_schema_and_camera_track_rule_cooldown():
    pipeline = UnifiedEventPipeline(cooldown_seconds=30)
    first = pipeline.prepare(raw_event())
    duplicate = pipeline.prepare(raw_event("event-2"))

    assert duplicate is None
    for field in (
        "event_id", "camera_id", "track_id", "object_type", "event_type",
        "severity", "description", "timestamp", "metadata", "snapshot_path",
        "clip_path", "status",
    ):
        assert field in first
    assert first["timestamp"] == first["timestamp_utc"]
    assert first["description"] == first["explanation"]
    assert first["metadata"]["rule_id"] == "restricted-1"


def test_unified_event_persists_in_existing_sqlite_table(tmp_path):
    payload = UnifiedEventPipeline(cooldown_seconds=0).prepare(raw_event())
    payload.update({
        "snapshot_path": "/evidence/cam-1/event-1/snapshot.jpg",
        "clip_path": "/evidence/cam-1/event-1/incident.mp4",
        "metadata": {"rule_id": "restricted-1", "source": "test"},
    })
    db_path = tmp_path / "events.db"
    database = SyncDatabase(str(db_path))
    database.init()
    database.insert_event(payload)
    database.close()

    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    row = connection.execute("SELECT * FROM events WHERE event_id = ?", ("event-1",)).fetchone()
    connection.close()
    assert row["description"] == payload["description"]
    assert json.loads(row["metadata"])["source"] == "test"
    assert row["snapshot_path"].endswith("snapshot.jpg")
    assert row["clip_path"].endswith("incident.mp4")


def test_detector_preserves_mocked_bytetrack_ids_for_person_and_vehicle():
    class Boxes:
        cls = torch.tensor([0, 2])
        id = torch.tensor([41, 88])
        conf = torch.tensor([0.91, 0.82])
        xyxy = torch.tensor([[10, 20, 50, 100], [60, 30, 160, 110]])

        def __len__(self):
            return 2

    class Result:
        boxes = Boxes()

    class Model:
        def track(self, *args, **kwargs):
            return [Result()]

    detector = Detector.__new__(Detector)
    detector.model = Model()
    detector.stride = 1
    detector.confidence = 0.4
    detector.imgsz = 640
    detector.metrics = PipelineMetrics()
    detector._frame_counter = 0
    detector._last_detections = []
    batch = detector.detect(np.zeros((120, 180, 3), dtype=np.uint8))

    assert [(item.track_id, item.class_name) for item in batch.detections] == [
        (41, "person"), (88, "vehicle")
    ]


def test_websocket_manager_still_broadcasts_normalized_events():
    class Socket:
        def __init__(self):
            self.accepted = False
            self.messages = []

        async def accept(self):
            self.accepted = True

        async def send_text(self, message):
            self.messages.append(message)

    async def scenario():
        manager = ConnectionManager()
        socket = Socket()
        await manager.connect(socket)
        await manager.broadcast_event(UnifiedEventPipeline(0).prepare(raw_event()))
        manager.disconnect(socket)
        return socket

    socket = asyncio.run(scenario())
    assert socket.accepted is True
    assert json.loads(socket.messages[0])["event_type"] == "restricted_zone_entry"
