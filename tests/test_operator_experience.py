import asyncio

import cv2
import numpy as np

from ai.evidence import EvidenceManager
from backend.app.camera_manager import CameraManager
from backend.app.database import Database
from backend.app.event_pipeline import SeverityPolicy, UnifiedEventPipeline
from backend.app.models import IntrusionEventSchema


def operator_event():
    return IntrusionEventSchema(
        event_id="operator-event",
        event_type="restricted_zone_entry",
        timestamp_utc="2026-08-30T12:00:00+00:00",
        camera_id="north_gate",
        track_id=4,
        object_type="person",
        confidence=.9,
        zone_id="restricted",
        severity="HIGH",
        explanation="Person entered the restricted zone",
        status="NEW",
    )


def test_alert_can_be_acknowledged_then_resolved_with_a_note(tmp_path):
    async def scenario():
        database = Database(str(tmp_path / "events.db"))
        await database.init()
        await database.insert_event(operator_event())
        acknowledged = await database.update_event_workflow(
            "operator-event", "ACKNOWLEDGED", "2026-08-30T12:01:00+00:00", "Checking camera"
        )
        resolved = await database.update_event_workflow(
            "operator-event", "RESOLVED", "2026-08-30T12:02:00+00:00", "Patrol confirmed clear"
        )
        await database.close()
        return acknowledged, resolved

    acknowledged, resolved = asyncio.run(scenario())
    assert acknowledged.status == "ACKNOWLEDGED"
    assert acknowledged.acknowledged_at == "2026-08-30T12:01:00+00:00"
    assert resolved.status == "RESOLVED"
    assert resolved.resolved_at == "2026-08-30T12:02:00+00:00"
    assert resolved.operator_note == "Patrol confirmed clear"


def test_central_severity_policy_uses_observable_context():
    unknown = UnifiedEventPipeline.normalize({
        "event_type": "unknown_identity", "score": 99, "severity": "critical",
        "camera_id": "cam", "track_id": 1,
    })
    intrusion = UnifiedEventPipeline.normalize({
        "event_type": "restricted_zone_entry", "score": 70, "severity": "low",
        "camera_id": "cam", "track_id": 1,
    })
    assert unknown["severity"] == "INFO"
    assert intrusion["severity"] == "HIGH"
    assert SeverityPolicy.classify("unregistered_module", 60, {}) == "MEDIUM"


def test_snapshot_and_async_rolling_clip_are_playable(tmp_path):
    manager = EvidenceManager(str(tmp_path / "evidence"), fps=2, before_seconds=1, after_seconds=1)
    for value in (20, 30):
        manager.add_frame(np.full((48, 64, 3), value, dtype=np.uint8))
    payload = {"event_id": "clip-event"}
    manager.capture(payload, np.full((48, 64, 3), 100, dtype=np.uint8))
    for value in (40, 50):
        manager.add_frame(np.full((48, 64, 3), value, dtype=np.uint8))
    manager.close()

    snapshot = tmp_path / "evidence" / "clip-event" / "snapshot.jpg"
    clip = tmp_path / "evidence" / "clip-event" / "incident.mp4"
    capture = cv2.VideoCapture(str(clip))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    opened = capture.isOpened()
    capture.release()
    assert snapshot.exists()
    assert clip.exists() and opened
    assert frames >= 4


def test_system_health_counts_online_and_offline_cameras():
    class Worker:
        def __init__(self, status, ai_active):
            self.state = {"source_status": status, "ai_active": ai_active}

    manager = CameraManager.__new__(CameraManager)
    manager.workers = {"online": Worker("running", True)}
    manager.preview_workers = {"offline": Worker("error", False)}
    health = manager.system_health()
    assert health["camera_count"] == 2
    assert health["online_cameras"] == 1
    assert health["ai_camera_count"] == 1
    assert "ram_mb" in health and "gpu_allocated_mb" in health
