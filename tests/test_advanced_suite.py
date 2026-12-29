import json
from pathlib import Path

import numpy as np

from ai.audio_stream import AudioSetClassifier
from ai.pipeline.detector import Detection
from ai.zones.zone_manager import ZoneManager
from backend.app.database import SyncDatabase
from backend.app.health_monitor import OperationalHealthMonitor


def detection(track_id, kind, point, vehicle_type=None):
    x, y = point
    return Detection(track_id, kind, 0.9, (x - 15, y - 40, x + 15, y), point, vehicle_type)


def test_vehicle_counts_and_animal_events(tmp_path):
    config = tmp_path / "zones.json"
    config.write_text(json.dumps({
        "cooldown_seconds": 0,
        "rules": {"animal_movement": {"enabled": True}},
        "zones": [{"id": "p", "name": "Perimeter", "type": "perimeter",
                   "points": [[0, 0], [200, 0], [200, 200], [0, 200]]}],
        "lines": [{"id": "gate", "name": "Gate", "start": [0, 100], "end": [200, 100]}],
    }), encoding="utf-8")
    manager = ZoneManager(str(config), camera_id="cam")
    manager.check_intrusions([detection(8, "vehicle", (50, 80), "car")])
    events = manager.check_intrusions([detection(8, "vehicle", (50, 120), "car")])
    assert any(event.event_type == "vehicle_line_crossing" for event in events)
    assert manager.get_counts()["gate"]["vehicle_entries"] == 1
    animal_events = manager.check_intrusions([detection(9, "animal", (50, 50))])
    assert animal_events[0].event_type == "animal_movement"
    assert animal_events[0].object_type == "animal"


def test_incidents_are_consolidated(tmp_path):
    database = SyncDatabase(str(tmp_path / "events.db"))
    database.init()
    base = {"timestamp_utc": "2026-01-01T00:00:00+00:00", "camera_id": "cam", "track_id": 2,
            "object_type": "person", "confidence": 0.9, "zone_id": "z", "severity": "HIGH",
            "explanation": "signal", "metadata": {"incident_id": "inc-test", "priority_reasons": ["reason"]}}
    database.insert_event({**base, "event_id": "e1", "event_type": "possible_altercation"})
    database.insert_event({**base, "event_id": "e2", "event_type": "audio_impulsive_anomaly"})
    row = database._db.execute("SELECT * FROM incidents WHERE incident_id='inc-test'").fetchone()
    assert row["event_count"] == 2
    assert json.loads(row["signals"]) == ["possible_altercation", "audio_impulsive_anomaly"]
    database.close()


def test_health_reports_disk_gpu_and_write_failures(tmp_path):
    clock = [100.0]
    monitor = OperationalHealthMonitor("cam", 10, now_provider=lambda: clock[0], grace_seconds=0,
                                       persistence_seconds=0, cooldown_seconds=0, disk_path=str(tmp_path))
    state = {"source_status": "running", "ai_fps": 10, "latency_ms": 10, "dropped_frames": 0,
             "resource_metrics": {"gpu_memory_percent": 95, "gpu_reserved_mb": 7600, "gpu_total_mb": 8000},
             "evidence_write_errors": 1, "last_evidence_error": "disk write failed",
             "database_write_errors": 1, "last_database_error": "database locked"}
    events, alerts = monitor.evaluate(state)
    kinds = {event.metadata["health_signal"] for event in events}
    assert {"gpu_memory_pressure", "evidence_write_error", "database_write_error"} <= kinds
    assert any(alert["type"] == "gpu_memory_pressure" for alert in alerts)


def test_local_yamnet_is_loadable_and_has_required_classes():
    root = Path(__file__).resolve().parents[1]
    classifier = AudioSetClassifier(root, {})
    result = classifier.classify(np.zeros(16000, dtype=np.float32), 16000)
    assert result["trained_model_available"] is True
    labels = Path(root / "models/yamnet/yamnet_categories.tsv").read_text(encoding="utf-8")
    assert "Gunshot; gunfire" in labels and "Explosion" in labels and "Glass" in labels

