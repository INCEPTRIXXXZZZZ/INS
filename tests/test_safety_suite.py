import json

import numpy as np

from ai.audio import AudioAnomalyDetector
from ai.environmental import CameraIntegrityAnalyzer, FireSmokeHeuristic
from ai.pipeline.detector import CLASS_MAP, Detection
from ai.safety import PERSON_DOWN, RECOVERED, SafetyAnalyzer
from ai.zones.zone_manager import ZoneManager
from backend.app.event_pipeline import UnifiedEventPipeline
from backend.app.health_monitor import OperationalHealthMonitor


class Clock:
    def __init__(self, value=0.0):
        self.value = value

    def __call__(self):
        return self.value

    def set(self, value):
        self.value = value


def person(track_id, bbox):
    x1, y1, x2, y2 = bbox
    return Detection(track_id, "person", 0.92, bbox, ((x1 + x2) // 2, y2))


def item(track_id, point=(200, 220)):
    x, y = point
    return Detection(track_id, "portable_object", 0.8, (x - 15, y - 30, x + 15, y), point)


def vehicle(track_id, point):
    x, y = point
    return Detection(track_id, "vehicle", 0.9, (x - 40, y - 35, x + 40, y), point, "car")


def test_temporal_collapse_requires_transition_and_persistent_low_motion():
    clock = Clock()
    analyzer = SafetyAnalyzer(now_provider=clock)
    upright = person(1, (100, 40, 150, 240))
    horizontal = person(1, (80, 175, 300, 250))
    assert analyzer.process([upright], "cam", True) == []
    clock.set(0.2)
    assert analyzer.process([horizontal], "cam", True) == []
    clock.set(0.8)
    assert analyzer.process([horizontal], "cam", True) == []
    clock.set(1.4)
    assert analyzer.process([horizontal], "cam", True) == []
    clock.set(2.0)
    events = analyzer.process([horizontal], "cam", True)
    assert [event.event_type for event in events] == ["possible_person_collapse"]
    assert events[0].metadata["state"] == PERSON_DOWN
    assert events[0].metadata["human_verification_required"] is True


def test_horizontal_first_detection_and_sitting_do_not_claim_collapse():
    clock = Clock()
    analyzer = SafetyAnalyzer(now_provider=clock)
    horizontal = person(2, (80, 175, 300, 250))
    for moment in (0, 1, 2, 3):
        clock.set(moment)
        assert not any(event.event_type == "possible_person_collapse" for event in analyzer.process([horizontal], "cam", True))

    upright = person(3, (100, 40, 150, 240))
    seated = person(3, (100, 120, 180, 240))
    clock.set(4)
    analyzer.process([upright], "cam", True)
    for moment in (4.5, 5.5, 6.5):
        clock.set(moment)
        assert not any(event.event_type == "possible_person_collapse" for event in analyzer.process([seated], "cam", True))


def test_collapse_state_recovers_after_upright_persistence():
    clock = Clock()
    analyzer = SafetyAnalyzer({"collapse": {"confirmation_seconds": 0.5, "immobility_speed_px_s": 500}}, clock)
    upright = person(4, (100, 40, 150, 240))
    down = person(4, (80, 175, 300, 250))
    analyzer.process([upright], "cam", True)
    clock.set(0.2); analyzer.process([down], "cam", True)
    clock.set(0.8); analyzer.process([down], "cam", True)
    assert analyzer.status_for_track(4) == PERSON_DOWN
    clock.set(1.0); analyzer.process([upright], "cam", True)
    clock.set(2.1); analyzer.process([upright], "cam", True)
    assert analyzer.status_for_track(4) == RECOVERED


def test_low_posture_needs_motion_and_duration():
    clock = Clock()
    analyzer = SafetyAnalyzer({"low_posture": {"duration_seconds": 1.0, "min_distance_px": 20}}, clock)
    for index, moment in enumerate((0, 0.5, 1.0, 1.5)):
        clock.set(moment)
        detection = person(5, (100 + index * 20, 160, 190 + index * 20, 250))
        events = analyzer.process([detection], "cam", True)
    assert any(event.event_type == "low_posture_movement" for event in events)


def test_unattended_object_requires_stationary_time_and_no_nearby_person():
    clock = Clock()
    analyzer = SafetyAnalyzer({"unattended_object": {"duration_seconds": 1.0}}, clock)
    analyzer.process([item(10)], "cam", True)
    clock.set(0.2); analyzer.process([item(10)], "cam", True)
    clock.set(1.3)
    events = analyzer.process([item(10)], "cam", True)
    assert any(event.event_type == "unattended_object" for event in events)

    nearby = person(11, (170, 100, 220, 220))
    analyzer.reset(); clock.set(2)
    analyzer.process([item(12), nearby], "cam", True)
    clock.set(2.2); analyzer.process([item(12), nearby], "cam", True)
    clock.set(4)
    assert not any(event.event_type == "unattended_object" for event in analyzer.process([item(12), nearby], "cam", True))


def test_animal_and_portable_object_classes_are_separate_from_people():
    assert CLASS_MAP[16] == "animal"
    assert CLASS_MAP[24] == "portable_object"
    assert CLASS_MAP[0] == "person"


def test_camera_integrity_freeze_and_occlusion_are_temporal():
    clock = Clock()
    rng = np.random.default_rng(4)
    textured = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    analyzer = CameraIntegrityAnalyzer({"sample_seconds": 0, "freeze_seconds": 1, "freeze_mean_difference": 0.01}, clock)
    assert analyzer.process(textured, "cam") == []
    clock.set(0.5); assert analyzer.process(textured.copy(), "cam") == []
    clock.set(1.6)
    assert any(event.event_type == "camera_frozen" for event in analyzer.process(textured.copy(), "cam"))

    analyzer = CameraIntegrityAnalyzer({"sample_seconds": 0, "occlusion_seconds": 1, "freeze_seconds": 99}, clock)
    black = np.zeros((80, 120, 3), dtype=np.uint8)
    clock.set(2); assert analyzer.process(black, "cam") == []
    clock.set(3.1)
    assert any(event.event_type == "camera_occluded" for event in analyzer.process(black, "cam"))


def test_fire_heuristic_needs_n_of_m_changing_frames():
    clock = Clock()
    analyzer = FireSmokeHeuristic({"enabled": True, "sample_seconds": 0, "window_frames": 4, "required_frames": 3, "cooldown_seconds": 0}, clock)
    events = []
    for index in range(4):
        frame = np.zeros((120, 180, 3), dtype=np.uint8)
        x = 20 + index * 3
        frame[35:95, x:x + 35] = (0, 140, 255)
        clock.set(index * 0.2)
        events.extend(analyzer.process(frame, "cam"))
    assert any(event.event_type == "possible_fire" for event in events)
    fire = next(event for event in events if event.event_type == "possible_fire")
    assert fire.metadata["experimental"] is True
    assert "heuristic" in fire.metadata["claim_limit"].lower()


def test_audio_anomaly_is_honestly_labelled_and_uses_baseline():
    clock = Clock()
    detector = AudioAnomalyDetector({"cooldown_seconds": 0}, clock)
    ambient = np.full(1024, 0.01, dtype=np.float32)
    assert detector.process(ambient, 16000) is None
    impulse = np.zeros(1024, dtype=np.float32)
    impulse[500] = 1.0
    anomaly = detector.process(impulse, 16000)
    assert anomaly is not None
    event = detector.to_event("cam", anomaly)
    assert event.event_type == "audio_impulsive_anomaly"
    assert "gunshot" not in event.explanation.lower()


def test_incident_correlation_adds_shared_id_signals_and_priority_reasons():
    pipeline = UnifiedEventPipeline(0, correlation_window_seconds=10)
    collapse = pipeline.prepare({"camera_id": "cam", "track_id": 8, "object_type": "person", "event_type": "possible_person_collapse", "score": 88})
    audio = pipeline.prepare({"camera_id": "cam", "track_id": -1, "object_type": "audio", "event_type": "audio_impulsive_anomaly", "score": 60})
    assert collapse["metadata"]["incident_id"] == audio["metadata"]["incident_id"]
    assert audio["metadata"]["contributing_signals"] == ["possible_person_collapse", "audio_impulsive_anomaly"]
    assert len(audio["metadata"]["priority_reasons"]) >= 2


def test_zone_stopped_vehicle_crowd_surge_and_directional_counts(tmp_path, monkeypatch):
    config = {
        "cooldown_seconds": 0,
        "zones": [{"id": "road", "name": "Road", "type": "road", "points": [[0, 0], [500, 0], [500, 500], [0, 500]]}],
        "lines": [{"id": "gate", "name": "Gate", "start": [0, 200], "end": [500, 200]}],
        "rules": {"stopped_vehicle": {"enabled": True, "duration_seconds": 1, "stationary_speed_px_s": 8, "zone_types": ["road"]}},
    }
    path = tmp_path / "zones.json"
    path.write_text(json.dumps(config))
    clock = Clock(10)
    monkeypatch.setattr("ai.zones.zone_manager.time.monotonic", clock)
    manager = ZoneManager(str(path), "cam")
    manager.check_intrusions([vehicle(20, (250, 250))])
    clock.set(10.2); manager.check_intrusions([vehicle(20, (250, 250))])
    clock.set(11.3)
    assert any(event.event_type == "stopped_vehicle" for event in manager.check_intrusions([vehicle(20, (250, 250))]))

    clock.set(12); manager.check_intrusions([person(21, (40, 100, 80, 190))])
    clock.set(12.5)
    crossing = manager.check_intrusions([person(21, (40, 210, 80, 260))])
    line_event = next(event for event in crossing if event.event_type == "line_crossing")
    assert line_event.metadata["line_counts"]["total"] == 1
    assert manager.get_counts()["gate"]["total"] == 1


def test_crowd_surge_requires_dense_coherent_temporal_motion(tmp_path, monkeypatch):
    config = {
        "cooldown_seconds": 0,
        "zones": [{"id": "plaza", "name": "Plaza", "type": "public", "points": [[0, 0], [600, 0], [600, 500], [0, 500]]}],
        "lines": [],
        "rules": {
            "rapid_movement": {"enabled": False},
            "crowd_surge": {"enabled": True, "min_people": 3, "proximity_px": 150, "mean_speed_px_s": 50, "direction_coherence": 0.7, "duration_seconds": 0.5, "zone_types": ["public"]},
        },
    }
    path = tmp_path / "crowd.json"
    path.write_text(json.dumps(config))
    clock = Clock(20)
    monkeypatch.setattr("ai.zones.zone_manager.time.monotonic", clock)
    manager = ZoneManager(str(path), "cam")

    def crowd(offset):
        return [
            person(30, (100 + offset, 80, 140 + offset, 200)),
            person(31, (150 + offset, 80, 190 + offset, 200)),
            person(32, (200 + offset, 80, 240 + offset, 200)),
        ]

    manager.check_intrusions(crowd(0))
    clock.set(20.5)
    assert not any(event.event_type == "crowd_surge" for event in manager.check_intrusions(crowd(40)))
    clock.set(21.1)
    events = manager.check_intrusions(crowd(80))
    surge = next(event for event in events if event.event_type == "crowd_surge")
    assert surge.metadata["cues"]["person_count"] == 3
    assert surge.metadata["cues"]["direction_coherence"] >= 0.7


def test_operational_health_monitor_emits_after_persistence():
    clock = Clock()
    monitor = OperationalHealthMonitor("cam", 10, clock, grace_seconds=0, persistence_seconds=1, cooldown_seconds=0)
    state = {"source_status": "running", "ai_fps": 1, "latency_ms": 100, "dropped_frames": 0}
    assert monitor.evaluate(state)[0] == []
    clock.set(1.1)
    events, active = monitor.evaluate(state)
    assert any(event.event_type == "system_health_alert" for event in events)
    assert any(alert["type"] == "low_ai_fps" for alert in active)


def test_tailgating_and_climbing_optional_rules_use_temporal_crossing_cues(tmp_path, monkeypatch):
    config = {
        "cooldown_seconds": 0,
        "zones": [],
        "lines": [{"id": "gate", "name": "Gate", "start": [0, 200], "end": [500, 200]}],
        "rules": {
            "rapid_movement": {"enabled": False},
            "tailgating": {"enabled": True, "min_people": 2, "window_seconds": 2},
            "climbing": {"enabled": True, "vertical_speed_px_s": 50, "vertical_dominance": 1.2, "bbox_height_change_ratio": 0.1},
        },
    }
    path = tmp_path / "boundary.json"
    path.write_text(json.dumps(config))
    clock = Clock(30)
    monkeypatch.setattr("ai.zones.zone_manager.time.monotonic", clock)
    manager = ZoneManager(str(path), "cam")
    manager.check_intrusions([person(40, (100, 90, 150, 190)), person(41, (200, 90, 250, 190))])
    clock.set(30.5)
    first = manager.check_intrusions([person(40, (100, 100, 150, 250)), person(41, (200, 90, 250, 190))])
    assert any(event.event_type == "possible_boundary_climb" for event in first)
    clock.set(31)
    second = manager.check_intrusions([person(40, (100, 100, 150, 250)), person(41, (200, 100, 250, 250))])
    tailgate = next(event for event in second if event.event_type == "possible_gate_tailgating")
    assert tailgate.metadata["track_ids"] == [40, 41]
    assert tailgate.metadata["human_verification_required"] is True


def test_repeat_visit_is_session_track_pattern_not_identity_claim(tmp_path, monkeypatch):
    config = {
        "cooldown_seconds": 0,
        "zones": [{"id": "lobby", "name": "Lobby", "type": "public", "points": [[0, 0], [300, 0], [300, 300], [0, 300]]}],
        "lines": [],
        "rules": {"rapid_movement": {"enabled": False}, "repeat_visit": {"enabled": True, "visit_count": 3, "window_seconds": 20}},
    }
    path = tmp_path / "repeat.json"
    path.write_text(json.dumps(config))
    clock = Clock(40)
    monkeypatch.setattr("ai.zones.zone_manager.time.monotonic", clock)
    manager = ZoneManager(str(path), "cam")
    inside = person(50, (100, 80, 150, 200))
    outside = person(50, (400, 80, 450, 200))
    manager.check_intrusions([inside])
    clock.set(41); manager.check_intrusions([outside])
    clock.set(42); manager.check_intrusions([inside])
    clock.set(43); manager.check_intrusions([outside])
    clock.set(44)
    events = manager.check_intrusions([inside])
    repeat = next(event for event in events if event.event_type == "repeat_visit_pattern")
    assert repeat.metadata["cues"]["visit_count"] == 3
    assert "not biometric" in repeat.metadata["claim_limit"]


def test_route_deviation_requires_prior_corridor_presence_and_grace_time(tmp_path, monkeypatch):
    config = {
        "cooldown_seconds": 0,
        "zones": [{"id": "route", "name": "Patrol Route", "type": "route_corridor", "points": [[0, 0], [300, 0], [300, 300], [0, 300]]}],
        "lines": [],
        "rules": {"rapid_movement": {"enabled": False}, "route_deviation": {"enabled": True, "duration_seconds": 2, "zone_types": ["route_corridor"]}},
    }
    path = tmp_path / "route.json"
    path.write_text(json.dumps(config))
    clock = Clock(50)
    monkeypatch.setattr("ai.zones.zone_manager.time.monotonic", clock)
    manager = ZoneManager(str(path), "cam")
    inside = person(60, (100, 80, 150, 200))
    outside = person(60, (380, 80, 430, 200))
    assert not any(event.event_type == "route_deviation" for event in manager.check_intrusions([inside]))
    clock.set(51); assert not any(event.event_type == "route_deviation" for event in manager.check_intrusions([outside]))
    clock.set(53.1)
    route = next(event for event in manager.check_intrusions([outside]) if event.event_type == "route_deviation")
    assert route.metadata["cues"]["outside_seconds"] >= 2
