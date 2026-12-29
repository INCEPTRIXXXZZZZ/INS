import time

import cv2
import numpy as np
import pytest

from ai.behavior import SuspicionEngine
from ai.environmental import TrainedFireSmokeDetector
from ai.pipeline.detector import Detection
from ai.safety import SafetyAnalyzer
from ai.semantic_correction import PortableObjectSemanticCorrector
from backend.app.camera_manager import _resource_metrics
from backend.app.database import Database
from backend.app.models import IntrusionEventSchema


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


def detection(track_id, class_name, bbox, confidence=0.8):
    x1, y1, x2, y2 = bbox
    return Detection(track_id, class_name, confidence, bbox, ((x1 + x2) // 2, y2), raw_class_id=16, raw_class_name="dog")


def test_dark_upright_stationary_bag_is_corrected_from_animal():
    clock = Clock()
    corrector = PortableObjectSemanticCorrector(now_provider=clock)
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    cv2.rectangle(frame, (300, 280), (350, 430), (12, 12, 12), -1)
    item = detection(12, "animal", (300, 280, 350, 430), 0.54)
    assert corrector.process(frame, [item], True)[0].class_name == "portable_object_candidate"
    clock.value = 0.5
    item = detection(12, "animal", (300, 280, 350, 430), 0.54)
    corrected = corrector.process(frame, [item], True)[0]
    assert corrected.class_name == "portable_object"
    assert corrected.semantic_correction["raw_class_name"] == "dog"


def test_horizontal_moving_dark_animal_is_not_changed_to_bag():
    clock = Clock()
    corrector = PortableObjectSemanticCorrector(now_provider=clock)
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    for index in range(5):
        item = detection(3, "animal", (100 + index * 25, 250, 220 + index * 25, 300))
        assert corrector.process(frame, [item], True)[0].class_name == "animal"
        clock.value += 0.25


def test_crowded_parallel_visual_motion_does_not_become_fight(monkeypatch):
    clock = Clock()
    engine = SuspicionEngine({"fighting": {
        "candidate_distance_px": 100, "motion_threshold_px_s": 10,
        "relative_motion_threshold_px_s": 10, "distance_change_threshold_px_s": 5,
        "minimum_interaction_seconds": 0.3, "confirmation_frames": 4,
        "minimum_high_motion_observations": 2, "minimum_relative_motion_observations": 2,
        "minimum_distance_reversals": 1, "minimum_visual_motion_observations": 2,
        "crowd_gate_people": 4,
    }}, now_provider=clock)
    monkeypatch.setattr(engine, "_pair_visual_motion", lambda *args: 8.0)
    frame = np.zeros((400, 500, 3), dtype=np.uint8)
    events = []
    for offset in range(0, 50, 10):
        people = [detection(track, "person", (x + offset, 180, x + 30 + offset, 260))
                  for track, x in enumerate((160, 195, 230, 265), 1)]
        events.extend(engine.evaluate(people, "crowd", True, frame))
        clock.value += 0.1
    assert not any(event.event_type == "possible_altercation" for event in events)


def test_early_fire_quality_gate_accepts_interior_and_rejects_edge_boxes():
    detector = TrainedFireSmokeDetector.__new__(TrainedFireSmokeDetector)
    detector.fire_early_confidence = 0.075
    detector.fire_edge_margin_ratio = 0.01
    shape = (720, 1280, 3)
    assert detector._early_fire_candidate(shape, (0.08, [600, 200, 680, 300])) is True
    assert detector._early_fire_candidate(shape, (0.07, [600, 200, 680, 300])) is False
    assert detector._early_fire_candidate(shape, (0.09, [0, 200, 120, 400])) is False
    assert detector._early_fire_candidate(shape, (0.09, [500, 600, 800, 720])) is False


def test_fire_support_accepts_compact_white_flame_but_rejects_thin_bright_light():
    frame = np.zeros((720,1280,3),np.uint8)
    frame[100:210,1100:1220] = 255
    assert TrainedFireSmokeDetector._fire_candidate_supported(frame,(.08,[1100,100,1220,210]))
    frame[:] = 0
    frame[100:300,1100:1120] = 255
    assert not TrainedFireSmokeDetector._fire_candidate_supported(frame,(.20,[1100,100,1120,300]))


def test_mid_confidence_dull_orange_region_is_not_fire_support():
    # Regression for the supplied normal parking-lot footage: a trained-model
    # false box had only about 5.3% warm pixels and no white flame core.
    frame = np.zeros((200,200,3),np.uint8)
    frame[:10,:106] = (0,100,200)
    assert not TrainedFireSmokeDetector._fire_candidate_supported(frame,(.29,[0,0,200,200]))


def test_moving_orange_object_does_not_accumulate_fire_votes():
    detector = TrainedFireSmokeDetector.__new__(TrainedFireSmokeDetector)
    detector.window = 5
    detector.fire_required = detector.fire_early_required = 2
    detector.fire_strong_confidence = .30
    detector.fire_early_confidence = .075
    detector.fire_edge_margin_ratio = .01
    detector.fire_max_center_shift_ratio = .45
    detector.max_gap_seconds = 2
    detector._regions = {"fire":[],"smoke":[]}
    shape=(720,1280,3)
    assert not detector._confirm_regions("fire",[(.25,[389,412,437,468])],shape,0)
    assert not detector._confirm_regions("fire",[(.25,[384,450,434,490])],shape,.6)


def test_pose_supported_stationary_crouch_is_reported_after_persistence():
    clock = Clock()
    analyzer = SafetyAnalyzer({"collapse": {"enabled": False}, "low_posture": {
        "duration_seconds": 1.0, "stationary_duration_seconds": 1.5,
    }}, clock)
    person = detection(7, "person", (100, 100, 150, 220))
    pose = {"visible_keypoints": 10, "knees_near_or_above_hips": True}
    assert not analyzer.process([person], "cam", True, {7: pose})
    clock.value = 1.6
    events = analyzer.process([person], "cam", True, {7: pose})
    assert any(event.event_type == "sustained_low_posture" for event in events)


def test_health_uses_bounded_whole_system_cpu_and_driver_gpu_fields():
    metrics = _resource_metrics()
    assert metrics["cpu_percent"] is None or 0 <= metrics["cpu_percent"] <= 100
    assert "process_cpu_percent" in metrics
    assert "gpu_memory_used_mb" in metrics
    assert "gpu_utilization_percent" in metrics


@pytest.mark.asyncio
async def test_clear_incident_history_retains_non_event_data(tmp_path):
    database = Database(str(tmp_path / "events.db"))
    await database.init()
    event = IntrusionEventSchema(
        event_id="field-test", event_type="test", timestamp_utc="2026-08-31T00:00:00+00:00",
        camera_id="cam", track_id=1, object_type="person", confidence=0.8,
        zone_id="zone", severity="LOW", explanation="test",
    )
    await database.insert_event(event)
    result = await database.clear_incident_history()
    assert result["events_cleared"] == 1
    assert result["evidence_retained"] is True
    assert await database.get_event_count() == 0
    await database.close()
