"""Regressions for user-observed failures, including actual display-rate timing."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ai.behavior import SuspicionEngine
from ai.environmental import TrainedFireSmokeDetector
from ai.pipeline.detector import Detection
from ai.safety import SafetyAnalyzer
from ai.zones.zone_manager import ZoneManager


def person(track, x, y=180):
    return Detection(track, "person", .95, (x-20, y-160, x+20, y), (x, y))


@pytest.mark.parametrize("fps", [6, 12, 30])
def test_upper_body_interaction_is_detected_at_actual_camera_rates(fps):
    clock = [0.]
    engine = SuspicionEngine(now_provider=lambda: clock[0])
    events = []
    for index in range(fps * 3):
        clock[0] = index / fps
        frame = np.zeros((220, 200, 3), np.uint8)
        value = 230 if int(clock[0] * 5) % 2 else 0
        frame[50:85, 65:80] = value
        frame[50:85, 105:120] = value
        events += engine.evaluate([person(1, 70), person(2, 110)], "test", True, frame)
    assert any(e.event_type == "possible_altercation" for e in events)


def test_visual_reference_is_not_overwritten_between_samples():
    clock = [0.]
    engine = SuspicionEngine(now_provider=lambda: clock[0])
    engine.evaluate([], "test", True, np.zeros((50, 50, 3), np.uint8))
    clock[0] = .05
    engine.evaluate([], "test", True, np.full((50, 50, 3), 200, np.uint8))
    assert engine._previous_gray.max() == 0


def test_stationary_bag_tolerates_high_fps_tracking_jitter():
    clock = [0.]
    safety = SafetyAnalyzer(now_provider=lambda: clock[0])
    events = []
    for index in range(300):
        clock[0] = index / 30
        x = 100 + index % 2 * 3
        bag = Detection(1, "portable_object", .8, (x-20, 140, x+20, 200), (x, 200))
        events += safety.process([bag], "test", True)
    assert len([e for e in events if e.event_type == "unattended_object"]) == 1
    assert safety.object_progress()["1"]["status"] == "alerted"


def test_weak_wall_prediction_has_no_fire_support():
    wall = np.full((100, 200, 3), (70, 85, 95), np.uint8)
    assert not TrainedFireSmokeDetector._fire_candidate_supported(wall, (.2, [50, 20, 60, 80]))


def test_weak_dull_orange_object_is_not_supported_as_fire():
    orange = np.full((100, 100, 3), (70, 120, 190), np.uint8)
    assert not TrainedFireSmokeDetector._fire_candidate_supported(orange, (.15, [20, 20, 80, 80]))


def test_fire_overlay_requires_confirmation(tmp_path, monkeypatch):
    clock = [0.]
    model = TrainedFireSmokeDetector(tmp_path, {"enabled": False, "small_fire_tiling": False}, lambda: clock[0])
    model.enabled = True
    monkeypatch.setattr(TrainedFireSmokeDetector, "_model", SimpleNamespace(predict=lambda *a, **k: []))
    model._collect_results = lambda *a: {"fire": [(.4, [50, 40, 100, 90])], "smoke": []}
    frame = np.zeros((150, 200, 3), np.uint8)
    frame[40:90, 50:100] = (0, 130, 255)
    assert not model.process(frame, "test")
    assert not model.last_overlays
    clock[0] = .3
    assert model.process(frame, "test")
    assert model.last_overlays[0]["confirmed"]


def test_small_fire_gets_prompt_second_tile_sample(tmp_path, monkeypatch):
    clock = [0.]
    model = TrainedFireSmokeDetector(tmp_path, {"enabled": False, "tile_interval_seconds": .5}, lambda: clock[0])
    model.enabled = True
    monkeypatch.setattr(TrainedFireSmokeDetector, "_model", SimpleNamespace(predict=lambda *a, **k: []))
    model._collect_results = lambda results, offsets, thresholds: {"fire": [(.4, [50, 40, 100, 90])] if len(offsets) == 4 else [], "smoke": []}
    frame = np.zeros((150, 200, 3), np.uint8)
    frame[40:90, 50:100] = (0, 130, 255)
    assert not model.process(frame, "test")
    clock[0] = .3
    assert model.process(frame, "test")
    assert model._last_tile_sample == .3


@pytest.mark.parametrize("speed,expected", [(150, True), (15, False)])
def test_scene_crowd_surge_without_polygon(tmp_path, monkeypatch, speed, expected):
    path = tmp_path / "zones.json"
    path.write_text(json.dumps({"zones": [], "lines": [], "rules": {"crowd_surge": {"enabled": True, "scope": "scene"}}}))
    manager = ZoneManager(str(path))
    clock = [0.]
    monkeypatch.setattr("ai.zones.zone_manager.time.monotonic", lambda: clock[0])
    events = []
    for index in range(25):
        clock[0] = index / 10
        events += manager.check_intrusions([person(i+1, round(50 + i * 30 + speed * clock[0])) for i in range(4)])
    assert any(e.event_type == "crowd_surge" for e in events) == expected


def test_face_detector_stays_enabled_with_recognition(tmp_path, monkeypatch):
    from ai import analytics
    enabled_flags = []
    class FakeFace:
        name = "face_detection"
        def __init__(self, root, enabled, config):
            enabled_flags.append(enabled)
            self.enabled, self.status = enabled, "ready"
        def process(self, *args):
            return analytics.AnalyticsResult(overlays={"faces": [{"bbox": [1, 2, 10, 12]}]})
    class FakeRecognition:
        name, enabled, status = "face_recognition", True, "ready"
        def __init__(self, *args): pass
        def process(self, *args): return analytics.AnalyticsResult(overlays={"faces": []})
    monkeypatch.setattr(analytics, "FaceDetectionModule", FakeFace)
    monkeypatch.setattr(analytics, "FaceRecognitionModule", FakeRecognition)
    config = {key: {"enabled": False} for key in ("behavior", "safety", "pose", "camera_integrity", "fire_smoke", "anpr")}
    config.update(face_detection={"enabled": True}, face_recognition={"enabled": True})
    coordinator = analytics.AnalyticsCoordinator(tmp_path, "test", config, None)
    result = coordinator.process_tracks(np.zeros((40, 40, 3), np.uint8), [], True)
    assert enabled_flags == [True]
    assert result.overlays["faces"]


def test_model_numpy_values_can_reach_evidence_database_and_websocket():
    from backend.app.event_pipeline import UnifiedEventPipeline
    payload = UnifiedEventPipeline().prepare({"event_type": "possible_altercation", "camera_id": "cam", "track_id": 1,
        "metadata": {"pose": {"angle": np.float32(21.5), "visible": np.bool_(True), "points": np.array([1., 2.]), "missing": float("nan")}}})
    encoded = json.dumps(payload, allow_nan=False)
    assert json.loads(encoded)["metadata"]["pose"] == {"angle": 21.5, "visible": True, "points": [1., 2.], "missing": None}


def test_fall_safety_continues_across_unambiguous_short_id_switch():
    clock = [0.]
    analyzer = SafetyAnalyzer(now_provider=lambda: clock[0])
    def detection(track, box):
        x1, y1, x2, y2 = box
        return Detection(track, "person", .9, box, ((x1+x2)//2, y2))
    analyzer.process([detection(1, (100, 40, 150, 240))], "test", True)
    clock[0] = .2
    analyzer.process([detection(1, (100, 150, 150, 240))], "test", True)
    clock[0] = .4
    analyzer.process([detection(3, (80, 175, 240, 250))], "test", True)
    clock[0] = 1.
    analyzer.process([detection(3, (80, 175, 240, 250))], "test", True)
    clock[0] = 1.7
    events = analyzer.process([detection(3, (80, 175, 240, 250))], "test", True)
    assert any(e.event_type == "possible_person_collapse" for e in events)


@pytest.mark.parametrize("current_speed,expected", [(100, False), (50, True)])
def test_hybrid_fight_checks_current_travel_not_just_recent_average(current_speed, expected):
    from ai.behavior import _PairInteraction
    engine = SuspicionEngine()
    pair = _PairInteraction(started_at=0., last_seen_at=1.8, observations=8,
                            last_visual_at=2., last_visual_motion_percent=10.)
    pair.evidence.append((1.8, 0, 3, 3, 2))
    pair.translation_history.extend((1.8, 30.) for _ in range(10))
    engine._pairs[(1, 2)] = pair
    people = [person(1, 100), person(2, 140)]
    speeds = {1: current_speed + 50, 2: current_speed - 50}
    pixels = np.zeros((220, 220), np.uint8)
    event = engine._evaluate_pair(*people, people, {i: (v, 0) for i, v in speeds.items()},
                                  speeds, 2., pixels, pixels, "test")
    assert (event is not None) == expected


@pytest.mark.parametrize("outward,expected", [(True, True), (False, False)])
def test_surge_distinguishes_outward_escape_from_incoherent_motion(tmp_path, outward, expected):
    from ai.zones.zone_manager import Zone
    path = tmp_path / "zones.json"
    path.write_text(json.dumps({"rules": {"crowd_surge": {"enabled": True}}, "zones": [], "lines": []}))
    manager = ZoneManager(str(path))
    points = [(70, 100), (130, 100), (100, 70), (100, 130)]
    people = [person(i+1, x, y) for i, (x, y) in enumerate(points)]
    vectors = {i+1: ((x-100)*6, (y-100)*6) if outward else ((y-100)*6, -(x-100)*6)
               for i, (x, y) in enumerate(points)}
    zone = Zone("scene", "Scene", "public", [])
    events = []
    for now in (0., .5, 1., 1.5):
        events += manager._evaluate_crowd_surge({"scene": people}, {"scene": zone}, vectors, now)
    assert any(e.event_type == "crowd_surge" for e in events) == expected
