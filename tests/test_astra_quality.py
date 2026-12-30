"""Failure-oriented regressions for the cross-feature reliability audit."""
import asyncio
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ai.analytics import AnalyticsCoordinator, AnalyticsResult, TrackStateStore
from ai.anpr import OfflineANPRService, PlateReading, WATCHLIST
from ai.behavior import SuspicionEngine
from ai.environmental import CameraIntegrityAnalyzer, TrainedFireSmokeDetector
from ai.evidence import EvidenceManager
from ai.pipeline.detector import Detection
from ai.pose import PoseEstimator
from ai.safety import SafetyAnalyzer
from ai.semantic_correction import PortableObjectSemanticCorrector
from ai.sources.video_source import FileSource
from backend.app.camera_manager import CameraManager
from backend.app.database import Database, SyncDatabase
from backend.app.event_pipeline import UnifiedEventPipeline
from backend.app.models import IntrusionEventSchema
from backend.app.websocket import ConnectionManager
from ai.zones.zone_manager import ZoneManager


class Clock:
    value = 0.0
    def __call__(self):
        return self.value


def detection(track=1, kind="person", point=(50, 80), bbox=None):
    x, y = point
    return Detection(track, kind, .9, bbox or (x - 15, y - 40, x + 15, y), point)


def hazard(tmp_path, clock=None, **config):
    return TrainedFireSmokeDetector(tmp_path, {"enabled": False, **config}, clock)


@pytest.mark.parametrize("label,confidence,count", [("fire", .3, 2), ("fire", .25, 3), ("fire", .09, 3), ("smoke", .6, 3)])
def test_hazards_confirm_same_region(tmp_path, label, confidence, count):
    model = hazard(tmp_path)
    for step in range(count):
        result = model._confirm_regions(label, [(confidence, [100 + step, 100, 160 + step, 170])], (400, 600, 3), step * .3)
        assert bool(result) == (step == count - 1)


def test_recent_trained_smoke_allows_two_frame_weak_fire_confirmation(tmp_path):
    model = hazard(tmp_path)
    model._last_fired["smoke"] = 1.0
    assert not model._confirm_regions("fire", [(.25, [100, 100, 160, 170])], (400, 600, 3), 1.1)
    result = model._confirm_regions("fire", [(.25, [101, 100, 161, 170])], (400, 600, 3), 1.4)
    assert result and result[0][4] == "smoke_correlated_early_warning"


@pytest.mark.parametrize("label,confidence", [("fire", .5), ("smoke", .6)])
def test_hazard_boxes_in_different_places_never_combine(tmp_path, label, confidence):
    model = hazard(tmp_path)
    for step in range(5):
        assert not model._confirm_regions(label, [(confidence, [20 + 100 * step, 100, 50 + 100 * step, 140])], (400, 600, 3), step * .3)


def test_hazard_duplicates_are_only_one_vote_and_gap_expires(tmp_path):
    model = hazard(tmp_path)
    boxes = [(.5, [100, 100, 160, 170]), (.4, [102, 102, 162, 172])]
    assert not model._confirm_regions("fire", boxes, (400, 600, 3), 0)
    assert not model._confirm_regions("fire", boxes, (400, 600, 3), 10)
    assert not model._confirm_regions("fire", [], (400, 600, 3), 10.3)


def test_hazards_do_not_alert_on_current_empty_frame(tmp_path, monkeypatch):
    clock = Clock()
    model = hazard(tmp_path, clock)
    model.enabled = True
    model.tiled_fire_enabled = False
    monkeypatch.setattr(TrainedFireSmokeDetector, "_model", SimpleNamespace(predict=lambda *args, **kwargs: []))
    candidates = iter([{"fire": [(.5, [100, 100, 160, 170])], "smoke": []}, {"fire": [], "smoke": []}])
    model._collect_results = lambda *args: next(candidates)
    frame = np.zeros((400, 600, 3), np.uint8)
    assert not model.process(frame, "cam")
    clock.value = .3
    assert not model.process(frame, "cam")


def test_integrity_recovers_from_resolution_change():
    clock = Clock()
    model = CameraIntegrityAnalyzer({"sample_seconds": 0}, clock)
    assert not model.process(np.zeros((100, 200, 3), np.uint8), "cam")
    clock.value = .5
    assert not model.process(np.zeros((200, 200, 3), np.uint8), "cam")


def test_integrity_does_not_count_a_long_gap_as_occlusion():
    clock = Clock()
    model = CameraIntegrityAnalyzer({"sample_seconds": .5}, clock)
    frame = np.zeros((40, 40, 3), np.uint8)
    assert not model.process(frame, "cam")
    clock.value = 20
    assert not model.process(frame, "cam")


def test_uniform_exposure_change_is_not_fighting():
    engine = SuspicionEngine()
    prior = np.full((150, 150), 40, np.uint8)
    current = np.full((150, 150), 100, np.uint8)
    left, right = detection(), detection(2, point=(100, 80))
    engine._previous_boxes = {item.track_id: item.bbox for item in (left, right)}
    assert engine._pair_visual_motion(prior, current, left, right) == 0


def test_pair_visual_motion_requires_both_upper_bodies_to_change():
    engine = SuspicionEngine()
    left, right = detection(), detection(2, point=(100, 80))
    engine._previous_boxes = {item.track_id: item.bbox for item in (left, right)}
    prior = np.zeros((150, 150), np.uint8)
    current = prior.copy()
    current[50:60, 40:55] = 255
    assert engine._pair_visual_motion(prior, current, left, right) == 0
    current[50:60, 90:105] = 255
    assert engine._pair_visual_motion(prior, current, left, right) > 10


def test_camera_shutdown_timeout_is_visible_and_prevents_silent_restart():
    from backend.app.camera_manager import CameraWorker
    worker = object.__new__(CameraWorker)
    worker.running, worker.state = True, {}
    worker.thread = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
    with pytest.raises(TimeoutError, match="shutdown timed out"):
        worker.stop()
    assert not worker.running
    assert worker.state["source_status"] == "error"


def test_running_rejects_fast_box_jitter():
    clock = Clock()
    engine = SuspicionEngine({"fighting": {"enabled": False}}, clock)
    events = []
    for index in range(15):
        clock.value = index * .1
        events += engine.evaluate([detection(point=(50 + (index % 2) * 40, 80))], "cam", True)
    assert not events


def test_fight_votes_expire_instead_of_accumulating_indefinitely(monkeypatch):
    clock = Clock()
    engine = SuspicionEngine({"fighting": {"evidence_window_seconds": 1.5, "minimum_visual_motion_observations": 3}}, clock)
    engine._pair_visual_motion = lambda *args: 10.0 if clock.value in {0.0, 2.0, 4.0} else 0.0
    frame = np.zeros((200, 200, 3), np.uint8)
    events = []
    for step in range(26):
        clock.value = round(step * .2, 1)
        events += engine.evaluate([detection(), detection(2, point=(80, 80))], "cam", True, frame)
    assert not any(event.event_type == "possible_altercation" for event in events)


def test_animal_beside_handler_is_not_reclassified_as_bag():
    clock = Clock()
    model = PortableObjectSemanticCorrector(now_provider=clock)
    frame = np.zeros((400, 600, 3), np.uint8)
    for index in range(6):
        clock.value = index * .3
        animal = detection(2, "animal", (110 + index * 10, 200), (60 + index * 10, 150, 170 + index * 10, 200))
        assert model.process(frame, [animal, detection(1, point=(130, 200))], True)[0].class_name == "animal"


def test_slowly_drifting_bag_does_not_count_as_stationary():
    clock = Clock()
    model = SafetyAnalyzer({"unattended_object": {"duration_seconds": 2}}, clock)
    events = []
    for step in range(12):
        clock.value = step * .5
        events += model.process([detection(1, "portable_object", (100 + step * 8, 200))], "cam", True)
    assert not events


def test_explicit_unattended_duration_is_respected():
    assert SafetyAnalyzer({"unattended_object": {"duration_seconds": 12}}).object_seconds == 12


def test_unattended_gap_resets_observation(tmp_path):
    clock = Clock()
    model = SafetyAnalyzer({"unattended_object": {"duration_seconds": 2}}, clock)
    bag = detection(1, "portable_object")
    model.process([bag], "cam", True)
    clock.value = .3
    model.process([bag], "cam", True)
    clock.value = 20
    assert not model.process([bag], "cam", True)


def test_pose_expires_without_new_keypoints(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr("ai.pose.time.monotonic", clock)
    model = PoseEstimator(tmp_path, {"enabled": False})
    states = {1: SimpleNamespace(metadata={"pose": {"horizontal_torso": True}, "pose_observed_at": 0})}
    clock.value = 3
    model.process(np.zeros((20, 20, 3), np.uint8), [], states, True)
    assert "pose" not in states[1].metadata


def zone_manager(tmp_path):
    path = tmp_path / "zones.json"
    path.write_text(json.dumps({"zones": [], "cooldown_seconds": 0,
                                "lines": [{"id": "gate", "name": "Gate", "start": [100, 100], "end": [200, 100]}]}))
    return ZoneManager(str(path))


@pytest.mark.parametrize("kind", ["person", "vehicle"])
def test_tripwire_ignores_crossing_outside_drawn_segment(tmp_path, kind):
    zones = zone_manager(tmp_path)
    zones.check_intrusions([detection(kind=kind, point=(50, 80))])
    assert not zones.check_intrusions([detection(kind=kind, point=(50, 120))])


def test_tripwire_counts_when_person_steps_exactly_on_line(tmp_path):
    zones = zone_manager(tmp_path)
    zones.check_intrusions([detection(point=(150, 80))])
    assert not zones.check_intrusions([detection(point=(150, 100))])
    events = zones.check_intrusions([detection(point=(150, 120))])
    assert events[0].metadata["crossing_direction"] == "entry"
    assert zones.get_counts()["gate"]["person_entries"] == 1


def test_cached_boxes_never_create_new_zone_events(tmp_path):
    zones = zone_manager(tmp_path)
    assert not zones.check_intrusions([detection(kind="animal")], evaluate_motion=False)


def test_file_playback_skips_overdue_frames(monkeypatch):
    model = FileSource.__new__(FileSource)
    model._use_threading = False
    model.realtime = True
    model._playback_started = 0
    model._next_frame = 0
    model._skipped_frames = 0
    model._fps = 10
    grabbed = []
    model._cap = SimpleNamespace(grab=lambda: grabbed.append(1) or True, read=lambda: (True, "frame"))
    monkeypatch.setattr("ai.sources.video_source.time.monotonic", lambda: 1.0)
    assert model.read() == (True, "frame")
    assert len(grabbed) == 10 and model._next_frame == 11


def test_file_playback_sync_excludes_model_cold_start(monkeypatch):
    model = FileSource.__new__(FileSource)
    model.realtime = True
    model._next_frame = 1
    model._fps = 10
    model._playback_started = 0
    monkeypatch.setattr("ai.sources.video_source.time.monotonic", lambda: 20.0)
    model.synchronize_playback()
    assert model._playback_started == pytest.approx(19.9)


def test_short_prebuffer_finishes_after_correct_number_of_postframes(tmp_path):
    manager = EvidenceManager(str(tmp_path), 2, before_seconds=5, after_seconds=1)
    frame = np.zeros((40, 60, 3), np.uint8)
    manager.add_frame(frame)
    manager.capture({"event_id": "short"}, frame)
    manager.add_frame(frame)
    manager.add_frame(frame)
    assert "short" not in manager.pending
    manager.close()
    assert json.loads((tmp_path / "short" / "clip-status.json").read_text())["state"] == "ready"


def test_realtime_clip_duration_handles_slow_feed(tmp_path):
    clock = Clock()
    manager = EvidenceManager(str(tmp_path), 12, before_seconds=5, after_seconds=1, realtime=True, now_provider=clock)
    frame = np.zeros((40, 60, 3), np.uint8)
    manager.add_frame(frame)
    manager.capture({"event_id": "slow"}, frame)
    clock.value = 1.1
    manager.add_frame(frame)
    manager.close()
    capture = cv2.VideoCapture(str(tmp_path / "slow" / "incident.mp4"))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS) >= 1.0
    capture.release()


def test_snapshot_write_failure_is_visible(tmp_path, monkeypatch):
    manager = EvidenceManager(str(tmp_path), 2)
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    with pytest.raises(OSError, match="snapshot"):
        manager.capture({"event_id": "failed"}, np.zeros((40, 60, 3), np.uint8))
    manager.close()


def test_codec_failure_does_not_kill_evidence_worker(tmp_path):
    manager = EvidenceManager(str(tmp_path), 2, before_seconds=1, after_seconds=0)
    calls = []
    def encode(path, *args):
        calls.append(path.parent.name)
        if len(calls) == 1:
            raise OSError("encoder test failure")
    manager._write_clip = encode
    frame = np.zeros((40, 60, 3), np.uint8)
    manager.add_frame(frame)
    for event_id in ("bad", "good"):
        manager.capture({"event_id": event_id}, frame)
        manager.add_frame(frame)
    manager.close()
    assert calls == ["bad", "good"]
    assert manager.error_count == 1
    assert json.loads((tmp_path / "bad" / "clip-status.json").read_text())["state"] == "failed"


def test_different_person_incidents_are_not_merged():
    pipeline = UnifiedEventPipeline(0)
    first = pipeline.prepare({"camera_id": "cam", "track_id": 1, "event_type": "possible_person_collapse"})
    second = pipeline.prepare({"camera_id": "cam", "track_id": 2, "event_type": "possible_person_collapse"})
    assert first["metadata"]["incident_id"] != second["metadata"]["incident_id"]


def test_audio_delayed_beyond_correlation_window_is_not_fused():
    pipeline = UnifiedEventPipeline(0)
    visual = pipeline.prepare({"camera_id": "cam", "track_id": 1, "event_type": "possible_altercation"})
    audio = pipeline.prepare({"camera_id": "cam", "track_id": -1, "event_type": "audio_impulsive_anomaly",
                              "metadata": {"audio_observed_monotonic": -100}})
    assert visual["metadata"]["incident_id"] != audio["metadata"]["incident_id"]
    assert not audio["metadata"]["multimodal_fusion"]


@pytest.mark.asyncio
async def test_camera_filter_applies_before_pagination_and_workflow_updates_signals(tmp_path):
    db = Database(str(tmp_path / "events.db"))
    await db.init()
    for index in range(4):
        await db.insert_event(IntrusionEventSchema(event_id=str(index), event_type="test", camera_id="a" if index == 0 else "b",
            timestamp_utc=f"2026-01-01T00:00:0{index}+00:00", track_id=1, object_type="person", confidence=.9,
            zone_id="z", severity="LOW", explanation="test", metadata={"incident_id": f"inc-{index}"}))
    assert [event.event_id for event in await db.get_events(limit=1, camera_id="a")] == ["0"]
    assert (await db.get_incidents(limit=1, camera_id="a"))[0]["incident_id"] == "inc-0"
    await db.update_incident_workflow("inc-0", "RESOLVED", "2026-01-01T00:01:00+00:00")
    assert (await db.get_event("0")).status == "RESOLVED"
    await db.close()


def test_rejected_camera_update_leaves_original_config_intact():
    manager = CameraManager.__new__(CameraManager)
    original = {"camera_id": "cam", "name": "original", "source_type": "file", "source_uri": "video.mp4"}
    manager.registry = {"cameras": [original]}
    with pytest.raises(ValueError):
        manager.update_camera("cam", {"name": "bad edit", "source_type": "invalid"})
    assert original["name"] == "original" and original["source_type"] == "file"


def test_camera_edit_preserves_nested_calibration(tmp_path):
    manager = CameraManager.__new__(CameraManager)
    manager.registry = {"cameras": [{"camera_id": "cam", "source_type": "file", "source_uri": "clip.mp4",
                                     "analytics": {"fire_smoke": {"enabled": True, "fire_confidence": .6}}}]}
    manager.registry_path = tmp_path / "cameras.json"
    manager.workers = {}
    manager.preview_workers = {}
    result = manager.update_camera("cam", {"analytics": {"fire_smoke": {"enabled": False}}})
    assert result["analytics"]["fire_smoke"] == {"enabled": False, "fire_confidence": .6}


def test_gallery_removal_invalidates_matched_track(tmp_path):
    from tests.test_face_recognition import service, frame, tracked_person, Clock as FaceClock, AUTHORIZED, UNKNOWN
    clock = FaceClock()
    recognition = service(tmp_path, clock=clock)
    assert recognition.recognize_track(frame(1), tracked_person()).status == AUTHORIZED
    recognition.database._db.execute("DELETE FROM face_embeddings WHERE person_id='person_auth'")
    recognition.database._db.commit()
    clock.advance(11)
    assert recognition.recognize_track(frame(1), tracked_person()).status == UNKNOWN
    recognition.database.close()


@pytest.mark.asyncio
async def test_slow_websocket_does_not_delay_healthy_subscriber():
    delivered = asyncio.Event()
    release = asyncio.Event()
    class Slow:
        async def send_text(self, text):
            await release.wait()
    class Fast:
        async def send_text(self, text):
            delivered.set()
    manager = ConnectionManager()
    manager.active_connections = [Slow(), Fast()]
    task = asyncio.create_task(manager.broadcast_event({"event_id": "1"}))
    await asyncio.wait_for(delivered.wait(), .5)
    release.set()
    await task


def test_unreadable_plate_is_retried_and_watchlist_edits_refresh(tmp_path):
    clock = Clock()
    watchlist = set()
    reader = SimpleNamespace(read=lambda frame: None)
    db = SimpleNamespace(get_watchlist_plate=lambda plate: plate in watchlist)
    model = OfflineANPRService(tmp_path, db, True, {"max_attempts": 1, "sample_interval_seconds": .2}, reader=reader, clock=clock)
    vehicle = detection(kind="vehicle")
    frame = np.zeros((200, 200, 3), np.uint8)
    assert not model.recognize_track(frame, vehicle).finalized
    clock.value = .3
    assert model.recognize_track(frame, vehicle).finalized
    reader.read = lambda frame: PlateReading("AB12CD3456", .9)
    clock.value = 6
    assert not model.recognize_track(frame, vehicle).finalized
    clock.value = 6.3
    assert model.recognize_track(frame, vehicle).plate == "AB12CD3456"
    watchlist.add("AB12CD3456")
    clock.value = 8
    result = model.recognize_track(frame, vehicle)
    assert result.status == WATCHLIST and not result.cached


def test_audit_detects_changed_evidence_and_malformed_record(tmp_path):
    from backend.app.integrity import AuditChain
    path = tmp_path / "snapshot.jpg"
    path.write_bytes(b"original")
    audit = AuditChain(str(tmp_path / "audit.jsonl"))
    audit.append("snapshot", "e1", [path])
    assert audit.verify(check_files=True)["checked_files"] == 1
    path.write_bytes(b"changed")
    assert audit.verify()["valid"]
    assert not audit.verify(check_files=True)["valid"]
    audit.path.write_text("broken json")
    assert not audit.verify()["valid"]


def test_backend_lifespan_and_operator_endpoints(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app import main
    registry = tmp_path / "cameras.json"
    registry.write_text(json.dumps({"cameras": [], "max_active_ai_cameras": 2}))
    monkeypatch.setattr(main, "DATABASE_ABS_PATH", str(tmp_path / "events.db"))
    monkeypatch.setattr(main, "CAMERA_CONFIG_PATH", registry)
    monkeypatch.setattr(main, "C2_SYNC_ENABLED", False)
    with TestClient(main.app) as client:
        for path in ("/", "/cameras", "/camera-catalog", "/health/system", "/health/cameras", "/health/c2",
                     "/health/alerts", "/incidents", "/events", "/face-gallery/persons", "/watchlist/plates", "/audit/verify"):
            assert client.get(path).status_code == 200, path
        assert client.delete("/incidents").status_code == 400
        assert client.get("/events/missing/clip-status").status_code == 404
        assert client.post("/events/missing/local-summary").status_code == 404


def test_audio_file_runs_at_playback_speed_and_stops(tmp_path):
    import queue
    import time
    import wave
    from ai.audio_stream import FFmpegAudioWorker
    path = tmp_path / "impulse.wav"
    samples = np.zeros(16000 * 2, dtype="<i2")
    samples[8000:8160] = 30000
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())
    output = queue.Queue()
    worker = FFmpegAudioWorker(tmp_path, "cam", str(path), "file", {"classification_enabled": False, "window_seconds": 1}, output)
    started = time.monotonic()
    worker.start()
    try:
        event = output.get(timeout=5)
        assert time.monotonic() - started >= .35
        assert event.event_type == "audio_impulsive_anomaly"
        assert event.metadata["audio_sample_rate"] == 16000
    finally:
        worker.stop()
    assert not worker.thread.is_alive()


def test_slowing_walk_does_not_reuse_earlier_visual_votes(monkeypatch):
    clock = Clock()
    engine = SuspicionEngine({"fighting": {"minimum_interaction_seconds": .3, "confirmation_frames": 3,
                                            "minimum_visual_motion_observations": 2}}, clock)
    engine._pair_visual_motion = lambda *args: 35
    events = []
    for index in range(12):
        clock.value = index * .2
        x = index * 12 if index < 10 else 120
        events += engine.evaluate([detection(point=(100 + x, 150)), detection(2, point=(140 + x, 150))], "cam", True,
                                  np.zeros((300, 500, 3), np.uint8))
    assert not any(event.event_type == "possible_altercation" for event in events)
