"""Phase 2 policy, gallery, quality, retry, and cache tests."""

from datetime import datetime, timezone

import numpy as np

from ai.analytics import FaceRecognitionModule, TrackStateStore
from ai.face_recognition import (
    AUTHORIZED,
    LOW_CONFIDENCE,
    NO_FACE,
    UNKNOWN,
    WATCHLIST,
    FaceObservation,
    FaceRecognitionService,
)
from ai.pipeline.detector import Detection
from backend.app.database import SyncDatabase


class Clock:
    def __init__(self):
        self.value = 100.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class FakeFaceBackend:
    model_name = "test_embeddings_v1"

    def __init__(self):
        self.calls = 0

    def analyze(self, image):
        self.calls += 1
        code = int(image[0, 0, 0])
        bbox = (2, 2, 18, 18)
        if code == 1:
            return FaceObservation(np.array([1, 0, 0], np.float32), bbox, .95, .9)
        if code == 2:
            return FaceObservation(np.array([0, 1, 0], np.float32), bbox, .95, .9)
        if code == 3:
            return FaceObservation(np.array([0, 0, 1], np.float32), bbox, .95, .9)
        if code == 4:
            return FaceObservation(None, None, 0, 0, "No visible face")
        return FaceObservation(None, bbox, .91, .2, "face too blurred")


class EnrollmentFallbackBackend(FakeFaceBackend):
    def __init__(self):
        super().__init__()
        self.enrollment_calls = 0

    def analyze(self, image):
        self.calls += 1
        return FaceObservation(None, None, 0, 0, "No visible face")

    def analyze_enrollment(self, image):
        self.enrollment_calls += 1
        return FaceObservation(np.array([1, 0, 0], np.float32), (2, 2, 18, 18), .72, .85)


def tracked_person(track_id=15):
    return Detection(track_id, "person", .91, (0, 0, 20, 20), (10, 20))


def frame(code):
    return np.full((24, 24, 3), code, dtype=np.uint8)


def database_with_gallery(tmp_path):
    database = SyncDatabase(str(tmp_path / "events.db"))
    database.init()
    timestamp = datetime.now(timezone.utc).isoformat()
    database.upsert_person("person_auth", "Demo Authorized", AUTHORIZED, "SIH-DEMO-CONSENT-A", timestamp)
    database.add_face_embedding("embedding_auth", "person_auth", "test_embeddings_v1", np.array([1, 0, 0]), .9, None, timestamp)
    database.upsert_person("person_watch", "Demo Watchlist", WATCHLIST, "SIH-DEMO-CONSENT-W", timestamp)
    database.add_face_embedding("embedding_watch", "person_watch", "test_embeddings_v1", np.array([0, 1, 0]), .9, None, timestamp)
    return database


def service(tmp_path, database=None, backend=None, clock=None, enabled=True):
    return FaceRecognitionService(
        tmp_path,
        database or database_with_gallery(tmp_path),
        enabled=enabled,
        config={
            "similarity_threshold": .8,
            "low_confidence_margin": .1,
            "retry_interval_seconds": 2,
            "unknown_retry_interval_seconds": 10,
        },
        model_backend=backend or FakeFaceBackend(),
        clock=clock or Clock(),
    )


def test_1_known_authorized(tmp_path):
    recognition = service(tmp_path)
    result = recognition.recognize_track(frame(1), tracked_person())
    assert result.status == AUTHORIZED
    assert result.person_id == "person_auth"
    assert result.name == "Demo Authorized"
    assert result.human_verification_required is True


def test_2_watchlist_creates_one_high_verification_event(tmp_path):
    recognition = service(tmp_path)
    module = FaceRecognitionModule.__new__(FaceRecognitionModule)
    module.camera_id, module.service, module.enabled, module.status = "cam-1", recognition, True, "ready"
    states = TrackStateStore("cam-1").update([tracked_person()], fresh=True)

    first = module.process(frame(2), [tracked_person()], states, True)
    repeated = module.process(frame(2), [tracked_person()], states, True)
    assert states[15].identity["status"] == WATCHLIST
    assert len(first.events) == 1
    assert first.events[0].severity == "high"
    assert first.events[0].metadata["human_verification_required"] is True
    assert repeated.events == []


def test_3_unknown_is_metadata_not_alert(tmp_path):
    recognition = service(tmp_path)
    result = recognition.recognize_track(frame(3), tracked_person())
    assert result.status == UNKNOWN
    assert result.person_id is None
    assert result.confidence == 0


def test_4_no_visible_face_retries_after_interval(tmp_path):
    clock, backend = Clock(), FakeFaceBackend()
    recognition = service(tmp_path, backend=backend, clock=clock)
    first = recognition.recognize_track(frame(4), tracked_person())
    cached = recognition.recognize_track(frame(4), tracked_person())
    clock.advance(2.1)
    retried = recognition.recognize_track(frame(4), tracked_person())
    assert first.status == NO_FACE
    assert cached.cached is True
    assert retried.cached is False
    assert backend.calls == 2


def test_5_low_quality_face(tmp_path):
    recognition = service(tmp_path)
    result = recognition.recognize_track(frame(5), tracked_person())
    assert result.status == LOW_CONFIDENCE
    assert result.person_id is None
    assert "blurred" in result.reason


def test_6_module_disabled_does_not_initialize_or_raise(tmp_path):
    database = database_with_gallery(tmp_path)
    backend = FakeFaceBackend()
    recognition = service(tmp_path, database=database, backend=backend, enabled=False)
    result = recognition.recognize_track(frame(1), tracked_person())
    assert recognition.status == "disabled"
    assert recognition.model_initializations == 0
    assert backend.calls == 0
    assert result.status == NO_FACE


def test_7_same_track_many_frames_uses_one_model_inference(tmp_path):
    backend = FakeFaceBackend()
    recognition = service(tmp_path, backend=backend)
    results = [recognition.recognize_track(frame(1), tracked_person()) for _ in range(20)]
    assert recognition.model_initializations == 1
    assert backend.calls == 1
    assert results[0].status == AUTHORIZED
    assert all(result.status == AUTHORIZED for result in results)
    assert all(result.cached for result in results[1:])


def test_consent_enrollment_stores_embedding_not_raw_image(tmp_path):
    database = SyncDatabase(str(tmp_path / "enrollment.db"))
    database.init()
    recognition = FaceRecognitionService(
        tmp_path, database, enabled=True, model_backend=FakeFaceBackend(), clock=Clock()
    )
    result = recognition.enroll_identity(
        frame(1), "person_new", "Consented Demo User", AUTHORIZED,
        "SIH-DEMO-CONSENT-NEW", b"consented-image-bytes",
    )
    persons = database.list_persons()
    assert result["raw_image_stored"] is False
    assert persons[0]["person_id"] == "person_new"
    assert persons[0]["embedding_count"] == 1
    database.close()


def test_enrollment_uses_phone_photo_fallback_without_weakening_live_analysis(tmp_path):
    database = SyncDatabase(str(tmp_path / "fallback-enrollment.db"))
    database.init()
    backend = EnrollmentFallbackBackend()
    recognition = FaceRecognitionService(
        tmp_path, database, enabled=True, model_backend=backend, clock=Clock()
    )
    result = recognition.enroll_identity(
        frame(4), "phone_photo", "Phone Photo", AUTHORIZED, "CONSENT-1", b"jpeg-bytes"
    )
    assert result["person_id"] == "phone_photo"
    assert backend.enrollment_calls == 1
    assert backend.calls == 0
    database.close()


def test_multiple_samples_for_one_identity_are_not_ambiguous(tmp_path):
    database = database_with_gallery(tmp_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    database.add_face_embedding(
        "embedding_auth_2", "person_auth", "test_embeddings_v1",
        np.array([.99, .01, 0]), .9, None, timestamp,
    )
    recognition = service(tmp_path, database=database)
    assert recognition.recognize_track(frame(1), tracked_person()).status == AUTHORIZED


def test_stale_reused_track_id_does_not_inherit_identity(tmp_path):
    clock, backend = Clock(), FakeFaceBackend()
    recognition = service(tmp_path, backend=backend, clock=clock)
    assert recognition.recognize_track(frame(1), tracked_person()).status == AUTHORIZED
    clock.advance(61)
    replacement = recognition.recognize_track(frame(2), tracked_person())
    assert replacement.status == WATCHLIST
    assert replacement.cached is False
    assert backend.calls == 2
