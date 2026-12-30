"""Offline, consent-oriented facial recognition for tracked person crops.

YuNet detects and aligns a face, SFace creates a normalized embedding, and a
small local SQLite gallery is searched with cosine similarity. Recognition is
advisory: every WATCHLIST result explicitly requires human verification.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from ai.pipeline.detector import Detection


AUTHORIZED = "AUTHORIZED"
WATCHLIST = "WATCHLIST"
UNKNOWN = "UNKNOWN"
NO_FACE = "NO_FACE"
LOW_CONFIDENCE = "LOW_CONFIDENCE"
PERSON_CATEGORIES = {AUTHORIZED, WATCHLIST}
RESULT_STATUSES = PERSON_CATEGORIES | {UNKNOWN, NO_FACE, LOW_CONFIDENCE}


@dataclass
class FaceObservation:
    """Face model output before gallery comparison."""

    embedding: np.ndarray | None
    face_bbox: tuple[int, int, int, int] | None
    detection_confidence: float
    quality_score: float
    reason: str | None = None


@dataclass
class FaceRecognitionResult:
    track_id: int
    status: str
    person_id: str | None
    name: str | None
    confidence: float
    quality_score: float
    face_bbox: tuple[int, int, int, int] | None
    reason: str | None = None
    cached: bool = False
    human_verification_required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "status": self.status,
            "person_id": self.person_id,
            "name": self.name,
            "confidence": round(self.confidence, 4),
            "quality_score": round(self.quality_score, 4),
            "face_bbox": list(self.face_bbox) if self.face_bbox else None,
            "reason": self.reason,
            "cached": self.cached,
            "human_verification_required": self.human_verification_required,
        }


class FaceModelBackend(Protocol):
    """Testable model boundary; implementations are initialized once."""

    model_name: str

    def analyze(self, image: np.ndarray) -> FaceObservation: ...


class OpenCVSFaceBackend:
    """OpenCV Zoo YuNet detector plus SFace embedding model."""

    model_name = "opencv_sface_2021dec"

    def __init__(
        self,
        detector_path: Path,
        recognizer_path: Path,
        detection_threshold: float = 0.85,
        enrollment_detection_threshold: float = 0.60,
        min_face_size: int = 48,
        min_sharpness: float = 35.0,
        min_brightness: float = 35.0,
        max_brightness: float = 225.0,
        min_eye_distance: float = 14.0,
    ):
        if not detector_path.exists():
            raise FileNotFoundError(f"YuNet model missing: {detector_path}")
        if not recognizer_path.exists():
            raise FileNotFoundError(f"SFace model missing: {recognizer_path}")
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("This OpenCV build does not provide YuNet/SFace APIs")

        self.detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), float(detection_threshold), 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self.detection_threshold = float(detection_threshold)
        self.enrollment_detection_threshold = min(
            self.detection_threshold, float(enrollment_detection_threshold)
        )
        self.min_face_size = int(min_face_size)
        self.min_sharpness = float(min_sharpness)
        self.min_brightness = float(min_brightness)
        self.max_brightness = float(max_brightness)
        self.min_eye_distance = float(min_eye_distance)
        self._lock = threading.Lock()
        self._reject_multiple_faces = False

    def analyze(self, image: np.ndarray, detection_threshold: float | None = None) -> FaceObservation:
        if image is None or image.size == 0 or min(image.shape[:2]) < 8:
            return FaceObservation(None, None, 0.0, 0.0, "No usable person crop")

        height, width = image.shape[:2]
        threshold = float(self.detection_threshold if detection_threshold is None else detection_threshold)
        with self._lock:
            self.detector.setScoreThreshold(threshold)
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            return FaceObservation(None, None, 0.0, 0.0, "No visible face")
        if getattr(self, "_reject_multiple_faces", False) and len(faces) > 1:
            return FaceObservation(
                None, None, float(max(float(item[-1]) for item in faces)), 0.0,
                f"Multiple faces detected ({len(faces)}). Enroll a single-person, front-facing photo.",
            )

        face = max(faces, key=lambda item: float(item[-1]))
        x, y, face_width, face_height = [int(round(value)) for value in face[:4]]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + face_width), min(height, y + face_height)
        bbox = (x1, y1, x2, y2)
        if x2 <= x1 or y2 <= y1:
            return FaceObservation(None, bbox, float(face[-1]), 0.0, "Invalid face bounds")

        face_crop = image[y1:y2, x1:x2]
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        right_eye = (float(face[4]), float(face[5]))
        left_eye = (float(face[6]), float(face[7]))
        eye_distance = math.dist(right_eye, left_eye)

        size_score = min(1.0, min(face_width, face_height) / max(1, self.min_face_size))
        sharpness_score = min(1.0, sharpness / max(1.0, self.min_sharpness))
        eye_score = min(1.0, eye_distance / max(1.0, self.min_eye_distance))
        brightness_score = 1.0 if self.min_brightness <= brightness <= self.max_brightness else 0.0
        quality = float(min(size_score, sharpness_score, eye_score, brightness_score))

        failures = []
        if min(face_width, face_height) < self.min_face_size:
            failures.append("face too small")
        if sharpness < self.min_sharpness:
            failures.append("face too blurred")
        if not self.min_brightness <= brightness <= self.max_brightness:
            failures.append("face exposure too dark or bright")
        if eye_distance < self.min_eye_distance:
            failures.append("facial landmarks too small")
        if failures:
            return FaceObservation(None, bbox, float(face[-1]), quality, ", ".join(failures))

        aligned = self.recognizer.alignCrop(image, face)
        embedding = np.asarray(self.recognizer.feature(aligned), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(norm) or norm <= 1e-8:
            return FaceObservation(None, bbox, float(face[-1]), quality, "Invalid face embedding")
        embedding /= norm
        return FaceObservation(embedding, bbox, float(face[-1]), quality)

    def analyze_enrollment(self, image: np.ndarray) -> FaceObservation:
        """Use tolerant, orientation-aware detection for a user-supplied photo.

        Live recognition keeps the stricter threshold and receives upright
        person crops. Enrollment images often come from phones, where EXIF or
        manually rotated pixels can leave the face sideways and compression can
        lower YuNet's score despite an otherwise usable face.
        """
        previous_flag = getattr(self, "_reject_multiple_faces", False)
        self._reject_multiple_faces = True
        try:
            primary = self.analyze(image)
            if primary.face_bbox is not None or "Multiple faces detected" in primary.reason:
                return primary

            candidates = [
                image,
                cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
                cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
                cv2.rotate(image, cv2.ROTATE_180),
            ]

            best = primary
            for index, candidate in enumerate(candidates):
                # Rotation multiplies false-positive opportunities. Do not accept
                # a weak wall/door pattern merely because one orientation scores
                # above the permissive upright-photo fallback threshold.
                threshold = self.enrollment_detection_threshold if index == 0 else max(.80, self.enrollment_detection_threshold)
                observation = self.analyze(candidate, threshold)
                if "Multiple faces detected" in observation.reason:
                    return observation
                if observation.face_bbox is None:
                    continue
                if observation.embedding is not None:
                    return observation
                if best.face_bbox is None or observation.quality_score > best.quality_score:
                    best = observation
            if best.face_bbox is not None:
                return best
            return FaceObservation(
                None, None, 0.0, 0.0,
                "No face detected after checking phone-photo orientation. Use a clear, front-facing photo with the face filling more of the image",
            )
        finally:
            self._reject_multiple_faces = previous_flag


@dataclass
class _GalleryEntry:
    person_id: str
    name: str
    category: str
    embedding: np.ndarray


@dataclass
class _TrackCacheEntry:
    result: FaceRecognitionResult
    next_attempt: float
    last_seen: float


class FaceRecognitionService:
    """Track-aware offline recognition with a cached SQLite gallery."""

    def __init__(
        self,
        project_root: Path,
        database,
        enabled: bool = False,
        config: dict | None = None,
        model_backend: FaceModelBackend | None = None,
        clock=time.monotonic,
    ):
        config = config or {}
        self.project_root = project_root
        self.database = database
        self.enabled = bool(enabled)
        self.clock = clock
        self.similarity_threshold = float(config.get("similarity_threshold", 0.45))
        self.low_confidence_margin = float(config.get("low_confidence_margin", 0.08))
        self.ambiguity_margin = float(config.get("ambiguity_margin", 0.03))
        self.retry_interval = float(config.get("retry_interval_seconds", 2.0))
        self.unknown_retry_interval = float(config.get("unknown_retry_interval_seconds", 10.0))
        self.cache_ttl = float(config.get("cache_ttl_seconds", 60.0))
        self.gallery_reload_interval = float(config.get("gallery_reload_seconds", 10.0))
        self.status = "disabled"
        self.backend: FaceModelBackend | None = None
        self.gallery: list[_GalleryEntry] = []
        self._track_cache: dict[int, _TrackCacheEntry] = {}
        self._last_gallery_load = 0.0
        self.model_initializations = 0

        if not self.enabled:
            return
        try:
            if model_backend is None:
                detector_path = project_root / config.get(
                    "detector_model", "models/face_detection_yunet_2023mar.onnx"
                )
                recognizer_path = project_root / config.get(
                    "recognizer_model", "models/face_recognition_sface_2021dec.onnx"
                )
                model_backend = OpenCVSFaceBackend(
                    detector_path,
                    recognizer_path,
                    detection_threshold=float(config.get("detection_threshold", 0.85)),
                    enrollment_detection_threshold=float(config.get("enrollment_detection_threshold", 0.60)),
                    min_face_size=int(config.get("min_face_size", 48)),
                    min_sharpness=float(config.get("min_sharpness", 35.0)),
                    min_brightness=float(config.get("min_brightness", 35.0)),
                    max_brightness=float(config.get("max_brightness", 225.0)),
                    min_eye_distance=float(config.get("min_eye_distance", 14.0)),
                )
            self.backend = model_backend
            self.model_initializations = 1
            self.reload_gallery(force=True)
            self.status = "ready"
        except Exception as error:
            self.enabled = False
            self.status = f"initialization error: {error}"

    def reload_gallery(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_gallery_load < self.gallery_reload_interval:
            return
        rows = self.database.load_face_embeddings()
        gallery = []
        for row in rows:
            if self.backend is not None and row["model_name"] != self.backend.model_name:
                continue
            vector = np.asarray(row["embedding"], dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-8 or row["category"] not in PERSON_CATEGORIES:
                continue
            gallery.append(_GalleryEntry(
                person_id=row["person_id"],
                name=row["display_name"],
                category=row["category"],
                embedding=vector / norm,
            ))
        changed = len(gallery) != len(self.gallery) or any(
            a.person_id != b.person_id or a.category != b.category or a.name != b.name or not np.array_equal(a.embedding, b.embedding)
            for a, b in zip(gallery, self.gallery)
        )
        self.gallery = gallery
        if changed:
            self._track_cache.clear()
        self._last_gallery_load = now

    def _search(self, embedding: np.ndarray) -> tuple[str, _GalleryEntry | None, float, str | None]:
        if not self.gallery:
            return UNKNOWN, None, 0.0, "Local gallery is empty"
        # Keep only the strongest sample per identity. Multiple enrollment
        # photos of one person must not be treated as competing identities.
        best_by_person: dict[str, tuple[float, _GalleryEntry]] = {}
        for entry in self.gallery:
            if entry.embedding.shape != embedding.shape:
                continue
            score = float(np.dot(embedding, entry.embedding))
            prior = best_by_person.get(entry.person_id)
            if prior is None or score > prior[0]:
                best_by_person[entry.person_id] = (score, entry)
        scores = sorted(best_by_person.values(), key=lambda item: item[0], reverse=True)
        if not scores:
            return UNKNOWN, None, 0.0, "No compatible embeddings in the local gallery"
        best_score, best = scores[0]
        second_score = scores[1][0] if len(scores) > 1 else -1.0
        if best_score >= self.similarity_threshold:
            if best_score - second_score < self.ambiguity_margin:
                return LOW_CONFIDENCE, None, best_score, "Top gallery matches are ambiguous"
            return best.category, best, best_score, None
        if best_score >= self.similarity_threshold - self.low_confidence_margin:
            return LOW_CONFIDENCE, None, best_score, "Similarity is below the configured match threshold"
        return UNKNOWN, None, max(0.0, best_score), "No gallery match"

    @staticmethod
    def _person_crop(frame: np.ndarray, detection: Detection):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = detection.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        return frame[y1:y2, x1:x2], (x1, y1)

    def recognize_track(self, frame: np.ndarray, detection: Detection) -> FaceRecognitionResult:
        if not self.enabled or self.backend is None:
            return FaceRecognitionResult(
                detection.track_id, NO_FACE, None, None, 0.0, 0.0, None,
                reason="Face recognition module disabled", human_verification_required=False,
            )
        now = self.clock()
        self.reload_gallery()
        cached = self._track_cache.get(detection.track_id)
        if cached and now - cached.last_seen > self.cache_ttl:
            self._track_cache.pop(detection.track_id, None)
            cached = None
        if cached and now < cached.next_attempt:
            cached.last_seen = now
            return replace(cached.result, cached=True)

        crop, offset = self._person_crop(frame, detection)
        observation = self.backend.analyze(crop)
        global_bbox = None
        if observation.face_bbox:
            x1, y1, x2, y2 = observation.face_bbox
            global_bbox = (x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1])

        if observation.face_bbox is None:
            result = FaceRecognitionResult(
                detection.track_id, NO_FACE, None, None, 0.0,
                observation.quality_score, None, observation.reason,
            )
            retry_after = self.retry_interval
        elif observation.embedding is None:
            result = FaceRecognitionResult(
                detection.track_id, LOW_CONFIDENCE, None, None,
                observation.detection_confidence, observation.quality_score,
                global_bbox, observation.reason,
            )
            retry_after = self.retry_interval
        else:
            status, match, score, reason = self._search(observation.embedding)
            result = FaceRecognitionResult(
                detection.track_id,
                status,
                match.person_id if match else None,
                match.name if match else None,
                score,
                observation.quality_score,
                global_bbox,
                reason,
            )
            retry_after = min(15.0, self.cache_ttl) if status in PERSON_CATEGORIES else self.unknown_retry_interval

        self._track_cache[detection.track_id] = _TrackCacheEntry(result, now + retry_after, now)
        self._prune_cache(now)
        return result

    def _prune_cache(self, now: float) -> None:
        stale = [track_id for track_id, entry in self._track_cache.items() if now - entry.last_seen > self.cache_ttl]
        for track_id in stale:
            self._track_cache.pop(track_id, None)

    def enroll_identity(
        self,
        image: np.ndarray,
        person_id: str,
        name: str,
        category: str,
        consent_reference: str,
        source_bytes: bytes | None = None,
    ) -> dict:
        category = category.upper()
        if category not in PERSON_CATEGORIES:
            raise ValueError("category must be AUTHORIZED or WATCHLIST")
        if not consent_reference.strip():
            raise ValueError("consent_reference is required")
        if not self.enabled or self.backend is None:
            raise RuntimeError(self.status)
        enrollment_analyzer = getattr(self.backend, "analyze_enrollment", self.backend.analyze)
        observation = enrollment_analyzer(image)
        if observation.face_bbox is None:
            raise ValueError(f"NO_FACE: {observation.reason or 'No visible face'}")
        if observation.embedding is None:
            raise ValueError(f"LOW_CONFIDENCE: {observation.reason or 'Face quality rejected'}")

        now_utc = datetime.now(timezone.utc).isoformat()
        self.database.upsert_person(person_id, name, category, consent_reference, now_utc)
        embedding_id = uuid.uuid4().hex
        source_hash = hashlib.sha256(source_bytes).hexdigest() if source_bytes else None
        self.database.add_face_embedding(
            embedding_id,
            person_id,
            self.backend.model_name,
            observation.embedding,
            observation.quality_score,
            source_hash,
            now_utc,
        )
        self.reload_gallery(force=True)
        return {
            "person_id": person_id,
            "name": name,
            "category": category,
            "embedding_id": embedding_id,
            "quality_score": round(observation.quality_score, 4),
            "model": self.backend.model_name,
            "raw_image_stored": False,
        }

    def clear_track_cache(self) -> None:
        self._track_cache.clear()
