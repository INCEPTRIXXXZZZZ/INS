"""Shared track-state and optional-analytics integration for camera workers.

This module does not track objects itself. ByteTrack remains authoritative for
track IDs; this layer only keeps the small amount of per-track context needed
by rules and optional analytics.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ai.anpr import OfflineANPRService, WATCHLIST as PLATE_WATCHLIST
from ai.behavior import SuspicionEngine
from ai.environmental import CameraIntegrityAnalyzer, TrainedFireSmokeDetector
from ai.pose import PoseEstimator
from ai.face_recognition import FaceRecognitionService, WATCHLIST as FACE_WATCHLIST
from ai.faces import FaceAnalytics
from ai.pipeline.detector import Detection
from ai.safety import SafetyAnalyzer
from ai.zones.zone_manager import IntrusionEvent


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TrackState:
    """Analytics context associated with one ByteTrack track ID."""

    camera_id: str
    track_id: int
    object_type: str
    first_seen: str
    last_seen: str
    centroid_history: deque[tuple[int, int]]
    identity: dict[str, Any] | None = None
    plate: dict[str, Any] | None = None
    rule_state: dict[str, Any] = field(default_factory=dict)
    last_alerts: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class TrackStateStore:
    """Maintains analytics state without duplicating ByteTrack internals."""

    def __init__(self, camera_id: str, history_size: int = 30, stale_seconds: float = 30.0):
        self.camera_id = camera_id
        self.history_size = max(2, int(history_size))
        self.stale_seconds = max(1.0, float(stale_seconds))
        self._states: dict[int, TrackState] = {}
        self._last_observed: dict[int, float] = {}

    @property
    def states(self) -> dict[int, TrackState]:
        return self._states

    def update(self, detections: list[Detection], fresh: bool = True) -> dict[int, TrackState]:
        """Update context only when YOLO/ByteTrack produced a fresh result."""
        if not fresh:
            return self._states

        now_mono = time.monotonic()
        now_utc = _utc_now()
        for detection in detections:
            state = self._states.get(detection.track_id)
            if state is None:
                state = TrackState(
                    camera_id=self.camera_id,
                    track_id=detection.track_id,
                    object_type=detection.class_name,
                    first_seen=now_utc,
                    last_seen=now_utc,
                    centroid_history=deque(maxlen=self.history_size),
                )
                self._states[detection.track_id] = state
            state.object_type = detection.class_name
            state.last_seen = now_utc
            state.centroid_history.append(detection.bottom_center)
            state.metadata["confidence"] = round(detection.confidence, 3)
            state.metadata["bbox"] = list(detection.bbox)
            if detection.vehicle_type:
                state.metadata["vehicle_type"] = detection.vehicle_type
            if detection.semantic_correction:
                state.metadata["semantic_correction"] = detection.semantic_correction
            self._last_observed[detection.track_id] = now_mono

        stale = [
            track_id
            for track_id, observed_at in self._last_observed.items()
            if now_mono - observed_at > self.stale_seconds
        ]
        for track_id in stale:
            self._last_observed.pop(track_id, None)
            self._states.pop(track_id, None)
        return self._states

    def record_alert(self, track_id: int, rule_id: str, timestamp: str) -> None:
        state = self._states.get(track_id)
        if state is not None:
            state.last_alerts[rule_id] = timestamp

    def reset(self) -> None:
        self._states.clear()
        self._last_observed.clear()


@dataclass
class AnalyticsResult:
    events: list[Any] = field(default_factory=list)
    overlays: dict[str, Any] = field(default_factory=dict)
    track_states: dict[int, TrackState] = field(default_factory=dict)


class AnalyticsModule(Protocol):
    """Contract for analytics that consume existing tracked detections."""

    name: str
    enabled: bool
    status: str

    def process(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        track_states: dict[int, TrackState],
        fresh: bool,
    ) -> AnalyticsResult: ...


@dataclass(frozen=True)
class AnalyticsSettings:
    """Backward-compatible view of old flat and new module config flags."""

    behavior_enabled: bool
    behavior_config: dict[str, Any]
    safety_enabled: bool
    safety_config: dict[str, Any]
    pose_enabled: bool
    pose_config: dict[str, Any]
    camera_integrity_enabled: bool
    camera_integrity_config: dict[str, Any]
    fire_smoke_enabled: bool
    fire_smoke_config: dict[str, Any]
    face_detection_enabled: bool
    face_recognition_enabled: bool
    face_recognition_config: dict[str, Any]
    anpr_enabled: bool
    anpr_config: dict[str, Any]
    anpr_confidence: float
    anpr_cooldown_seconds: float
    night_mode_enabled: bool
    night_mode_config: dict[str, Any]
    audio_enabled: bool
    audio_config: dict[str, Any]
    event_cooldown_seconds: float

    @staticmethod
    def _enabled(config: dict, name: str, legacy_name: str, default: bool) -> bool:
        value = config.get(name)
        if isinstance(value, dict):
            return bool(value.get("enabled", default))
        if isinstance(value, bool):
            return value
        return bool(config.get(legacy_name, default))

    @classmethod
    def from_config(cls, config: dict | None) -> "AnalyticsSettings":
        config = config or {}
        behavior = config.get("behavior", {})
        behavior_config = dict(behavior) if isinstance(behavior, dict) else {}
        safety = config.get("safety", {}) if isinstance(config.get("safety"), dict) else {}
        pose = config.get("pose", {}) if isinstance(config.get("pose"), dict) else {}
        camera_integrity = config.get("camera_integrity", {}) if isinstance(config.get("camera_integrity"), dict) else {}
        fire_smoke = config.get("fire_smoke", {}) if isinstance(config.get("fire_smoke"), dict) else {}
        anpr = config.get("anpr", {}) if isinstance(config.get("anpr"), dict) else {}
        night_mode = config.get("night_mode", {}) if isinstance(config.get("night_mode"), dict) else {}
        audio = config.get("audio", {}) if isinstance(config.get("audio"), dict) else {}
        face_recognition = config.get("face_recognition", {})
        face_recognition_config = dict(face_recognition) if isinstance(face_recognition, dict) else {}
        for key in ("face_detector_model", "face_recognizer_model"):
            if key in config:
                mapped = "detector_model" if key == "face_detector_model" else "recognizer_model"
                face_recognition_config.setdefault(mapped, config[key])
        return cls(
            behavior_enabled=cls._enabled(config, "behavior", "behavior_enabled", True),
            behavior_config=behavior_config,
            safety_enabled=cls._enabled(config, "safety", "safety_enabled", True),
            safety_config=dict(safety),
            pose_enabled=cls._enabled(config, "pose", "pose_enabled", True),
            pose_config=dict(pose),
            camera_integrity_enabled=cls._enabled(config, "camera_integrity", "camera_integrity_enabled", True),
            camera_integrity_config=dict(camera_integrity),
            fire_smoke_enabled=cls._enabled(config, "fire_smoke", "fire_smoke_enabled", True),
            fire_smoke_config=dict(fire_smoke),
            face_detection_enabled=cls._enabled(config, "face_detection", "face_detection_enabled", False),
            face_recognition_enabled=cls._enabled(config, "face_recognition", "face_recognition_enabled", False),
            face_recognition_config=face_recognition_config,
            anpr_enabled=cls._enabled(config, "anpr", "anpr_enabled", False),
            anpr_config=dict(anpr),
            anpr_confidence=float(anpr.get("confidence", config.get("anpr_confidence", 0.75))),
            anpr_cooldown_seconds=float(anpr.get("cooldown_seconds", config.get("plate_event_cooldown_seconds", 90))),
            night_mode_enabled=cls._enabled(config, "night_mode", "night_mode_enabled", False),
            night_mode_config=dict(night_mode),
            audio_enabled=cls._enabled(config, "audio", "audio_enabled", True),
            audio_config=dict(audio),
            event_cooldown_seconds=float(config.get("event_cooldown_seconds", 5)),
        )


class BehaviorAnalyticsModule:
    name = "behavior"

    def __init__(self, camera_id: str, enabled: bool, config: dict):
        self.camera_id = camera_id
        self.enabled = enabled
        self.engine = SuspicionEngine(config) if enabled else None
        self.status = "ready" if enabled else "disabled"

    def process(self, frame, detections, track_states, fresh) -> AnalyticsResult:
        events = self.engine.evaluate(detections, self.camera_id, fresh, frame=frame) if self.engine else []
        return AnalyticsResult(events=events)

    def reset(self):
        if self.engine:
            self.engine.reset()


class SafetyAnalyticsModule:
    """Track-temporal human safety and unattended-object adapter."""

    name = "safety"

    def __init__(self, camera_id: str, enabled: bool, config: dict):
        self.camera_id = camera_id
        self.enabled = enabled
        self.analyzer = SafetyAnalyzer(config) if enabled else None
        self.status = "ready (temporal geometry)" if enabled else "disabled"

    def process(self, frame, detections, track_states, fresh) -> AnalyticsResult:
        poses = {track_id: state.metadata.get("pose") for track_id, state in track_states.items() if state.metadata.get("pose")}
        events = self.analyzer.process(detections, self.camera_id, fresh, poses=poses) if self.analyzer else []
        if fresh and self.analyzer:
            for track_id, state in track_states.items():
                if state.object_type == "person":
                    state.rule_state["safety_status"] = self.analyzer.status_for_track(track_id)
        return AnalyticsResult(events=events)

    def reset(self) -> None:
        if self.analyzer:
            self.analyzer.reset()


class CameraIntegrityModule:
    """Runs independently of detector cadence so decoded-frame freezes remain visible."""

    name = "camera_integrity"

    def __init__(self, camera_id: str, enabled: bool, config: dict):
        self.camera_id = camera_id
        self.enabled = enabled
        safe_config = dict(config)
        safe_config["enabled"] = enabled
        self.analyzer = CameraIntegrityAnalyzer(safe_config)
        self.status = "ready" if enabled else "disabled"

    def process(self, frame, detections, track_states, fresh) -> AnalyticsResult:
        return AnalyticsResult(events=self.analyzer.process(frame, self.camera_id))

    def reset(self) -> None:
        self.analyzer.reset()


class PoseAnalyticsModule:
    """Selective pose enrichment adapter; it emits evidence, not standalone alarms."""

    name = "pose"

    def __init__(self, project_root: Path, enabled: bool, config: dict):
        safe_config = dict(config)
        safe_config["enabled"] = enabled
        self.estimator = PoseEstimator(project_root, safe_config)
        self.enabled = enabled
        self.status = self.estimator.status

    def process(self, frame, detections, track_states, fresh) -> AnalyticsResult:
        poses = self.estimator.process(frame, detections, track_states, fresh)
        return AnalyticsResult(overlays={"poses": poses})

    def reset(self):
        self.estimator.reset()


class FireSmokeAnalyticsModule:
    """Purpose-trained, temporally confirmed visual hazard adapter."""

    name = "fire_smoke"

    def __init__(self, project_root: Path, camera_id: str, enabled: bool, config: dict):
        self.camera_id = camera_id
        self.enabled = enabled
        safe_config = dict(config)
        safe_config["enabled"] = enabled
        self.analyzer = TrainedFireSmokeDetector(project_root, safe_config)
        self.status = self.analyzer.status

    def process(self, frame, detections, track_states, fresh) -> AnalyticsResult:
        events = self.analyzer.process(frame, self.camera_id)
        return AnalyticsResult(events=events, overlays={"hazards": list(self.analyzer.last_overlays)})

    def reset(self) -> None:
        self.analyzer.reset()


class FaceDetectionModule:
    """Existing face detection adapter; identity matching remains disabled."""

    name = "face_detection"

    def __init__(self, root: Path, enabled: bool, config: dict):
        safe_config = dict(config)
        safe_config["face_detection_enabled"] = enabled
        safe_config["face_recognition_enabled"] = False
        self.analytics = FaceAnalytics(root, safe_config)
        self.enabled = enabled and self.analytics.enabled
        self.status = self.analytics.status
        self._last_sample = float("-inf")
        self._faces = []

    def process(self, frame, detections, track_states, fresh) -> AnalyticsResult:
        now = time.monotonic()
        if fresh and self.enabled and now - self._last_sample >= .35:
            self._faces = self.analytics.detect(frame, detections)
            self._last_sample = now
        return AnalyticsResult(overlays={"faces": self._faces if now - self._last_sample < 1 else []})

    def reset(self):
        self._faces = []
        self._last_sample = float("-inf")


class FaceRecognitionModule:
    """Track-aware adapter around the offline SFace gallery service."""

    name = "face_recognition"

    def __init__(self, root: Path, camera_id: str, enabled: bool, config: dict, database):
        self.camera_id = camera_id
        self.database = database
        self.recurrence_enabled = bool(config.get("recurrence_enabled", True))
        self.recurrence_count = max(2, int(config.get("recurrence_count", 3)))
        self.recurrence_window_seconds = int(config.get("recurrence_window_seconds", 86400))
        self._recorded_tracks: set[int] = set()
        self.service = FaceRecognitionService(root, database, enabled, config)
        self.enabled = enabled and self.service.enabled
        self.status = self.service.status

    def process(self, frame, detections, track_states, fresh) -> AnalyticsResult:
        if not fresh or not self.enabled:
            return AnalyticsResult()
        events, overlays = [], []
        for detection in (item for item in detections if item.class_name == "person"):
            result = self.service.recognize_track(frame, detection)
            identity = result.to_dict()
            state = track_states.get(detection.track_id)
            if state is not None:
                state.identity = identity
                state.metadata["face_recognition"] = identity
            if result.face_bbox:
                x1, y1, x2, y2 = result.face_bbox
                label = result.status if not result.name else f"{result.status}: {result.name}"
                overlays.append({
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "confidence": result.confidence,
                    "label": label,
                    "status": result.status,
                })
            if result.status == FACE_WATCHLIST and not result.cached:
                event = IntrusionEvent(
                    uuid.uuid4().hex,
                    "face_watchlist_match",
                    _utc_now(),
                    self.camera_id,
                    detection.track_id,
                    detection.class_name,
                    detection.confidence,
                    "face_watchlist",
                    "high",
                    f"Potential watchlist match for {result.name}; human verification required",
                    score=90,
                )
                event.metadata = {"face_recognition": identity, "human_verification_required": True}
                events.append(event)
            recorded_tracks = getattr(self, "_recorded_tracks", set())
            self._recorded_tracks = recorded_tracks
            if result.person_id and not result.cached and detection.track_id not in recorded_tracks and getattr(self, "database", None) is not None:
                recorded_tracks.add(detection.track_id)
                seen = self.database.record_sighting("face", result.person_id, self.camera_id, "face_recognition",
                                                     detection.track_id, _utc_now(), self.recurrence_window_seconds)
                if self.recurrence_enabled and seen >= self.recurrence_count:
                    event = IntrusionEvent(uuid.uuid4().hex, "repeated_identity_visit", _utc_now(), self.camera_id,
                                           detection.track_id, "person", detection.confidence, "identity_recurrence",
                                           "warning", f"Recognized identity {result.name or result.person_id} appeared {seen} times within the configured recurrence window", score=65)
                    event.metadata = {"rule_id": "persistent_face_recurrence", "identity_kind": "face",
                                      "person_id": result.person_id, "visit_count": seen,
                                      "window_seconds": self.recurrence_window_seconds,
                                      "human_verification_required": True}
                    events.append(event)
        return AnalyticsResult(events=events, overlays={"faces": overlays})

    def reset(self) -> None:
        self.service.clear_track_cache()
        self._recorded_tracks.clear()


class ANPRAnalyticsModule:
    """Vehicle-track adapter around offline temporal ANPR."""

    name = "anpr"

    def __init__(self, project_root: Path, camera_id: str, enabled: bool, config: dict, database):
        self.camera_id = camera_id
        self.database = database
        self.recurrence_enabled = bool(config.get("recurrence_enabled", True))
        self.recurrence_count = max(2, int(config.get("recurrence_count", 3)))
        self.recurrence_window_seconds = int(config.get("recurrence_window_seconds", 86400))
        self._recorded_tracks: set[int] = set()
        self.service = OfflineANPRService(project_root, database, enabled, config)
        self.enabled = enabled and self.service.enabled
        self.status = self.service.status

    @staticmethod
    def _event(kind, camera_id, detection, rule_id, severity, score, description, metadata=None):
        event = IntrusionEvent(
            uuid.uuid4().hex,
            kind,
            _utc_now(),
            camera_id,
            detection.track_id,
            detection.class_name,
            detection.confidence,
            rule_id,
            severity,
            description,
            score=score,
        )
        event.metadata = metadata or {}
        return event

    def process(self, frame, detections, track_states, fresh) -> AnalyticsResult:
        if not fresh or not self.enabled:
            return AnalyticsResult()
        events, overlays = [], []
        for vehicle in (item for item in detections if item.class_name == "vehicle"):
            result = self.service.recognize_track(frame, vehicle)
            result_data = result.to_dict()
            state = track_states.get(vehicle.track_id)
            if state is not None:
                state.plate = result_data
                state.metadata["anpr"] = result_data
            if result.plate_bbox:
                overlays.append({"bbox": list(result.plate_bbox), "status": result.status, "plate": result.plate})
            if result.status == PLATE_WATCHLIST and not result.cached:
                events.append(self._event(
                    "plate_watchlist_match", self.camera_id, vehicle, "plate_watchlist", "high", 85,
                    f"Potential watchlist plate {result.plate} matched; human verification required",
                    {"anpr": result_data, "human_verification_required": True},
                ))
            recorded_tracks = getattr(self, "_recorded_tracks", set())
            self._recorded_tracks = recorded_tracks
            if result.plate and result.finalized and not result.cached and vehicle.track_id not in recorded_tracks and getattr(self, "database", None) is not None:
                recorded_tracks.add(vehicle.track_id)
                seen = self.database.record_sighting("plate", result.plate, self.camera_id, "anpr",
                                                     vehicle.track_id, _utc_now(), self.recurrence_window_seconds)
                if self.recurrence_enabled and seen >= self.recurrence_count:
                    events.append(self._event(
                        "repeated_identity_visit", self.camera_id, vehicle, "identity_recurrence", "warning", 60,
                        f"Plate {result.plate} appeared {seen} times within the configured recurrence window",
                        {"rule_id": "persistent_plate_recurrence", "identity_kind": "plate", "plate": result.plate,
                         "visit_count": seen, "window_seconds": self.recurrence_window_seconds,
                         "human_verification_required": True},
                    ))
        return AnalyticsResult(events=events, overlays={"plates": overlays})

    def reset(self) -> None:
        self.service.clear_track_cache()
        self._recorded_tracks.clear()


class AnalyticsCoordinator:
    """The single enrichment point between tracking and event persistence."""

    def __init__(self, project_root: Path, camera_id: str, config: dict | None, database):
        self.camera_id = camera_id
        self.settings = AnalyticsSettings.from_config(config)
        self.resource_priority = str((config or {}).get("resource_priority", "balanced")).lower()
        if self.resource_priority == "fire_smoke":
            # A camera explicitly assigned to early fire warning must not lose
            # the brief flame frames while optional pose/face/OCR models take
            # their turns on the same GPU. Core person tracking, behavior,
            # safety, integrity, fire/smoke and audio remain active.
            self.settings = replace(
                self.settings,
                pose_enabled=False,
                face_detection_enabled=False,
                face_recognition_enabled=False,
                anpr_enabled=False,
            )
        self.track_store = TrackStateStore(camera_id)
        self._modules: list[AnalyticsModule] = []
        self._failed_modules: set[str] = set()
        self.status = {
            "night_mode": "configured" if self.settings.night_mode_enabled else "disabled",
            "audio_anomaly": "FFmpeg PCM ingestion configured" if self.settings.audio_enabled else "disabled",
            "resource_priority": self.resource_priority,
        }
        self._register_factory("behavior", lambda: BehaviorAnalyticsModule(
            camera_id, self.settings.behavior_enabled, self.settings.behavior_config
        ))
        self._register_factory("pose", lambda: PoseAnalyticsModule(
            project_root, self.settings.pose_enabled, self.settings.pose_config
        ))
        self._register_factory("safety", lambda: SafetyAnalyticsModule(
            camera_id, self.settings.safety_enabled, self.settings.safety_config
        ))
        self._register_factory("camera_integrity", lambda: CameraIntegrityModule(
            camera_id, self.settings.camera_integrity_enabled, self.settings.camera_integrity_config
        ))
        self._register_factory("fire_smoke", lambda: FireSmokeAnalyticsModule(
            project_root, camera_id, self.settings.fire_smoke_enabled, self.settings.fire_smoke_config
        ))
        self._register_factory("face_detection", lambda: FaceDetectionModule(
            project_root,
            self.settings.face_detection_enabled,
            config or {},
        ))
        self._register_factory("face_recognition", lambda: FaceRecognitionModule(
            project_root,
            camera_id,
            self.settings.face_recognition_enabled,
            self.settings.face_recognition_config,
            database,
        ))
        self._register_factory("anpr", lambda: ANPRAnalyticsModule(
            project_root,
            camera_id,
            self.settings.anpr_enabled,
            self.settings.anpr_config,
            database,
        ))

    def _register_factory(self, name: str, factory) -> None:
        try:
            self.register(factory())
        except Exception as error:
            self._failed_modules.add(name)
            self.status[name] = f"initialization error: {error}"
            print(f"[Analytics:{self.camera_id}:{name}] Initialization failed; core pipeline continues: {error}")

    def register(self, module: AnalyticsModule) -> None:
        """Register a future module without creating another frame pipeline."""
        self._modules.append(module)
        self.status[module.name] = module.status

    def process_tracks(self, frame: np.ndarray, detections: list[Detection], fresh: bool, raw_frame: np.ndarray | None = None) -> AnalyticsResult:
        states = self.track_store.update(detections, fresh=fresh)
        combined = AnalyticsResult(track_states=states)
        for module in self._modules:
            if not module.enabled or module.name in self._failed_modules:
                continue
            try:
                # Photometric integrity and hazard models must see actual camera
                # colors, unaffected by optional low-light preprocessing.
                module_frame = raw_frame if raw_frame is not None and module.name in {"camera_integrity", "fire_smoke"} else frame
                result = module.process(module_frame, detections, states, fresh)
                combined.events.extend(result.events)
                for key, overlays in result.overlays.items():
                    if key == "faces":
                        merged = combined.overlays.get(key, []) + overlays
                        kept = []
                        for face in sorted(merged, key=lambda f: (bool(f.get("status")), f.get("confidence", 0)), reverse=True):
                            x, y, w, h = face["bbox"]
                            duplicate = False
                            for other in kept:
                                ox, oy, ow, oh = other["bbox"]
                                overlap = max(0, min(x+w, ox+ow)-max(x, ox)) * max(0, min(y+h, oy+oh)-max(y, oy))
                                if overlap / max(1, w*h+ow*oh-overlap) > .3:
                                    duplicate = True
                                    break
                            if not duplicate:
                                kept.append(face)
                        combined.overlays[key] = kept
                    else:
                        combined.overlays[key] = overlays
            except Exception as error:
                # Optional analytics must never terminate camera/core rule processing.
                self._failed_modules.add(module.name)
                self.status[module.name] = f"error: {error}"
                print(f"[Analytics:{self.camera_id}:{module.name}] Disabled after error: {error}")
        return combined

    def record_alert(self, payload: dict) -> None:
        rule_id = payload.get("metadata", {}).get("rule_id") or payload.get("zone_id") or payload["event_type"]
        self.track_store.record_alert(payload["track_id"], rule_id, payload["timestamp"])

    def enrich_event(self, event):
        """Attach track analytics to any existing rule event before normalization."""
        track_id = event.get("track_id") if isinstance(event, dict) else getattr(event, "track_id", None)
        state = self.track_store.states.get(track_id)
        if state is None:
            return event
        track_context = {
            "track_id": state.track_id,
            "object_type": state.object_type,
            "first_seen": state.first_seen,
            "last_seen": state.last_seen,
            "bbox": state.metadata.get("bbox"),
            "detection_confidence": state.metadata.get("confidence"),
            "safety_status": state.rule_state.get("safety_status"),
            "pose": state.metadata.get("pose"),
            "semantic_correction": state.metadata.get("semantic_correction"),
        }
        if isinstance(event, dict):
            metadata = dict(event.get("metadata", {}))
            metadata.setdefault("track_context", track_context)
            if state.identity is not None:
                metadata.setdefault("face_recognition", state.identity)
            event["metadata"] = metadata
        else:
            metadata = dict(getattr(event, "metadata", {}))
            metadata.setdefault("track_context", track_context)
            if state.identity is not None:
                metadata.setdefault("face_recognition", state.identity)
            event.metadata = metadata
        return event

    def reset(self) -> None:
        self.track_store.reset()
        for module in self._modules:
            reset = getattr(module, "reset", None)
            if reset:
                reset()
