"""Temporal, explainable safety analytics built on existing YOLO tracks.

These rules intentionally report observable cues instead of claiming a medical
diagnosis or a specific human action.  They reuse ByteTrack IDs and do not load
another neural network, keeping the edge-camera latency bounded.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from ai.pipeline.detector import Detection
from ai.zones.zone_manager import IntrusionEvent


NORMAL = "NORMAL"
POSSIBLE_FALL = "POSSIBLE_FALL"
PERSON_DOWN = "PERSON_DOWN"
RECOVERED = "RECOVERED"


@dataclass
class _PersonState:
    status: str = NORMAL
    last_seen: float = 0.0
    last_center: tuple[float, float] | None = None
    last_ratio: float = 0.0
    last_height: float = 0.0
    upright_height: float = 0.0
    standing_seen: bool = False
    transition_at: float | None = None
    possible_at: float | None = None
    down_at: float | None = None
    recovery_at: float | None = None
    low_posture_at: float | None = None
    low_posture_distance: float = 0.0
    low_posture_fired: bool = False
    fired: bool = False
    recent_speeds: list[float] = field(default_factory=list)


@dataclass
class _ObjectState:
    last_seen: float
    last_point: tuple[int, int]
    stationary_at: float | None = None
    unattended_at: float | None = None
    fired: bool = False
    anchor: tuple[int, int] | None = None


class SafetyAnalyzer:
    """Fall/collapse, crawling/low-posture, and unattended-object rules."""

    def __init__(self, config: dict | None = None, now_provider: Callable[[], float] | None = None):
        config = config or {}
        collapse = config.get("collapse", {}) if isinstance(config.get("collapse"), dict) else {}
        low = config.get("low_posture", {}) if isinstance(config.get("low_posture"), dict) else {}
        unattended = config.get("unattended_object", {}) if isinstance(config.get("unattended_object"), dict) else {}

        self.collapse_enabled = bool(collapse.get("enabled", True))
        self.standing_ratio = float(collapse.get("standing_aspect_ratio", 0.82))
        self.down_ratio = float(collapse.get("down_aspect_ratio", 1.0))
        self.transition_ratio_delta = float(collapse.get("transition_ratio_delta", 0.20))
        self.downward_fraction = float(collapse.get("downward_center_fraction", 0.08))
        self.transition_window = float(collapse.get("transition_window_seconds", 2.5))
        self.confirm_seconds = float(collapse.get("confirmation_seconds", 1.2))
        self.immobility_speed = float(collapse.get("immobility_speed_px_s", 90.0))
        self.recovery_seconds = float(collapse.get("recovery_seconds", 1.0))
        self.stale_seconds = float(collapse.get("stale_seconds", 5.0))

        self.low_posture_enabled = bool(low.get("enabled", True))
        self.low_ratio = float(low.get("aspect_ratio", 0.82))
        self.low_seconds = float(low.get("duration_seconds", 1.5))
        self.low_min_speed = float(low.get("min_speed_px_s", 18.0))
        self.low_max_speed = float(low.get("max_speed_px_s", 260.0))
        self.low_min_distance = float(low.get("min_distance_px", 25.0))
        self.low_stationary_seconds = float(low.get("stationary_duration_seconds", max(2.0, self.low_seconds)))

        self.unattended_enabled = bool(unattended.get("enabled", True))
        self.object_seconds = float(unattended.get("duration_seconds", 8.0))
        self.object_stationary_speed = float(unattended.get("stationary_speed_px_s", 45.0))
        self.person_distance = float(unattended.get("person_distance_px", 130.0))
        self.object_stale_seconds = float(unattended.get("stale_seconds", 5.0))

        self._now = now_provider or time.monotonic
        self._people: dict[int, _PersonState] = {}
        self._objects: dict[int, _ObjectState] = {}

    @staticmethod
    def _event(
        camera_id: str,
        event_type: str,
        detection: Detection,
        severity: str,
        score: int,
        explanation: str,
        metadata: dict[str, Any],
    ) -> IntrusionEvent:
        event = IntrusionEvent(
            str(uuid.uuid4()),
            event_type,
            datetime.now(timezone.utc).isoformat(),
            camera_id,
            detection.track_id,
            detection.class_name,
            round(detection.confidence, 3),
            event_type,
            severity,
            explanation,
            score=score,
        )
        event.metadata = metadata
        return event

    @staticmethod
    def _geometry(detection: Detection) -> tuple[float, float, float, tuple[float, float]]:
        x1, y1, x2, y2 = detection.bbox
        width, height = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        return width, height, width / height, ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _person_events(self, detection: Detection, camera_id: str, now: float, pose: dict | None = None) -> list[IntrusionEvent]:
        _, height, ratio, center = self._geometry(detection)
        state = self._people.get(detection.track_id)
        if state is None or now - state.last_seen > self.stale_seconds:
            state = _PersonState()
            self._people[detection.track_id] = state
        events: list[IntrusionEvent] = []
        speed = 0.0
        downward = 0.0
        ratio_delta = 0.0
        if state.last_center is not None and now > state.last_seen:
            elapsed = now - state.last_seen
            dx, dy = center[0] - state.last_center[0], center[1] - state.last_center[1]
            speed = math.hypot(dx, dy) / elapsed
            downward = dy
            ratio_delta = ratio - state.last_ratio
            state.recent_speeds.append(speed)
            state.recent_speeds = state.recent_speeds[-5:]

        if ratio <= self.standing_ratio:
            state.standing_seen = True
            state.upright_height = max(state.upright_height, height)

        transition = state.standing_seen and (
            downward >= max(5.0, (state.upright_height or height) * self.downward_fraction)
            or ratio_delta >= self.transition_ratio_delta
            or (state.upright_height and height <= state.upright_height * 0.64)
        )
        if transition:
            state.transition_at = now

        recent_transition = state.transition_at is not None and now - state.transition_at <= self.transition_window
        pose_horizontal = bool((pose or {}).get("horizontal_torso")) and int((pose or {}).get("visible_keypoints", 0)) >= 5
        is_down_posture = ratio >= self.down_ratio or pose_horizontal
        mean_speed = sum(state.recent_speeds[-3:]) / max(1, len(state.recent_speeds[-3:]))

        if self.collapse_enabled:
            if is_down_posture and recent_transition and state.status in {NORMAL, RECOVERED}:
                state.status = POSSIBLE_FALL
                state.possible_at = now
                state.recovery_at = None
            elif state.status == POSSIBLE_FALL:
                if not is_down_posture:
                    state.status, state.possible_at = NORMAL, None
                elif state.possible_at is not None and now - state.possible_at >= self.confirm_seconds and mean_speed <= self.immobility_speed:
                    state.status = PERSON_DOWN
                    state.down_at = now
                    if not state.fired:
                        duration = now - state.possible_at
                        events.append(self._event(
                            camera_id,
                            "possible_person_collapse",
                            detection,
                            "high",
                            88,
                            f"Person track {detection.track_id} changed rapidly from upright to horizontal and remained down for {duration:.1f}s; verify immediately",
                            {
                                "rule_id": "temporal_person_collapse",
                                "state": PERSON_DOWN,
                                "state_sequence": [NORMAL, POSSIBLE_FALL, PERSON_DOWN],
                                "cues": {
                                    "aspect_ratio": round(ratio, 2),
                                    "ratio_change": round(ratio_delta, 2),
                                    "downward_center_px": round(downward, 1),
                                    "mean_motion_px_s": round(mean_speed, 1),
                                    "persistence_seconds": round(duration, 2),
                                    "pose_horizontal_torso": pose_horizontal,
                                },
                                "pose": pose,
                                "human_verification_required": True,
                                "claim_limit": "Image-plane posture and motion cue; not a medical diagnosis",
                            },
                        ))
                        state.fired = True
            elif state.status == PERSON_DOWN:
                if ratio <= self.standing_ratio:
                    if state.recovery_at is None:
                        state.recovery_at = now
                    if now - state.recovery_at >= self.recovery_seconds:
                        state.status = RECOVERED
                        state.possible_at = state.down_at = state.transition_at = None
                        state.fired = False
                else:
                    state.recovery_at = None

        pose_crouched = bool((pose or {}).get("knees_near_or_above_hips")) and int((pose or {}).get("visible_keypoints", 0)) >= 7
        low_geometry = ratio >= self.low_ratio or pose_crouched
        moving_low = low_geometry and self.low_min_speed <= speed <= self.low_max_speed
        stationary_pose_low = low_geometry and pose_crouched and speed < self.low_min_speed
        if self.low_posture_enabled and state.status not in {POSSIBLE_FALL, PERSON_DOWN} and (moving_low or stationary_pose_low):
            if state.low_posture_at is None:
                state.low_posture_at = now
                state.low_posture_distance = 0.0
            elif state.last_center is not None:
                state.low_posture_distance += math.hypot(center[0] - state.last_center[0], center[1] - state.last_center[1])
            duration = now - state.low_posture_at
            moving_confirmed = duration >= self.low_seconds and state.low_posture_distance >= self.low_min_distance
            stationary_confirmed = stationary_pose_low and duration >= self.low_stationary_seconds
            if not state.low_posture_fired and (moving_confirmed or stationary_confirmed):
                event_type = "low_posture_movement" if moving_confirmed else "sustained_low_posture"
                description = (
                    f"Person track {detection.track_id} persistently moved with a low posture"
                    if moving_confirmed else
                    f"Person track {detection.track_id} maintained a pose-supported crouched/low posture"
                )
                events.append(self._event(
                    camera_id,
                    event_type,
                    detection,
                    "warning",
                    58,
                    f"{description}; operator review required",
                    {
                        "rule_id": "temporal_low_posture",
                        "cues": {
                            "aspect_ratio": round(ratio, 2),
                            "motion_px_s": round(speed, 1),
                            "distance_px": round(state.low_posture_distance, 1),
                            "persistence_seconds": round(now - state.low_posture_at, 2),
                            "pose_crouch_cue": pose_crouched,
                        },
                        "pose": pose,
                        "human_verification_required": True,
                        "claim_limit": "Low image-plane posture; does not assert crawling",
                    },
                ))
                state.low_posture_fired = True
        else:
            state.low_posture_at = None
            state.low_posture_distance = 0.0
            if not low_geometry:
                state.low_posture_fired = False

        state.last_seen, state.last_center, state.last_ratio, state.last_height = now, center, ratio, height
        track_state = state.status
        return events

    def _unattended_events(self, detections: list[Detection], camera_id: str, now: float) -> list[IntrusionEvent]:
        if not self.unattended_enabled:
            return []
        people = [item.bottom_center for item in detections if item.class_name == "person"]
        objects = [item for item in detections if item.class_name == "portable_object"]
        events: list[IntrusionEvent] = []
        active_ids: set[int] = set()
        for detection in objects:
            active_ids.add(detection.track_id)
            state = self._objects.get(detection.track_id)
            if state is None or now - state.last_seen > self.object_stale_seconds:
                self._objects[detection.track_id] = _ObjectState(now, detection.bottom_center)
                continue
            elapsed = max(0.001, now - state.last_seen)
            movement = math.dist(state.last_point, detection.bottom_center)
            speed = movement / elapsed
            anchor_radius = max(8.0, min(35.0, (detection.bbox[3] - detection.bbox[1]) * 0.2))
            # A few pixels of detector jitter at high FPS can exceed 45 px/s.
            # Measure displacement from a fixed anchor, not instantaneous speed.
            if state.anchor is None or math.dist(state.anchor, detection.bottom_center) <= anchor_radius:
                if state.stationary_at is None:
                    state.stationary_at = now
                    state.anchor = detection.bottom_center
            else:
                state.stationary_at = None
                state.anchor = None
                state.unattended_at = None
                state.fired = False

            x1, y1, x2, y2 = detection.bbox
            adaptive_distance = max(self.person_distance, math.hypot(x2 - x1, y2 - y1) * 2.0)
            nearest = min((math.dist(detection.bottom_center, person) for person in people), default=float("inf"))
            stationary = state.stationary_at is not None
            if stationary and nearest > adaptive_distance:
                if state.unattended_at is None:
                    state.unattended_at = now
                duration = now - state.unattended_at
                if not state.fired and duration >= self.object_seconds:
                    events.append(self._event(
                        camera_id,
                        "unattended_object",
                        detection,
                        "warning",
                        62,
                        f"Portable object track {detection.track_id} remained stationary without a nearby person for {duration:.1f}s",
                        {
                            "rule_id": "temporal_unattended_object",
                            "cues": {
                                "stationary_seconds": round(now - state.stationary_at, 2),
                                "unattended_seconds": round(duration, 2),
                                "nearest_person_px": None if math.isinf(nearest) else round(nearest, 1),
                                "association_radius_px": round(adaptive_distance, 1),
                            },
                            "human_verification_required": True,
                        },
                    ))
                    state.fired = True
            else:
                state.unattended_at = None
            state.last_seen, state.last_point = now, detection.bottom_center

        for track_id, state in list(self._objects.items()):
            if track_id not in active_ids and now - state.last_seen > self.object_stale_seconds:
                self._objects.pop(track_id, None)
        return events

    def object_progress(self) -> dict:
        now = self._now()
        return {str(track): {"elapsed_seconds": round(max(0, now - state.unattended_at), 1) if state.unattended_at is not None else 0,
                             "required_seconds": self.object_seconds,
                             "status": "alerted" if state.fired else ("counting" if state.unattended_at is not None else "moving_or_attended")}
                for track, state in self._objects.items() if now - state.last_seen <= self.object_stale_seconds}

    def process(self, detections: list[Detection], camera_id: str, fresh: bool, poses: dict[int, dict] | None = None) -> list[IntrusionEvent]:
        if not fresh:
            return []
        now = self._now()
        events: list[IntrusionEvent] = []
        active_people: set[int] = set()
        visible_people = {d.track_id for d in detections if d.class_name == "person"}
        for detection in detections:
            if detection.class_name == "person":
                # ByteTrack can change ID during a fall's brief occlusion.
                # Transfer ONLY an unambiguous recent safety transition nearby;
                # this is local event continuity, never biometric identity.
                if detection.track_id not in self._people:
                    x1, y1, x2, y2 = detection.bbox
                    center = ((x1 + x2) / 2, (y1 + y2) / 2)
                    candidates = [(track, state) for track, state in self._people.items()
                        if track not in visible_people and now - state.last_seen <= 1.0
                        and state.transition_at is not None and now - state.transition_at <= self.transition_window
                        and state.last_center is not None
                        and math.dist(center, state.last_center) <= max(25., state.upright_height * .5)
                        and (x2 - x1) / max(1, y2 - y1) >= .8]
                    if len(candidates) == 1:
                        track, prior = candidates[0]
                        self._people[detection.track_id] = self._people.pop(track)
                active_people.add(detection.track_id)
                events.extend(self._person_events(detection, camera_id, now, (poses or {}).get(detection.track_id)))
        events.extend(self._unattended_events(detections, camera_id, now))
        for track_id, state in list(self._people.items()):
            if track_id not in active_people and now - state.last_seen > self.stale_seconds:
                self._people.pop(track_id, None)
        return events

    def status_for_track(self, track_id: int) -> str:
        state = self._people.get(track_id)
        return state.status if state else NORMAL

    def reset(self) -> None:
        self._people.clear()
        self._objects.clear()
