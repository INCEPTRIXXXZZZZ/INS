"""Explainable, low-cost behaviour cues built on tracked detections.

These rules are triage signals, not action-recognition claims. In particular,
an altercation alert requires sustained, high-relative-motion interaction;
proximity alone is never enough and every alert requires operator review.
"""

from __future__ import annotations

import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import cv2
import numpy as np

from ai.pipeline.detector import Detection
from ai.trajectory import TrajectorySpeed
from ai.zones.zone_manager import IntrusionEvent


@dataclass
class _Motion:
    point: tuple[int, int]
    timestamp: float
    velocity: tuple[float, float] = (0.0, 0.0)


@dataclass
class _PairInteraction:
    started_at: float
    last_seen_at: float
    observations: int = 0
    high_motion_observations: int = 0
    visual_motion_observations: int = 0
    relative_motion_observations: int = 0
    distance_reversals: int = 0
    last_distance: float | None = None
    last_distance_direction: int = 0
    last_visual_at: float = float("-inf")
    last_visual_motion_percent: float = 0.0
    fired: bool = False
    distance_history: deque[float] = field(default_factory=lambda: deque(maxlen=12))
    evidence: deque = field(default_factory=lambda: deque(maxlen=120))
    translation_history: deque = field(default_factory=lambda: deque(maxlen=120))


@dataclass
class _RapidMovement:
    started_at: float
    observations: int = 0
    origin: tuple[int, int] | None = None
    distance: float = 0.0


class SuspicionEngine:
    """Track-aware, temporal behaviour rules.

    Pair state is intentionally created only after a proximity gate, keeping
    fighting analysis small even in crowded views.
    """

    def __init__(self, config: dict | None = None, now_provider: Callable[[], float] | None = None):
        config = config or {}
        fighting = config.get("fighting", {})
        fighting = fighting if isinstance(fighting, dict) else {}
        self.running_speed = float(config.get("running_speed_px_s", 420))
        self.running_body_heights_per_second = float(config.get("running_body_heights_per_second", 1.65))
        self.running_min_seconds = float(config.get("running_minimum_seconds", 0.6))
        self.running_min_observations = max(2, int(config.get("running_minimum_observations", 3)))
        self.running_min_confidence = float(config.get("running_minimum_confidence", .6))
        self.running_min_height = float(config.get("running_minimum_person_height_px", 60))
        self.fall_ratio = float(config.get("fall_aspect_ratio", 1.15))
        self.fall_seconds = float(config.get("fall_seconds", 1.0))
        # Preserve explicit legacy configurations/tests, but new cameras use
        # SafetyAnalyzer's transition + persistence + immobility state machine.
        self.legacy_fall_enabled = bool(
            config.get("legacy_fall_enabled", "fall_aspect_ratio" in config or "fall_seconds" in config)
        )
        self.cooldown = float(config.get("cooldown_seconds", 20))

        # Legacy flat options stay supported while new tuning is grouped.
        self.fighting_enabled = bool(fighting.get("enabled", config.get("fighting_enabled", True)))
        self.fight_distance = float(fighting.get("candidate_distance_px", config.get("fight_distance_px", 90)))
        self.fight_speed = float(fighting.get("motion_threshold_px_s", config.get("fight_speed_px_s", 280)))
        self.fight_relative_speed = float(fighting.get("relative_motion_threshold_px_s", max(80.0, self.fight_speed * 0.45)))
        self.fight_distance_change = float(fighting.get("distance_change_threshold_px_s", max(35.0, self.fight_speed * 0.2)))
        self.fight_min_seconds = float(fighting.get("minimum_interaction_seconds", 1.2))
        self.fight_min_observations = max(1, int(fighting.get("confirmation_frames", 6)))
        self.fight_min_high_motion = max(1, int(fighting.get("minimum_high_motion_observations", 3)))
        self.fight_min_visual_motion = max(1, int(fighting.get("minimum_visual_motion_observations", 3)))
        self.fight_min_relative_motion = max(0, int(fighting.get("minimum_relative_motion_observations", 3)))
        self.fight_min_reversals = max(0, int(fighting.get("minimum_distance_reversals", 2)))
        self.fight_pair_stale_seconds = max(0.1, float(fighting.get("pair_stale_seconds", 2.0)))
        self.fight_incident_cooldown = max(0.0, float(fighting.get("incident_cooldown_seconds", self.cooldown)))
        self.fight_visual_interval = max(0.05, float(fighting.get("visual_motion_interval_seconds", 0.2)))
        self.fight_visual_threshold = max(0.1, float(fighting.get("visual_motion_percent_threshold", 2.0)))
        self.fight_visual_pixel_delta = max(1, min(255, int(fighting.get("visual_motion_pixel_delta", 20))))
        # Frame differencing is useful for arm/body motion when box centres are
        # stable, but it also lights up the background behind two people who are
        # simply walking together.  Visual-only confirmation is therefore
        # allowed only while pair translation remains small relative to body
        # height. Moving pairs must satisfy the reciprocal kinematic checks.
        self.fight_visual_max_translation_body_heights_s = max(
            0.0, float(fighting.get("visual_max_translation_body_heights_per_second", 0.25))
        )
        self.fight_crowd_gate_people = max(3, int(fighting.get("crowd_gate_people", 4)))
        self.fight_evidence_seconds = max(self.fight_min_seconds, float(fighting.get("evidence_window_seconds", 3.0)))
        self.fight_visual_max_distance = max(0.1, float(fighting.get("visual_max_distance_body_heights", 0.5)))
        self.fight_visual_min_height = max(0.0, float(fighting.get("minimum_visual_person_height_px", 80)))

        self._now = now_provider or time.monotonic
        self._last: dict[int, _Motion] = {}
        self._fall_since: dict[int, float] = {}
        self._fired: dict[tuple, float] = {}
        self._pairs: dict[tuple[int, int], _PairInteraction] = {}
        self._rapid: dict[int, _RapidMovement] = {}
        self._rapid_motion = TrajectorySpeed()
        self._previous_gray: np.ndarray | None = None
        self._previous_boxes = {}
        self._previous_visual_at = float("-inf")

    def _event(self, kind, det, severity, score, text):
        return IntrusionEvent(str(uuid.uuid4()), kind, datetime.now(timezone.utc).isoformat(), "", det.track_id,
                              det.class_name, det.confidence, kind, severity, text, score=score)

    def _ready(self, key, now, cooldown: float | None = None):
        effective_cooldown = self.cooldown if cooldown is None else cooldown
        if key in self._fired and now - self._fired[key] < effective_cooldown:
            return False
        self._fired[key] = now
        return True

    def _update_motion(self, det: Detection, now: float) -> tuple[float, tuple[float, float]]:
        prior = self._last.get(det.track_id)
        velocity = (0.0, 0.0)
        speed = 0.0
        if prior:
            elapsed = now - prior.timestamp
            # Ignore timestamp jitter; no behaviour cue should be based on it.
            if 0.02 <= elapsed <= self.fight_pair_stale_seconds:
                velocity = ((det.bottom_center[0] - prior.point[0]) / elapsed, (det.bottom_center[1] - prior.point[1]) / elapsed)
                speed = math.hypot(*velocity)
        self._last[det.track_id] = _Motion(det.bottom_center, now, velocity)
        return speed, velocity

    @staticmethod
    def _relative_speed(left: tuple[float, float], right: tuple[float, float]) -> float:
        return math.hypot(left[0] - right[0], left[1] - right[1])

    def _pair_visual_motion(self, previous_gray: np.ndarray | None, current_gray: np.ndarray | None, left: Detection, right: Detection) -> float:
        """Return changed-pixel percentage in a candidate interaction crop.

        It deliberately runs only after the person-pair proximity gate. This
        picks up arm/body agitation when tracked box centres barely move, which
        is common in close physical fights captured by a fixed CCTV camera.
        """
        if previous_gray is None or current_gray is None or previous_gray.shape != current_gray.shape:
            return 0.0
        height, width = current_gray.shape[:2]
        x1 = max(0, min(left.bbox[0], right.bbox[0]))
        y1 = max(0, min(left.bbox[1], right.bbox[1]))
        x2 = min(width, max(left.bbox[2], right.bbox[2]))
        y2 = min(height, max(left.bbox[3], right.bbox[3]))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return 0.0
        scores = []
        for person in (left, right):
            previous_box = self._previous_boxes.get(person.track_id)
            if previous_box is None:
                return 0.0
            crops = []
            for gray, box in ((previous_gray, previous_box), (current_gray, person.bbox)):
                bx1, by1, bx2, by2 = box
                # Upper-body crops reduce ordinary walking-leg motion. Align
                # each track's own crop to remove image-plane translation.
                top = max(0, int(by1 + (by2 - by1) * .15))
                bottom = min(height, int(by1 + (by2 - by1) * .7))
                crop = gray[top:bottom, max(0, bx1):min(width, bx2)]
                if crop.size == 0:
                    return 0.0
                crops.append(cv2.GaussianBlur(cv2.resize(crop, (48, 64)), (3, 3), 0))
            delta = crops[1].astype(np.float32) - crops[0].astype(np.float32)
            changed = np.abs(delta - np.median(delta)) >= self.fight_visual_pixel_delta
            scores.append(float(np.count_nonzero(changed) * 100.0 / changed.size))
        # Both participants need motion evidence; unrelated activity behind
        # one stationary person must not confirm an interaction.
        return min(scores)

    @staticmethod
    def _mutual_nearest(left: Detection, right: Detection, people: list[Detection]) -> bool:
        def nearest(candidate: Detection):
            others = [item for item in people if item.track_id != candidate.track_id]
            return min(others, key=lambda item: math.dist(candidate.bottom_center, item.bottom_center), default=None)
        return nearest(left) is right and nearest(right) is left

    def _evaluate_pair(self, left: Detection, right: Detection, people: list[Detection], velocities: dict[int, tuple[float, float]], speeds: dict[int, float], now: float, previous_gray: np.ndarray | None, current_gray: np.ndarray | None, camera_id: str):
        if not self.fighting_enabled:
            return None
        distance = math.dist(left.bottom_center, right.bottom_center)
        mean_height = ((left.bbox[3] - left.bbox[1]) + (right.bbox[3] - right.bbox[1])) / 2.0
        adaptive_distance = max(self.fight_distance, min(220.0, mean_height * 0.85))
        if distance > adaptive_distance:
            return None
        key = tuple(sorted((left.track_id, right.track_id)))
        pair = self._pairs.get(key)
        if pair is None or now - pair.last_seen_at > self.fight_pair_stale_seconds:
            pair = _PairInteraction(started_at=now, last_seen_at=now)
            self._pairs[key] = pair
        prior_seen = pair.last_seen_at
        previous_counts = (pair.high_motion_observations, pair.relative_motion_observations,
                           pair.visual_motion_observations, pair.distance_reversals)
        pair.observations += 1
        pair.last_seen_at = now
        pair.distance_history.append(distance)

        relative_speed = self._relative_speed(velocities[left.track_id], velocities[right.track_id])
        translation = (speeds[left.track_id] + speeds[right.track_id]) / 2.0
        pair.translation_history.append((now, translation))
        while pair.translation_history and now - pair.translation_history[0][0] > self.fight_evidence_seconds:
            pair.translation_history.popleft()
        if max(speeds[left.track_id], speeds[right.track_id]) >= self.fight_speed:
            pair.high_motion_observations += 1
        if relative_speed >= self.fight_relative_speed:
            pair.relative_motion_observations += 1
        if now - pair.last_visual_at >= self.fight_visual_interval:
            if previous_gray is not None and current_gray is not None:
                pair.last_visual_motion_percent = self._pair_visual_motion(previous_gray, current_gray, left, right)
                pair.last_visual_at = now
                if pair.last_visual_motion_percent >= self.fight_visual_threshold and translation <= max(12.0, mean_height * self.fight_visual_max_translation_body_heights_s):
                    pair.visual_motion_observations += 1
        if pair.last_distance is not None:
            distance_rate = (distance - pair.last_distance) / max(0.02, now - prior_seen)
            direction = 1 if distance_rate >= self.fight_distance_change else (-1 if distance_rate <= -self.fight_distance_change else 0)
            if direction and pair.last_distance_direction and direction != pair.last_distance_direction:
                pair.distance_reversals += 1
            if direction:
                pair.last_distance_direction = direction
        pair.last_distance = distance
        current_counts = (pair.high_motion_observations, pair.relative_motion_observations,
                          pair.visual_motion_observations, pair.distance_reversals)
        pair.evidence.append((now, *(new - old for new, old in zip(current_counts, previous_counts))))
        while pair.evidence and now - pair.evidence[0][0] > self.fight_evidence_seconds:
            pair.evidence.popleft()
        (pair.high_motion_observations, pair.relative_motion_observations,
         pair.visual_motion_observations, pair.distance_reversals) = (
            sum(item[index] for item in pair.evidence) for index in range(1, 5)
        )

        duration = now - pair.started_at
        recent_translation_speed = sum(speed for _, speed in pair.translation_history) / max(1, len(pair.translation_history))
        # A slow recent average must not disguise current shared travel. This
        # occurs when pedestrians start walking after waiting next to each other.
        travel_gate = current_gray is None or max(translation, recent_translation_speed) <= max(12., mean_height * .35)
        visual_evidence = pair.visual_motion_observations >= self.fight_min_visual_motion and pair.last_visual_motion_percent >= self.fight_visual_threshold
        kinematic_evidence = (
            pair.high_motion_observations >= self.fight_min_high_motion
            and pair.relative_motion_observations >= self.fight_min_relative_motion
            and pair.distance_reversals >= self.fight_min_reversals
            # Real video must corroborate box motion. Walking/occlusion and
            # irregular inference intervals can otherwise create speed spikes.
            and (current_gray is None or visual_evidence)
            and travel_gate
        )
        # Reciprocal movement plus current upper-body motion can corroborate
        # a fight without requiring several extreme box-centre speed spikes.
        hybrid_evidence = (visual_evidence
                           and travel_gate
                           and relative_speed >= self.fight_relative_speed * .65
                           and min(left.bbox[3] - left.bbox[1], right.bbox[3] - right.bbox[1]) >= self.fight_visual_min_height
                           and distance <= mean_height * self.fight_visual_max_distance
                           and pair.relative_motion_observations >= max(2, self.fight_min_relative_motion)
                           and pair.distance_reversals >= max(1, self.fight_min_reversals - 1))
        mean_translation_speed = (speeds[left.track_id] + speeds[right.track_id]) / 2.0
        visual_translation_limit = max(12.0, mean_height * self.fight_visual_max_translation_body_heights_s)
        horizontal_gap = max(0., max(left.bbox[0], right.bbox[0]) - min(left.bbox[2], right.bbox[2]))
        vertical_overlap = max(0., min(left.bbox[3], right.bbox[3]) - max(left.bbox[1], right.bbox[1]))
        close_body_geometry = horizontal_gap <= mean_height * .10 and vertical_overlap >= mean_height * .25
        stationary_visual_evidence = (visual_evidence
                                     and close_body_geometry
                                     and min(left.bbox[3] - left.bbox[1], right.bbox[3] - right.bbox[1]) >= self.fight_visual_min_height
                                     and distance <= mean_height * self.fight_visual_max_distance
                                     and max(mean_translation_speed, recent_translation_speed) <= visual_translation_limit)
        local_people = [person for person in people if min(
            math.dist(person.bottom_center, left.bottom_center),
            math.dist(person.bottom_center, right.bottom_center),
        ) <= adaptive_distance * 1.6]
        crowded = len(local_people) >= self.fight_crowd_gate_people
        crowd_evidence = not crowded or (
            (kinematic_evidence or hybrid_evidence) and visual_evidence and self._mutual_nearest(left, right, local_people)
        )
        confirmed = (
            not pair.fired
            and pair.observations >= self.fight_min_observations
            and duration >= self.fight_min_seconds
            and (kinematic_evidence or hybrid_evidence or stationary_visual_evidence)
            and crowd_evidence
        )
        # Pair cooldown prevents repeats for stable IDs; camera-level incident
        # cooldown also protects against short-lived ByteTrack ID switches.
        if not confirmed or not self._ready(("fight_incident", camera_id), now, self.fight_incident_cooldown):
            return None
        pair.fired = True
        score = min(95, 60 + 5 * pair.high_motion_observations + 5 * pair.distance_reversals + 4 * pair.visual_motion_observations)
        event = self._event(
            "possible_altercation", left, "high", score,
            f"Possible physical altercation: tracks {left.track_id} and {right.track_id} showed sustained high-intensity interaction; operator verification required",
        )
        event.metadata = {
            "track_ids": list(key), "duration_seconds": round(duration, 2),
            "candidate_distance_px": round(distance, 1), "relative_speed_px_s": round(relative_speed, 1),
            "high_motion_observations": pair.high_motion_observations,
            "visual_motion_observations": pair.visual_motion_observations,
            "visual_motion_percent": round(pair.last_visual_motion_percent, 2),
            "mean_pair_translation_px_s": round(mean_translation_speed, 1),
            "recent_pair_translation_px_s": round(recent_translation_speed, 1),
            "visual_translation_limit_px_s": round(visual_translation_limit, 1),
            "visual_interaction_distance_limit_px": round(mean_height * self.fight_visual_max_distance, 1),
            "minimum_visual_person_height_px": self.fight_visual_min_height,
            "horizontal_body_gap_px": round(horizontal_gap, 1),
            "visual_only_confirmation": bool(stationary_visual_evidence and not (kinematic_evidence or hybrid_evidence)),
            "hybrid_confirmation": bool(hybrid_evidence and not kinematic_evidence),
            "relative_motion_observations": pair.relative_motion_observations,
            "distance_reversals": pair.distance_reversals,
            "local_person_count": len(local_people),
            "crowd_false_positive_gate": crowded,
            "human_verification_required": True,
        }
        return event

    def _cleanup(self, now: float, visible_track_ids: set[int]) -> None:
        self._fired = {key: at for key, at in self._fired.items() if now - at <= max(self.cooldown, self.fight_incident_cooldown)}
        stale_tracks = [track_id for track_id, motion in self._last.items() if track_id not in visible_track_ids and now - motion.timestamp > self.fight_pair_stale_seconds]
        for track_id in stale_tracks:
            self._last.pop(track_id, None)
            self._fall_since.pop(track_id, None)
            self._rapid.pop(track_id, None)
        self._pairs = {key: pair for key, pair in self._pairs.items() if now - pair.last_seen_at <= self.fight_pair_stale_seconds}

    def evaluate(self, detections: list[Detection], camera_id: str, fresh: bool, frame: np.ndarray | None = None) -> list[IntrusionEvent]:
        if not fresh:
            return []
        now, events, speeds, velocities = self._now(), [], {}, {}
        self._rapid_motion.prune(now)
        self._cleanup(now, set())
        current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame is not None else None
        people = [d for d in detections if d.class_name == "person"]
        for det in people:
            previous_motion = self._last.get(det.track_id)
            speed, velocity = self._update_motion(det, now)
            speeds[det.track_id], velocities[det.track_id] = speed, velocity
            x1, y1, x2, y2 = det.bbox
            ratio = (x2 - x1) / max(1, y2 - y1)
            if self.legacy_fall_enabled and ratio >= self.fall_ratio:
                self._fall_since.setdefault(det.track_id, now)
                if now - self._fall_since[det.track_id] >= self.fall_seconds and self._ready(("fall", det.track_id), now):
                    event = self._event("possible_fall", det, "high", 75, f"Possible fall: person track {det.track_id} has remained horizontal")
                    event.camera_id = camera_id
                    events.append(event)
            else:
                self._fall_since.pop(det.track_id, None)
            motion = self._rapid_motion.observe(det, now)
            person_height = float(motion["height"])
            perspective_threshold = max(120.0, person_height * self.running_body_heights_per_second)
            running_threshold = min(self.running_speed, perspective_threshold)
            running_speed = motion["speed"]
            reliable_runner = (min(det.confidence, motion["confidence"]) >= self.running_min_confidence
                               and min(y2-y1, person_height) >= self.running_min_height)
            if motion["ready"] and reliable_runner and motion["coherence"] >= .7 and running_speed >= running_threshold:
                state = self._rapid.setdefault(det.track_id, _RapidMovement(now))
                if state.origin is None:
                    state.origin = previous_motion.point if previous_motion else det.bottom_center
                state.distance += math.dist(previous_motion.point, det.bottom_center) if previous_motion else 0.0
                coherent = math.dist(state.origin, det.bottom_center) >= state.distance * 0.65
                state.observations += 1
                if (state.observations >= self.running_min_observations
                        and now - state.started_at >= self.running_min_seconds
                        and coherent
                        and self._ready(("running", det.track_id), now)):
                    event = self._event("rapid_running", det, "warning", 35, f"Person track {det.track_id} sustained rapid movement ({int(running_speed)} px/s)")
                    event.camera_id = camera_id
                    event.metadata = {"speed_px_s": round(running_speed, 1), "threshold_px_s": round(running_threshold, 1),
                                      "motion_window_seconds": round(motion["window_seconds"], 2), "motion_coherence": round(motion["coherence"], 2),
                                      "body_heights_per_second": round(running_speed / person_height, 2),
                                      "duration_seconds": round(now - state.started_at, 2)}
                    events.append(event)
            else:
                self._rapid.pop(det.track_id, None)
        for index, left in enumerate(people):
            for right in people[index + 1:]:
                event = self._evaluate_pair(left, right, people, velocities, speeds, now, self._previous_gray, current_gray, camera_id)
                if event:
                    event.camera_id = camera_id
                    events.append(event)
        self._cleanup(now, {det.track_id for det in people})
        # Keep a fixed-time visual baseline. Comparing adjacent frames made
        # agitation disappear as camera FPS increased (6 FPS tests vs 30 FPS UI).
        if current_gray is not None and now - self._previous_visual_at >= self.fight_visual_interval:
            self._previous_gray = current_gray
            self._previous_boxes = {person.track_id: person.bbox for person in people}
            self._previous_visual_at = now
        return events

    def reset(self):
        self._last.clear()
        self._fall_since.clear()
        self._fired.clear()
        self._pairs.clear()
        self._rapid.clear()
        self._rapid_motion.reset()
        self._previous_gray = None
        self._previous_boxes.clear()
        self._previous_visual_at = float("-inf")
