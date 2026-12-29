"""Temporal correction for portable objects confused with COCO animals."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from ai.pipeline.detector import Detection


@dataclass
class _Candidate:
    last_point: tuple[int, int]
    last_seen: float
    carried_observations: int = 0
    stationary_observations: int = 0
    bag_votes: int = 0


class PortableObjectSemanticCorrector:
    """Conservatively reclassify bag-shaped animal detections over time."""

    def __init__(self, stale_seconds: float = 5.0, now_provider=None):
        self.stale_seconds = stale_seconds
        self._now = now_provider or time.monotonic
        self._states: dict[int, _Candidate] = {}

    @staticmethod
    def _appearance(frame: np.ndarray, detection: Detection) -> dict:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = detection.bbox
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return {"dark_ratio": 0.0, "low_saturation_ratio": 0.0, "aspect_ratio": 0.0, "area_ratio": 1.0}
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        box_width, box_height = max(1, x2 - x1), max(1, y2 - y1)
        return {
            "dark_ratio": float(np.mean(gray <= 62)),
            "low_saturation_ratio": float(np.mean(hsv[:, :, 1] <= 75)),
            "aspect_ratio": box_height / box_width,
            "area_ratio": (box_width * box_height) / max(1.0, width * height),
        }

    @staticmethod
    def _near_person(detection: Detection, people: list[Detection]) -> bool:
        cx = (detection.bbox[0] + detection.bbox[2]) / 2.0
        cy = (detection.bbox[1] + detection.bbox[3]) / 2.0
        for person in people:
            x1, y1, x2, y2 = person.bbox
            person_height = max(1.0, y2 - y1)
            expanded = (x1 - person_height * 0.25, y1, x2 + person_height * 0.25, y2 + person_height * 0.15)
            if expanded[0] <= cx <= expanded[2] and expanded[1] <= cy <= expanded[3]:
                return True
            if math.dist(detection.bottom_center, person.bottom_center) <= person_height * 0.65:
                return True
        return False

    def process(self, frame: np.ndarray, detections: list[Detection], fresh: bool) -> list[Detection]:
        if not fresh:
            return detections
        now = self._now()
        people = [item for item in detections if item.class_name == "person"]
        active: set[int] = set()
        for detection in detections:
            if detection.class_name != "animal":
                continue
            active.add(detection.track_id)
            state = self._states.get(detection.track_id)
            if state is None or now - state.last_seen > self.stale_seconds:
                state = _Candidate(detection.bottom_center, now)
                self._states[detection.track_id] = state
            elapsed = max(0.02, now - state.last_seen)
            speed = math.dist(state.last_point, detection.bottom_center) / elapsed
            cues = self._appearance(frame, detection)
            bag_shape = 1.12 <= cues["aspect_ratio"] <= 4.2 and cues["area_ratio"] <= 0.075
            # A dog beside its handler is not evidence of a carried bag.
            if bag_shape and cues["dark_ratio"] >= 0.42 and self._near_person(detection, people):
                state.carried_observations += 1
            else:
                state.carried_observations = max(0, state.carried_observations - 1)
            if speed <= 45.0:
                state.stationary_observations += 1
            else:
                state.stationary_observations = 0

            score = sum((
                cues["dark_ratio"] >= 0.42,
                cues["low_saturation_ratio"] >= 0.55,
                1.12 <= cues["aspect_ratio"] <= 4.2,
                cues["area_ratio"] <= 0.075,
                state.stationary_observations >= 3,
            )) + 2 * int(state.carried_observations >= 2)
            state.bag_votes = state.bag_votes + 1 if bag_shape and score >= 4 else max(0, state.bag_votes - 1)
            corrected = bag_shape and (state.carried_observations >= 2 or state.bag_votes >= 2)
            if corrected:
                detection.semantic_correction = {
                    "from": "animal", "to": "portable_object",
                    "raw_class_id": detection.raw_class_id, "raw_class_name": detection.raw_class_name,
                    "reason": "dark upright object with carry/stationary temporal context",
                    "score": score, "cues": {key: round(value, 3) for key, value in cues.items()},
                }
                detection.class_name = "portable_object"
            elif bag_shape and (score >= 4 or (
                score >= 3 and cues["dark_ratio"] >= 0.42
                and 1.12 <= cues["aspect_ratio"] <= 4.2
                and cues["area_ratio"] <= 0.075
            )):
                # Suppress a one-frame animal alert while the temporal vote is
                # pending. The next fresh observation either confirms a bag or
                # restores the detector's original animal class.
                detection.semantic_correction = {
                    "from": "animal", "to": "portable_object_candidate",
                    "raw_class_id": detection.raw_class_id, "raw_class_name": detection.raw_class_name,
                    "reason": "awaiting second temporal portable-object vote", "score": score,
                }
                detection.class_name = "portable_object_candidate"
            state.last_point, state.last_seen = detection.bottom_center, now

        for track_id, state in list(self._states.items()):
            if track_id not in active and now - state.last_seen > self.stale_seconds:
                self._states.pop(track_id, None)
        return detections

    def reset(self) -> None:
        self._states.clear()
