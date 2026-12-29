"""Selective pose enrichment using the compact Ultralytics YOLO26 pose model."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from ai.pipeline.detector import Detection


COCO_KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if not intersection:
        return 0.0
    area_a = max(1, a[2] - a[0]) * max(1, a[3] - a[1])
    area_b = max(1, b[2] - b[0]) * max(1, b[3] - b[1])
    return intersection / max(1.0, area_a + area_b - intersection)


class PoseEstimator:
    """Runs low-rate pose only when people are present and enriches ByteTrack state."""

    _model = None
    _model_path = None
    _lock = threading.Lock()

    def __init__(self, project_root: Path, config: dict | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", True))
        self.sample_seconds = max(0.2, float(config.get("sample_seconds", 0.5)))
        self.confidence = float(config.get("confidence", 0.35))
        self.keypoint_confidence = float(config.get("keypoint_confidence", 0.35))
        self.imgsz = int(config.get("imgsz", 512))
        self.model_path = str(project_root / config.get("model", "models/yolo26n-pose.pt"))
        self.device = str(config.get("device", "auto"))
        self._last_run = float("-inf")
        self.max_pose_age_seconds = max(self.sample_seconds, float(config.get("max_pose_age_seconds", 1.5)))
        self.status = "disabled"
        if self.enabled:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Pose model missing: {self.model_path}")
            with self._lock:
                if self.__class__._model is None or self.__class__._model_path != self.model_path:
                    self.__class__._model = YOLO(self.model_path)
                    self.__class__._model_path = self.model_path
            self.status = "ready (YOLO26n pose, selective 17-keypoint inference)"

    @staticmethod
    def _midpoint(points: np.ndarray, confidence: np.ndarray, a: int, b: int, threshold: float):
        if confidence[a] < threshold or confidence[b] < threshold:
            return None
        return (points[a] + points[b]) / 2.0

    def _summarize(self, points: np.ndarray, confidence: np.ndarray) -> dict:
        shoulders = self._midpoint(points, confidence, 5, 6, self.keypoint_confidence)
        hips = self._midpoint(points, confidence, 11, 12, self.keypoint_confidence)
        ankles = self._midpoint(points, confidence, 15, 16, self.keypoint_confidence)
        torso_angle = None
        if shoulders is not None and hips is not None:
            delta = shoulders - hips
            torso_angle = abs(math.degrees(math.atan2(float(delta[1]), float(delta[0]))))
            torso_angle = min(torso_angle, 180.0 - torso_angle)
        wrists_above_shoulders = False
        if shoulders is not None:
            visible_wrists = [points[index, 1] for index in (9, 10) if confidence[index] >= self.keypoint_confidence]
            wrists_above_shoulders = bool(visible_wrists and min(visible_wrists) < shoulders[1])
        knees_above_hips = False
        if hips is not None:
            visible_knees = [points[index, 1] for index in (13, 14) if confidence[index] >= self.keypoint_confidence]
            knees_above_hips = bool(visible_knees and min(visible_knees) < hips[1] + 8)
        visible = int(np.sum(confidence >= self.keypoint_confidence))
        return {
            "model": "yolo26n-pose.pt",
            "visible_keypoints": visible,
            "torso_angle_from_horizontal_deg": None if torso_angle is None else round(torso_angle, 1),
            "horizontal_torso": torso_angle is not None and torso_angle <= 35.0,
            "wrists_above_shoulders": wrists_above_shoulders,
            "knees_near_or_above_hips": knees_above_hips,
            "ankles_visible": ankles is not None,
            "keypoints": [
                {"name": name, "x": round(float(point[0]), 1), "y": round(float(point[1]), 1), "confidence": round(float(score), 3)}
                for name, point, score in zip(COCO_KEYPOINTS, points, confidence)
                if score >= self.keypoint_confidence
            ],
        }

    def process(self, frame: np.ndarray, detections: list[Detection], track_states: dict, fresh: bool) -> list[dict]:
        people = [item for item in detections if item.class_name == "person"]
        now = time.monotonic()
        for state in track_states.values():
            if now - state.metadata.get("pose_observed_at", float("-inf")) > self.max_pose_age_seconds:
                state.metadata.pop("pose", None)
        if not self.enabled or not fresh or not people or now - self._last_run < self.sample_seconds:
            return []
        self._last_run = now
        for person in people:
            state = track_states.get(person.track_id)
            if state is not None:
                state.metadata.pop("pose", None)
        device = None if self.device == "auto" else self.device
        with self._lock:
            results = self.__class__._model.predict(frame, classes=[0], conf=self.confidence, imgsz=self.imgsz,
                                                    device=device, verbose=False)
        overlays: list[dict] = []
        if not results or results[0].boxes is None or results[0].keypoints is None:
            return overlays
        boxes = results[0].boxes.xyxy.cpu().numpy()
        xy = results[0].keypoints.xy.cpu().numpy()
        conf = results[0].keypoints.conf
        scores = conf.cpu().numpy() if conf is not None else np.ones((len(xy), 17), dtype=np.float32)
        # One pose may belong to only one person, even when person boxes overlap.
        matches = sorted(((_iou(person.bbox, box), p, index)
                          for p, person in enumerate(people) for index, box in enumerate(boxes)), reverse=True)
        used_people, used_poses = set(), set()
        for overlap, person_index, index in matches:
            if overlap < 0.25 or person_index in used_people or index in used_poses:
                continue
            used_people.add(person_index)
            used_poses.add(index)
            detection = people[person_index]
            pose = self._summarize(xy[index], scores[index])
            pose["person_box_iou"] = round(overlap, 3)
            state = track_states.get(detection.track_id)
            if state is not None:
                state.metadata["pose"] = pose
                state.metadata["pose_observed_at"] = now
            overlays.append({"track_id": detection.track_id, "keypoints": pose["keypoints"]})
        return overlays

    def reset(self):
        self._last_run = float("-inf")
