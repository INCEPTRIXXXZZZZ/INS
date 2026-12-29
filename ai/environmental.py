"""Low-cost temporal environmental and camera-integrity analytics.

The fire/smoke rules are deliberately labelled experimental.  They combine
colour, foreground change, connected area and persistence, but are not a
replacement for a trained fire/smoke model or certified alarm sensor.
"""

from __future__ import annotations

import time
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from ultralytics import YOLO

from ai.zones.zone_manager import IntrusionEvent


def _event(camera_id: str, event_type: str, score: int, explanation: str, metadata: dict[str, Any]) -> IntrusionEvent:
    item = IntrusionEvent(
        str(uuid.uuid4()),
        event_type,
        datetime.now(timezone.utc).isoformat(),
        camera_id,
        -1,
        "environment",
        float(metadata.get("confidence", 0.0)),
        event_type,
        "warning",
        explanation,
        score=score,
    )
    item.metadata = metadata
    return item


class CameraIntegrityAnalyzer:
    """Detect persistent frozen, covered, defocused, or displaced views."""

    def __init__(self, config: dict | None = None, now_provider: Callable[[], float] | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", True))
        self.sample_seconds = float(config.get("sample_seconds", 0.5))
        self.freeze_seconds = float(config.get("freeze_seconds", 6.0))
        self.freeze_difference = float(config.get("freeze_mean_difference", 0.035))
        self.occlusion_seconds = float(config.get("occlusion_seconds", 2.5))
        self.dark_mean = float(config.get("dark_mean", 4.0))
        self.bright_mean = float(config.get("bright_mean", 251.0))
        self.uniform_std = float(config.get("uniform_std", 4.0))
        self.blur_seconds = float(config.get("blur_seconds", 4.0))
        self.blur_laplacian = float(config.get("blur_laplacian_variance", 6.0))
        self.scene_change_enabled = bool(config.get("scene_change_enabled", False))
        self.scene_change_seconds = float(config.get("scene_change_seconds", 1.0))
        self.scene_change_ratio = float(config.get("scene_change_ratio", 0.72))
        self.scene_change_delta = float(config.get("scene_change_pixel_delta", 45.0))
        self.cooldown_seconds = float(config.get("cooldown_seconds", 30.0))
        self._now = now_provider or time.monotonic
        self._last_sample = float("-inf")
        self._last_gray: np.ndarray | None = None
        self._baseline_gray: np.ndarray | None = None
        self._started: dict[str, float] = {}
        self._last_fired: dict[str, float] = {}

    def _persistent(self, name: str, active: bool, seconds: float, now: float) -> bool:
        if not active:
            self._started.pop(name, None)
            return False
        self._started.setdefault(name, now)
        if now - self._started[name] < seconds:
            return False
        if now - self._last_fired.get(name, float("-inf")) < self.cooldown_seconds:
            return False
        self._last_fired[name] = now
        return True

    def process(self, frame: np.ndarray, camera_id: str) -> list[IntrusionEvent]:
        if not self.enabled or frame is None or frame.size == 0:
            return []
        now = self._now()
        if now - self._last_sample < self.sample_seconds:
            return []
        if self._last_gray is not None and now - self._last_sample > max(2.0, self.sample_seconds * 4):
            self.reset()
        self._last_sample = now
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        width = min(320, gray.shape[1])
        height = max(1, round(gray.shape[0] * width / gray.shape[1]))
        small = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        if self._last_gray is not None and self._last_gray.shape != small.shape:
            self.reset()
            self._last_sample = now
        mean, std = float(np.mean(small)), float(np.std(small))
        laplacian = float(cv2.Laplacian(small, cv2.CV_64F).var())
        events: list[IntrusionEvent] = []

        covered = (mean <= self.dark_mean or mean >= self.bright_mean) and std <= self.uniform_std
        if self._persistent("camera_occluded", covered, self.occlusion_seconds, now):
            events.append(_event(
                camera_id,
                "camera_occluded",
                72,
                "Camera view stayed nearly uniform and fully dark/bright, consistent with obstruction or view loss",
                {
                    "rule_id": "camera_integrity_occlusion",
                    "cues": {"brightness_mean": round(mean, 2), "brightness_std": round(std, 2), "persistence_seconds": self.occlusion_seconds},
                    "human_verification_required": True,
                },
            ))

        # A uniform wall is not treated as blur; this rule requires a previously
        # detailed baseline so an intentionally simple scene does not self-alert.
        baseline_detail = float(cv2.Laplacian(self._baseline_gray, cv2.CV_64F).var()) if self._baseline_gray is not None else 0.0
        blurred = not covered and baseline_detail >= self.blur_laplacian * 5 and laplacian <= self.blur_laplacian
        if self._persistent("camera_blurred", blurred, self.blur_seconds, now):
            events.append(_event(
                camera_id,
                "camera_blurred",
                58,
                "Camera sharpness remained far below its established view baseline",
                {
                    "rule_id": "camera_integrity_blur",
                    "cues": {"laplacian_variance": round(laplacian, 2), "baseline_variance": round(baseline_detail, 2), "persistence_seconds": self.blur_seconds},
                    "human_verification_required": True,
                },
            ))

        if self._last_gray is not None:
            mean_difference = float(np.mean(cv2.absdiff(small, self._last_gray)))
            frozen = not covered and mean_difference <= self.freeze_difference
            if self._persistent("camera_frozen", frozen, self.freeze_seconds, now):
                events.append(_event(
                    camera_id,
                    "camera_frozen",
                    66,
                    "Successive decoded frames remained effectively identical beyond the freeze threshold",
                    {
                        "rule_id": "camera_integrity_freeze",
                        "cues": {"mean_frame_difference": round(mean_difference, 4), "persistence_seconds": self.freeze_seconds},
                        "human_verification_required": True,
                    },
                ))

            if self.scene_change_enabled and self._baseline_gray is not None:
                baseline_diff = cv2.absdiff(small, self._baseline_gray)
                changed_ratio = float(np.mean(baseline_diff >= self.scene_change_delta))
                view_changed = changed_ratio >= self.scene_change_ratio and not covered
                if self._persistent("camera_view_changed", view_changed, self.scene_change_seconds, now):
                    events.append(_event(
                        camera_id,
                        "camera_view_changed",
                        65,
                        "Most of the camera image changed from the established view; check for displacement or intentional repositioning",
                        {
                            "rule_id": "camera_integrity_view_change",
                            "cues": {"changed_frame_ratio": round(changed_ratio, 3), "pixel_delta": self.scene_change_delta},
                            "human_verification_required": True,
                        },
                    ))

        if self._baseline_gray is None:
            self._baseline_gray = small.copy()
        elif not covered and laplacian > self.blur_laplacian and "camera_view_changed" not in self._started:
            # Very slow adaptation tolerates daylight shifts without following a
            # sudden pan quickly enough to hide it.
            self._baseline_gray = cv2.addWeighted(self._baseline_gray, 0.995, small, 0.005, 0)
        self._last_gray = small
        return events

    def reset(self) -> None:
        self._last_sample = float("-inf")
        self._last_gray = None
        self._baseline_gray = None
        self._started.clear()
        self._last_fired.clear()


class FireSmokeHeuristic:
    """Experimental N-of-M visual fire/smoke cue detector.

    It is opt-in by default because colour-only methods can confuse sunsets,
    lights, steam, and dust with hazards.  The metadata makes that limitation
    explicit for every resulting alert.
    """

    def __init__(self, config: dict | None = None, now_provider: Callable[[], float] | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", False))
        self.sample_seconds = float(config.get("sample_seconds", 0.25))
        self.window = max(3, int(config.get("window_frames", 8)))
        self.required = max(2, int(config.get("required_frames", 5)))
        self.fire_area_ratio = float(config.get("fire_area_ratio", 0.003))
        self.smoke_area_ratio = float(config.get("smoke_area_ratio", 0.015))
        self.cooldown_seconds = float(config.get("cooldown_seconds", 30.0))
        self._now = now_provider or time.monotonic
        self._last_sample = float("-inf")
        self._last_fire_centroid: tuple[float, float] | None = None
        self._last_smoke_centroid: tuple[float, float] | None = None
        self._background: np.ndarray | None = None
        self._fire_votes: deque[bool] = deque(maxlen=self.window)
        self._smoke_votes: deque[bool] = deque(maxlen=self.window)
        self._last_fired: dict[str, float] = {}

    @staticmethod
    def _largest(mask: np.ndarray) -> tuple[float, tuple[float, float] | None]:
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return 0.0, None
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return float(stats[index, cv2.CC_STAT_AREA]), tuple(float(value) for value in centroids[index])

    def _ready(self, event_type: str, votes: deque[bool], now: float) -> bool:
        if len(votes) < self.window or sum(votes) < self.required:
            return False
        if now - self._last_fired.get(event_type, float("-inf")) < self.cooldown_seconds:
            return False
        self._last_fired[event_type] = now
        return True

    def process(self, frame: np.ndarray, camera_id: str) -> list[IntrusionEvent]:
        if not self.enabled or frame is None or frame.size == 0:
            return []
        now = self._now()
        if now - self._last_sample < self.sample_seconds:
            return []
        self._last_sample = now
        width = min(480, frame.shape[1])
        height = max(1, round(frame.shape[0] * width / frame.shape[1]))
        image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        pixels = float(width * height)

        fire_mask = (((hue <= 35) | (hue >= 170)) & (saturation >= 110) & (value >= 155)).astype(np.uint8) * 255
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fire_area, fire_centroid = self._largest(fire_mask)
        fire_ratio = fire_area / pixels
        fire_motion = 0.0 if fire_centroid is None or self._last_fire_centroid is None else float(np.linalg.norm(np.subtract(fire_centroid, self._last_fire_centroid)))
        fire_candidate = fire_ratio >= self.fire_area_ratio and (fire_motion >= 0.5 or not self._fire_votes)
        self._fire_votes.append(fire_candidate)
        if fire_centroid is not None:
            self._last_fire_centroid = fire_centroid

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self._background is None:
            self._background = gray.astype(np.float32)
        background_u8 = cv2.convertScaleAbs(self._background)
        difference = cv2.absdiff(gray, background_u8)
        smoke_mask = ((difference >= 12) & (saturation <= 55) & (value >= 45) & (value <= 235)).astype(np.uint8) * 255
        smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        smoke_area, smoke_centroid = self._largest(smoke_mask)
        smoke_ratio = smoke_area / pixels
        rising = False
        if smoke_centroid is not None and self._last_smoke_centroid is not None:
            rising = smoke_centroid[1] <= self._last_smoke_centroid[1] + 1.0
        smoke_candidate = smoke_ratio >= self.smoke_area_ratio and rising
        self._smoke_votes.append(smoke_candidate)
        if smoke_centroid is not None:
            self._last_smoke_centroid = smoke_centroid
        cv2.accumulateWeighted(gray, self._background, 0.01)

        events: list[IntrusionEvent] = []
        limitation = "Experimental visual heuristic; hot-coloured lights/sunsets or steam/dust may produce false alerts"
        if self._ready("possible_fire", self._fire_votes, now):
            events.append(_event(
                camera_id,
                "possible_fire",
                82,
                "Persistent flickering orange/red region matched the experimental visual fire cue; verify immediately",
                {
                    "rule_id": "experimental_visual_fire",
                    "confidence": round(min(0.9, 0.45 + fire_ratio * 8 + sum(self._fire_votes) / self.window * 0.3), 3),
                    "cues": {"area_ratio": round(fire_ratio, 4), "positive_frames": int(sum(self._fire_votes)), "window_frames": self.window, "centroid_motion_px": round(fire_motion, 2)},
                    "experimental": True,
                    "human_verification_required": True,
                    "claim_limit": limitation,
                },
            ))
        if self._ready("possible_smoke", self._smoke_votes, now):
            events.append(_event(
                camera_id,
                "possible_smoke",
                76,
                "Persistent low-saturation moving region matched the experimental visual smoke cue; verify promptly",
                {
                    "rule_id": "experimental_visual_smoke",
                    "confidence": round(min(0.85, 0.4 + smoke_ratio * 5 + sum(self._smoke_votes) / self.window * 0.25), 3),
                    "cues": {"area_ratio": round(smoke_ratio, 4), "positive_frames": int(sum(self._smoke_votes)), "window_frames": self.window, "upward_motion": rising},
                    "experimental": True,
                    "human_verification_required": True,
                    "claim_limit": limitation,
                },
            ))
        return events

    def reset(self) -> None:
        self._last_sample = float("-inf")
        self._last_fire_centroid = None
        self._last_smoke_centroid = None
        self._background = None
        self._fire_votes.clear()
        self._smoke_votes.clear()
        self._last_fired.clear()


class TrainedFireSmokeDetector:
    """Purpose-trained YOLO fire/smoke detector with N-of-M temporal confirmation."""

    _model = None
    _model_path = None
    _lock = threading.Lock()

    def __init__(self, project_root: Path, config: dict | None = None, now_provider: Callable[[], float] | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", True))
        self.model_path = str(project_root / config.get("model", "models/fire_smoke_yolov8.pt"))
        # Run inference at a permissive floor, then apply label-specific
        # thresholds. Small flames often score below large smoke plumes.
        self.confidence = float(config.get("inference_confidence", 0.05))
        self.fire_confidence = float(config.get("fire_confidence", 0.05))
        # Legacy demo settings labelled a 14% guess "strong" and bypassed
        # the longer confirmation path. Preserve weak candidates for the
        # early-warning path, but never let that setting bypass this floor.
        self.fire_strong_confidence = max(.30, float(config.get("fire_strong_confidence", .30)))
        # A small flame can remain well below the old single-frame 0.14 gate.
        # Permit an earlier alert when a lower-confidence, non-edge-clipped
        # detection persists, while retaining the strong-confidence fast path.
        self.fire_early_confidence = float(config.get("fire_early_confidence", 0.075))
        self.smoke_confidence = float(config.get("smoke_confidence", config.get("confidence", 0.42)))
        # This detector is a small YOLOv8n; 960 input materially improves
        # distant/partly overexposed flames on the supplied CCTV clips while
        # remaining cheaper than the primary person detector.
        self.imgsz = max(640, min(1280, int(config.get("imgsz", 960))))
        self.sample_seconds = max(0.15, float(config.get("sample_seconds", 0.25)))
        self.window = max(3, int(config.get("window_frames", 5)))
        self.required = max(2, min(self.window, int(config.get("required_frames", 3))))
        self.fire_required = max(2, min(self.window, int(config.get("fire_required_frames", 2))))
        self.fire_early_required = max(
            self.fire_required,
            min(self.window, int(config.get("fire_early_required_frames", 3))),
        )
        self.fire_edge_margin_ratio = max(0.0, min(0.1, float(config.get("fire_edge_margin_ratio", 0.01))))
        self.fire_max_center_shift_ratio = max(0.1, min(1.0, float(config.get("fire_max_center_shift_box_ratio", 0.45))))
        # A purpose-trained smoke confirmation is useful corroboration for a
        # weak flame proposal.  In that narrow case, allow one fewer weak-fire
        # vote while still requiring two spatially consistent frames.  This
        # improves early flame pickup without reopening orange-object alarms.
        self.fire_smoke_context_seconds = max(0.0, float(config.get("fire_smoke_context_seconds", 20.0)))
        self.smoke_required = max(2, min(self.window, int(config.get("smoke_required_frames", self.required))))
        self.tiled_fire_enabled = bool(config.get("small_fire_tiling", True))
        self.tile_interval_seconds = max(0.2, float(config.get("tile_interval_seconds", 0.4)))
        self.cooldown_seconds = float(config.get("cooldown_seconds", 30.0))
        self.device = str(config.get("device", "auto"))
        self._now = now_provider or time.monotonic
        self._last_sample = float("-inf")
        self._last_tile_sample = float("-inf")
        self._votes = {"fire": deque(maxlen=self.window), "smoke": deque(maxlen=self.window)}
        self._confidence_votes = {"fire": deque(maxlen=self.window), "smoke": deque(maxlen=self.window)}
        self._early_fire_votes: deque[bool] = deque(maxlen=self.window)
        self._strong_fire_votes: deque[bool] = deque(maxlen=self.window)
        self._last_fired: dict[str, float] = {}
        self.last_overlays: list[dict] = []
        self._regions: dict[str, list[dict]] = {"fire": [], "smoke": []}
        self.max_gap_seconds = max(1.0, float(config.get("max_gap_seconds", self.sample_seconds * self.window * 1.5)))
        self._frame_shape = None
        self.status = "disabled"
        if self.enabled:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Trained fire/smoke model missing: {self.model_path}")
            with self._lock:
                if self.__class__._model is None or self.__class__._model_path != self.model_path:
                    self.__class__._model = YOLO(self.model_path)
                    self.__class__._model_path = self.model_path
            self.status = "ready (trained YOLO fire/smoke + temporal confirmation)"

    @staticmethod
    def _collect_results(results, offsets, thresholds) -> dict:
        candidates = {"fire": [], "smoke": []}
        for result, (offset_x, offset_y) in zip(results or [], offsets):
            if result.boxes is None:
                continue
            for box in result.boxes:
                label = str(result.names[int(box.cls.item())]).lower()
                if label not in candidates:
                    continue
                confidence = float(box.conf.item())
                if confidence < thresholds[label]:
                    continue
                xyxy = [int(value) for value in box.xyxy[0].cpu().tolist()]
                xyxy = [xyxy[0] + offset_x, xyxy[1] + offset_y, xyxy[2] + offset_x, xyxy[3] + offset_y]
                candidates[label].append((confidence, xyxy))
        return candidates

    @staticmethod
    def _tiles(frame: np.ndarray):
        height, width = frame.shape[:2]
        overlap_x, overlap_y = max(8, width // 12), max(8, height // 12)
        mid_x, mid_y = width // 2, height // 2
        bounds = [
            (0, 0, min(width, mid_x + overlap_x), min(height, mid_y + overlap_y)),
            (max(0, mid_x - overlap_x), 0, width, min(height, mid_y + overlap_y)),
            (0, max(0, mid_y - overlap_y), min(width, mid_x + overlap_x), height),
            (max(0, mid_x - overlap_x), max(0, mid_y - overlap_y), width, height),
        ]
        return [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in bounds], [(x1, y1) for x1, y1, _, _ in bounds]

    def _early_fire_candidate(self, frame_shape, candidate) -> bool:
        confidence, (x1, y1, x2, y2) = candidate
        if confidence < self.fire_early_confidence or x2 <= x1 or y2 <= y1:
            return False
        height, width = frame_shape[:2]
        margin_x = width * self.fire_edge_margin_ratio
        margin_y = height * self.fire_edge_margin_ratio
        # Boxes clipped by an image boundary are common model artefacts in the
        # demo negatives, including an occasional high-confidence false box.
        return x1 > margin_x and y1 > margin_y and x2 < width - margin_x and y2 < height - margin_y

    @staticmethod
    def _fire_candidate_supported(frame, candidate) -> bool:
        """Reject weak wall/edge predictions before voting or drawing an alarm.

        Conservative visible-light corroboration, not a second fire detector.
        Low-score detections need warm flame pixels; stronger detections may
        also contain an overexposed white flame core. Infrared is unsupported.
        """
        confidence, (x1, y1, x2, y2) = candidate
        h, w = frame.shape[:2]
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if not crop.size or confidence < .05 or min(x2 - x1, y2 - y1) < 4:
            return False
        short_side = min(x2 - x1, y2 - y1)
        long_side = max(x2 - x1, y2 - y1)
        compactness = short_side / max(1, long_side)
        area_ratio = (x2 - x1) * (y2 - y1) / max(1, h * w)
        if confidence < .65 and compactness < .20:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        # Weak predictions on dull orange umbrellas/clothes need more than
        # colour alone. Require genuinely bright flame-coloured pixels.
        warm = float((((hue <= 35) | (hue >= 170)) & (saturation >= 85) & (value >= (200 if confidence < .25 else 150))).mean())
        white_core = float(((value >= 225) & (saturation <= 70)).mean())
        # Overexposed CCTV flames may have almost no saturation. Admit only a
        # compact, bounded bright region with a trained-model proposal; this
        # excludes the thin wall/light false box that motivated the old gate.
        white_flame = white_core >= .65 and compactness >= .35 and area_ratio <= .05
        return (confidence >= .65 or warm >= .12
                or (confidence >= .10 and white_core >= .50 and compactness >= .25)
                or (confidence >= .25 and white_core >= .12)
                or white_flame)

    @staticmethod
    def _overlap(a, b) -> float:
        intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
        return intersection / max(1, union)

    def _confirm_regions(self, label, candidates, shape, now):
        """One vote per sampled frame per region, with bounded age and memory."""
        regions = [region for region in self._regions[label] if now - region["seen"] <= self.max_gap_seconds]
        for region in regions:
            region["votes"].append((False, False, False))
        selected = []
        matched = set()
        confirmed = []
        for score, box in sorted(candidates, reverse=True, key=lambda item: item[0]):
            if box[2] <= box[0] or box[3] <= box[1] or any(self._overlap(box, other) > 0.5 for other in selected):
                continue
            selected.append(box)
            options = []
            for i, region in enumerate(regions):
                if i in matched:
                    continue
                overlap = self._overlap(box, region["box"])
                if label == "fire" and overlap >= 0.1:
                    previous = region["box"]
                    center_shift = float(np.linalg.norm((
                        (box[0]+box[2]-previous[0]-previous[2]) / 2,
                        (box[1]+box[3]-previous[1]-previous[3]) / 2,
                    )))
                    reference_size = max(box[2]-box[0],box[3]-box[1],previous[2]-previous[0],previous[3]-previous[1],1)
                    if center_shift / reference_size > self.fire_max_center_shift_ratio:
                        continue
                options.append((overlap,i))
            overlap, index = max(options, default=(0, -1))
            if overlap < 0.1:
                if len(regions) >= 24:
                    continue
                regions.append({"box": box, "seen": now, "votes": deque([(False, False, False)], maxlen=self.window)})
                index = len(regions) - 1
            matched.add(index)
            region = regions[index]
            early = label == "fire" and self._early_fire_candidate(shape, (score, box))
            strong = early and score >= self.fire_strong_confidence
            region["votes"][-1] = (True, early, strong)
            region.update(box=box, seen=now)
            positive = sum(vote[0] for vote in region["votes"])
            early_count = sum(vote[1] for vote in region["votes"])
            strong_count = sum(vote[2] for vote in region["votes"])
            if label == "fire":
                smoke_context = now - getattr(self, "_last_fired", {}).get("smoke", float("-inf")) <= getattr(self, "fire_smoke_context_seconds", 20.0)
                contextual_required = max(self.fire_required, self.fire_early_required - (1 if smoke_context else 0))
                ready = positive >= self.fire_required and (strong_count >= self.fire_required or early_count >= contextual_required)
                mode = ("strong_confidence" if strong_count >= self.fire_required else
                        "smoke_correlated_early_warning" if smoke_context and early_count >= contextual_required else
                        "persistent_early_warning")
            else:
                ready = positive >= self.smoke_required
                mode = "temporal_persistence"
            if ready:
                confirmed.append((score, box, positive, early_count, mode))
        self._regions[label] = regions
        return confirmed

    def process(self, frame: np.ndarray, camera_id: str) -> list[IntrusionEvent]:
        if not self.enabled or frame is None or frame.size == 0:
            return []
        now = self._now()
        if now - self._last_sample < self.sample_seconds:
            return []
        if now - self._last_sample > self.max_gap_seconds or self._frame_shape != frame.shape:
            self._regions = {"fire": [], "smoke": []}
        self._frame_shape = frame.shape
        self._last_sample = now
        device = None if self.device == "auto" else self.device
        thresholds = {"fire": self.fire_confidence, "smoke": self.smoke_confidence}
        with self._lock:
            results = self.__class__._model.predict(frame, conf=self.confidence, imgsz=self.imgsz,
                                                    device=device, verbose=False)
        candidates = self._collect_results(results, [(0, 0)], thresholds)
        candidates["fire"] = [item for item in candidates["fire"] if self._fire_candidate_supported(frame, item)]
        # Give a newly supported tiled region its next confirmation sample
        # promptly. Otherwise the tile interval can skip a brief small flame
        # precisely between two full-frame misses. Stop the burst on a miss
        # or after enough votes; do not run every tile indefinitely.
        confirmation_burst = any(region["votes"] and region["votes"][-1][0]
                                 and sum(vote[0] for vote in region["votes"]) < self.fire_early_required
                                 for region in self._regions["fire"])
        if self.tiled_fire_enabled and not any(self._early_fire_candidate(frame.shape, item) for item in candidates["fire"]) and (confirmation_burst or now - self._last_tile_sample >= self.tile_interval_seconds):
            tiles, offsets = self._tiles(frame)
            with self._lock:
                tile_results = self.__class__._model.predict(tiles, conf=self.confidence, imgsz=512,
                                                              device=device, verbose=False)
            tiled = self._collect_results(tile_results, offsets, thresholds)
            candidates["fire"].extend(item for item in tiled["fire"] if self._fire_candidate_supported(frame, item))
            self._last_tile_sample = now
        self.last_overlays = []
        self._early_fire_votes.append(any(
            self._early_fire_candidate(frame.shape, candidate) for candidate in candidates["fire"]
        ))
        self._strong_fire_votes.append(any(
            candidate[0] >= self.fire_strong_confidence and self._early_fire_candidate(frame.shape, candidate)
            for candidate in candidates["fire"]
        ))
        events = []
        for label in ("fire", "smoke"):
            confirmed_regions = self._confirm_regions(label, candidates[label], frame.shape, now)
            # Only confirmed, currently visible regions are operator overlays.
            # Previously even a single 5% model guess was drawn as FIRE.
            self.last_overlays.extend({"label": label, "confidence": round(item[0], 3), "bbox": item[1], "confirmed": True}
                                      for item in confirmed_regions)
            self._votes[label].append(bool(candidates[label]))
            self._confidence_votes[label].append(max((score for score, _ in candidates[label]), default=0.0))
            if not confirmed_regions:
                continue
            if now - self._last_fired.get(label, float("-inf")) < self.cooldown_seconds:
                continue
            self._last_fired[label] = now
            strongest = max(confirmed_regions, key=lambda item: item[0])
            confirmation_mode = strongest[4]
            event_type = f"{label}_detected"
            explanation = f"Purpose-trained visual model detected {label} in the same region in {strongest[2]}/{self.window} sampled frames; verify and follow site emergency procedure"
            events.append(_event(camera_id, event_type, 91 if label == "fire" else 84, explanation, {
                "rule_id": f"trained_visual_{label}",
                "confidence": round(strongest[0], 3),
                "trained_model_confirmed": True,
                "model": Path(self.model_path).name,
                "detections": [{"confidence": round(item[0], 3), "bbox": item[1]} for item in confirmed_regions],
                "confirmation_mode": confirmation_mode,
                "cues": {"positive_frames": strongest[2], "window_frames": self.window,
                         "spatially_consistent": True, "early_quality_frames": strongest[3] if label == "fire" else None},
                "human_verification_required": True,
                "claim_limit": "Visual detector output; use certified fire alarms as the life-safety authority",
            }))
        return events

    def reset(self) -> None:
        self._last_sample = float("-inf")
        self._last_tile_sample = float("-inf")
        self._regions = {"fire": [], "smoke": []}
        self._frame_shape = None
        self.last_overlays = []
        for votes in self._votes.values():
            votes.clear()
        for confidence_votes in self._confidence_votes.values():
            confidence_votes.clear()
        self._early_fire_votes.clear()
        self._strong_fire_votes.clear()
        self._last_fired.clear()
