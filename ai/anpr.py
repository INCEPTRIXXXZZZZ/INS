"""Offline, track-aware ANPR using plate crops and temporal voting."""

from __future__ import annotations

import re
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ai.pipeline.detector import Detection


NORMAL = "NORMAL"
WATCHLIST = "WATCHLIST"
UNKNOWN = "UNKNOWN"
UNREADABLE = "UNREADABLE"
PLATE_STATUSES = {NORMAL, WATCHLIST, UNKNOWN, UNREADABLE}


def draw_plate_overlays(frame: np.ndarray, overlays: list[dict]) -> None:
    colors = {NORMAL: (0, 190, 0), WATCHLIST: (0, 0, 255), UNKNOWN: (0, 180, 255), UNREADABLE: (100, 100, 255)}
    for overlay in overlays:
        x1, y1, x2, y2 = overlay["bbox"]
        status = overlay.get("status", UNKNOWN)
        color = colors.get(status, (0, 180, 255))
        label = overlay.get("plate") or f"PLATE {status}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)


def normalize_plate(text: str | None) -> str:
    """Conservatively normalize OCR output without guessing substitutions."""
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def valid_plate(text: str) -> bool:
    """Basic format guard; regional patterns remain configurable policy."""
    if not 6 <= len(text) <= 12:
        return False
    letters = sum(character.isalpha() for character in text)
    digits = sum(character.isdigit() for character in text)
    return letters >= 2 and digits >= 2 and len(set(text)) >= 3


@dataclass
class PlateCandidate:
    crop: np.ndarray
    bbox: tuple[int, int, int, int]
    detector_score: float


@dataclass
class PlateReading:
    plate: str
    confidence: float
    bbox: tuple[int, int, int, int] | None = None


@dataclass
class PlateTrackResult:
    track_id: int
    status: str
    plate: str | None
    ocr_confidence: float
    vote_confidence: float
    vehicle_type: str
    plate_bbox: tuple[int, int, int, int] | None
    attempts: int
    observations: int
    finalized: bool
    cached: bool = False
    reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "status": self.status,
            "plate": self.plate,
            "ocr_confidence": round(self.ocr_confidence, 4),
            "vote_confidence": round(self.vote_confidence, 4),
            "vehicle_type": self.vehicle_type,
            "plate_bbox": list(self.plate_bbox) if self.plate_bbox else None,
            "attempts": self.attempts,
            "observations": self.observations,
            "finalized": self.finalized,
            "cached": self.cached,
            "reason": self.reason,
        }


class ContourPlateDetector:
    """Existing lower-vehicle proposal upgraded to explicit scored crops."""

    def __init__(self, max_candidates: int = 4, min_width: int = 36, min_height: int = 10):
        self.max_candidates = max(1, int(max_candidates))
        self.min_width = max(8, int(min_width))
        self.min_height = max(4, int(min_height))

    def detect(self, vehicle_crop: np.ndarray) -> list[PlateCandidate]:
        if vehicle_crop is None or vehicle_crop.size == 0:
            return []
        height, width = vehicle_crop.shape[:2]
        if width < self.min_width or height < self.min_height:
            return []

        roi_offset = int(height * 0.30)
        roi = vehicle_crop[roi_offset:height]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        filtered = cv2.bilateralFilter(clahe, 7, 45, 45)
        gradient = cv2.Sobel(filtered, cv2.CV_32F, 1, 0, ksize=3)
        gradient = cv2.convertScaleAbs(gradient)
        _, binary = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        # Edge morphology sometimes splits each glyph into a separate region.
        # Add light plate-panel contours, still restricted to the vehicle ROI
        # and the same geometry filters. Blank panels are rejected by OCR.
        _, panels = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        panels = cv2.morphologyEx(panels, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
        panel_contours, _ = cv2.findContours(panels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        edge_count = len(contours)
        contours = list(contours) + list(panel_contours)

        candidates = []
        vehicle_area = max(1, width * height)
        for contour_index, contour in enumerate(contours):
            x, y, candidate_width, candidate_height = cv2.boundingRect(contour)
            if candidate_width < self.min_width or candidate_height < self.min_height:
                continue
            ratio = candidate_width / max(1, candidate_height)
            area_ratio = candidate_width * candidate_height / vehicle_area
            if not 2.0 <= ratio <= 7.0 or not 0.004 <= area_ratio <= 0.25:
                continue
            contour_area = cv2.contourArea(contour)
            rectangularity = min(1.0, contour_area / max(1, candidate_width * candidate_height))
            region = binary[y:y + candidate_height, x:x + candidate_width]
            edge_density = float(np.count_nonzero(region) / max(1, region.size))
            ratio_score = max(0.0, 1.0 - abs(ratio - 4.2) / 4.2)
            score = 0.45 * ratio_score + 0.30 * rectangularity + 0.25 * min(1.0, edge_density * 2)

            pad_x, pad_y = max(2, candidate_width // 20), max(2, candidate_height // 8)
            if contour_index >= edge_count:
                # A panel contour already encloses the full plate. Expanding
                # it adds dark bumper edges that OCR mistakes for characters.
                pad_x = pad_y = -1
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(width, x + candidate_width + pad_x), min(roi.shape[0], y + candidate_height + pad_y)
            crop = roi[y1:y2, x1:x2]
            if crop.size:
                candidates.append(PlateCandidate(crop, (x1, y1 + roi_offset, x2, y2 + roi_offset), score))
        return sorted(candidates, key=lambda item: item.detector_score, reverse=True)[:self.max_candidates]


class OCRBackend(Protocol):
    name: str

    def recognize(self, image: np.ndarray) -> list[tuple[str, float]]: ...


class EasyOCRBackend:
    """Recognition-only EasyOCR backend; no full-scene text detector is loaded."""

    name = "easyocr_english_g2"

    def __init__(self, model_directory: Path, use_gpu: bool = False):
        try:
            import easyocr
        except ModuleNotFoundError:
            # Demo fallback for machines where the user site-packages directory
            # is locked. The vendored wheel remains fully offline at runtime.
            vendor = Path(__file__).resolve().parents[1] / "vendor"
            if str(vendor) not in sys.path:
                sys.path.insert(0, str(vendor))
            import easyocr

        user_network = model_directory / "user_network"
        model_directory.mkdir(parents=True, exist_ok=True)
        user_network.mkdir(parents=True, exist_ok=True)
        self.reader = easyocr.Reader(
            ["en"], gpu=bool(use_gpu), model_storage_directory=str(model_directory),
            user_network_directory=str(user_network), download_enabled=False,
            detector=False, recognizer=True, verbose=False,
        )

    def recognize(self, image: np.ndarray) -> list[tuple[str, float]]:
        if image is None or image.size == 0:
            return []
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        results = self.reader.recognize(
            gray, horizontal_list=[[0, width, 0, height]], free_list=[],
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1,
            paragraph=False, batch_size=1, workers=0,
        )
        readings = []
        for item in results:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                readings.append((str(item[1]), float(item[2])))
        return readings


class PlateReader:
    """Detect plate candidates, preprocess crops, and return one frame reading."""

    def __init__(self, detector: ContourPlateDetector, ocr: OCRBackend, min_ocr_confidence: float = 0.45):
        self.detector = detector
        self.ocr = ocr
        self.min_ocr_confidence = float(min_ocr_confidence)

    @staticmethod
    def preprocess(crop: np.ndarray) -> list[np.ndarray]:
        if crop is None or crop.size == 0:
            return []
        height, width = crop.shape[:2]
        scale = 72 / max(1, height)
        resized = cv2.resize(crop, (max(1, int(width * scale)), 72), interpolation=cv2.INTER_CUBIC)
        original_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(original_gray)
        denoised = cv2.bilateralFilter(gray, 5, 35, 35)
        thresholded = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 7
        )
        return [original_gray, denoised, thresholded]

    def read(self, vehicle_crop: np.ndarray) -> PlateReading | None:
        best = None
        for candidate in self.detector.detect(vehicle_crop):
            # Keep a high-confidence native-pixel read. Resizing/thresholding
            # can alter glyphs (notably D/0) while making OCR more confident.
            native = [PlateReading(normalize_plate(text), float(score), candidate.bbox)
                      for text, score in self.ocr.recognize(candidate.crop)
                      if score >= max(.85, self.min_ocr_confidence) and valid_plate(normalize_plate(text))]
            if native:
                reading = max(native, key=lambda item: item.confidence)
                if best is None or reading.confidence > best.confidence:
                    best = reading
                continue
            for processed in self.preprocess(candidate.crop):
                for raw_text, confidence in self.ocr.recognize(processed):
                    plate = normalize_plate(raw_text)
                    if confidence < self.min_ocr_confidence or not valid_plate(plate):
                        continue
                    reading = PlateReading(plate, float(confidence), candidate.bbox)
                    if best is None or reading.confidence > best.confidence:
                        best = reading
        return best


@dataclass
class _TrackVoteState:
    readings: deque[PlateReading]
    attempts: int
    next_sample: float
    last_seen: float
    result: PlateTrackResult


class OfflineANPRService:
    """Selectively samples each vehicle track and finalizes by temporal vote."""

    def __init__(self, project_root: Path, database, enabled: bool = False,
                 config: dict | None = None, reader: PlateReader | None = None,
                 clock=time.monotonic):
        config = config or {}
        self.database = database
        self.enabled = bool(enabled)
        self.clock = clock
        self.sample_interval = float(config.get("sample_interval_seconds", 0.75))
        self.max_attempts = max(1, int(config.get("max_attempts", 8)))
        self.min_votes = max(2, int(config.get("min_votes", 2)))
        self.max_attempts = max(self.max_attempts, self.min_votes)
        self.vote_window = max(self.min_votes, int(config.get("vote_window", 6)))
        self.vote_ratio = min(1.0, max(0.0, float(config.get("vote_ratio", 0.55))))
        self.track_ttl = float(config.get("track_cache_ttl_seconds", 45.0))
        self.reader = None
        self.status = "disabled"
        self.model_initializations = 0
        self._tracks: dict[int, _TrackVoteState] = {}

        if not self.enabled:
            return
        try:
            if reader is None:
                backend = EasyOCRBackend(
                    project_root / config.get("model_directory", "models/easyocr"),
                    use_gpu=bool(config.get("use_gpu", False)),
                )
                reader = PlateReader(
                    ContourPlateDetector(
                        max_candidates=int(config.get("max_plate_candidates", 4)),
                        min_width=int(config.get("min_plate_width", 36)),
                        min_height=int(config.get("min_plate_height", 10)),
                    ), backend, min_ocr_confidence=float(config.get("min_ocr_confidence", 0.45)),
                )
            self.reader = reader
            self.model_initializations = 1
            self.status = "ready"
        except Exception as error:
            self.enabled = False
            self.status = f"initialization error: {error}"

    @staticmethod
    def _vehicle_type(detection: Detection) -> str:
        return detection.vehicle_type or "vehicle"

    @staticmethod
    def _vehicle_crop(frame: np.ndarray, detection: Detection):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = detection.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        return frame[y1:y2, x1:x2], (x1, y1)

    def _intermediate(self, detection: Detection, reason: str) -> PlateTrackResult:
        return PlateTrackResult(
            detection.track_id, UNKNOWN, None, 0.0, 0.0,
            self._vehicle_type(detection), None, 0, 0, False, reason=reason,
        )

    def _vote(self, state: _TrackVoteState, detection: Detection) -> PlateTrackResult | None:
        if not state.readings:
            return None
        counts = Counter(reading.plate for reading in state.readings)
        weights = defaultdict(float)
        confidences = defaultdict(list)
        boxes = {}
        for reading in state.readings:
            weights[reading.plate] += reading.confidence
            confidences[reading.plate].append(reading.confidence)
            boxes[reading.plate] = reading.bbox
        plate = max(weights, key=weights.get)
        total_weight = sum(weights.values())
        vote_confidence = weights[plate] / max(1e-8, total_weight)
        if counts[plate] < self.min_votes or vote_confidence < self.vote_ratio:
            return None
        ocr_confidence = float(sum(confidences[plate]) / len(confidences[plate]))
        status = WATCHLIST if self.database.get_watchlist_plate(plate) else NORMAL
        return PlateTrackResult(
            detection.track_id, status, plate, ocr_confidence, vote_confidence,
            self._vehicle_type(detection), boxes.get(plate), state.attempts,
            len(state.readings), True,
        )

    def recognize_track(self, frame: np.ndarray, detection: Detection) -> PlateTrackResult:
        if not self.enabled or self.reader is None:
            return self._intermediate(detection, "ANPR module disabled")
        now = self.clock()
        state = self._tracks.get(detection.track_id)
        if state and now - state.last_seen > self.track_ttl:
            self._tracks.pop(detection.track_id, None)
            state = None
        if state is None:
            result = self._intermediate(detection, "Awaiting temporal plate samples")
            state = _TrackVoteState(deque(maxlen=self.vote_window), 0, 0.0, now, result)
            self._tracks[detection.track_id] = state
        state.last_seen = now
        if state.result.finalized and state.result.plate and now >= state.next_sample:
            status = WATCHLIST if self.database.get_watchlist_plate(state.result.plate) else NORMAL
            changed = status != state.result.status
            state.result = replace(state.result, status=status)
            state.next_sample = now + max(1.0, self.sample_interval)
            return replace(state.result, cached=not changed)
        if state.result.finalized and not state.result.plate and now >= state.next_sample + 5.0:
            # A plate may become readable as the vehicle approaches the camera.
            state.attempts = 0
            state.readings.clear()
            state.result = self._intermediate(detection, "Retrying previously unreadable plate")
        if state.result.finalized or now < state.next_sample:
            return replace(state.result, cached=True)

        vehicle_crop, offset = self._vehicle_crop(frame, detection)
        reading = self.reader.read(vehicle_crop)
        state.attempts += 1
        state.next_sample = now + self.sample_interval
        if reading:
            if reading.bbox:
                x1, y1, x2, y2 = reading.bbox
                reading = replace(reading, bbox=(x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]))
            state.readings.append(reading)

        voted = self._vote(state, detection)
        if voted:
            state.result = voted
        elif state.attempts >= self.max_attempts:
            state.result = PlateTrackResult(
                detection.track_id, UNKNOWN if state.readings else UNREADABLE,
                None, 0.0, 0.0, self._vehicle_type(detection), None,
                state.attempts, len(state.readings), True,
                reason="Temporal vote did not stabilize" if state.readings else "No readable plate after selected samples",
            )
        else:
            top = Counter(item.plate for item in state.readings).most_common(1)
            state.result = PlateTrackResult(
                detection.track_id, UNKNOWN, None, 0.0, 0.0,
                self._vehicle_type(detection), reading.bbox if reading else None,
                state.attempts, len(state.readings), False,
                reason=f"Collecting temporal votes ({top[0][1] if top else 0}/{self.min_votes})",
            )
        self._prune(now)
        return state.result

    def _prune(self, now: float) -> None:
        stale = [track_id for track_id, state in self._tracks.items() if now - state.last_seen > self.track_ttl]
        for track_id in stale:
            self._tracks.pop(track_id, None)

    def clear_track_cache(self) -> None:
        self._tracks.clear()


# Backward-compatible name for imports outside the active coordinator.
ANPR = OfflineANPRService
