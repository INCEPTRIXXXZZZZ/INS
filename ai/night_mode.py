"""Lightweight, optional preprocessing for dark RGB/IR CCTV frames.

This module does not replace the detector and does not claim thermal-camera
capability.  It only chooses a conservative OpenCV enhancement when image
quality measurements indicate that the result is preferable to the input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class LowLightResult:
    frame: np.ndarray
    applied: bool
    brightness_before: float
    brightness_after: float
    contrast_before: float
    contrast_after: float
    method: str


class LowLightProcessor:
    """Detect and conservatively enhance low-light frames.

    CLAHE is the default because it improves local contrast without globally
    washing out a typical CCTV scene.  Gamma correction and percentile-based
    brightness normalization are available for controlled testing.
    """

    VALID_METHODS = {"clahe", "gamma", "normalize", "zero_dce"}

    def __init__(self, config: dict[str, Any] | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", False))
        self.brightness_threshold = float(config.get("brightness_threshold", 55))
        self.method = str(config.get("method", "clahe")).lower()
        self.clip_limit = float(config.get("clip_limit", 2.0))
        self.tile_grid_size = max(2, int(config.get("tile_grid_size", 8)))
        self.target_brightness = float(config.get("target_brightness", 110))
        self.min_contrast_ratio = float(config.get("min_contrast_ratio", 0.85))
        self.status = "ready" if self.enabled else "disabled"
        if self.method not in self.VALID_METHODS:
            self.method = "clahe"
            self.status = "ready (invalid method replaced with clahe)" if self.enabled else "disabled"
        self._clahe_operator = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.tile_grid_size, self.tile_grid_size))

    @staticmethod
    def _gray(frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        if width > 320:
            frame = cv2.resize(frame, (320, max(1, round(height * 320 / width))), interpolation=cv2.INTER_AREA)
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def brightness_score(self, frame: np.ndarray) -> float:
        """Median luminance, resistant to small headlights or bright lamps."""
        return float(np.median(self._gray(frame)))

    def contrast_score(self, frame: np.ndarray) -> float:
        """Robust luminance spread (P90-P10), not a detector-confidence proxy."""
        gray = self._gray(frame)
        return float(np.percentile(gray, 90) - np.percentile(gray, 10))

    def is_low_light(self, frame: np.ndarray) -> bool:
        return self.enabled and self.brightness_score(frame) < self.brightness_threshold

    def _clahe(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        return cv2.cvtColor(cv2.merge((self._clahe_operator.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)

    def _gamma(self, frame: np.ndarray, brightness: float) -> np.ndarray:
        # An exponent below one brightens dark pixels; bounds avoid noisy blow-up.
        source = max(1.0, min(254.0, brightness))
        target = max(source + 1.0, min(220.0, self.target_brightness))
        gamma = float(np.clip(np.log(target / 255.0) / np.log(source / 255.0), 0.40, 1.0))
        table = np.array([((index / 255.0) ** gamma) * 255 for index in range(256)], dtype=np.uint8)
        return cv2.LUT(frame, table)

    @staticmethod
    def _normalize(frame: np.ndarray) -> np.ndarray:
        low, high = np.percentile(frame, (2, 98))
        if high <= low:
            return frame.copy()
        scaled = (frame.astype(np.float32) - low) * (235.0 / (high - low)) + 10.0
        return np.clip(scaled, 0, 255).astype(np.uint8)

    def enhance(self, frame: np.ndarray) -> LowLightResult:
        """Return input unchanged unless a candidate improves image metrics.

        This guard cannot prove detector accuracy without a second YOLO pass;
        it prevents obviously poorer preprocessing by requiring more usable
        luminance and no material local-contrast collapse.
        """
        # Disabled is the normal daylight/default path: no color conversion,
        # percentile calculation, allocation, or measurable inference overhead.
        if not self.enabled:
            return LowLightResult(frame, False, 0.0, 0.0, 0.0, 0.0, "disabled")
        before_brightness = self.brightness_score(frame)
        before_contrast = self.contrast_score(frame)
        if before_brightness >= self.brightness_threshold:
            return LowLightResult(frame, False, before_brightness, before_brightness,
                                  before_contrast, before_contrast, "none")
        if self.method == "gamma":
            candidate = self._gamma(frame, before_brightness)
        elif self.method == "normalize":
            candidate = self._normalize(frame)
        elif self.method == "zero_dce":
            try:
                from ai.plugins import plugin_hub

                if plugin_hub.night_enhance and plugin_hub.night_enhance.is_available():
                    candidate = plugin_hub.night_enhance.enhance(frame)
                else:
                    candidate = self._clahe(frame)
            except Exception:
                candidate = self._clahe(frame)
        else:
            candidate = self._clahe(frame)
        after_brightness = self.brightness_score(candidate)
        after_contrast = self.contrast_score(candidate)
        improves_light = after_brightness > before_brightness + 2.0
        retains_detail = after_contrast >= before_contrast * self.min_contrast_ratio
        if not (improves_light and retains_detail):
            return LowLightResult(frame, False, before_brightness, before_brightness,
                                  before_contrast, before_contrast, "rejected")
        return LowLightResult(candidate, True, before_brightness, after_brightness,
                              before_contrast, after_contrast, self.method)
