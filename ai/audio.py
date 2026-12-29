"""Optional PCM audio anomaly analysis.

PCM is supplied by the separate FFmpeg reader for supported file/RTSP sources.
This gate detects impulses, not their cause; optional YAMNet classification in
audio_stream supplies explicitly qualified sound-class cues.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import numpy as np

from ai.zones.zone_manager import IntrusionEvent


@dataclass(frozen=True)
class AudioAnomaly:
    rms: float
    peak: float
    crest_factor: float
    spectral_centroid_hz: float
    baseline_rms: float


class AudioAnomalyDetector:
    """Detect unusually loud impulsive sounds relative to a local baseline."""

    def __init__(
        self,
        config: dict | None = None,
        now_provider: Callable[[], float] | None = None,
    ):
        config = config or {}
        self.absolute_peak = float(config.get("absolute_peak", 0.65))
        self.rms_multiplier = float(config.get("rms_multiplier", 3.0))
        self.crest_threshold = float(config.get("crest_factor", 4.0))
        self.cooldown_seconds = float(config.get("cooldown_seconds", 8.0))
        self.baseline_alpha = float(config.get("baseline_alpha", 0.03))
        self.baseline_floor = float(config.get("baseline_floor", 0.005))
        self.relative_peak_floor = max(.02, float(config.get("relative_peak_floor", .08)))
        self.local_contrast = max(3., float(config.get("local_contrast_multiplier", 4.)))
        self._now = now_provider or time.monotonic
        self._baseline_rms = self.baseline_floor
        self._last_fired = float("-inf")

    def process(self, samples: np.ndarray, sample_rate: int) -> AudioAnomaly | None:
        values = np.asarray(samples, dtype=np.float32).reshape(-1)
        if values.size < 64 or sample_rate <= 0:
            return None
        values = np.nan_to_num(values)
        max_value = float(np.max(np.abs(values)))
        if max_value > 1.5:
            values = values / 32768.0
        values = np.clip(values, -1.0, 1.0)
        rms = float(np.sqrt(np.mean(values * values)))
        peak = float(np.max(np.abs(values)))
        crest = peak / max(rms, 1e-7)
        windowed = values * np.hanning(values.size)
        spectrum = np.abs(np.fft.rfft(windowed))
        frequencies = np.fft.rfftfreq(values.size, d=1.0 / sample_rate)
        centroid = float(np.sum(frequencies * spectrum) / max(np.sum(spectrum), 1e-9))
        baseline = max(self.baseline_floor, self._baseline_rms)
        now = self._now()
        # A distant impulse can be well below a fixed full-scale peak gate.
        # Require contrast against BOTH within-window quiet blocks and the
        # learned ambient level; never normalize the signal before this gate.
        block = max(32, int(sample_rate * .05))
        trimmed = values[:values.size // block * block]
        levels = np.sqrt(np.mean(trimmed.reshape(-1, block) ** 2, axis=1)) if trimmed.size else np.array([rms])
        quiet_level = max(.001, float(np.percentile(levels, 20)))
        relative_impulse = (len(levels) >= 4 and peak >= self.relative_peak_floor
                            and float(np.max(levels)) >= quiet_level * self.local_contrast
                            and rms >= quiet_level * 1.5
                            and peak >= baseline * self.rms_multiplier * self.crest_threshold)
        anomalous = ((peak >= self.absolute_peak and rms >= baseline * self.rms_multiplier)
                     or relative_impulse) and crest >= self.crest_threshold
        # Do not let an impulse immediately redefine normal ambient loudness.
        if not anomalous:
            self._baseline_rms = (1.0 - self.baseline_alpha) * baseline + self.baseline_alpha * rms
        if not anomalous or now - self._last_fired < self.cooldown_seconds:
            return None
        self._last_fired = now
        return AudioAnomaly(rms, peak, crest, centroid, baseline)

    @staticmethod
    def to_event(camera_id: str, anomaly: AudioAnomaly) -> IntrusionEvent:
        event = IntrusionEvent(
            str(uuid.uuid4()),
            "audio_impulsive_anomaly",
            datetime.now(timezone.utc).isoformat(),
            camera_id,
            -1,
            "audio",
            1.0,
            "audio_impulsive_anomaly",
            "warning",
            "Unusually loud short-duration audio impulse exceeded the local ambient baseline; source is unknown",
            score=60,
        )
        event.metadata = {
            "rule_id": "audio_impulsive_anomaly",
            "cues": {
                "rms": round(anomaly.rms, 4),
                "peak": round(anomaly.peak, 4),
                "crest_factor": round(anomaly.crest_factor, 2),
                "spectral_centroid_hz": round(anomaly.spectral_centroid_hz, 1),
                "baseline_rms": round(anomaly.baseline_rms, 4),
            },
            "human_verification_required": True,
            "claim_limit": "Audio anomaly only; sound source and event type are not identified",
        }
        return event
