"""Operational health signals for edge-camera workers."""

from __future__ import annotations

import time
import uuid
import shutil
from datetime import datetime, timezone
from typing import Callable

from ai.zones.zone_manager import IntrusionEvent


class OperationalHealthMonitor:
    """Turn persistent worker degradation into normal auditable events."""

    def __init__(
        self,
        camera_id: str,
        target_ai_fps: float,
        now_provider: Callable[[], float] | None = None,
        grace_seconds: float = 15.0,
        persistence_seconds: float = 8.0,
        cooldown_seconds: float = 60.0,
        disk_path: str | None = None,
    ):
        self.camera_id = camera_id
        self.target_ai_fps = target_ai_fps
        self._now = now_provider or time.monotonic
        self.started_at = self._now()
        self.grace_seconds = grace_seconds
        self.persistence_seconds = persistence_seconds
        self.cooldown_seconds = cooldown_seconds
        self._condition_started: dict[str, float] = {}
        self._last_fired: dict[str, float] = {}
        self._last_dropped = 0
        self.disk_path = disk_path or "."

    def _persistent(self, key: str, active: bool, now: float) -> bool:
        if not active:
            self._condition_started.pop(key, None)
            return False
        self._condition_started.setdefault(key, now)
        if now - self._condition_started[key] < self.persistence_seconds:
            return False
        if now - self._last_fired.get(key, float("-inf")) < self.cooldown_seconds:
            return False
        self._last_fired[key] = now
        return True

    def _event(self, key: str, score: int, explanation: str, cues: dict) -> IntrusionEvent:
        event = IntrusionEvent(
            str(uuid.uuid4()),
            "system_health_alert",
            datetime.now(timezone.utc).isoformat(),
            self.camera_id,
            -1,
            "system",
            1.0,
            key,
            "warning",
            explanation,
            score=score,
        )
        event.metadata = {
            "rule_id": key,
            "health_signal": key,
            "cues": cues,
            "operator_action": "Check source connectivity, configured AI rate, processing load, and camera logs",
        }
        return event

    def evaluate(self, state: dict) -> tuple[list[IntrusionEvent], list[dict]]:
        now = self._now()
        active: list[dict] = []
        events: list[IntrusionEvent] = []
        source_status = str(state.get("source_status", "unknown"))
        if source_status not in {"running", "connecting"}:
            active.append({"type": "source_unavailable", "severity": "HIGH", "reason": state.get("last_error") or source_status})

        if now - self.started_at < self.grace_seconds:
            return events, active
        ai_fps = float(state.get("ai_fps") or 0.0)
        low_threshold = max(0.5, self.target_ai_fps * 0.35)
        low_ai = source_status == "running" and ai_fps < low_threshold
        if low_ai:
            active.append({"type": "low_ai_fps", "severity": "MEDIUM", "reason": f"{ai_fps:.1f} < {low_threshold:.1f} FPS"})
        if self._persistent("low_ai_fps", low_ai, now):
            events.append(self._event("low_ai_fps", 58, f"AI processing stayed below its safe-rate threshold ({ai_fps:.1f} FPS)", {"ai_fps": ai_fps, "target_ai_fps": self.target_ai_fps, "threshold_fps": round(low_threshold, 2)}))

        latency = float(state.get("latency_ms") or 0.0)
        high_latency = source_status == "running" and latency >= 1200.0
        if high_latency:
            active.append({"type": "high_inference_latency", "severity": "MEDIUM", "reason": f"{latency:.0f} ms"})
        if self._persistent("high_inference_latency", high_latency, now):
            events.append(self._event("high_inference_latency", 55, f"Inference latency remained high ({latency:.0f} ms)", {"latency_ms": latency, "threshold_ms": 1200}))

        dropped = int(state.get("dropped_frames") or 0)
        new_drops = max(0, dropped - self._last_dropped)
        self._last_dropped = dropped
        excessive_drops = source_status == "running" and new_drops >= max(10, int(self.target_ai_fps * 2))
        if excessive_drops:
            active.append({"type": "excessive_frame_drops", "severity": "LOW", "reason": f"{new_drops} new dropped frames"})
        if self._persistent("excessive_frame_drops", excessive_drops, now):
            events.append(self._event("excessive_frame_drops", 45, f"Camera input dropped {new_drops} frames in the latest health interval", {"new_dropped_frames": new_drops, "total_dropped_frames": dropped}))

        resources = state.get("resource_metrics") or {}
        gpu_percent = float(resources.get("gpu_memory_percent") or 0.0)
        gpu_pressure = gpu_percent >= 92.0
        if gpu_pressure:
            active.append({"type": "gpu_memory_pressure", "severity": "HIGH", "reason": f"{gpu_percent:.1f}% total VRAM in use"})
        if self._persistent("gpu_memory_pressure", gpu_pressure, now):
            events.append(self._event("gpu_memory_pressure", 72, "GPU memory stayed above the safe operating threshold", {
                "gpu_memory_percent": gpu_percent, "gpu_memory_used_mb": resources.get("gpu_memory_used_mb"),
                "pytorch_reserved_mb": resources.get("gpu_reserved_mb"),
                "gpu_total_mb": resources.get("gpu_total_mb"), "threshold_percent": 92,
            }))

        try:
            usage = shutil.disk_usage(self.disk_path)
            free_gb = usage.free / (1024 ** 3)
            free_percent = 100.0 * usage.free / max(1, usage.total)
        except Exception as error:
            free_gb, free_percent = None, None
            active.append({"type": "disk_metrics_unavailable", "severity": "MEDIUM", "reason": str(error)})
        disk_low = free_gb is not None and (free_gb < 2.0 or free_percent < 5.0)
        if disk_low:
            active.append({"type": "disk_space_low", "severity": "HIGH", "reason": f"{free_gb:.2f} GB free ({free_percent:.1f}%)"})
        if self._persistent("disk_space_low", disk_low, now):
            events.append(self._event("disk_space_low", 78, "Evidence storage is close to full", {
                "free_gb": round(free_gb, 2), "free_percent": round(free_percent, 1), "minimum_gb": 2.0,
            }))

        for key, count_key, error_key, score in (
            ("evidence_write_error", "evidence_write_errors", "last_evidence_error", 82),
            ("database_write_error", "database_write_errors", "last_database_error", 88),
        ):
            count = int(state.get(count_key) or 0)
            failed = count > 0 and bool(state.get(error_key))
            if failed:
                active.append({"type": key, "severity": "HIGH", "reason": state.get(error_key)})
            if self._persistent(key, failed, now):
                events.append(self._event(key, score, f"{key.replace('_', ' ').title()} prevented complete incident persistence", {
                    "error_count": count, "last_error": state.get(error_key),
                }))
        return events, active
