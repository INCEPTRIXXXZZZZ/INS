"""Compatibility-preserving normalization and cooldown for IBVAP events."""

from __future__ import annotations

import json
import math
import time
import uuid
from collections import deque
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from typing import Any


def json_safe(value):
    """Convert model scalars/arrays at the shared persistence/network boundary."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class SeverityPolicy:
    """Single explainable severity authority for all analytics modules."""

    EVENT_LEVELS = {
        "restricted_zone_entry": "HIGH",
        "line_crossing": "HIGH",
        "vehicle_line_crossing": "INFO",
        "face_watchlist_match": "HIGH",
        "plate_watchlist_match": "HIGH",
        "possible_altercation": "HIGH",
        "possible_fall": "HIGH",
        "possible_person_collapse": "HIGH",
        "possible_fire": "HIGH",
        "possible_smoke": "HIGH",
        "fire_detected": "CRITICAL",
        "smoke_detected": "HIGH",
        "possible_gunshot_like_sound": "HIGH",
        "possible_explosion_like_sound": "HIGH",
        "possible_glass_break_sound": "MEDIUM",
        "multimodal_security_event": "HIGH",
        "animal_movement": "LOW",
        "crowd_surge": "HIGH",
        "camera_occluded": "HIGH",
        "camera_frozen": "MEDIUM",
        "camera_blurred": "MEDIUM",
        "camera_view_changed": "MEDIUM",
        "audio_impulsive_anomaly": "MEDIUM",
        "unattended_object": "MEDIUM",
        "stopped_vehicle": "MEDIUM",
        "low_posture_movement": "MEDIUM",
        "sustained_low_posture": "MEDIUM",
        "possible_boundary_climb": "HIGH",
        "possible_gate_tailgating": "MEDIUM",
        "repeat_visit_pattern": "MEDIUM",
        "repeated_identity_visit": "MEDIUM",
        "route_deviation": "MEDIUM",
        "system_health_alert": "MEDIUM",
        "after_hours_movement": "MEDIUM",
        "wrong_direction": "MEDIUM",
        "group_loitering": "MEDIUM",
        "loitering": "LOW",
        "rapid_movement": "LOW",
        "rapid_running": "LOW",
        "unreadable_plate": "INFO",
        "face_unknown": "INFO",
        "unknown_identity": "INFO",
        "authorized_identity": "INFO",
    }

    @classmethod
    def classify(cls, event_type: str, score: int, metadata: dict) -> str:
        event_type = str(event_type).lower()
        if event_type in {"confirmed_fire", "confirmed_hazard"} and (
            metadata.get("trained_model_confirmed") or metadata.get("confirming_sensor")
        ):
            return "CRITICAL"
        if event_type in {"face_unknown", "unknown_identity"}:
            return "INFO"
        if event_type in cls.EVENT_LEVELS:
            return cls.EVENT_LEVELS[event_type]
        # Unknown modules cannot self-declare CRITICAL. Their observable score
        # is mapped centrally and conservatively.
        if score >= 85:
            return "HIGH"
        if score >= 55:
            return "MEDIUM"
        if score >= 25:
            return "LOW"
        return "INFO"


class IncidentCorrelator:
    """Attach related signals to a shared explainable incident timeline."""

    FAMILY = {
        "possible_fall": "safety",
        "possible_person_collapse": "safety",
        "low_posture_movement": "safety",
        "sustained_low_posture": "safety",
        "possible_altercation": "violence",
        "rapid_running": "movement",
        "rapid_movement": "movement",
        "possible_fire": "hazard",
        "possible_smoke": "hazard",
        "fire_detected": "hazard",
        "smoke_detected": "hazard",
        "audio_impulsive_anomaly": "audio",
        "possible_gunshot_like_sound": "audio",
        "possible_explosion_like_sound": "audio",
        "possible_glass_break_sound": "audio",
        "camera_occluded": "integrity",
        "camera_frozen": "integrity",
        "camera_blurred": "integrity",
        "camera_view_changed": "integrity",
        "unattended_object": "object",
        "stopped_vehicle": "vehicle",
        "crowd_surge": "crowd",
        "possible_boundary_climb": "boundary",
        "possible_gate_tailgating": "boundary",
        "repeat_visit_pattern": "pattern",
        "repeated_identity_visit": "pattern",
        "route_deviation": "route",
    }

    PRIORITY_REASON = {
        "possible_person_collapse": "rapid upright-to-horizontal transition followed by persistent low motion",
        "possible_altercation": "sustained close-person interaction with repeated relative/visual motion",
        "possible_fire": "persistent multi-frame visual fire cue",
        "possible_smoke": "persistent multi-frame visual smoke cue",
        "fire_detected": "purpose-trained fire detector persisted across multiple sampled frames",
        "smoke_detected": "purpose-trained smoke detector persisted across multiple sampled frames",
        "possible_gunshot_like_sound": "trained AudioSet model classified an anomalous impulse as gunshot-like",
        "possible_explosion_like_sound": "trained AudioSet model classified an anomalous impulse as explosion-like",
        "audio_impulsive_anomaly": "unusually loud short-duration audio impulse",
        "camera_occluded": "camera view is unavailable or likely obstructed",
        "camera_frozen": "decoded video is no longer changing",
        "camera_blurred": "camera sharpness degraded from its baseline",
        "camera_view_changed": "most of the established camera view changed",
        "unattended_object": "stationary portable object has no nearby person",
        "stopped_vehicle": "vehicle remained stationary beyond configured dwell time",
        "crowd_surge": "dense group showed coordinated rapid movement",
        "low_posture_movement": "persistent moving low-posture cue",
        "sustained_low_posture": "persistent pose-supported crouched or low-posture cue",
        "possible_boundary_climb": "boundary crossing included strong vertical motion and rapid scale change",
        "possible_gate_tailgating": "multiple same-direction gate crossings occurred within a short interval",
        "repeat_visit_pattern": "the same continuous-session track repeatedly re-entered a zone",
        "repeated_identity_visit": "a consented face identity or readable plate recurred across persisted sightings",
        "route_deviation": "a track stayed outside its configured corridor beyond the grace time",
        "system_health_alert": "AI/source health fell below an operational threshold",
    }

    def __init__(self, window_seconds: float = 12.0):
        self.window_seconds = max(1.0, float(window_seconds))
        self._incidents: dict[str, dict[str, Any]] = {}
        self._recent: deque[tuple[float, str]] = deque()

    def _compatible(self, payload: dict, incident: dict) -> bool:
        if payload["camera_id"] != incident["camera_id"]:
            return False
        audio_at = payload.get("metadata", {}).get("audio_observed_monotonic")
        if audio_at is not None and abs(float(audio_at) - incident["last_seen"]) > self.window_seconds:
            return False
        if incident.get("audio_at") is not None and abs(incident["audio_at"] - incident["last_seen"]) > self.window_seconds:
            return False
        incoming_tracks = set(payload.get("metadata", {}).get("track_ids", []))
        if payload["track_id"] >= 0:
            incoming_tracks.add(payload["track_id"])
        if incoming_tracks and incident["track_ids"] and not incoming_tracks.intersection(incident["track_ids"]):
            return False
        incoming_boxes = [item["bbox"] for item in payload.get("metadata", {}).get("detections", []) if item.get("bbox")]
        if incoming_boxes and incident.get("boxes"):
            if not any(min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
                       for a in incoming_boxes for b in incident["boxes"]):
                return False
        if payload["track_id"] >= 0 and payload["track_id"] in incident["track_ids"]:
            return True
        zone = str(payload.get("zone_id") or "")
        if zone and zone not in {"unknown", payload["event_type"]} and zone in incident["zone_ids"]:
            return True
        family = self.FAMILY.get(payload["event_type"], payload["event_type"])
        families = incident["families"]
        if family in families:
            return True
        # Audio may corroborate a safety, violence, or hazard incident without
        # pretending to identify the sound source.
        return family == "audio" and bool(families & {"safety", "violence", "hazard"}) or (
            "audio" in families and family in {"safety", "violence", "hazard"}
        )

    def enrich(self, payload: dict, now: float) -> dict:
        while self._recent and now - self._recent[0][0] > self.window_seconds:
            _, incident_id = self._recent.popleft()
            incident = self._incidents.get(incident_id)
            if incident and now - incident["last_seen"] > self.window_seconds:
                self._incidents.pop(incident_id, None)

        incident_id = None
        for _, candidate_id in reversed(self._recent):
            candidate = self._incidents.get(candidate_id)
            if candidate and self._compatible(payload, candidate):
                incident_id = candidate_id
                break
        family = self.FAMILY.get(payload["event_type"], payload["event_type"])
        if incident_id is None:
            incident_id = f"inc-{uuid.uuid4().hex[:12]}"
            self._incidents[incident_id] = {
                "camera_id": payload["camera_id"],
                "started": now,
                "last_seen": now,
                "track_ids": set(),
                "zone_ids": set(),
                "families": set(),
                "signals": [],
            }
        incident = self._incidents[incident_id]
        incident["last_seen"] = now
        metadata = payload.get("metadata", {})
        if "audio_observed_monotonic" in metadata:
            incident["audio_at"] = float(metadata["audio_observed_monotonic"])
        boxes = [item["bbox"] for item in metadata.get("detections", []) if item.get("bbox")]
        if boxes:
            incident["boxes"] = boxes[:24]
        incident["track_ids"].update(track for track in metadata.get("track_ids", []) if isinstance(track, int) and track >= 0)
        if payload["track_id"] >= 0:
            incident["track_ids"].add(payload["track_id"])
        if payload.get("zone_id"):
            incident["zone_ids"].add(str(payload["zone_id"]))
        incident["families"].add(family)
        if payload["event_type"] not in incident["signals"]:
            incident["signals"].append(payload["event_type"])
        self._recent.append((now, incident_id))

        metadata = dict(payload.get("metadata", {}))
        reasons = list(metadata.get("priority_reasons", []))
        reason = self.PRIORITY_REASON.get(payload["event_type"])
        if reason and reason not in reasons:
            reasons.append(reason)
        if len(incident["signals"]) > 1:
            reasons.append(f"{len(incident['signals'])} related signals occurred within {self.window_seconds:.0f}s")
        metadata.update({
            "incident_id": incident_id,
            "incident_started_monotonic": round(incident["started"], 3),
            "correlation_window_seconds": self.window_seconds,
            "correlated_event_count": len(incident["signals"]),
            "contributing_signals": list(incident["signals"]),
            "priority_reasons": reasons,
            "multimodal_fusion": "audio" in incident["families"] and bool(incident["families"] & {"safety", "violence", "hazard"}),
        })
        payload["metadata"] = metadata
        return json_safe(payload)

    def reset(self) -> None:
        self._incidents.clear()
        self._recent.clear()


class UnifiedEventPipeline:
    """Normalizes rule outputs before existing evidence/DB/WebSocket delivery."""

    def __init__(self, cooldown_seconds: float = 5.0, correlation_window_seconds: float = 12.0):
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._last_alert: dict[tuple[str, int, str], float] = {}
        self.correlator = IncidentCorrelator(correlation_window_seconds)

    @staticmethod
    def normalize(event: Any) -> dict:
        if isinstance(event, dict):
            payload = dict(event)
        elif is_dataclass(event):
            payload = asdict(event)
            # Dynamically attached metadata is not included by asdict.
            if hasattr(event, "metadata"):
                payload["metadata"] = getattr(event, "metadata")
        else:
            payload = dict(vars(event))

        timestamp = payload.get("timestamp") or payload.get("timestamp_utc")
        if not timestamp:
            timestamp = datetime.now(timezone.utc).isoformat()
        description = payload.get("description") or payload.get("explanation") or payload.get("event_type", "Event")
        metadata = payload.get("metadata", {})
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {"legacy_metadata": metadata}
        metadata = dict(metadata or {})
        rule_id = metadata.get("rule_id") or payload.get("zone_id") or payload.get("event_type", "unknown")
        metadata.setdefault("rule_id", rule_id)
        if "confidence" in payload:
            metadata.setdefault("detection_confidence", payload["confidence"])

        score = int(payload.get("score", 0))
        payload.update({
            "event_id": str(payload.get("event_id") or uuid.uuid4()),
            "camera_id": str(payload.get("camera_id") or "unknown"),
            "track_id": int(payload.get("track_id", -1)),
            "object_type": str(payload.get("object_type") or "unknown"),
            "event_type": str(payload.get("event_type") or "unknown_event"),
            "severity": SeverityPolicy.classify(str(payload.get("event_type") or "unknown_event"), score, metadata),
            "description": str(description),
            "explanation": str(description),
            "timestamp": str(timestamp),
            "timestamp_utc": str(timestamp),
            "metadata": metadata,
            "snapshot_path": payload.get("snapshot_path"),
            "clip_path": payload.get("clip_path"),
            "status": str(payload.get("status") or "NEW").upper().replace("UNREVIEWED", "NEW"),
            # Existing columns remain populated during the compatibility migration.
            "confidence": float(payload.get("confidence", 0.0)),
            "zone_id": str(payload.get("zone_id") or rule_id),
            "evidence_path": payload.get("evidence_path"),
            "score": score,
            "sync_state": str(payload.get("sync_state") or "LOCAL_ONLY"),
            "sync_attempts": int(payload.get("sync_attempts", 0)),
        })
        return payload

    def prepare(self, event: Any) -> dict | None:
        payload = self.normalize(event)
        rule_id = str(payload["metadata"].get("rule_id") or payload["event_type"])
        key = (payload["camera_id"], payload["track_id"], rule_id)
        now = time.monotonic()
        if len(self._last_alert) > 1000:
            self._last_alert = {key: at for key, at in self._last_alert.items() if now - at < self.cooldown_seconds}
        if self.cooldown_seconds and now - self._last_alert.get(key, float("-inf")) < self.cooldown_seconds:
            return None
        self._last_alert[key] = now
        payload = self.correlator.enrich(payload, now)
        payload["severity"] = SeverityPolicy.classify(payload["event_type"], payload["score"], payload["metadata"])
        return payload

    def reset(self) -> None:
        self._last_alert.clear()
        self.correlator.reset()
