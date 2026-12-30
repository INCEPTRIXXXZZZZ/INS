"""
IBVAP Pydantic Models — Event schema and API response models.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Any, Optional


class IntrusionEventSchema(BaseModel):
    """Pydantic schema for intrusion events (API serialization)."""
    event_id: str = Field(..., description="Unique event identifier (UUID)")
    event_type: str = Field(..., description="Event type, e.g. restricted_zone_entry")
    timestamp_utc: str = Field(..., description="ISO 8601 UTC timestamp")
    camera_id: str = Field(..., description="Camera source identifier")
    track_id: int = Field(..., description="Persistent tracking ID of the object")
    object_type: str = Field(..., description="Object class: person or vehicle")
    confidence: float = Field(..., description="Detection confidence score")
    zone_id: str = Field(..., description="Zone identifier that was entered")
    severity: str = Field(..., pattern="^(INFO|LOW|MEDIUM|HIGH|CRITICAL)$")
    explanation: str = Field(..., description="Human-readable event description")
    timestamp: Optional[str] = Field(default=None, description="Canonical ISO 8601 event timestamp")
    description: Optional[str] = Field(default=None, description="Canonical human-readable event description")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Analytics-specific structured metadata")
    snapshot_path: Optional[str] = Field(default=None, description="Relative evidence snapshot path")
    clip_path: Optional[str] = Field(default=None, description="Relative evidence clip path")
    status: str = Field(default="NEW", pattern="^(NEW|ACKNOWLEDGED|RESOLVED)$")
    acknowledged_at: Optional[str] = None
    resolved_at: Optional[str] = None
    operator_note: Optional[str] = Field(default=None, max_length=1000)
    evidence_path: Optional[str] = Field(default=None, description="Relative evidence directory")
    score: int = Field(default=0, description="Explainable severity score")
    sync_state: str = Field(default="LOCAL_ONLY", pattern="^(LOCAL_ONLY|PENDING|SYNCED|FAILED)$")
    sync_attempts: int = 0
    last_sync_error: Optional[str] = None
    synced_utc: Optional[str] = None

    @field_validator("severity", mode="before")
    @classmethod
    def normalize_severity(cls, value):
        aliases = {"WARNING": "MEDIUM"}
        normalized = str(value or "INFO").upper()
        return aliases.get(normalized, normalized)

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, value):
        aliases = {"UNREVIEWED": "NEW", "ACKNOWLEDGED": "ACKNOWLEDGED",
                   "FALSE_POSITIVE": "RESOLVED", "RESOLVED": "RESOLVED"}
        return aliases.get(str(value or "NEW").upper(), str(value or "NEW").upper())


class SystemStatus(BaseModel):
    """System status response."""
    model_name: str
    inference_device: str
    gpu_available: bool
    gpu_name: Optional[str] = None
    gpu_memory_gb: Optional[float] = None
    source_status: str  # "running", "stopped", "no_source"
    source_type: str
    source_uri: str
    latest_fps: float
    latest_latency_ms: float
    frame_count: int
    detection_count: int


class CameraInfo(BaseModel):
    """Camera/source information."""
    camera_id: str
    name: Optional[str] = None
    source_type: str
    source_uri: str
    status: str
    resolution: Optional[str] = None
    native_fps: Optional[float] = None
    ai_active: bool = True
    preview_only: bool = False
    reconnect_attempts: int = 0
    last_error: Optional[str] = None
    priority: str = "NORMAL"
    ai_target_fps: float = 0.0


class PlateWatchlistEntry(BaseModel):
    """Operator-provided watchlist record; no biometric identity data is stored."""
    plate: str = Field(..., min_length=2, max_length=20)
    label: str = Field(..., min_length=1, max_length=100)
    severity: str = Field(default="HIGH")
    notes: Optional[str] = Field(default=None, max_length=500)
    enabled: bool = True

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, value: Any) -> str:
        normalized = str(value or "HIGH").strip().upper()
        if normalized == "WARNING":
            normalized = "MEDIUM"
        if normalized not in {"INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"}:
            raise ValueError("severity must be one of INFO, LOW, MEDIUM, HIGH, CRITICAL")
        return normalized
