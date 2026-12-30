"""Dashboard API: camera registry, events, operator actions and streams."""

import asyncio
import json
import re
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse

from backend.app.models import CameraInfo, IntrusionEventSchema, PlateWatchlistEntry, SystemStatus
from backend.app.qr_pair import qr_pair_store, resolve_pair_base_url
from ai.plugins import plugin_hub
from ai.local_vision import summarize_incident, summary_jobs
from ai.face_recognition import FaceRecognitionService
from backend.app.database import SyncDatabase

router = APIRouter()
_database = None
_camera_states = None
_camera_manager = None
_c2_sync_service = None


def set_dependencies(database, camera_states, camera_manager=None, c2_sync_service=None):
    global _database, _camera_states, _camera_manager, _c2_sync_service
    _database, _camera_states, _camera_manager, _c2_sync_service = database, camera_states, camera_manager, c2_sync_service


def _states() -> dict:
    """Read current manager state, including feeds added after application startup."""
    return _camera_manager.states if _camera_manager is not None else (_camera_states or {})


def _get_camera(camera_id: str | None = None):
    states = _states()
    if not states:
        raise HTTPException(status_code=503, detail="No active camera pipeline")
    if camera_id is None:
        return next(iter(states.values()))
    state = states.get(camera_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")
    return state


@router.get("/system/status", response_model=SystemStatus)
async def get_system_status(camera_id: str | None = None):
    state = _get_camera(camera_id)
    return SystemStatus(
        model_name=state.get("model_name", "unknown"), inference_device=state.get("device", "unknown"),
        gpu_available=state.get("gpu_available", False), gpu_name=state.get("gpu_name"),
        gpu_memory_gb=state.get("gpu_memory_gb"), source_status=state.get("source_status", "stopped"),
        source_type=state.get("source_type", "unknown"), source_uri=state.get("source_uri", ""),
        latest_fps=round(state.get("fps", 0), 1), latest_latency_ms=round(state.get("latency_ms", 0), 1),
        frame_count=state.get("frame_count", 0), detection_count=state.get("detection_count", 0),
    )


@router.get("/cameras", response_model=list[CameraInfo])
async def get_cameras():
    return [CameraInfo(camera_id=s["camera_id"], name=s.get("name"), source_type=s["source_type"], source_uri=s["source_uri"],
                       status=s["source_status"], resolution=f"{s['frame_width']}x{s['frame_height']}" if s.get("frame_width") else None,
                       native_fps=s.get("native_fps"), ai_active=s.get("ai_active", True), preview_only=s.get("preview_only", False),
                       reconnect_attempts=s.get("reconnect_attempts", 0), last_error=s.get("last_error"),
                       priority=s.get("priority", "NORMAL"), ai_target_fps=s.get("target_ai_fps", 0.0)) for s in _states().values()]


@router.post("/cameras")
async def add_camera(camera: dict = Body(...)):
    try:
        result = await asyncio.to_thread(_camera_manager.add_camera, camera)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    uri = str(camera.get("source_uri") or "").strip()
    if uri.startswith("qr_stream://"):
        token = uri[len("qr_stream://"):].strip()
        qr_pair_store.bind_camera(token, str(camera.get("camera_id") or result.get("camera_id", "")))
    return result


# ════════════════ QR PHONE CAMERA PAIRING ════════════════

@router.post("/cameras/qr-pair")
async def create_qr_pair(request: Request, payload: dict = Body(default={})):
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    base_url = resolve_pair_base_url(proto, host)
    return qr_pair_store.create_session(
        base_url=base_url,
        name=str(payload.get("name") or ""),
        camera_id=str(payload.get("camera_id") or ""),
    )


@router.get("/cameras/qr-pair/{token}")
async def get_qr_pair(token: str):
    sess = qr_pair_store.get_session(token)
    if sess is None:
        raise HTTPException(status_code=404, detail="QR pairing session not found or expired")
    return sess


@router.post("/cameras/qr-pair/{token}/frame")
async def upload_qr_pair_frame(
    token: str,
    request: Request,
    width: int = Query(0, ge=0, le=8192),
    height: int = Query(0, ge=0, le=8192),
):
    raw = await request.body()
    try:
        sess = qr_pair_store.push_frame(token, raw, width=width, height=height)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    if sess is None:
        raise HTTPException(status_code=404, detail="QR pairing session not found or expired")
    return sess


@router.get("/cameras/qr-pair/{token}/frame")
async def get_qr_pair_frame(token: str):
    frame = qr_pair_store.get_latest_frame(token)
    if not frame:
        raise HTTPException(status_code=404, detail="No frame received yet")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/cameras/qr-pair/{token}/url")
async def set_qr_pair_url(token: str, payload: dict = Body(...)):
    try:
        sess = qr_pair_store.set_stream_url(token, str(payload.get("stream_url") or ""))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    if sess is None:
        raise HTTPException(status_code=404, detail="QR pairing session not found or expired")
    return sess


@router.get("/mobile-cam/{token}")
async def serve_mobile_cam_page(token: str):
    page = Path(__file__).resolve().parents[2] / "frontend" / "mobile_cam.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="Mobile camera page missing")
    return FileResponse(str(page), media_type="text/html")


# ════════════════ AI INTEGRATIONS HUB & TRAINING DATASETS ════════════════

_INTEGRATIONS_STATE_PATH = Path(__file__).resolve().parents[2] / "configs" / "integrations_state.json"


def _load_integration_toggles() -> dict[str, bool]:
    try:
        if _INTEGRATIONS_STATE_PATH.is_file():
            raw = json.loads(_INTEGRATIONS_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): bool(v) for k, v in raw.items()}
    except (OSError, ValueError):
        pass
    return {}


def _save_integration_toggles(state: dict[str, bool]) -> None:
    _INTEGRATIONS_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _INTEGRATIONS_STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


@router.get("/integrations")
async def list_integrations():
    status = plugin_hub.full_registry_status()
    toggles = _load_integration_toggles()
    adapters = plugin_hub.adapter_statuses()
    status["adapters"] = adapters
    for item in status.get("integrations", []):
        iid = item["id"]
        item["enabled"] = bool(toggles.get(iid, False))
        ad = adapters.get(iid) or {}
        item["adapter_available"] = bool(ad.get("available", False))
    status["enabled_count"] = sum(1 for item in status.get("integrations", []) if item.get("enabled"))
    return status


@router.post("/integrations/{integration_id}/toggle")
async def toggle_integration(integration_id: str, payload: dict = Body(...)):
    if plugin_hub.get(integration_id) is None:
        raise HTTPException(status_code=404, detail=f"Integration '{integration_id}' not found")
    enabled = bool(payload.get("enabled", True))
    toggles = _load_integration_toggles()
    toggles[integration_id] = enabled
    _save_integration_toggles(toggles)
    return {"id": integration_id, "enabled": enabled, "adapter": plugin_hub.get(integration_id).status()}


@router.post("/integrations/{integration_id}/check")
async def check_integration(integration_id: str):
    adapter = plugin_hub.get(integration_id)
    if adapter is None:
        raise HTTPException(status_code=404, detail=f"Integration '{integration_id}' not found")
    st = adapter.status()
    toggles = _load_integration_toggles()
    return {
        "id": integration_id,
        "enabled": bool(toggles.get(integration_id, False)),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        **st,
    }


@router.get("/search")
async def semantic_event_search(
    q: str = Query("", max_length=200),
    camera_id: str | None = None,
    severity: str | None = None,
    limit: int = Query(50, ge=1, le=200),
):
    """Unified search across recorded events (upgrades to SigLIP+Qdrant when active)."""
    query = q.strip().lower()
    terms = [t for t in query.split() if t]
    events = await _database.get_events(limit=300, offset=0, camera_id=camera_id or None)
    results = []
    for ev in events:
        if severity and str(ev.severity).lower() != severity.lower():
            continue
        blob = " ".join([
            str(ev.event_type or ""),
            str(ev.camera_id or ""),
            str(ev.severity or ""),
            str(ev.explanation or ""),
            str(ev.status or ""),
            json.dumps(ev.metadata or {}),
        ]).lower()
        if terms and not all(term in blob for term in terms):
            continue
        score = 1.0 if not terms else sum(blob.count(t) for t in terms) / max(1, len(terms))
        row = ev.model_dump()
        row["search_score"] = round(min(1.0, score / 2.0 + 0.5), 3) if terms else 1.0
        results.append(row)
    results.sort(key=lambda r: (r["search_score"], r.get("timestamp_utc", "")), reverse=True)
    mode = "siglip_qdrant" if (plugin_hub.semantic_search and plugin_hub.semantic_search.is_available()) else "indexed_keyword"
    return {"query": q, "mode": mode, "count": len(results[:limit]), "results": results[:limit]}


@router.get("/training/datasets")
async def list_training_datasets():
    manifest = Path(__file__).resolve().parents[2] / "training" / "datasets_manifest.json"
    if not manifest.is_file():
        return {"datasets": []}
    return json.loads(manifest.read_text(encoding="utf-8"))

@router.get("/camera-catalog")
async def camera_catalog(): return _camera_manager.camera_catalog()

@router.get("/cameras/{camera_id}/config")
async def get_camera_config(camera_id: str):
    try: return _camera_manager.get_camera_config(camera_id)
    except KeyError: raise HTTPException(status_code=404, detail="Camera not found")

@router.put("/cameras/{camera_id}")
async def update_camera(camera_id: str, changes: dict = Body(...)):
    try: return await asyncio.to_thread(_camera_manager.update_camera, camera_id, changes)
    except KeyError: raise HTTPException(status_code=404, detail="Camera not found")
    except ValueError as error: raise HTTPException(status_code=422, detail=str(error))

@router.get("/media/videos")
async def local_videos(): return _camera_manager.local_videos()

@router.post("/cameras/test-source")
async def test_camera_source(payload: dict = Body(...)):
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                _camera_manager.test_source,
                str(payload.get("source_type", "")),
                str(payload.get("source_uri", "")),
            ),
            timeout=10,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except TimeoutError:
        raise HTTPException(status_code=504, detail="Connection test timed out. The phone is reachable only if its stream port is open on this Wi-Fi.")

@router.post("/cameras/{camera_id}/activate")
async def activate_camera(camera_id: str):
    try: return await asyncio.to_thread(_camera_manager.activate_camera, camera_id)
    except KeyError: raise HTTPException(status_code=404, detail="Camera not found")


@router.post("/cameras/{camera_id}/deactivate")
async def deactivate_camera(camera_id: str):
    try: return await asyncio.to_thread(_camera_manager.deactivate_camera, camera_id)
    except KeyError: raise HTTPException(status_code=404, detail="Camera not found")


@router.post("/cameras/{camera_id}/restart")
async def restart_camera(camera_id: str):
    try: return await asyncio.to_thread(_camera_manager.restart_camera, camera_id)
    except KeyError: raise HTTPException(status_code=404, detail="Camera not found")


@router.delete("/cameras/{camera_id}")
async def remove_camera(camera_id: str):
    try: return await asyncio.to_thread(_camera_manager.remove_camera, camera_id)
    except KeyError: raise HTTPException(status_code=404, detail="Camera not found")


@router.get("/cameras/{camera_id}/zones")
async def get_camera_zones(camera_id: str):
    try:
        return _camera_manager.get_zone_config(camera_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Camera not found")


@router.put("/cameras/{camera_id}/zones")
async def save_camera_zones(camera_id: str, config: dict = Body(...)):
    """Persist a camera-specific boundary and request safe in-place reload."""
    try:
        return _camera_manager.save_zone_config(camera_id, config)
    except KeyError:
        raise HTTPException(status_code=404, detail="Camera not found")
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


@router.get("/audit/verify")
async def verify_audit_chain(check_files: bool = Query(False)):
    """Verify the append-only evidence audit chain without modifying it."""
    return await asyncio.to_thread(_camera_manager.audit.verify, check_files=check_files)


@router.get("/health/cameras")
async def camera_health():
    """Source health, including reconnect state, for operations monitoring."""
    fields = ("camera_id", "name", "source_status", "ai_active", "preview_only", "priority", "target_ai_fps", "fps", "input_fps", "display_fps", "ai_fps", "latency_ms", "queue_size", "dropped_frames", "resource_metrics", "reconnect_attempts", "last_error", "last_frame_utc", "analytics_status", "face_status", "anpr_status", "audio_status", "night_mode", "health_alerts", "entry_exit_counts", "evidence_write_errors", "database_write_errors")
    fields += ("detection_counts", "visible_face_count", "unattended_objects", "crowd_surge_status")
    fields += ("last_evidence_error", "last_evidence_failure", "last_database_error")
    return [{field: state.get(field) for field in fields} for state in _states().values()]


@router.get("/health/alerts")
async def health_alerts():
    alerts = _camera_manager.health_alerts()
    if _c2_sync_service is not None:
        status = await _c2_sync_service.status()
        if status.get("enabled") and not status.get("operational"):
            alerts.append({"camera_id": "system", "type": "c2_disconnected", "severity": "HIGH",
                           "reason": status.get("last_error") or "C2 endpoint is not operational",
                           "timestamp_utc": datetime.now(timezone.utc).isoformat()})
    return alerts


@router.get("/health/c2")
async def c2_health():
    if _c2_sync_service is None:
        return {"enabled": False, "operational": False, "worker_running": False,
                "outbox": await _database.get_sync_summary()}
    return await _c2_sync_service.status()


@router.get("/health/system")
async def system_health():
    result = _camera_manager.system_health()
    result["event_count"] = await _database.get_event_count()
    return result


@router.post("/c2/retry")
async def retry_c2_events():
    count = await _database.retry_failed_syncs()
    if _c2_sync_service is not None:
        _c2_sync_service.notify()
    return {"queued": count}


@router.get("/rule-templates")
async def rule_templates():
    return {
        "gate": {"cooldown_seconds": 45, "rules": {"loitering": {"enabled": True, "seconds": 20}, "rapid_movement": {"enabled": True, "threshold_px_per_sec": 320, "min_duration_seconds": 1}, "crowd_surge": {"enabled": True, "min_people": 4, "duration_seconds": 1}, "after_hours": {"enabled": True, "start": "22:00", "end": "06:00", "object_classes": ["person", "vehicle"]}}},
        "road": {"cooldown_seconds": 30, "rules": {"wrong_direction": {"enabled": True, "vector": [1, 0], "cosine_threshold": -0.5, "min_observations": 3}, "rapid_movement": {"enabled": True, "threshold_px_per_sec": 400, "min_duration_seconds": 1}, "stopped_vehicle": {"enabled": True, "duration_seconds": 15, "zone_types": ["road", "loading", "no_stopping"]}}},
        "fence": {"cooldown_seconds": 60, "rules": {"loitering": {"enabled": True, "seconds": 10}, "rapid_movement": {"enabled": True, "threshold_px_per_sec": 250, "min_duration_seconds": 1}, "after_hours": {"enabled": True, "start": "20:00", "end": "06:00", "object_classes": ["person", "vehicle"]}}},
        "restricted_zone": {"cooldown_seconds": 45, "rules": {"loitering": {"enabled": True, "seconds": 15}, "rapid_movement": {"enabled": True, "threshold_px_per_sec": 300, "min_duration_seconds": 1}, "crowd_surge": {"enabled": True, "min_people": 4, "duration_seconds": 1}}},
    }


@router.get("/watchlist/plates")
async def list_plates():
    return await _database.list_watchlist()


@router.put("/watchlist/plates/{plate}")
async def save_plate(plate: str, entry: PlateWatchlistEntry):
    item = entry.model_dump(); item["plate"] = plate; item["created_utc"] = datetime.now(timezone.utc).isoformat()
    return await _database.upsert_watchlist(item)


@router.delete("/watchlist/plates/{plate}", status_code=204)
async def delete_plate(plate: str):
    await _database.remove_watchlist(plate)


@router.get("/events", response_model=list[IntrusionEventSchema])
async def get_events(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), camera_id: str | None = None):
    if _database is None: raise HTTPException(status_code=503, detail="Database not initialized")
    return await _database.get_events(limit=limit, offset=offset, camera_id=camera_id)


@router.get("/incidents")
async def get_incidents(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), camera_id: str | None = None):
    return await _database.get_incidents(limit=limit, offset=offset, camera_id=camera_id)


@router.delete("/incidents")
async def clear_incident_history(confirm: bool = Query(False)):
    if not confirm:
        raise HTTPException(status_code=400, detail="Set confirm=true to clear incident history")
    return await _database.clear_incident_history()


@router.get("/incidents/{incident_id}")
async def get_incident(incident_id: str):
    incident = await _database.get_incident(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    incident["events"] = []
    for event_id in incident["event_ids"]:
        event = await _database.get_event(event_id)
        if event is not None:
            incident["events"].append(event.model_dump())
    return incident


@router.post("/incidents/{incident_id}/acknowledge")
async def acknowledge_incident(incident_id: str, payload: dict | None = Body(default=None)):
    incident = await _database.update_incident_workflow(
        incident_id, "ACKNOWLEDGED", datetime.now(timezone.utc).isoformat(), _operator_note(payload)
    )
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@router.post("/incidents/{incident_id}/resolve")
async def resolve_incident(incident_id: str, payload: dict | None = Body(default=None)):
    incident = await _database.update_incident_workflow(
        incident_id, "RESOLVED", datetime.now(timezone.utc).isoformat(), _operator_note(payload)
    )
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@router.get("/events/{event_id}", response_model=IntrusionEventSchema)
async def get_event(event_id: str):
    event = await _database.get_event(event_id)
    if event is None: raise HTTPException(status_code=404, detail="Event not found")
    return event


@router.get("/events/{event_id}/clip-status")
async def evidence_clip_status(event_id: str):
    event = await _database.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    root = Path(__file__).resolve().parents[2]
    clip = root / "outputs" / "evidence" / event.camera_id / event.event_id / "incident.mp4"
    ready = clip.is_file() and clip.stat().st_size > 1024
    status = {"state": "ready" if ready else "pending", "error": None}
    status_path = clip.with_name("clip-status.json")
    if not ready and status_path.is_file():
        try:
            status.update(json.loads(status_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return {"event_id": event_id, "ready": ready, "clip_path": event.clip_path,
            "size_bytes": clip.stat().st_size if ready else 0, **status}


def _operator_note(payload: dict | None) -> str | None:
    note = str((payload or {}).get("operator_note") or "").strip() or None
    if note and len(note) > 1000:
        raise HTTPException(status_code=422, detail="operator_note must be at most 1000 characters")
    return note


@router.post("/events/{event_id}/acknowledge", response_model=IntrusionEventSchema)
async def acknowledge_event(event_id: str, payload: dict | None = Body(default=None)):
    event = await _database.update_event_workflow(
        event_id, "ACKNOWLEDGED", datetime.now(timezone.utc).isoformat(), _operator_note(payload)
    )
    if event is None: raise HTTPException(status_code=404, detail="Event not found")
    return event


@router.post("/events/{event_id}/resolve", response_model=IntrusionEventSchema)
async def resolve_event(event_id: str, payload: dict | None = Body(default=None)):
    event = await _database.update_event_workflow(
        event_id, "RESOLVED", datetime.now(timezone.utc).isoformat(), _operator_note(payload)
    )
    if event is None: raise HTTPException(status_code=404, detail="Event not found")
    return event


@router.post("/events/{event_id}/false-positive", response_model=IntrusionEventSchema)
async def false_positive_event(event_id: str):
    event = await _database.update_event_workflow(
        event_id, "RESOLVED", datetime.now(timezone.utc).isoformat(), "Marked false positive"
    )
    if event is None: raise HTTPException(status_code=404, detail="Event not found")
    return event


@router.post("/events/{event_id}/local-summary")
async def local_incident_summary(event_id: str, background: bool = Query(default=False)):
    """Optional local-VLM narration. It never modifies event severity/status."""
    event = await _database.get_event(event_id)
    if event is None: raise HTTPException(status_code=404, detail="Event not found")
    if not event.evidence_path: raise HTTPException(status_code=422, detail="This event has no evidence image")
    root = Path(__file__).resolve().parents[2]
    snapshot = root / "outputs" / "evidence" / event.camera_id / event.event_id / "snapshot.jpg"
    frame = cv2.imread(str(snapshot))
    if frame is None: raise HTTPException(status_code=404, detail="Evidence image unavailable")
    cues = (event.metadata or {}).get("cues", {})
    cue_text = ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in list(cues.items())[:3])
    fallback = f"Recorded {event.event_type.replace('_', ' ')} on {event.camera_id}. {event.explanation}"
    if cue_text:
        fallback += f" Observed cues: {cue_text}."
    fallback = {"event_id": event_id, "summary": fallback, "model": "local-evidence-summary",
                "alarm_authority": False, "fallback": True}
    if background:
        return {"event_id": event_id, **summary_jobs.start(event_id, frame, event.explanation, fallback)}
    result = await asyncio.to_thread(summarize_incident, frame, event.explanation)
    return {"event_id": event_id, **result, "alarm_authority": False, "fallback": False} if result else fallback


@router.get("/events/{event_id}/local-summary")
async def local_summary_status(event_id: str):
    if await _database.get_event(event_id) is None:
        raise HTTPException(status_code=404, detail="Event not found")
    result = summary_jobs.get(event_id)
    if result is None:
        raise HTTPException(status_code=404, detail="No summary job; request a new summary")
    return {"event_id": event_id, **result}


@router.get("/face-gallery/persons")
async def list_face_gallery():
    return await _database.list_persons()


def _enroll_face_bytes(root: Path, db_path: str, raw: bytes, person_id: str, name: str,
                       category: str, consent_reference: str) -> dict:
    try:
        with Image.open(BytesIO(raw)) as uploaded:
            upright = ImageOps.exif_transpose(uploaded).convert("RGB")
            image = cv2.cvtColor(np.asarray(upright), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, ValueError):
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("The selected file is not a readable image")
    database = SyncDatabase(db_path)
    database.init()
    try:
        service = FaceRecognitionService(root, database, enabled=True, config={})
        return service.enroll_identity(image, person_id, name, category, consent_reference, raw)
    finally:
        database.close()


@router.post("/face-gallery/enroll")
async def enroll_face(
    image: UploadFile = File(...),
    name: str = Form(...),
    category: str = Form("AUTHORIZED"),
    consent_reference: str = Form(...),
    person_id: str = Form(""),
):
    name = name.strip()
    consent_reference = consent_reference.strip()
    if not name or not consent_reference:
        raise HTTPException(status_code=422, detail="Name and consent reference are required")
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", person_id.strip()) or f"person_{uuid.uuid4().hex[:10]}"
    raw = await image.read()
    if not raw or len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Choose an image between 1 byte and 12 MB")
    try:
        return await asyncio.to_thread(
            _enroll_face_bytes, Path(__file__).resolve().parents[2], _database.db_path,
            raw, safe_id, name, category.upper(), consent_reference,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=f"Face model unavailable: {error}")


@router.delete("/face-gallery/persons/{person_id}", status_code=204)
async def remove_face_person(person_id: str):
    if not await _database.remove_person(person_id):
        raise HTTPException(status_code=404, detail="Person not found")


def _mjpeg(camera_id: str | None):
    async def frames():
        previous = None
        while True:
            frame = qr_pair_store.get_frame_by_camera(camera_id) if camera_id else None
            if frame is None:
                try:
                    state = _get_camera(camera_id)
                except HTTPException:
                    return
                frame = state.get("latest_frame_jpeg")
            if frame and frame is not previous:
                previous = frame
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            await asyncio.sleep(0.08)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/live/mjpeg")
async def get_default_mjpeg(): return _mjpeg(None)


@router.get("/live/mjpeg/{camera_id}")
async def get_camera_mjpeg(camera_id: str): return _mjpeg(camera_id)


@router.get("/live/frame/{camera_id}")
async def get_live_frame(camera_id: str):
    frame = qr_pair_store.get_frame_by_camera(camera_id)
    if not frame:
        frame = _get_camera(camera_id).get("latest_frame_jpeg")
    if not frame: raise HTTPException(status_code=503, detail="No frame available yet")
    return StreamingResponse(BytesIO(frame), media_type="image/jpeg")
