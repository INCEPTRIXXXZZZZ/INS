"""Lightweight Cloud Run entrypoint for the IBVAP Command Center dashboard.

Runs without heavy GPU/ML packages (PyTorch, Ultralytics, OpenCV, EasyOCR) or
native libsqlite3 so it runs cleanly on Cloud Run Starter Tier's python313
--no-build runtime while full edge AI runs on GPU hosts.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
CONFIGS_DIR = PROJECT_ROOT / "configs"
CAMERAS_FILE = CONFIGS_DIR / "cameras.json"
DEFAULT_ZONES_FILE = CONFIGS_DIR / "zones.json"
STATE_PATH = Path(os.getenv("CLOUD_STATE_PATH", "/tmp/ibvap_cloud_state.json"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


_store_lock = threading.Lock()
_store: dict[str, dict[str, dict]] = {"events": {}, "plates": {}, "persons": {}}
if STATE_PATH.exists():
    _loaded = _load_json(STATE_PATH, {})
    if isinstance(_loaded, dict):
        for _key in ("events", "plates", "persons"):
            if isinstance(_loaded.get(_key), dict):
                _store[_key] = _loaded[_key]


def _save_store() -> None:
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps(_store), encoding="utf-8")
    except OSError:
        pass


_ws_clients: list[WebSocket] = []


def _camera_registry() -> list[dict]:
    data = _load_json(CAMERAS_FILE, {"cameras": []})
    return data.get("cameras", []) if isinstance(data, dict) else []


def _camera_state(cfg: dict) -> dict:
    return {
        "camera_id": cfg.get("camera_id"),
        "name": cfg.get("name") or cfg.get("camera_id"),
        "source_type": cfg.get("source_type", "file"),
        "source_uri": cfg.get("source_uri", ""),
        "zone_config": cfg.get("zone_config", ""),
        "resolution": cfg.get("resolution", "Cloud Preview"),
        "priority": cfg.get("priority", "NORMAL"),
        "ai_target_fps": cfg.get("ai_target_fps", 0),
        "status": "cloud_standby",
        "source_status": "cloud_standby",
        "ai_active": False,
        "preview_only": True,
        "input_fps": 0,
        "display_fps": 0,
        "ai_fps": 0,
        "last_error": "Cloud Command Center mode — connect an RTX/CUDA edge node for live YOLO inference.",
        "last_frame_utc": None,
        "analytics_status": {"cloud_mode": "standby"},
    }


def _safe_zone_path(cfg: dict) -> Path:
    raw = str(cfg.get("zone_config") or "").strip()
    if raw:
        candidate = (PROJECT_ROOT / raw).resolve()
        if candidate.is_relative_to(PROJECT_ROOT.resolve()) and candidate.exists():
            return candidate
    return DEFAULT_ZONES_FILE


app = FastAPI(
    title="IBVAP — Intelligent Border Video Analytics Platform (Cloud Command Center)",
    version="1.0.0",
)

_cors_raw = os.getenv("CORS_ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def api_token_auth_middleware(request, call_next):
    expected = os.getenv("API_AUTH_TOKEN", "").strip()
    if expected and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        auth_header = request.headers.get("authorization", "")
        token_header = request.headers.get("x-api-token", "")
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        if bearer != expected and token_header != expected:
            return JSONResponse(status_code=401, content={"detail": "Unauthorized: valid API_AUTH_TOKEN required"})
    return await call_next(request)


if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_dashboard():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"status": "ok", "mode": "cloud_command_center", "repo": "INCEPTRIXXXZZZZ/INS"}


@app.get("/healthz")
async def healthz():
    return {"ok": True, "mode": "cloud_command_center", "timestamp_utc": _utc_now()}


@app.get("/system/status")
@app.get("/health/system")
async def health_system():
    cams = _camera_registry()
    with _store_lock:
        event_count = len(_store["events"])
    return {
        "status": "online",
        "mode": "cloud_command_center",
        "gpu_name": "Cloud Run (CPU — Edge AI runs on GPU host)",
        "camera_count": len(cams),
        "online_cameras": 0,
        "ai_camera_count": 0,
        "max_active_ai_cameras": _load_json(CAMERAS_FILE, {}).get("max_active_ai_cameras", 2),
        "event_count": event_count,
        "cpu_percent": None,
        "ram_mb": None,
        "gpu_utilization_percent": None,
        "gpu_memory_used_mb": None,
        "gpu_total_mb": None,
    }


@app.get("/health/cameras")
async def health_cameras():
    return [_camera_state(cfg) for cfg in _camera_registry()]


@app.get("/health/alerts")
async def health_alerts():
    return [
        {
            "camera_id": "cloud-runtime",
            "type": "edge_ai_standby",
            "severity": "MEDIUM",
            "reason": "Running in lightweight Cloud Command Center mode (no GPU attached). Live YOLO26 inference runs on a local CUDA/RTX host.",
        }
    ]


@app.get("/health/c2")
async def health_c2():
    return {"enabled": False, "operational": False, "outbox": {"pending": 0, "failed": 0, "synced": 0}}


@app.get("/audit/verify")
async def audit_verify():
    return {"valid": True, "mode": "cloud_command_center", "records": 0}


@app.get("/cameras")
async def list_cameras():
    return [_camera_state(cfg) for cfg in _camera_registry()]


@app.get("/camera-catalog")
async def camera_catalog():
    return [_camera_state(cfg) for cfg in _camera_registry()]


@app.get("/cameras/{camera_id}/config")
async def get_camera_config(camera_id: str):
    for cfg in _camera_registry():
        if cfg.get("camera_id") == camera_id:
            return cfg
    raise HTTPException(status_code=404, detail="Camera not found")


@app.get("/cameras/{camera_id}/zones")
async def get_camera_zones(camera_id: str):
    for cfg in _camera_registry():
        if cfg.get("camera_id") == camera_id:
            return _load_json(_safe_zone_path(cfg), {"camera_id": camera_id, "zones": [], "lines": [], "rules": {}})
    raise HTTPException(status_code=404, detail="Camera not found")


@app.get("/media/videos")
async def list_videos():
    return []


@app.get("/live/mjpeg/{camera_id}")
@app.get("/live/frame/{camera_id}")
async def no_live_frame(camera_id: str):
    return Response(status_code=204)


@app.get("/events")
async def list_events(limit: int = Query(50, ge=1, le=500)):
    with _store_lock:
        items = sorted(_store["events"].values(), key=lambda e: e.get("timestamp_utc", ""), reverse=True)
    return items[:limit]


@app.post("/events")
async def ingest_event(payload: dict = Body(...)):
    event_id = str(payload.get("event_id") or uuid.uuid4())
    item = {
        "event_id": event_id,
        "event_type": str(payload.get("event_type") or "edge_event"),
        "timestamp_utc": str(payload.get("timestamp_utc") or _utc_now()),
        "camera_id": str(payload.get("camera_id") or "edge_cam"),
        "severity": str(payload.get("severity") or "MEDIUM").upper(),
        "status": str(payload.get("status") or "NEW").upper(),
        "explanation": str(payload.get("explanation") or payload.get("event_type") or "Event received"),
        "score": float(payload.get("score") or 50),
        "confidence": float(payload.get("confidence") or 0.5),
        "zone_id": payload.get("zone_id"),
        "object_type": payload.get("object_type"),
        "track_id": payload.get("track_id"),
        "operator_note": payload.get("operator_note"),
        "metadata": payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
    }
    with _store_lock:
        _store["events"][event_id] = item
        _save_store()
    for ws in list(_ws_clients):
        try:
            await ws.send_json(item)
        except Exception:
            if ws in _ws_clients:
                _ws_clients.remove(ws)
    return item


@app.post("/events/{event_id}/{action}")
async def update_event(event_id: str, action: str, body: dict = Body(default={})):
    if action not in {"acknowledge", "resolve", "false-positive"}:
        raise HTTPException(status_code=400, detail="Unsupported action")
    status = "ACKNOWLEDGED" if action == "acknowledge" else "RESOLVED"
    note = body.get("operator_note")
    with _store_lock:
        item = _store["events"].get(event_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Event not found")
        item["status"] = status
        if note is not None:
            item["operator_note"] = note
        _save_store()
    return item


@app.get("/incidents")
async def list_incidents(limit: int = Query(200, ge=1, le=500)):
    with _store_lock:
        items = sorted(_store["events"].values(), key=lambda e: e.get("timestamp_utc", ""), reverse=True)[:limit]
    return [
        {
            "incident_id": r["event_id"],
            "camera_id": r["camera_id"],
            "last_seen": r["timestamp_utc"],
            "severity": r["severity"],
            "status": r["status"],
            "title": r["explanation"],
            "event_count": 1,
            "event_ids": [r["event_id"]],
        }
        for r in items
    ]


@app.delete("/incidents")
async def clear_incidents(confirm: bool = Query(False)):
    if not confirm:
        raise HTTPException(status_code=400, detail="Pass ?confirm=true to clear history")
    with _store_lock:
        count = len(_store["events"])
        _store["events"].clear()
        _save_store()
    return {"events_cleared": count, "incidents_cleared": count}


@app.get("/watchlist/plates")
async def list_plates():
    with _store_lock:
        return sorted(_store["plates"].values(), key=lambda p: p.get("created_utc", ""), reverse=True)


@app.put("/watchlist/plates/{plate}")
async def upsert_plate(plate: str, body: dict = Body(default={})):
    norm = plate.strip().upper()
    with _store_lock:
        _store["plates"][norm] = {
            "plate": norm,
            "category": str(body.get("category") or "watchlist"),
            "notes": body.get("notes"),
            "active": int(bool(body.get("active", True))),
            "created_utc": _utc_now(),
        }
        _save_store()
    return {"plate": norm, "saved": True}


@app.delete("/watchlist/plates/{plate}")
async def delete_plate(plate: str):
    with _store_lock:
        _store["plates"].pop(plate.strip().upper(), None)
        _save_store()
    return {"deleted": True}


@app.get("/face-gallery/persons")
async def list_persons():
    with _store_lock:
        return sorted(_store["persons"].values(), key=lambda p: p.get("created_utc", ""), reverse=True)


@app.websocket("/live/events")
async def ws_events(websocket: WebSocket):
    await websocket.accept()
    _ws_clients.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        if websocket in _ws_clients:
            _ws_clients.remove(websocket)
