"""Lightweight Cloud Run entrypoint for the IBVAP Command Center dashboard.

Runs without heavy GPU/ML packages (PyTorch, Ultralytics, OpenCV, EasyOCR) or
native libsqlite3 so it runs cleanly on Cloud Run Starter Tier's python313
--no-build runtime while full edge AI runs on GPU hosts.
"""

from __future__ import annotations

import html
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.app.qr_pair import qr_pair_store, resolve_pair_base_url
from integrations.adapters.registry_status import get_integrations_status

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


def _initial_cameras() -> dict[str, dict]:
    data = _load_json(CAMERAS_FILE, {"cameras": []})
    items = data.get("cameras", []) if isinstance(data, dict) else []
    return {str(c["camera_id"]): dict(c) for c in items if isinstance(c, dict) and c.get("camera_id")}


def _initial_zones(cams: dict[str, dict]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for cid, cfg in cams.items():
        path = _safe_zone_path(cfg)
        result[cid] = _load_json(path, {"camera_id": cid, "zones": [], "lines": [], "rules": {}})
    return result


def _safe_zone_path(cfg: dict) -> Path:
    raw = str(cfg.get("zone_config") or "").strip()
    if raw:
        candidate = (PROJECT_ROOT / raw).resolve()
        if candidate.is_relative_to(PROJECT_ROOT.resolve()) and candidate.exists():
            return candidate
    return DEFAULT_ZONES_FILE


_store_lock = threading.Lock()
_base_cams = _initial_cameras()
_store: dict[str, Any] = {
    "events": {},
    "plates": {},
    "persons": {},
    "cameras": _base_cams,
    "zones": _initial_zones(_base_cams),
    "active_ids": [cid for cid, c in _base_cams.items() if c.get("enabled")][:4],
}
if not _store["active_ids"]:
    _store["active_ids"] = list(_base_cams.keys())[:4]

if STATE_PATH.exists():
    _loaded = _load_json(STATE_PATH, {})
    if isinstance(_loaded, dict):
        for _key in ("events", "plates", "persons", "cameras", "zones"):
            if isinstance(_loaded.get(_key), dict):
                _store[_key] = _loaded[_key]
        if isinstance(_loaded.get("active_ids"), list):
            _store["active_ids"] = _loaded["active_ids"]


def _save_store() -> None:
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps(_store), encoding="utf-8")
    except OSError:
        pass


_ws_clients: list[WebSocket] = []


def _camera_state(cfg: dict, is_active: bool = False) -> dict:
    cid = str(cfg.get("camera_id"))
    return {
        "camera_id": cid,
        "name": cfg.get("name") or cid,
        "source_type": cfg.get("source_type", "file"),
        "source_uri": cfg.get("source_uri", ""),
        "zone_config": cfg.get("zone_config", ""),
        "resolution": cfg.get("resolution", "Cloud Standby"),
        "priority": cfg.get("priority", "NORMAL"),
        "ai_target_fps": cfg.get("ai_target_fps", 0),
        "enabled": bool(cfg.get("enabled", False)),
        "status": "running" if is_active else "saved",
        "source_status": "cloud_standby" if is_active else "saved",
        "ai_active": False,
        "preview_only": True,
        "input_fps": 0,
        "display_fps": 0,
        "ai_fps": 0,
        "visible_face_count": 0,
        "crowd_surge_status": "cloud standby",
        "last_error": "Cloud Command Center mode — connect an RTX/CUDA edge node for live YOLO26 video inference.",
        "last_frame_utc": None,
        "analytics_status": {"cloud_mode": "standby"},
    }


def _standby_svg(cfg: dict) -> bytes:
    name = html.escape(str(cfg.get("name") or cfg.get("camera_id") or "Camera"))
    cid = html.escape(str(cfg.get("camera_id") or ""))
    src_type = html.escape(str(cfg.get("source_type") or "file").upper())
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f7f5ee"/>
      <stop offset="55%" stop-color="#e5ece4"/>
      <stop offset="100%" stop-color="#dce6da"/>
    </linearGradient>
    <linearGradient id="arc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#d6be76" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#3c4532" stop-opacity="0.08"/>
    </linearGradient>
  </defs>
  <rect width="640" height="360" rx="18" fill="url(#bg)"/>
  <circle cx="560" cy="40" r="140" fill="none" stroke="url(#arc)" stroke-width="1.5"/>
  <circle cx="520" cy="10" r="105" fill="none" stroke="url(#arc)" stroke-width="1"/>
  <circle cx="90" cy="340" r="120" fill="rgba(255,255,255,0.42)"/>
  <rect x="22" y="20" width="144" height="28" rx="14" fill="#3c4532"/>
  <circle cx="38" cy="34" r="4" fill="#d6be76"/>
  <text x="50" y="38" fill="#f7f5ee" font-family="Plus Jakarta Sans,system-ui,Segoe UI,sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.05em">CLOUD STANDBY</text>
  <rect x="115" y="128" width="410" height="114" rx="20" fill="rgba(255,254,250,0.72)" stroke="rgba(255,255,255,0.9)" stroke-width="1.5"/>
  <text x="320" y="170" text-anchor="middle" fill="#1f241c" font-family="Plus Jakarta Sans,system-ui,Segoe UI,sans-serif" font-size="22" font-weight="700">{name}</text>
  <text x="320" y="196" text-anchor="middle" fill="#3c4532" font-family="ui-monospace,Menlo,monospace" font-size="12.5" font-weight="600">{cid} · {src_type}</text>
  <text x="320" y="222" text-anchor="middle" fill="#4e564a" font-family="Plus Jakarta Sans,system-ui,Segoe UI,sans-serif" font-size="11.5">Connect an RTX/CUDA edge node for live video &amp; YOLO26 inference</text>
</svg>"""
    return svg.encode("utf-8")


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


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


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
    with _store_lock:
        cam_count = len(_store["cameras"])
        active_count = len(_store["active_ids"])
        event_count = len(_store["events"])
    return {
        "status": "online",
        "mode": "cloud_command_center",
        "gpu_name": "Cloud Run (CPU — Edge AI runs on GPU host)",
        "camera_count": cam_count,
        "online_cameras": active_count,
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
    with _store_lock:
        active = set(_store["active_ids"])
        return [_camera_state(cfg, cid in active) for cid, cfg in _store["cameras"].items()]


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


@app.get("/rule-templates")
async def rule_templates():
    return [
        {"id": "gate", "name": "Gate Tripwire", "description": "Directional entry/exit line crossing"},
        {"id": "restricted", "name": "Restricted Zone", "description": "Polygon intrusion & loitering"},
        {"id": "road", "name": "Road / Vehicle", "description": "Stopped vehicle & wrong-direction cues"},
    ]


@app.get("/cameras")
async def list_cameras():
    with _store_lock:
        active = set(_store["active_ids"])
        return [_camera_state(cfg, cid in active) for cid, cfg in _store["cameras"].items() if cid in active]


@app.get("/camera-catalog")
async def camera_catalog():
    with _store_lock:
        active = set(_store["active_ids"])
        return [_camera_state(cfg, cid in active) for cid, cfg in _store["cameras"].items()]


@app.post("/cameras")
async def add_camera(camera: dict = Body(...)):
    cid = str(camera.get("camera_id") or "").strip()
    if not cid:
        raise HTTPException(status_code=422, detail="camera_id is required")
    with _store_lock:
        if cid in _store["cameras"]:
            raise HTTPException(status_code=422, detail=f"Camera '{cid}' already exists")
        _store["cameras"][cid] = dict(camera, camera_id=cid)
        _store["zones"].setdefault(cid, {"camera_id": cid, "zones": [], "lines": [], "rules": {}})
        if cid not in _store["active_ids"]:
            _store["active_ids"].append(cid)
        _save_store()
        uri = str(camera.get("source_uri") or "").strip()
        if uri.startswith("qr_stream://"):
            qr_pair_store.bind_camera(uri[len("qr_stream://"):].strip(), cid)
        return _camera_state(_store["cameras"][cid], True)


@app.post("/cameras/qr-pair")
async def create_qr_pair_cloud(request: Request, payload: dict = Body(default={})):
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    base_url = resolve_pair_base_url(proto, host)
    return qr_pair_store.create_session(
        base_url=base_url,
        name=str(payload.get("name") or ""),
        camera_id=str(payload.get("camera_id") or ""),
    )


@app.get("/cameras/qr-pair/{token}")
async def get_qr_pair_cloud(token: str):
    sess = qr_pair_store.get_session(token)
    if sess is None:
        raise HTTPException(status_code=404, detail="QR pairing session not found or expired")
    return sess


@app.post("/cameras/qr-pair/{token}/frame")
async def upload_qr_pair_frame_cloud(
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


@app.get("/cameras/qr-pair/{token}/frame")
async def get_qr_pair_frame_cloud(token: str):
    frame = qr_pair_store.get_latest_frame(token)
    if not frame:
        raise HTTPException(status_code=404, detail="No frame received yet")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/cameras/qr-pair/{token}/url")
async def set_qr_pair_url_cloud(token: str, payload: dict = Body(...)):
    try:
        sess = qr_pair_store.set_stream_url(token, str(payload.get("stream_url") or ""))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    if sess is None:
        raise HTTPException(status_code=404, detail="QR pairing session not found or expired")
    return sess


@app.get("/mobile-cam/{token}")
async def serve_mobile_cam_page_cloud(token: str):
    page = FRONTEND_DIR / "mobile_cam.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="Mobile camera page missing")
    return FileResponse(str(page), media_type="text/html")


@app.get("/integrations")
async def list_integrations_cloud():
    from ai.plugins import plugin_hub

    status = get_integrations_status()
    adapters = plugin_hub.adapter_statuses()
    status["adapters"] = adapters
    status["adapter_count"] = len(plugin_hub.adapters)
    with _store_lock:
        toggles = dict(_store.get("integration_toggles") or {})
    for item in status.get("integrations", []):
        iid = item["id"]
        item["enabled"] = bool(toggles.get(iid, False))
        item["adapter_available"] = bool((adapters.get(iid) or {}).get("available", False))
    status["enabled_count"] = sum(1 for item in status.get("integrations", []) if item.get("enabled"))
    return status


@app.post("/integrations/{integration_id}/toggle")
async def toggle_integration_cloud(integration_id: str, payload: dict = Body(...)):
    from ai.plugins import plugin_hub

    adapter = plugin_hub.get(integration_id)
    if adapter is None:
        raise HTTPException(status_code=404, detail=f"Integration '{integration_id}' not found")
    enabled = bool(payload.get("enabled", True))
    with _store_lock:
        toggles = dict(_store.get("integration_toggles") or {})
        toggles[integration_id] = enabled
        _store["integration_toggles"] = toggles
        _save_store()
    return {"id": integration_id, "enabled": enabled, "adapter": adapter.status()}


@app.post("/integrations/{integration_id}/check")
async def check_integration_cloud(integration_id: str):
    from ai.plugins import plugin_hub

    adapter = plugin_hub.get(integration_id)
    if adapter is None:
        raise HTTPException(status_code=404, detail=f"Integration '{integration_id}' not found")
    with _store_lock:
        enabled = bool((_store.get("integration_toggles") or {}).get(integration_id, False))
    return {"id": integration_id, "enabled": enabled, "checked_at": _utc_now(), **adapter.status()}


@app.get("/search")
async def search_events_cloud(
    q: str = Query("", max_length=200),
    camera_id: str | None = None,
    severity: str | None = None,
    limit: int = Query(50, ge=1, le=200),
):
    from ai.plugins import plugin_hub

    terms = [t for t in q.strip().lower().split() if t]
    with _store_lock:
        rows = list(_store["events"].values())
    results = []
    for ev in rows:
        if camera_id and ev.get("camera_id") != camera_id:
            continue
        if severity and str(ev.get("severity", "")).lower() != severity.lower():
            continue
        blob = " ".join([
            str(ev.get("event_type", "")),
            str(ev.get("camera_id", "")),
            str(ev.get("severity", "")),
            str(ev.get("explanation", "")),
            str(ev.get("status", "")),
            json.dumps(ev.get("metadata") or {}),
        ]).lower()
        if terms and not all(t in blob for t in terms):
            continue
        item = dict(ev)
        score = 1.0 if not terms else sum(blob.count(t) for t in terms) / max(1, len(terms))
        item["search_score"] = round(min(1.0, score / 2.0 + 0.5), 3) if terms else 1.0
        results.append(item)
    results.sort(key=lambda r: (r["search_score"], r.get("timestamp_utc", "")), reverse=True)
    mode = "siglip_qdrant" if (plugin_hub.semantic_search and plugin_hub.semantic_search.is_available()) else "indexed_keyword"
    return {"query": q, "mode": mode, "count": len(results[:limit]), "results": results[:limit]}


@app.get("/training/datasets")
async def list_training_datasets_cloud():
    manifest = PROJECT_ROOT / "training" / "datasets_manifest.json"
    return _load_json(manifest, {"datasets": []})


@app.put("/cameras/{camera_id}")
async def update_camera(camera_id: str, changes: dict = Body(...)):
    with _store_lock:
        cfg = _store["cameras"].get(camera_id)
        if cfg is None:
            raise HTTPException(status_code=404, detail="Camera not found")
        cfg.update(changes)
        cfg["camera_id"] = camera_id
        _save_store()
        return _camera_state(cfg, camera_id in _store["active_ids"])


@app.delete("/cameras/{camera_id}")
async def remove_camera(camera_id: str):
    with _store_lock:
        if camera_id not in _store["cameras"]:
            raise HTTPException(status_code=404, detail="Camera not found")
        _store["cameras"].pop(camera_id, None)
        _store["zones"].pop(camera_id, None)
        _store["active_ids"] = [c for c in _store["active_ids"] if c != camera_id]
        _save_store()
    return {"deleted": True, "camera_id": camera_id}


@app.post("/cameras/test-source")
async def test_source(payload: dict = Body(...)):
    uri = str(payload.get("source_uri") or "").strip()
    if not uri:
        raise HTTPException(status_code=422, detail="source_uri is required")
    return {
        "ok": False,
        "detail": "Direct camera stream probing is disabled in Cloud Standby mode. Register the feed and connect an RTX/CUDA edge node to stream live video.",
    }


@app.post("/cameras/{camera_id}/activate")
async def activate_camera(camera_id: str):
    with _store_lock:
        cfg = _store["cameras"].get(camera_id)
        if cfg is None:
            raise HTTPException(status_code=404, detail="Camera not found")
        if camera_id not in _store["active_ids"]:
            _store["active_ids"].append(camera_id)
        _save_store()
        return _camera_state(cfg, True)


@app.post("/cameras/{camera_id}/deactivate")
async def deactivate_camera(camera_id: str):
    with _store_lock:
        cfg = _store["cameras"].get(camera_id)
        if cfg is None:
            raise HTTPException(status_code=404, detail="Camera not found")
        _store["active_ids"] = [c for c in _store["active_ids"] if c != camera_id]
        _save_store()
        return _camera_state(cfg, False)


@app.post("/cameras/{camera_id}/restart")
async def restart_camera(camera_id: str):
    with _store_lock:
        cfg = _store["cameras"].get(camera_id)
        if cfg is None:
            raise HTTPException(status_code=404, detail="Camera not found")
        if camera_id not in _store["active_ids"]:
            _store["active_ids"].append(camera_id)
        _save_store()
        return _camera_state(cfg, True)


@app.get("/cameras/{camera_id}/config")
async def get_camera_config(camera_id: str):
    with _store_lock:
        cfg = _store["cameras"].get(camera_id)
        if cfg is None:
            raise HTTPException(status_code=404, detail="Camera not found")
        return cfg


@app.get("/cameras/{camera_id}/zones")
async def get_camera_zones(camera_id: str):
    with _store_lock:
        if camera_id not in _store["cameras"]:
            raise HTTPException(status_code=404, detail="Camera not found")
        return _store["zones"].get(camera_id, {"camera_id": camera_id, "zones": [], "lines": [], "rules": {}})


@app.put("/cameras/{camera_id}/zones")
async def save_camera_zones(camera_id: str, config: dict = Body(...)):
    with _store_lock:
        if camera_id not in _store["cameras"]:
            raise HTTPException(status_code=404, detail="Camera not found")
        _store["zones"][camera_id] = config
        _save_store()
        return {"saved": True, "camera_id": camera_id, "zones": len(config.get("zones", [])), "lines": len(config.get("lines", []))}


@app.get("/media/videos")
async def list_videos():
    return []


@app.get("/live/frame/{camera_id}")
async def standby_frame(camera_id: str):
    frame = qr_pair_store.get_frame_by_camera(camera_id)
    if frame:
        return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    with _store_lock:
        cfg = _store["cameras"].get(camera_id) or {"camera_id": camera_id, "name": camera_id, "source_type": "cloud"}
    return Response(content=_standby_svg(cfg), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.get("/live/mjpeg/{camera_id}")
async def standby_mjpeg(camera_id: str):
    frame = qr_pair_store.get_frame_by_camera(camera_id)
    if frame:
        import asyncio as _asyncio

        async def _stream():
            previous = None
            while True:
                current = qr_pair_store.get_frame_by_camera(camera_id)
                if current and current is not previous:
                    previous = current
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + current + b"\r\n"
                await _asyncio.sleep(0.15)

        return StreamingResponse(_stream(), media_type="multipart/x-mixed-replace; boundary=frame")
    with _store_lock:
        cfg = _store["cameras"].get(camera_id) or {"camera_id": camera_id, "name": camera_id, "source_type": "cloud"}
    return Response(content=_standby_svg(cfg), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.get("/events")
async def list_events(limit: int = Query(50, ge=1, le=500)):
    with _store_lock:
        items = sorted(_store["events"].values(), key=lambda e: e.get("timestamp_utc", ""), reverse=True)
    return items[:limit]


@app.get("/events/{event_id}")
async def get_event(event_id: str):
    with _store_lock:
        item = _store["events"].get(event_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return item


@app.get("/events/{event_id}/clip-status")
async def clip_status(event_id: str):
    return {"ready": False, "state": "failed", "error": "Video clips are recorded on the edge GPU node."}


@app.post("/events/{event_id}/local-summary")
@app.get("/events/{event_id}/local-summary")
async def local_summary(event_id: str):
    with _store_lock:
        item = _store["events"].get(event_id)
    summary = item["explanation"] if item else "No event details found."
    return {"status": "done", "fallback": True, "summary": summary, "reason": "Cloud Command Center mode"}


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
        if item.get("status") == "RESOLVED" and status == "ACKNOWLEDGED":
            return item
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


@app.get("/incidents/{incident_id}")
async def get_incident(incident_id: str):
    with _store_lock:
        item = _store["events"].get(incident_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Incident not found")
    return {
        "incident_id": item["event_id"],
        "camera_id": item["camera_id"],
        "last_seen": item["timestamp_utc"],
        "severity": item["severity"],
        "status": item["status"],
        "summary": item["explanation"],
        "signals": [item["event_type"]],
        "priority_reasons": [],
        "event_count": 1,
        "event_ids": [item["event_id"]],
        "events": [item],
    }


@app.post("/incidents/{incident_id}/{action}")
async def update_incident(incident_id: str, action: str, body: dict = Body(default={})):
    updated = await update_event(incident_id, action, body)
    return {
        "incident_id": updated["event_id"],
        "status": updated["status"],
        "event_ids": [updated["event_id"]],
    }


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


@app.post("/face-gallery/enroll")
async def enroll_face_cloud():
    raise HTTPException(
        status_code=503,
        detail="Face embedding extraction (YuNet + SFace) runs on the local/edge server (backend/app/main.py). OpenCV and the 37 MB SFace ONNX model are excluded from the lightweight Cloud Standby runtime.",
    )


@app.delete("/face-gallery/persons/{person_id}", status_code=204)
async def remove_person_cloud(person_id: str):
    with _store_lock:
        if person_id not in _store["persons"]:
            raise HTTPException(status_code=404, detail="Person not found")
        _store["persons"].pop(person_id, None)
        _save_store()
    return Response(status_code=204)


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
