"""
IBVAP FastAPI Main Application
Manages the CV pipeline as a background thread and serves the API + frontend.
"""

import asyncio
import os
import sys
import time
import threading
import uuid
import cv2
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import Database, SyncDatabase
from backend.app.routes import router, set_dependencies
from backend.app.websocket import ws_manager
from backend.app.models import IntrusionEventSchema
from ai.sources.video_source import create_source
from ai.pipeline.detector import Detector
from ai.tracking.tracker import annotate_frame
from ai.zones.zone_manager import ZoneManager
from ai.evidence import EvidenceManager
from backend.app.camera_manager import CameraManager
from backend.app.integrity import AuditChain
from backend.app.c2_sync import C2SyncConfig, C2SyncService

# Load environment
load_dotenv(PROJECT_ROOT / ".env.example")
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Configuration from environment
MODEL_NAME = os.getenv("MODEL_NAME", "yolo26s.pt")
CONFIDENCE = float(os.getenv("CONFIDENCE_THRESHOLD", "0.4"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "640"))
DETECTION_STRIDE = int(os.getenv("DETECTION_STRIDE", "2"))
DEVICE = os.getenv("DEVICE", "auto")
SOURCE_TYPE = os.getenv("SOURCE_TYPE", "file")
VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "data/videos/demo.mp4")
CAMERA_ID = os.getenv("CAMERA_ID", "demo_cam_01")
ZONE_CONFIG = os.getenv("ZONE_CONFIG", "configs/zones.json")
DATABASE_PATH = os.getenv("DATABASE_PATH", "data/events.db")
CAMERA_CONFIG = os.getenv("CAMERA_CONFIG", "configs/cameras.json")
C2_SYNC_ENABLED = os.getenv("C2_SYNC_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
C2_ENDPOINT = os.getenv("C2_ENDPOINT", "").strip()
C2_TOKEN = os.getenv("C2_TOKEN", "")
C2_POLL_SECONDS = float(os.getenv("C2_POLL_SECONDS", "5"))
C2_TIMEOUT_SECONDS = float(os.getenv("C2_TIMEOUT_SECONDS", "5"))

# Resolve paths relative to project root
VIDEO_SOURCE_PATH = str(PROJECT_ROOT / VIDEO_SOURCE) if SOURCE_TYPE == "file" else VIDEO_SOURCE
ZONE_CONFIG_PATH = str(PROJECT_ROOT / ZONE_CONFIG)
DATABASE_ABS_PATH = str(PROJECT_ROOT / DATABASE_PATH)
CAMERA_CONFIG_PATH = PROJECT_ROOT / CAMERA_CONFIG
OUTPUT_DIR = str(PROJECT_ROOT / "outputs")

# Shared pipeline state (thread-safe via GIL for simple reads/writes)
pipeline_state = {
    "model_name": MODEL_NAME,
    "device": "unknown",
    "gpu_available": False,
    "gpu_name": None,
    "gpu_memory_gb": None,
    "source_status": "stopped",
    "source_type": SOURCE_TYPE,
    "source_uri": VIDEO_SOURCE,
    "camera_id": CAMERA_ID,
    "fps": 0.0,
    "latency_ms": 0.0,
    "frame_count": 0,
    "detection_count": 0,
    "frame_width": 0,
    "frame_height": 0,
    "native_fps": 0.0,
    "latest_frame_jpeg": None,
}

# Event queue for WebSocket broadcasting (thread → async)
event_queue: asyncio.Queue = None  # initialized in lifespan
event_loop: asyncio.AbstractEventLoop = None

# Database instances
db_async: Database = None
db_sync: SyncDatabase = None

# Pipeline control
pipeline_running = False
pipeline_thread: threading.Thread = None
camera_manager: CameraManager = None
c2_sync_service: C2SyncService = None


def run_pipeline():
    """
    Main CV pipeline loop — runs in a background thread.
    Processes video frames, runs detection+tracking, checks zones,
    generates events, saves annotated output.
    """
    global pipeline_running

    print("\n[Pipeline] Starting CV pipeline...")
    print(f"[Pipeline] Source: {SOURCE_TYPE} → {VIDEO_SOURCE_PATH}")
    print(f"[Pipeline] Zone config: {ZONE_CONFIG_PATH}")

    try:
        # Initialize video source
        source = create_source(SOURCE_TYPE, VIDEO_SOURCE_PATH)
        w, h = source.get_frame_size()
        native_fps = source.get_fps()
        total_frames = source.get_total_frames()

        pipeline_state["frame_width"] = w
        pipeline_state["frame_height"] = h
        pipeline_state["native_fps"] = native_fps
        pipeline_state["source_status"] = "running"

        print(f"[Pipeline] Video: {w}x{h} @ {native_fps:.1f} FPS, {total_frames} frames")

        # Initialize detector
        detector = Detector(
            model_name=MODEL_NAME,
            confidence=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            stride=DETECTION_STRIDE,
        )

        # Update pipeline state with device info
        device_info = detector.get_device_info()
        pipeline_state["device"] = device_info["device"]
        pipeline_state["gpu_available"] = device_info["gpu_available"]
        pipeline_state["gpu_name"] = device_info.get("gpu_name")
        pipeline_state["gpu_memory_gb"] = device_info.get("gpu_memory_gb")

        # Initialize zone manager
        zone_mgr = ZoneManager(ZONE_CONFIG_PATH, camera_id=CAMERA_ID)

        # Initialize sync database for this thread
        db_sync = SyncDatabase(DATABASE_ABS_PATH)
        db_sync.init()

        # Output video writer and bounded evidence buffer
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        output_path = os.path.join(OUTPUT_DIR, "annotated_output.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(output_path, fourcc, native_fps, (w, h))
        evidence_manager = EvidenceManager(os.path.join(OUTPUT_DIR, "evidence"), native_fps)
        print(f"[Pipeline] Output video: {output_path}")

        # Processing loop
        fps_counter = 0
        fps_timer = time.perf_counter()
        current_fps = 0.0
        frame_interval = 1.0 / native_fps if native_fps > 0 else 1.0 / 30.0
        loop_count = 0
        first_pass = True  # Only write output video on first pass

        while pipeline_running:
            ret, frame = source.read()
            if not ret or frame is None:
                loop_count += 1
                print(f"[Pipeline] End of video source (loop {loop_count}), restarting...")
                # Release and reopen for looping
                source.release()
                if first_pass:
                    out_writer.release()
                    print(f"[Pipeline] Annotated output saved to {output_path}")
                    first_pass = False
                # A live source is retried with its original URI; file sources loop.
                source = create_source(SOURCE_TYPE, VIDEO_SOURCE_PATH)
                # Reset zone and tracker state for clean loop
                zone_mgr.reset()
                detector._frame_counter = 0
                detector._last_detections = []
                # Re-initialize tracker by resetting model tracking state
                detector.model.predictor = None
                continue

            frame_start = time.perf_counter()

            # Run detection + tracking
            batch = detector.detect(frame)
            detections = batch.detections

            # Check zone intrusions
            events = zone_mgr.check_intrusions(detections, evaluate_motion=batch.inferred)

            # Draw zones on frame
            annotated = zone_mgr.draw_zones(frame)

            # Draw detection annotations
            annotated = annotate_frame(annotated, detections, fps=current_fps)
            evidence_manager.add_frame(frame)

            # Encode frame as JPEG for live streaming
            _, jpeg_buffer = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75]
            )
            pipeline_state["latest_frame_jpeg"] = jpeg_buffer.tobytes()

            # Write to output video (first pass only)
            if first_pass:
                out_writer.write(annotated)

            # Process events
            for ev in events:
                event_dict = {
                    "event_id": ev.event_id,
                    "event_type": ev.event_type,
                    "timestamp_utc": ev.timestamp_utc,
                    "camera_id": ev.camera_id,
                    "track_id": ev.track_id,
                    "object_type": ev.object_type,
                    "confidence": ev.confidence,
                    "zone_id": ev.zone_id,
                    "severity": ev.severity,
                    "explanation": ev.explanation,
                    "status": ev.status,
                    "score": ev.score,
                }
                event_dict["evidence_path"] = evidence_manager.capture(event_dict, annotated)
                # Persist to SQLite
                db_sync.insert_event(event_dict)
                print(f"[EVENT] {ev.explanation}")

                # Queue for WebSocket broadcast
                if event_queue is not None and event_loop is not None:
                    event_loop.call_soon_threadsafe(_queue_event, event_dict)

            # FPS calculation
            fps_counter += 1
            elapsed = time.perf_counter() - fps_timer
            if elapsed >= 1.0:
                current_fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = time.perf_counter()

            # Update shared state
            pipeline_state["fps"] = current_fps
            pipeline_state["latency_ms"] = detector.metrics.latency_ms
            pipeline_state["frame_count"] = detector.metrics.frame_count
            pipeline_state["detection_count"] = detector.metrics.detection_count

            # Frame pacing — sleep to match native video FPS
            frame_elapsed = time.perf_counter() - frame_start
            sleep_time = frame_interval - frame_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        # Cleanup
        source.release()
        out_writer.release()
        evidence_manager.close()
        db_sync.close()
        pipeline_state["source_status"] = "stopped"
        print(f"[Pipeline] Finished. Output saved to {output_path}")

    except FileNotFoundError as e:
        print(f"[Pipeline] ERROR: {e}")
        print(f"[Pipeline] Please place a video file at: {VIDEO_SOURCE_PATH}")
        pipeline_state["source_status"] = "error"
    except Exception as e:
        print(f"[Pipeline] ERROR: {e}")
        import traceback
        traceback.print_exc()
        pipeline_state["source_status"] = "error"


async def event_broadcaster():
    """Async task that reads events from the queue and broadcasts via WebSocket."""
    while True:
        try:
            event_data = await event_queue.get()
            await ws_manager.broadcast_event(event_data)
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"[WebSocket] Broadcast error: {e}")


async def c2_health_event_monitor():
    """Persist C2 disconnection as a first-class operational incident."""
    last_emitted = 0.0
    while True:
        try:
            await asyncio.sleep(10)
            if c2_sync_service is None or not c2_sync_service.config.enabled:
                continue
            status = await c2_sync_service.status()
            disconnected = not status.get("operational") or bool(status.get("last_error"))
            if not disconnected or time.monotonic() - last_emitted < 300:
                continue
            last_emitted = time.monotonic()
            timestamp = datetime.now(timezone.utc).isoformat()
            event_id = str(uuid.uuid4())
            payload = IntrusionEventSchema(
                event_id=event_id, event_type="system_health_alert", timestamp_utc=timestamp,
                camera_id="system", track_id=-1, object_type="system", confidence=1.0,
                zone_id="c2_disconnected", severity="HIGH", score=82,
                explanation="C2 synchronization is configured but disconnected; local evidence remains authoritative",
                timestamp=timestamp, description="C2 synchronization is unavailable",
                metadata={"rule_id": "c2_disconnected", "health_signal": "c2_disconnected",
                          "incident_id": "inc-c2-connectivity", "cues": status,
                          "operator_action": "Check the C2 endpoint, token, and network path"},
            )
            await db_async.insert_event(payload)
            await ws_manager.broadcast_event(payload.model_dump())
        except asyncio.CancelledError:
            break
        except Exception as error:
            print(f"[Health] C2 health monitor error: {error}")


def _queue_event(event_data: dict) -> None:
    """Runs on FastAPI's loop; safe bridge from the CV thread."""
    try:
        event_queue.put_nowait(event_data)
    except asyncio.QueueFull:
        print("[WebSocket] Event queue full; dropping live broadcast (event persisted).")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — init DB, start pipeline, cleanup."""
    global db_async, event_queue, event_loop, pipeline_running, pipeline_thread, camera_manager, c2_sync_service

    # Initialize async database
    db_async = Database(DATABASE_ABS_PATH)
    await db_async.init()

    # Initialize event queue
    event_queue = asyncio.Queue(maxsize=100)
    event_loop = asyncio.get_running_loop()

    # Start event broadcaster
    broadcaster_task = asyncio.create_task(event_broadcaster())
    c2_health_task = asyncio.create_task(c2_health_event_monitor())

    c2_sync_service = C2SyncService(db_async, C2SyncConfig(
        enabled=C2_SYNC_ENABLED,
        endpoint=C2_ENDPOINT,
        token=C2_TOKEN,
        poll_seconds=C2_POLL_SECONDS,
        request_timeout_seconds=C2_TIMEOUT_SECONDS,
    ))
    c2_sync_service.start()

    def publish_from_worker(event_data: dict) -> None:
        event_loop.call_soon_threadsafe(_queue_event, event_data)
        event_loop.call_soon_threadsafe(c2_sync_service.notify)

    settings = {
        "model_name": MODEL_NAME, "confidence": CONFIDENCE, "imgsz": IMAGE_SIZE,
        "device": DEVICE, "stride": DETECTION_STRIDE, "database_path": DATABASE_PATH,
        "c2_sync_enabled": c2_sync_service.operational,
    }
    audit_chain = AuditChain(str(PROJECT_ROOT / "data" / "audit_chain.jsonl"))
    camera_manager = CameraManager(PROJECT_ROOT, CAMERA_CONFIG_PATH, settings, publish_from_worker, audit_chain)
    set_dependencies(db_async, camera_manager.states, camera_manager, c2_sync_service)
    camera_manager.start()

    print("[App] IBVAP backend started")
    print(f"[App] Dashboard: http://localhost:{os.getenv('PORT', '8000')}")

    yield

    # Shutdown
    if camera_manager:
        camera_manager.stop()
    if c2_sync_service:
        await c2_sync_service.stop()
    broadcaster_task.cancel()
    c2_health_task.cancel()
    await db_async.close()
    print("[App] Shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="IBVAP — Intelligent Border Video Analytics Platform",
    description="Phase 1: Detection, Tracking & Zone Intrusion",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configured via environment (defaults to local dashboard origins)
_cors_raw = os.getenv("CORS_ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
_cors_origins = [origin.strip() for origin in _cors_raw.split(",") if origin.strip()]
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
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=401, content={"detail": "Unauthorized: valid API_AUTH_TOKEN required"})
    return await call_next(request)

# Include REST routes
app.include_router(router)

# Serve frontend static files
FRONTEND_DIR = str(PROJECT_ROOT / "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

EVIDENCE_DIR = os.path.join(OUTPUT_DIR, "evidence")
os.makedirs(EVIDENCE_DIR, exist_ok=True)
app.mount("/evidence", StaticFiles(directory=EVIDENCE_DIR), name="evidence")


@app.get("/")
async def serve_dashboard():
    """Serve the dashboard HTML."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "IBVAP API is running. Frontend not found."}


@app.websocket("/live/events")
async def websocket_events(websocket: WebSocket):
    """WebSocket endpoint for live event streaming."""
    await ws_manager.connect(websocket)
    try:
        while True:
            # Keep connection alive, wait for client messages (ping/pong)
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)
