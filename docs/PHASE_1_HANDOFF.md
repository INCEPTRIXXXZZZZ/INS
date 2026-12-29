# IBVAP Phase 1 — Handoff Document

## What Works

### Core CV Pipeline
- **YOLO26 detection**: Person and vehicle detection using `yolo26s.pt` (default) or `yolo26n.pt` (fallback)
- **ByteTrack tracking**: Persistent object tracking with stable track IDs across frames
- **GPU acceleration**: Auto-detects NVIDIA CUDA GPU, falls back to CPU
- **Detection stride**: Configurable N-frame stride (default: every 2 frames) for performance tuning
- **Annotated output**: Bounding boxes, class labels, confidence scores, track IDs, FPS overlay

### Video Source Abstraction
- **MP4 file input**: Fully working — sequential frame processing for offline videos
- **Webcam support**: Structural implementation with threaded latest-frame capture
- **RTSP support**: Structural implementation with threaded latest-frame capture
- **Latest-frame approach**: Threaded reader for live sources prevents latency buildup

### Restricted Zone Intrusion
- **Polygon zone**: Loaded from `configs/zones.json`
- **Point-in-polygon**: Ray-casting algorithm on bottom-center of person bounding boxes
- **Transition detection**: Events fire only on outside→inside transitions
- **No duplicates**: Staying inside does not re-trigger events
- **Per-track cooldown**: Configurable cooldown prevents rapid re-triggering
- **Visual overlay**: Zone drawn on frame; turns red during active intrusion

### Event System
- **Pydantic schema**: Full event model with event_id, type, timestamp, track_id, zone_id, severity, explanation
- **SQLite persistence**: Events stored in `data/events.db`
- **WebSocket broadcast**: New events pushed to connected dashboard clients in real-time

### Backend API
- `GET /system/status` — Model, device, GPU, FPS, latency, source status
- `GET /cameras` — Demo camera info
- `GET /events` — All events, newest first (with pagination)
- `GET /events/{id}` — Single event lookup
- `GET /live/frame` — Latest annotated frame as JPEG
- `WS /live/events` — Real-time event stream

### Frontend Dashboard
- Dark UI with live video frame polling
- System status card (model, device, FPS, latency)
- Real-time event feed via WebSocket
- Historical event loading on startup

---

## Exact Commands to Run

### Install Dependencies
```bash
cd ibvap
pip install -r requirements.txt
```

### Run the Full App (Backend + Dashboard)
```bash
cd ibvap
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```
Then open: **http://localhost:8000**

### Run Standalone Demo Pipeline
```bash
cd ibvap
python scripts/run_demo.py --video data/videos/demo.mp4
```
Add `--show` flag to display video window during processing.

### Run Tests
```bash
cd ibvap
python -m pytest tests/ -v
```

### Windows One-Command Startup
```bash
scripts\start.bat
```

---

## Files / Components Created

| File | Purpose |
|------|---------|
| `ai/sources/video_source.py` | Video input abstraction (file/webcam/RTSP) |
| `ai/pipeline/detector.py` | YOLO26 detection with GPU, stride, diagnostics |
| `ai/tracking/tracker.py` | ByteTrack adapter + frame annotation |
| `ai/zones/zone_manager.py` | Zone loading, point-in-polygon, transition detection, cooldown |
| `backend/app/main.py` | FastAPI app, pipeline thread, event queue, lifespan |
| `backend/app/models.py` | Pydantic schemas (IntrusionEvent, SystemStatus, CameraInfo) |
| `backend/app/database.py` | SQLite async + sync database wrappers |
| `backend/app/routes.py` | REST API endpoints |
| `backend/app/websocket.py` | WebSocket connection manager |
| `frontend/index.html` | Dashboard HTML |
| `frontend/style.css` | Dark theme CSS |
| `frontend/app.js` | Client-side JS (polling, WebSocket, events) |
| `configs/zones.json` | Default zone configuration |
| `scripts/run_demo.py` | Standalone demo pipeline |
| `scripts/start.bat` | Windows startup script |
| `tests/test_zones.py` | Unit tests for zone logic + persistence |
| `requirements.txt` | Python dependencies |
| `.env.example` | Environment configuration template |
| `README.md` | Setup and usage instructions |

---

## Known Limitations

1. **Demo video required**: User must provide their own MP4 video at `data/videos/demo.mp4`
2. **Webcam/RTSP untested**: Structurally implemented but not tested in Phase 1
3. **Zone coordinates are static**: Must be manually configured in `zones.json` to match video
4. **No authentication**: API is open (by design for Phase 1)
5. **Single camera only**: One video source at a time
6. **Frame polling for video**: Dashboard polls `/live/frame` (not true video streaming)
7. **No evidence capture**: No screenshots or video clips saved for events
8. **SQLite only**: Not designed for high-concurrency production use

---

## Suggested Next Implementation Steps

### Phase 2 Priorities
1. **Multi-zone support** — Multiple restricted zones per camera
2. **Evidence capture** — Save screenshot + short video clip on intrusion
3. **Zone drawing UI** — Click-to-draw polygon zones on the video frame
4. **Loitering detection** — Track dwell time in zones
5. **Line-crossing detection** — Virtual tripwire with direction

### Phase 3 Priorities
6. **Multi-camera** — Support multiple video sources simultaneously
7. **RTSP testing** — Validate with real IP cameras
8. **Authentication** — JWT auth for API endpoints
9. **Email/SMS alerts** — Notification on intrusion events
10. **Direction detection** — Track movement direction across lines

### Infrastructure
11. **PostgreSQL migration** — Replace SQLite for production
12. **Video streaming** — MJPEG or WebRTC for true live video in dashboard
13. **Docker packaging** — Containerize for deployment
14. **Performance benchmarking** — Formal FPS/latency measurement on target hardware
# Current implementation addendum (2026-08-30)

The command centre now preserves registered camera settings and zones, supports RTSP edit/reconnect, and distinguishes full AI workers from low-rate preview workers. `max_active_ai_cameras` remains 2; configure `preview_fps` in `configs/cameras.json` for judge-facing 7–8 feed grids.

Rule configuration supports virtual polygons/tripwires plus `wrong_direction_vector`, `wrong_direction_cosine`, and `after_hours` time windows. Templates are served from `/rule-templates` and can be applied per camera from the dashboard.

Evidence integrity is SHA-256 chained and exposed at `/audit/verify`. Plate-watchlist storage/endpoints and the optional ANPR adapter are present, but OCR is intentionally inactive without a local PaddleOCR install and a readable plate model/data setup. Optional face/ReID/action/PTZ/thermal extensions are contracts only; no biometric, action, ONVIF, or thermal model is claimed active.
