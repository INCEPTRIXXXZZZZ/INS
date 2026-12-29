# IBVAP - Intelligent Border Video Analytics Platform

IBVAP includes temporal person-collapse and low-posture cues, unattended objects, animal filtering, stopped vehicles, crowd surge, entry/exit counts, camera-integrity alerts, trained fire/smoke detection, optional audio classification, incident correlation, Smart Focus, annotated evidence, and operational health alerts. See the [2026-09-08 feature audit](docs/FEATURE_AUDIT.md) for improvements, measured results, and remaining validation gaps; [Safety Suite](docs/SAFETY_SUITE.md) for demo steps; and [Capability Status](docs/CAPABILITY_STATUS.md) for scope.

## Current operational guide

Run the dashboard with the project environment, then open `http://127.0.0.1:8000` in the browser (`0.0.0.0` is only the server bind address). Register or edit feeds from the dashboard; a phone RTSP address can be changed there whenever Wi-Fi assigns a new address.

The RTX 4060 8 GB profile defaults to two independent AI feeds. Extra registered feeds use bounded latest-frame previews (8 FPS by default) and can be promoted with **Run AI on selected**. Each feed can be HIGH, NORMAL (reduced AI FPS), or PREVIEW ONLY; the dashboard exposes input/display/AI FPS, inference latency, dropped-frame count, queue size, and process/GPU metrics. The dashboard retains each camera's polygon/tripwire and shows source reconnect state and audit verification.

Rules are saved per camera in `configs/zones/`; use **Apply rule template** for gate, road, fence, or restricted-zone defaults. Evidence hashes are verified through `/audit/verify`.

IBVAP is offline-first: all camera analytics, alerts, evidence, SQLite storage, and the dashboard operate on the local machine/LAN. Optional upstream C2 delivery is disabled by default. When enabled with `C2_SYNC_ENABLED=true` and `C2_ENDPOINT`, events are locally persisted first, then delivered by a retrying async outbox with `PENDING`, `FAILED`, and `SYNCED` states. Check `/health/c2` or request an immediate retry with `POST /c2/retry`. Existing integration endpoints are `/events`, `/events/{id}`, `/cameras`, `/health/cameras`, and WebSocket `/live/events`; no duplicate `/api` pipeline is maintained.

Run the simple external command-centre console in another terminal:

```bash
python tools/c2_demo_client.py --url ws://127.0.0.1:8000/live/events
```

Operator workflow uses `NEW → ACKNOWLEDGED → RESOLVED`, recording acknowledgement/resolution timestamps and an optional note. Use `POST /events/{id}/acknowledge` and `POST /events/{id}/resolve` with `{"operator_note":"..."}`. Every incident gets an immediate snapshot and a bounded rolling clip (5 seconds before and 5 seconds after) encoded off the inference thread. `/health/system` exposes CPU, RAM, GPU memory, camera totals, and event totals; `/health/cameras` exposes camera connectivity, input/display/AI FPS, reconnects, last-frame time, and analytics status.

Optional ANPR and consented face recognition require enabling camera settings and supplying readable references/local model dependencies. Person Gallery supports browser enrollment. Anonymous cross-camera ReID, a dedicated trained fight-action classifier, ONVIF/PTZ actuation, and thermal-specific detection are not implemented production capabilities. See [capability status](docs/CAPABILITY_STATUS.md).

## Phase 1: Detection, Tracking & Zone Intrusion

A local, GPU-accelerated video analytics platform that:
- Detects and tracks **people and vehicles** using YOLO26 + ByteTrack
- Monitors a configurable **restricted zone** polygon
- Generates **intrusion events** when a person enters the zone
- Provides a **real-time dashboard** and REST/WebSocket API

### Hardware Requirements
- Windows 10/11
- NVIDIA GPU with CUDA support (tested on RTX 4060 Laptop)
- 8+ GB VRAM recommended
- 16+ GB RAM
- Python 3.11+

### Tech Stack
| Component | Technology |
|-----------|-----------|
| Detection | Ultralytics YOLO26 (yolo26s.pt / yolo26n.pt) |
| Tracking | ByteTrack (via Ultralytics) |
| Backend | FastAPI + Uvicorn |
| Database | SQLite (aiosqlite) |
| Frontend | Vanilla HTML/CSS/JS |
| GPU | NVIDIA CUDA via PyTorch |

---

## Quick Start

### 1. Clone & Install

```bash
cd ibvap
pip install -r requirements.txt
```

### 2. Configure

```bash
# Copy environment template
copy .env.example .env

# Edit .env to set your video path:
# VIDEO_SOURCE=data/videos/your_video.mp4
```

### 3. Place a Demo Video

Put an MP4 video (with people/vehicles) in:
```
ibvap/data/videos/demo.mp4
```

### 4. Run the Dashboard

```bash
# Option A: Fast restart in PowerShell (existing .venv)
.\scripts\start.ps1

# Option B: Direct command, also works if PowerShell script execution is restricted
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser.

Use `scripts\start.bat` for initial environment/dependency setup, not every demo restart.

### 5. Run the Standalone Demo

To process a video without the server:
```bash
python scripts/run_demo.py --video data/videos/demo.mp4 --show
```

### 6. Run Tests

```bash
python -m pytest tests/ -v
```

---

## Configuration

### Environment Variables (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `yolo26s.pt` | YOLO model (yolo26s.pt or yolo26n.pt) |
| `CONFIDENCE_THRESHOLD` | `0.4` | Detection confidence threshold |
| `IMAGE_SIZE` | `640` | Inference image size |
| `DETECTION_STRIDE` | `2` | Run detection every N frames |
| `DEVICE` | `auto` | Inference device (auto/cuda/cpu) |
| `SOURCE_TYPE` | `file` | Source type (file/webcam/rtsp) |
| `VIDEO_SOURCE` | `data/videos/demo.mp4` | Video file path |

### Zone Configuration (`configs/zones.json`)

```json
{
  "camera_id": "demo_cam_01",
  "cooldown_seconds": 30,
  "zones": [
    {
      "id": "restricted_zone_1",
      "name": "Restricted Area",
      "type": "restricted",
      "points": [[100,100], [500,100], [500,400], [100,400]]
    }
  ]
}
```

Adjust the `points` array to match your video's restricted area.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/system/status` | System status & metrics |
| `GET` | `/cameras` | Camera/source info |
| `GET` | `/events` | All events (newest first) |
| `GET` | `/events/{id}` | Single event by ID |
| `GET` | `/live/frame` | Latest annotated frame (JPEG) |
| `WS` | `/live/events` | Real-time event stream |

---

## Project Structure

```
ibvap/
├── ai/
│   ├── sources/video_source.py    # Video input abstraction
│   ├── pipeline/detector.py       # YOLO26 detection
│   ├── tracking/tracker.py        # ByteTrack + annotation
│   └── zones/zone_manager.py      # Zone intrusion logic
├── backend/app/
│   ├── main.py                    # FastAPI app + pipeline
│   ├── models.py                  # Pydantic schemas
│   ├── database.py                # SQLite persistence
│   ├── routes.py                  # REST endpoints
│   └── websocket.py               # WebSocket manager
├── frontend/
│   ├── index.html                 # Dashboard
│   ├── style.css                  # Dark theme
│   └── app.js                     # Client logic
├── configs/zones.json             # Zone definitions
├── scripts/
│   ├── run_demo.py                # Standalone demo
│   └── start.bat                  # Windows startup
├── tests/test_zones.py            # Unit tests
├── data/videos/                   # Place MP4 files here
├── models/                        # YOLO weights (auto-download)
└── outputs/                       # Annotated output videos
```

---

## Notes

- **YOLO26 weights** auto-download on first run (requires internet once).
- The system runs **fully offline** after initial model download.
- GPU is auto-detected and preferred; falls back to CPU if unavailable.
- Zone polygon coordinates are in **pixel space** of the video frame.
