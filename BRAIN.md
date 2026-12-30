# BRAIN.md — IBVAP (`INCEPTRIXXXZZZZ/INS`) Master Codebase Audit & Knowledge Base

> **Last Updated:** 2026-12-30  
> **Repository:** `INCEPTRIXXXZZZZ/INS` (`master`)  
> **Product:** IBVAP — Intelligent Border Video Analytics Platform  
> **Stack:** Python 3.12 · FastAPI · Uvicorn · SQLite (`aiosqlite` / `sqlite3`) · Ultralytics YOLO26 + ByteTrack · EasyOCR · ONNX Runtime (YuNet, SFace, YAMNet) · Vanilla HTML/CSS/JS  
> **Syntax Check:** `python3 -m compileall -q ai backend scripts tools tests` → **PASS**  
> **Baseline Tests:** `.venv/bin/pytest tests/ -q` → **196 passed, 1 failed** (`12.11s`)

---

## 1. System Architecture & Data Flow

```mermaid
flowchart TD
    VS["VideoSource (file / webcam / RTSP / MJPEG)"] --> NL["LowLightProcessor (optional)"]
    NL --> DET["Detector (YOLO26 + ByteTrack, stride=2)"]
    DET --> SC["PortableObjectSemanticCorrector (optional)"]
    SC --> AC["AnalyticsCoordinator (TrackStateStore, 30s TTL)"]
    AC --> MODS["1. behavior  2. pose  3. safety  4. camera_integrity\n5. fire_smoke  6. face_detection  7. face_recognition  8. anpr"]
    MODS --> ZM["ZoneManager (polygons, tripwires, rules)"]
    AU["FFmpegAudioWorker (16 kHz PCM + YAMNet ONNX)"] --> EP["UnifiedEventPipeline"]
    ZM --> EP
    EP --> EV["EvidenceManager (JPEG buffer + async H.264 MP4)"]
    EP --> AUD["AuditChain (SHA-256 JSONL)"]
    EP --> DB["SyncDatabase / SQLite (WAL mode)"]
    DB --> WS["WebSocket /live/events (Dashboard & C2 CLI)"]
    DB --> C2["C2SyncService (optional async outbox)"]
```

### Core Layout
| Directory | Size | Purpose |
| :--- | :--- | :--- |
| `ai/` | `816K` | 20 active Python modules (~5,703 lines): detection, tracking, zones, behavior, safety, pose, fire/smoke, audio, face, ANPR, evidence, local VLM. |
| `backend/app/` | `444K` | 11 Python modules: FastAPI routes, `CameraManager`, `EventPipeline`, `HealthMonitor`, `C2SyncService`, `AuditChain`, SQLite `Database`/`SyncDatabase`, WebSocket manager. |
| `frontend/` | `108K` | Zero-build SPA (`index.html`, `style.css`, `app.js`) + orphaned `package-lock.json`. 6 views: Dashboard, Cameras, Incidents, Watchlists, Rules, Health. |
| `tests/` | `416K` | 16 pytest modules (197 tests total). |
| `scripts/` | `280K` | 21 scripts (Windows startup `.bat`/`.ps1`, demo, enroll, benchmark, 14 `validate_*.py`). |
| `configs/` | `160K` | `cameras.json` (16 feeds, all disabled, `max_active_ai_cameras: 2`), `cameras.before-feedback.json`, `zones.json`, 21 per-camera JSONs in `configs/zones/`. |
| `docs/` | `112K` | 13 markdown docs (`CAPABILITY_STATUS.md`, `FEATURE_AUDIT.md`, `RUNTIME_GAPS.md`, `FIRE_DETECTION_FIX.md`, `BORDER_DEPLOYMENT_POSITION.md`, etc.). |
| `tools/` | `16K` | `c2_demo_client.py` (minimal WebSocket consumer). |
| `data/` | **`140M`** | Validation & demo videos (committed directly to Git, no LFS). |
| `demo_assets/` | **`107M`** | 5 demo MP4s + manifest (committed directly to Git, no LFS). |
| `models/` + `yolo26s.pt` | **`101M`** | ONNX & PyTorch weights (YuNet, SFace, EasyOCR, YAMNet, fire/smoke YOLOv8, YOLO26n-pose, YOLO26s). |

### SQLite Schema (`data/events.db`)
- `events` (PK `event_id`) — **missing indexes** on `timestamp_utc`, `camera_id`, `sync_state`
- `incidents` (PK `incident_id`) — **missing indexes** on `camera_id`, `last_seen`
- `identity_sightings` (indexed on `identity_kind, identity_value, timestamp_utc`)
- `plate_watchlist` (PK `plate`)
- `persons` (PK `person_id`)
- `face_embeddings` (FK `person_id` ON DELETE CASCADE, indexed on `person_id`)

---

## 2. All Verified Errors & Bugs

### Critical / High
| # | Location | Error / Bug | Impact |
| :- | :--- | :--- | :--- |
| 1 | `frontend/index.html:1` | Leading stray backtick: `` `<!doctype html> `` | Triggers browser quirks mode and renders a stray `` ` `` at the top of the page. |
| 2 | `frontend/app.js:540` | `openIncident()` calls undefined `showToast(...)` in `catch` block | Throws `ReferenceError` on any incident fetch failure. |
| 3 | `frontend/app.js:112, 1116` | `loadCameras()` rebuilds `grid.innerHTML` every 12s | Tears down & reconnects every live MJPEG stream; resets Smart Focus tile order. |
| 4 | `ai/zones/zone_manager.py:794` | `direction[:-1]` slices `"entries"` / `"exits"` → `"entrie"` / `"exi"` | Corrupts `crossing_direction` metadata on tailgating events. |
| 5 | `ai/zones/zone_manager.py:671` | Uses wall-clock `time.time()` instead of `time.monotonic()` | NTP/system clock shifts break cooldowns & durations. |
| 6 | `ai/zones/zone_manager.py:222` | `_prune_tracks()` evicts tracks after **30s** unseen, shorter than `repeat_visit_window_seconds` (**120s**) | Silently deletes repeat-visit history before the rule can trigger. |
| 7 | `backend/app/routes.py` | `async def` camera lifecycle routes call blocking `worker.stop()` (`thread.join(timeout=45)`); `local-summary` calls `cv2.imread` synchronously | Freezes the **entire FastAPI event loop** (all HTTP/WS traffic) for up to 45s. |

### Medium / Low
| # | Location | Error / Bug | Impact |
| :- | :--- | :--- | :--- |
| 8 | `frontend/app.js:348, 387` | `False Positive` on an open Incident calls `/events/{id}/false-positive` on primary event only | Leaves correlated sibling events unchanged; skips `renderIncidents()`. |
| 9 | `frontend/app.js:729-733` | Health page status dots (`WebSocket`, `SQLite`, `Local AI`) hardcoded to `var(--green)` | Shows fake green status even when disconnected or failing. |
| 10 | `frontend/app.js:875-976` | Zone Editor loads only `zones[0]`, clears points in `line` mode, lacks `zoneImage.onerror`, draws polygon on >2 line points, omits loitering/rapid controls | Overwrites multi-zone configs with a single item; fails silently if frame load fails. |
| 11 | `frontend/app.js:824` | Rules page iterates active `cameras` instead of `cameraCatalog` | Stopped/saved cameras disappear from Rules overview. |
| 12 | `frontend/app.js:264, 393, 416` | `addEvent()` counts `NEW \|\| unreviewed`, `updateEventStatus()` counts only `NEW`; badge counts up to 200 while DOM caps at 60 | Inconsistent alert badge numbers. |
| 13 | `frontend/app.js` (multiple) | Missing error handling on `updateEventStatus()` (non-incident), `editCamera()`, `addPlateBtn`, `removePlate()`, `removePerson()`; `saveFeed` hardcodes `event_cooldown_seconds: 5` and doesn't disable Save | Silent UI failures and accidental double-submits. |
| 14 | `frontend/style.css` | At `<=1100px`, stacked `.dashboard-layout` sits inside `body { overflow: hidden; height: 100vh }` | Clips content on smaller viewports. |
| 15 | `ai/zones/zone_manager.py:524-525` | `_evaluate_crowd_surge()` mutates `self.group_loitering_proximity_px` in-place | Fragile side effect instead of passing `proximity_px` as an argument. |
| 16 | `ai/behavior.py:230-234` | Global `_previous_gray` updated on interval while `last_visual_at` is per-pair | Newly formed pair can compare nearly identical frames and miss first motion score. |
| 17 | `ai/local_vision.py` | `qwen3-vl:8b` thinking variant times out / exhausts token budget even with `think: false` | Local VLM narration falls back to deterministic template summary. |
| 18 | `backend/app/routes.py` | `_mjpeg()` raises `HTTPException(404)` inside an active `StreamingResponse` generator | Unhandled stream abort if a camera is removed mid-stream. |
| 19 | `backend/app/camera_manager.py` | `PreviewWorker._run()` exits permanently on source-open exceptions | Preview feeds never auto-retry after transient errors. |
| 20 | `backend/app/database.py` | `update_incident_workflow()` allows overwriting `RESOLVED` back to `ACKNOWLEDGED` | Inconsistent with `update_event_workflow()`. |
| 21 | `backend/app/database.py` | `Database.insert_event()` lacks rollback if `_upsert_incident()` fails | Can leave orphaned event rows inconsistent with `incidents`. |
| 22 | `backend/app/database.py` | `clear_incident_history()` deletes unsynced C2 outbox rows too | Silent data loss if C2 sync is offline. |
| 23 | `backend/app/models.py` | `PlateWatchlistEntry.severity` uses legacy lowercase `low\|warning\|high` | Mismatches `INFO\|LOW\|MEDIUM\|HIGH\|CRITICAL` used elsewhere. |
| 24 | `backend/app/main.py` | `c2_health_event_monitor()` keeps alerting on stale `last_error` after recovery into hardcoded `inc-c2-connectivity` | Alert spam and unbounded growth on one incident row. |
| 25 | `tests/test_astra_quality.py:464` | `test_audio_file_runs_at_playback_speed_and_stops` failed (`0.478s` vs `>= 0.5s`) | ~22 ms timing flake breaks baseline test suite. |
| 26 | `pytest.ini` | `asyncio_default_fixture_loop_scope` unset | Emits `pytest-asyncio` deprecation warning on every run. |

---

## 3. Security Vulnerabilities & Production Blockers

1. **Zero Authentication / RBAC (`backend/app/routes.py`, `main.py`):** Every REST & WebSocket endpoint is completely open (`DELETE /incidents?confirm=true`, camera CRUD, watchlist edits, face enrollment/deletion).
2. **Wide-open CORS (`backend/app/main.py`):** `CORSMiddleware(allow_origins=["*"], allow_credentials=True)`.
3. **XSS / Unescaped `innerHTML` (`frontend/app.js`):** `escapeHtml()` is missing across `loadCameras()`, `addEvent()`, `openDrawer()`, `renderIncidents()`, `renderHealthPage()`, `loadWatchlist()`, `renderRulesPage()`, and `refreshLocalVideos()`.
4. **SSRF & Path Traversal (`backend/app/camera_manager.py`):** `_validate_source()` allows arbitrary `http://`, `https://`, and `rtsp://` URLs (`POST /cameras`, `POST /cameras/test-source`) and does not confine `file` `source_uri` or `zone_config` paths to `project_root`.
5. **Prototype Security Posture (`docs/BORDER_DEPLOYMENT_POSITION.md`):** No TLS, no secret vault, no encrypted evidence at rest, no data retention policy.

---

## 4. Concurrency, Performance & Reliability Risks

- **Missing database indexes (`backend/app/database.py`):** `events` and `incidents` lack indexes on `timestamp_utc`, `camera_id`, `last_seen`, and `sync_state`.
- **Missing thread locks:**
  - `backend/app/camera_manager.py`: `workers`, `preview_workers`, `registry`, and nested worker `state` dicts.
  - `ai/audio_stream.py:114-118, 172-177`: `self.process` accessed by `stop()` and cleared by `_run()` without a lock.
  - `ai/pipeline/detector.py:102-103`: lazy `hasattr` creation of `Detector._model_lock` is non-atomic.
  - `ai/face_recognition.py` & `ai/faces.py`: YuNet `setInputSize` / `setScoreThreshold` mutated without a lock.
  - `ai/evidence.py:43-68, 108-156`: `frames`, `pending`, `_deadlines`, `_targets` have no lock.
- **ANPR latency spike (`ai/anpr.py:236-257`):** Up to 4 candidates × (1 native + 3 preprocessed) = **16 EasyOCR calls** per sample attempt when no native read hits `>= 0.85`.
- **Duplicate gallery reload (`ai/face_recognition.py:358, 367`):** `recognize_track()` calls `self.reload_gallery()` twice per call.
- **C2 HTTP client churn (`backend/app/c2_sync.py`):** Creates a new `httpx.AsyncClient` per event instead of reusing one.
- **No WebSocket backoff or `onerror` handler (`frontend/app.js`).**

---

## 5. Silent Error-Swallowing (`except Exception: pass`)

All 5 blocks below silently drop exceptions without logging:
- `ai/audio_stream.py:117`
- `ai/audio_stream.py:193`
- `backend/app/camera_manager.py:74`
- `backend/app/camera_manager.py:113`
- `backend/app/camera_manager.py:122`

---

## 6. Dead Code, Unused Imports & Duplication

### Dead Code & Redundant State
- `backend/app/main.py` — unused legacy `run_pipeline()` and dead globals (`pipeline_state`, `pipeline_running`, `pipeline_thread`, `db_sync`).
- `ai/environmental.py:183` — unregistered `FireSmokeHeuristic` class (never wired into `AnalyticsCoordinator`).
- `ai/environmental.py:362-365` — dead vote lists (`_votes`, `_confidence_votes`, `_early_fire_votes`, `_strong_fire_votes`) written/reset but never read.
- `ai/audio_stream.py:183` — unreachable `"looping audio"` branch (file sources always `break` on line 182).
- `frontend/app.js:544, 571` — `window._evMap` rebuilt every 2s and never read anywhere.
- `backend/app/database.py` — schema, migration, and upsert logic duplicated between `Database` and `SyncDatabase`.

### All 14 Unused Top-Level Imports (AST-verified)
- `ai/evidence.py:10` — `Deque`, `Dict`, `List`, `Tuple`
- `ai/pipeline/detector.py:8-10` — `os`, `Optional`, `field`
- `ai/tracking/tracker.py:11` — `dataclass`
- `backend/app/camera_manager.py:7, 14` — `os`, `List`
- `backend/app/main.py:13` — `np`
- `backend/app/models.py:6, 7` — `List`, `datetime`
- `backend/app/websocket.py:8` — `WebSocketDisconnect`

---

## 7. Useless / Orphan Files, Config Clutter & Binary Bloat

### Orphan / Backup Files
- `frontend/package-lock.json` — orphaned lockfile with **no `package.json`**.
- `configs/cameras.before-feedback.json` — old backup snapshot committed to Git.

### Zone Config Clutter (`configs/zones/`)
Only **5 of 21** zone files actually contain zones or lines: `check_post.json`, `mojo1.json`, `mojo2.json`, `north_gate.json`, `walking.json`.

- **16 empty zone configs:** `2peoplefight.json`, `firetest.json`, `firetest3.json`, `mojo3.json`, `mojo4.json`, `mojo5.json`, `mojo6.json`, `mojo8.json`, `mojo9.json`, `mojo10.json`, `phone_perimeter123.json`, `phonecamera.json`, `smoketest.json`, `smoketestt.json`, `threepeoplefight.json`, `unidentified_object_left_behind.json`.
- **5 orphan zone files (not referenced in `configs/cameras.json`):** `mojo8.json`, `mojo9.json`, `mojo10.json`, `phonecamera.json`, `phone_perimeter123.json`.

### Binary Bloat (~350 MB Committed Without Git LFS)
- `data/` — **140 MB**, including:
  - `data/videos/VIRAT_S_050201_05_000890_000944.mp4` (`66.9 MB`)
  - `data/validation/umn-crowd.avi` (`23.7 MB`)
  - `data/videos/fire4.mp4` (`11.4 MB`)
  - `data/videos/Avi and Akshat fight.mp4` (`7.9 MB` — personal-named clip)
  - `data/videos/VIRAT_S_010204_05_000856_000890.mp4` (`5.0 MB`)
  - `data/videos/fire3.mp4` (`4.8 MB`)
  - `data/videos/unidentified object left behind.mp4` (`4.8 MB`)
  - `data/videos/harsh fight with avi and akshat fighttt.mp4` (`4.6 MB` — personal-named clip)
  - `data/videos/WhatsApp Video 2026-08-30 at 1.40.18 AM.mp4` (`3.5 MB`)
- `demo_assets/` — **107 MB**
- `models/` — **81 MB**
- `yolo26s.pt` — **20 MB**

### Tooling & Repo Hygiene Gaps
- **No CI/CD:** Zero `.github/workflows/` files.
- **Windows-only scripts:** `start.bat`, `start.ps1`, `download_optional_models.ps1` (no `start.sh` or `Dockerfile`).
- **Duplicate OpenCV wheels:** Installing `requirements.txt` with `easyocr` pulls both `opencv-python` (75 MB) and `opencv-python-headless` (60 MB).
- **14 overlapping validation scripts** in `scripts/validate_*.py` outside pytest/CI.
- **Stale docs:** `TESTING_RUNBOOK.md`, `LIVE_DEMO_PLAN.md`, and parts of `README.md` still reflect old `qwen3-vl:8b` / Phase 1 / `configs/zones.json` notes.
- **Cache-busting mismatch:** `style.css?v=safety-suite-1` vs `app.js?v=multimodal-suite-2`.

---

## 8. Honest AI & Product Limitations

- **Local VLM narration (`local_vision.py`):** Thinking-only `qwen3-vl:8b` times out / runs out of tokens; UI falls back to deterministic template text.
- **Unvalidated real-world accuracy:** Zero genuine positive CCTV face-recognition match tests, zero real-road ANPR benchmarks (only synthetic `AB12CD3456`), zero real gunshot audio validation (fireworks mapped to explosion-like), and unmeasured accuracy for crouching, climbing, tailgating, animals, stopped vehicles, route deviation, repeat visits, small/occluded fires, and steam/fog/welding/sunset confounders.
- **Hardware / scope limits:** Target RTX 4060 8 GB laptop (cap 2 active AI feeds); latest GPU benchmark covered 1 camera only. No ONVIF/PTZ actuation, no thermal inference, no dedicated fight classifier, no anonymous cross-camera ReID.
- **Not a certified life-safety system:** Fire/smoke, collapse, and audio detections are triage cues only.

---

## 9. Prioritized Action Checklist

### Batch 1 — Quick Fixes (Day 1)
- [ ] Remove stray backtick at `frontend/index.html:1`
- [ ] Define `showToast()` or replace call at `frontend/app.js:540`
- [ ] Wrap all dynamic `innerHTML` values in `escapeHtml()`
- [ ] Fix `loadCameras()` 12s poll so it patches DOM instead of destroying MJPEG streams
- [ ] Wire live status to Health page connectivity dots (`frontend/app.js:729-733`)
- [ ] Fix `direction[:-1]`, `time.monotonic()`, and 120s track TTL in `ai/zones/zone_manager.py`
- [ ] Fix `test_audio_file_runs_at_playback_speed_and_stops` flake and set `asyncio_default_fixture_loop_scope` in `pytest.ini`

### Batch 2 — Dead Code, Bloat & CI (Days 2–3)
- [ ] Remove 14 unused imports & 5 silent `except Exception: pass` blocks (log properly)
- [ ] Delete `run_pipeline()` + dead globals (`main.py`), `FireSmokeHeuristic` + dead vote lists (`environmental.py`), unreachable audio loop branch (`audio_stream.py`), `window._evMap` (`app.js`)
- [ ] Delete `frontend/package-lock.json`, `configs/cameras.before-feedback.json`, and 5 orphan / 16 empty zone configs
- [ ] Add `.github/workflows/ci.yml` (`pytest`, `compileall`, `node --check`)
- [ ] Add Linux `scripts/start.sh`
- [ ] Move large videos/models (~350 MB) to Git LFS or external storage

### Batch 3 — Hardening (Week 1–2)
- [ ] Add authentication/RBAC & restrict CORS origins
- [ ] Validate camera URLs & confine file/zone paths to `project_root`
- [ ] Offload blocking `worker.stop()` and `cv2.imread()` with `asyncio.to_thread()`
- [ ] Add SQLite indexes on `events` and `incidents`; add rollback to `Database.insert_event()`; protect unsynced C2 rows on clear
- [ ] Add thread locks in `camera_manager.py`, `audio_stream.py`, `detector.py`, `face_recognition.py`, `faces.py`, and `evidence.py`
- [ ] Reuse persistent `httpx.AsyncClient` in `c2_sync.py` and fix stale C2 alert loop
