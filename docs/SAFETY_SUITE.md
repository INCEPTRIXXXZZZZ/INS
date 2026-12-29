# Safety and incident-intelligence suite

Updated 2026-09-08. See [Feature Audit](FEATURE_AUDIT.md) for feature-by-feature changes, measured results, and explicit validation gaps.

## One-command run

From PowerShell:

```powershell
Set-Location "C:\Users\shaha\OneDrive\Desktop\SIH prototype\ibvap"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` on the laptop. For a phone stream, keep the phone and laptop on the same Wi-Fi, start the RTSP/MJPEG server in the phone app, use **Cameras -> Add Camera -> Test phone stream -> Save**, and press **Run AI** if the feed is preview-only.

Keep the terminal open; Ctrl+C stops the backend. Once the environment is installed, `.\scripts\start.ps1` is the shorter PowerShell equivalent. Stop/start retains camera registration; Remove is a separate action. Most MJPEG endpoints are video-only even when video works correctly.

## Architecture

One decoded frame path is shared by all features:

`camera -> latest-frame buffer -> optional low-light -> YOLO/ByteTrack -> temporal analytics + zone rules -> incident correlation/severity -> annotated evidence -> SQLite -> WebSocket/dashboard`

Optional analytics fail closed: an exception disables only that module and leaves the camera, detector, rules, and recording path running.

Fire/smoke and camera integrity receive original pixels, before low-light enhancement. Audio uses a separate timestamped FFmpeg PCM reader. Check each module's analytics status; a running camera does not imply every optional model is ready.

## Reproducible demonstrations

First check health and advancing video on one AI camera, then normal walking/crowd negative clips, then each configured positive scenario. Use prerecorded footage for dangerous scenarios: do not start fires, stage real fights/falls, or use weapons for a demo. Include a negative clip for every feature.

1. Collapse: use a recorded upright-to-horizontal transition with subsequent stillness for at least the configured interval (default 1.2 seconds). Inspect aspect change, displacement, motion, pose when visible, and persistence. Compare with sitting/crouching negatives; appearing already horizontal is not necessarily a witnessed fall.
2. Camera integrity: hold an already detailed camera image exactly frozen for 6 seconds, fully cover/overexpose it for 2.5 seconds, or severely defocus it for 4 seconds. The Health page continues to expose a disconnected source even if the event store cannot be reached from that worker.
3. Fire/smoke: enable **Trained fire / smoke detection**. Use `fire3.mp4`, `fire4.mp4`, and `smoke2.mp4`, then normal scenes and orange-object negatives. Confirmation requires repeated detections in the same region; a single orange frame must not confirm an alert. This is not a certified fire alarm.
4. Unattended object: use `unidentified object left behind.mp4`. Expect a portable-object track and an alert after the configured stationary/unattended interval (new-camera default: 8 seconds). Test real animals separately; success on the bag does not prove animal accuracy.
5. Stopped vehicle: create a polygon of type **Road / no-stopping zone**, enable the stopped-vehicle rule, and keep a tracked vehicle stationary longer than the configured duration.
6. Crowd surge: create a **Public / crowd zone**, enable crowd surge, and have at least four nearby tracks move rapidly in a coherent direction for roughly one second.
7. Entry/exit counting: draw a tripwire and cross it in both directions. Each line-crossing event includes cumulative entries, exits, and total counts in its metadata and the camera health response.
8. Incident fusion: produce a second compatible signal on the same camera within 12 seconds. The incident drawer shows one incident ID and the ordered contributing signals.
9. Optional boundary patterns: enable rapid gate crossings, possible climbing, repeat visits, or route deviation in the zone editor. These rules report temporal image/track cues only; repeat visits are limited to the same continuous ByteTrack session and climbing can be confused by perspective motion.
10. Fight/running: use both supplied fight clips and normal walking/crowd footage. Expect `possible_altercation` in the fights, not the normal clip. Compare sustained rapid travel with box jitter. Small/occluded people can still be missed; alert video positions are not measured onset latency.
11. Gallery/ANPR: enroll a consented reference in Person Gallery and enable camera face recognition; remove it and confirm old cached identity expires. With readable plate footage and OCR dependencies, edit the plate watchlist and confirm cached readings refresh their watchlist status.
12. Evidence/workflow: acknowledge/resolve an incident and check contributing signal rows update. Play its clip after encoding and verify `/audit/verify?check_files=true`. Encoding errors should be shown instead of endless loading. The test run creates isolated evidence, not changes to existing incidents.
13. Summary/history: ask for a summary. When no local vision model is available, expect an explicitly labelled evidence-based fallback. Clear History is intentional removal of incident rows; do not clear real incident history merely to test the button.
14. Recovery/delivery: test a phone disconnect/reconnect, stop/start an existing camera, and a file loop. Old votes must not leak into the next loop. If C2 is configured, test retry with your own test receiver; a stalled WebSocket client must not block healthy clients.

The deterministic test suite reproduces positive and negative temporal sequences:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
node --check frontend/app.js
.\.venv\Scripts\python.exe scripts/validate_field_feedback.py
.\.venv\Scripts\python.exe scripts/validate_behavior_footage.py
.\.venv\Scripts\python.exe scripts/validate_camera_worker.py
```

## Calibration controls

- Safety: `analytics.safety.collapse`, `low_posture`, and `unattended_object` in `configs/cameras.json`.
- Integrity: `analytics.camera_integrity` (`freeze_seconds`, `occlusion_seconds`, `blur_seconds`, and conservative thresholds).
- Fire/smoke: `analytics.fire_smoke`; trained model enabled by default for newly registered cameras, with spatial/temporal confirmation and small-fire tiling. Existing saved settings still apply.
- Stopped vehicle/crowd surge: per-camera zone JSON under `configs/zones/`, or the dashboard zone editor.
- Global alert deduplication and correlation: `event_cooldown_seconds` and the 12-second incident correlation window.

Start conservatively and review false positives from the target camera before reducing any threshold.

## Validation snapshot (RTX 4060 laptop, 2026-09-08)

- Full suite: 134 automated tests passed; JavaScript syntax check passed. One non-blocking Starlette test-client deprecation warning remains.
- Five hazard clip checks and four behavior/object/crowd clip checks passed. These cover supplied videos, not every real-world scenario.
- Production worker: approximately 27 preview FPS and 9-10 AI FPS at a 12 FPS target, with primary detection, pose, fire/smoke, temporal rules, and PCM ingestion active. Face/ANPR and semantic audio classification were disabled in this short single-camera benchmark.
- Seven events produced seven clips, shutdown completed, and deep audit verification checked 21 files successfully. No evidence/database errors. Results vary with source resolution, camera count, and GPU power mode.
- Browser visual verification was unavailable; API and JavaScript checks do not replace a manual UI run. See the audit for remaining real-footage validation gaps.

## Audio status

`ai/audio_stream.py` extracts timestamped PCM with FFmpeg from audio-bearing files/RTSP sources and compatible HTTP streams. File audio follows real time and restarts with video loops. The impulse detector can raise `audio_impulsive_anomaly`; optional local YAMNet classification can add gunshot-, explosion-, firecracker-, or glass-like labels, always requiring verification. Video-only MJPEG cannot supply audio. Confirm audio status before demonstrating fusion. Actual PCM extraction and model-input handling were tested; real gunshot/explosion classification and the physical phone's audio stream were not validated in this pass.
