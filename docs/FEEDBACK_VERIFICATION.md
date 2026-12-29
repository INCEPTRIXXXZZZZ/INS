# Follow-up fixes and complete feature checklist

Latest fire continuation: [fire latency and recall fix](FIRE_DETECTION_FIX.md). It follows the [summary, enrollment, plate and evidence fixes](RUNTIME_GAPS.md) and [running-quality/audio fixes](CONTINUATION_QUALITY.md). These reports supersede corresponding historical figures below.

2026-09-08. This follow-up supersedes the earlier validation figures and limitations in FEATURE_AUDIT.md where noted. Tests run locally with the actual installed models and the RTX 4060 Laptop GPU. Camera registrations and existing incident history are preserved.

## Fixes for the reported failures

- Unattended portable objects: use a stationary spatial anchor instead of resetting on high-FPS box jitter. The saved bag camera now uses 8 seconds, not its previous 12. A visible countdown and camera diagnostics explain whether an object is being counted, attended/moving, or already alerted. Timing starts only once the tracked object is stationary and no person is nearby; it is not necessarily 8 seconds from placing the bag down.
- Fighting: maintain a time-spaced visual reference at actual camera frame rates; combine recent reciprocal movement with both participants' upper-body motion; reject current/recent shared travel. Repeated tests caught false positives not seen in a single run. This remains a possible-altercation cue, not a trained fight-action classifier.
- Fire: reject weak boxes without supporting warm/bright pixels and implausibly thin regions. Legacy 14% confidence no longer counts as strong evidence. Only spatially and temporally confirmed current regions are drawn, instead of displaying raw low-confidence predictions as FIRE. Newly supported small regions get a prompt second tile sample; the burst ends on a miss or sufficient votes.
- Crowd surge: optional whole-scene analysis, smoothed and person-size-scaled speed, and outward dispersal as well as coordinated movement. A missing public/restricted polygon no longer silently disables an explicitly enabled whole-scene check.
- Faces: full-frame detection plus enlarged person-head crops; face detection remains enabled alongside recognition; merged overlays are deduplicated and cannot be erased by an empty recognition result. Detecting a face does not imply identifying it.
- Falls: preserve an unambiguous recent fall transition through a brief nearby tracker-ID change. Ambiguous identities are not merged.
- Event delivery: convert model NumPy values at the event boundary so valid pose/analytics data cannot break JSON, database, evidence, or WebSocket delivery.
- Camera configuration: fix the saved mojo4 source pointing at a nonexistent filename, preserve calibration during edits, and expose fight, unattended-duration, and whole-scene crowd-surge controls.

## Verification evidence

- `outputs/feedback_tests.xml`: 153 passing automated tests; one dependency deprecation warning. These include positive/negative rule, failure-path, API, database, camera configuration, streaming, audio ingestion, evidence encoding, and audit checks. JavaScript syntax check passes.
- `outputs/feedback_production_validation.json`: actual CameraWorker runs on the user's bag, two-person fight, three-person fight, normal crowd, and normal building footage. Includes repeated normal-crowd checks, live face/countdown observations, event metadata, clean shutdown, and deep evidence-file audit verification. See each case's `passed` field; do not infer success just because a detector reports ready.
- `outputs/feedback_hazard_validation.json`: five passing full-clip, media-time checks of two fire clips, one smoke clip, and two ordinary clips. First fire alerts at 8.0 and 19.2 seconds; first smoke alert in the smoke clip at 5.1 seconds.
- `outputs/feedback_final_regression.json`: five passing final actual-worker rechecks of both fights, repeated normal crowds, and the normal building after the latest shared-travel gate and small-fire resampling changes. Passing means the specified fight/fire/crowd expectations were met, not that the scene produced no alerts whatsoever. One ordinary-crowd replay still produced a rapid-movement cue on a small distant track: running-vs-walking discrimination remains scene-calibration sensitive. The copied test zones disable after-hours policy so results do not depend on when the test runs; user camera schedules are unchanged and have separate time-window tests. Earlier failed iterations remain in `feedback_final_negatives.json`: one exposed a crowd false positive, another exercised the documented overlapping-clip limit during an after-hours parked-vehicle alert burst.
- `outputs/feedback_running_app.json`: 15 read-only checks against the running server: dashboard controls, APIs, both live frames, and actual decoding of ready incident clips. This is not browser visual QA.
- `outputs/feedback_independent_validation.json`: independent URFD fall and normal-activity clips, plus the first 60 seconds of the UMN crowd-escape video. All three pass the clip-level expectation. Fall alert at video position 5.2 seconds, after 1.2 seconds of confirmed down posture; crowd alert at 45.1 seconds. This does not establish recall for every fall or every escape in those videos.
- `outputs/feedback_extra_validation.json`: real animal/vehicle image, three enhancement methods on an artificially darkened real image, and independent dog/glass/fireworks audio. Six of seven checks pass: the fireworks clip was missed. Glass-break detection and the dog negative check pass. Gunshot accuracy is not validated.
- Snapshots for review: `outputs/feedback/`. Independent media provenance and usage restrictions: `data/validation/SOURCES.md`.

Video timestamps are positions in recordings, not automatically onset-to-alert latency. These are smoke/regression tests on a small sample, not an accuracy benchmark or a promise that every real incident will be detected.

## Complete detection and analytics inventory

"Rule tests" means exercised with controlled tracks/pixels or mocked dependencies, not validated with representative real footage. Features requiring polygons, lines, enabled analytics, reference images, or a readable stream must be configured before demonstrating them.

| Existing feature | Verification in this follow-up / limits |
| --- | --- |
| Person detection and ByteTrack tracking | Actual supplied videos and production workers |
| Vehicle detection | Real example image; not a driving-video benchmark |
| Animal detection; optional animal-movement events | Real dog image plus event-rule tests; not a real animal-movement video benchmark |
| Portable-object candidates and animal/bag correction | User's actual bag footage; correction is conservative, not universal object recognition |
| Unattended portable object/bag | Production footage, 8-second qualifying timer; jitter/drift/attendance tests |
| Possible fight/altercation | Both supplied fight clips, repeated normal-crowd negatives, 6/12/30-FPS regressions |
| Rapid movement/running | Follow-up trajectory/confidence/size gates; repeated normal-crowd worker negatives and real UMN escape positive with explicit scene calibration; not universal running-vs-walking accuracy |
| Possible fall/collapse, person-down and recovery | Independent real fall/normal-activity clips plus transition/recovery tests |
| Low posture, crouching and crawling cues | Pose/geometry persistence tests; no dedicated real crouch benchmark |
| Fire | Trained YOLO plus pixel/temporal/spatial confirmation; actual fire and negative clips |
| Smoke | Trained YOLO with temporal/spatial confirmation; actual smoke clip; steam/fog confusion not benchmarked |
| Crowd surge/coordinated running/outward escape | Real UMN excerpt, ordinary crowd negatives, coherent/dispersal/incoherent rule tests |
| Pose/keypoint estimation | Actual YOLO pose in footage; one-to-one association and expiry tests |
| Face detection | Actual supplied footage; full-frame and person-crop inference |
| Face recognition, consented enrollment, known/unknown/watchlist handling | Gallery/cache/recognition rule tests and real hallway false-face rejection; genuine identity-match validation still needs clear consented reference photos |
| Plate OCR, plate watchlist and plate recurrence | Actual OCR/proposal/temporal-vote positive on controlled synthetic plate, blank negative and retry/watchlist tests; readable real-road benchmark outstanding |
| Restricted-zone intrusion | Actual production footage plus geometry/cooldown tests |
| Person and vehicle tripwires; directional entry/exit counts | Crossing/direction/deadband/finite-line rule tests |
| Individual and group loitering | Persistence and dispersal rule tests |
| Wrong-direction movement | Direction/persistence rule tests |
| After-hours activity | Time-window positive/negative tests |
| Stopped vehicle | Configured-zone temporal rule tests |
| Tailgating | Configured-line temporal crossing tests |
| Climbing | Configurable image-plane cue; rule tests, human verification required |
| Route deviation | Corridor/grace-period rule tests |
| Repeated visits | Same continuous tracking session only; not cross-camera biometric recurrence |
| Camera freeze/covered view/blur/view-change cues | Controlled-pixel tests including long gaps and resolution changes |
| Low-light/night enhancement: CLAHE, gamma, normalization | Actual enhancement on darkened image and quality-guard tests; not thermal or infrared vision |
| Audio impulse/anomaly | Actual FFmpeg PCM ingestion and supplied fight audio; baseline tests |
| Optional gunshot-like/explosion-like/glass-break sound classes | Local YAMNet; follow-up quiet-audio fixes pass glass, two fireworks clips, ordinary-audio negatives and real-time ingestion; no real gunshot test |
| Audio-video event fusion | Timestamp/correlation tests and production fight-plus-audio incident metadata; requires audio-bearing file/RTSP source |

## Complete application/supporting feature inventory

- Saved camera management: add/edit, upload/select local video, activate/deactivate without removing registration, restart, remove, source testing, priorities, AI-FPS targets, preview-only feeds and AI capacity limits.
- Live input: RTSP/phone streams, HTTP/MJPEG and supported camera sources; reconnect/stale-frame handling and real-time file replay. MJPEG does not supply audio. Physical phone/network behavior was not retested here.
- Operator dashboard: annotated live previews, zones/tripwire editing, per-camera analytics controls, active/preview/offline diagnostics, Smart Focus and priority explanations.
- Incidents: consolidated incident records and contributing signals, live WebSocket delivery, history/filtering, acknowledge/resolve with notes, deliberate Clear History action. Clear History tested only against temporary databases, not your history.
- Evidence: snapshots, bounded pre/post-event H.264 clips, collecting/encoding/ready/failed statuses, async encoding, file-backed hash-chain audit and deep file verification.
- Person gallery and plate watchlist management; consented reference enrollment, cached match invalidation and recurrence metadata.
- Health: OS-wide CPU/RAM, driver GPU utilization/device memory separately from application allocation, FPS/latency, camera availability, disk/GPU pressure, database/evidence/encoder errors and C2 connectivity events.
- Local incident summaries: bounded background jobs, local-model capability checks, status polling and explicitly labelled evidence fallback. Current installed thinking-only vision model is unsuitable for the short budget; replacement download awaits fresh approval. Successful narration is not yet verified.
- C2 synchronization: persistent outbox, retries/backoff, idempotency keys and local operation during outages. Tested with controlled receivers, not an external deployment.
- Offline/local inference and fast PowerShell startup using the existing virtual environment.

There is no implemented physical PTZ control, thermal-specific inference, dedicated trained fight-action model, or anonymous cross-camera biometric tracking. Browser visual/interaction checks could not run because the configured browser runtime returned no available browser; API tests and JS syntax checks are not substitutes for visual QA.

## Run and demonstrate

```powershell
cd "C:\Users\shaha\OneDrive\Desktop\SIH prototype\ibvap"
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Open http://127.0.0.1:8000 and hard-refresh with Ctrl+F5 after a backend restart. Do not launch a second instance if port 8000 is already serving this app.

1. Camera Management: activate a saved camera; ensure it is AI-active, not preview-only. Only two feeds receive AI simultaneously under the saved capacity.
2. Bag: Edit camera, set unattended duration to 8 seconds, save; watch the countdown after the owner leaves the association area.
3. Fight: enable fight detection and use HIGH priority for the supplied fight clips. Inspect the incident snapshot/clip; close proximity alone should not alert.
4. Crowd: enable the whole-scene crowd-surge checkbox, or configure the intended public/restricted zone. The test video is `data/validation/umn-crowd.avi` (research evaluation use only).
5. Faces: enable face detection. Recognition additionally requires consented enrolled reference images and adequate face quality; a rear-facing/small/occluded face may remain undetected.
6. Fire/smoke: replay the supplied positive and ordinary negative clips; inspect only confirmed overlays. Never stage a dangerous fire or violence for a demo.
7. After each incident, wait for the post-event buffer and check clip status, not just the initial placeholder.

Reproduce checks with `.\.venv\Scripts\python.exe -m pytest -q`, and the `scripts/validate_production_feedback.py`, `scripts/validate_field_feedback.py`, `scripts/validate_independent_media.py`, and `scripts/validate_audio_animal_night.py` scripts. The last script's historical fireworks failure was fixed in the running/audio continuation. Additional commands and current limitations are in the reports linked above.
