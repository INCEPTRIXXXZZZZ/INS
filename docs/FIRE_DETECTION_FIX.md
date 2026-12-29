# Fire detection latency and recall fix

2026-09-09. The reported behavior was reproduced before tuning: the supplied outdoor clip first alerted at 8.0 seconds and the indoor clip at 19.2 seconds in sampled media-time validation. The saved fire-camera registrations were also still using 0.5-second sampling.

## Changes

- Increased the indoor-fire camera model input from 640 to 960 pixels. The outdoor camera retains 640-pixel inference plus targeted 2x2 tiling, which measured better on its small flame.
- Changed the saved fire camera sampling interval from 0.5 to 0.25 seconds (0.15 seconds for the harder outdoor clip).
- Weak/medium fire proposals require three spatially consistent quality-supported frames; strong proposals require two. A recently confirmed trained-model smoke event can corroborate the two-frame fire path.
- Added a fire-priority processing profile for the two fire demo cameras. Optional pose, face and plate enrichment no longer starves the time-critical hazard model on those feeds; core detection, behavior, safety, integrity, fire/smoke and audio remain active.
- Fixed recorded-video playback synchronization so lazy GPU/model startup is excluded from media time. Previously startup latency could skip the opening seconds and miss a brief early flame.
- Added a compact overexposed-white-flame gate for the indoor CCTV clip, where saturation is lost. It requires a trained-model proposal, a bounded area, a non-thin shape and temporal/spatial agreement.
- Tightened the warm-color branch to require at least 12% bright flame-colored pixels below the strong-model threshold. This rejects the 5.3–7.9% dull-orange parking-lot false candidates found during the expanded negative replay.
- Edge-clipped, thin bright objects remain rejected. The life-safety authority remains a certified alarm/sensor and operator verification, not this visual model.
- A translation gate prevents moving orange objects from accumulating votes as a stationary flame region.

## Verification

- `outputs/fire_improved_tests.xml`: 197 automated tests pass; one existing Starlette/httpx deprecation warning.
- `outputs/fire_improved_extended_validation.json`: 7/7 full-clip checks pass: both supplied fire videos positive, the supplied smoke video positive, and four ordinary/fight/bag/surveillance videos negative for fire. A deliberately tested intermediate setting failed on the normal parking lot and was rejected rather than reported as success.
- `outputs/fire_production_validation.json`: both saved fire cameras pass actual `CameraWorker` replay. `fire3` alerts within the 12-second run; `fire4` alerts within the 22-second run. Both stop cleanly, report zero evidence-write errors, and pass deep snapshot/event/clip audit verification.
- `outputs/fire3_production_repeat.json`: the previously intermittent early-fire clip passes a second independent production replay.
- `outputs/fire_latency_validation.json`: sequential media-time measurement with the saved settings. Approximate visible-fire onsets are manually reviewed reference points, not frame-annotated ground truth.

## Live dashboard follow-up

Both saved fire feeds generated new CRITICAL fire incidents through the running server, while the unattended-object feed remained active. The two incident MP4s returned HTTP 200 with `video/mp4`, reported ready, and decoded successfully with OpenCV. These demo incidents remain in history.

Camera Management -> Edit -> Processing mode now exposes Balanced analytics and Prioritize fire / smoke. Fire priority visibly disables the face, pose and plate controls while retaining their selections; switching to Balanced restores access. The mode is included in camera saves. Refresh the page to load these controls.

These are regression checks on a small set, not a universal fire-detection accuracy estimate. Visual fire detection can still confuse unseen lights, reflections, welding and sunsets; site deployment needs representative negative footage and certified alarms.

## Reproduce

```powershell
.\.venv\Scripts\python.exe scripts\validate_fire_latency.py
.\.venv\Scripts\python.exe scripts\validate_field_feedback.py --output outputs\fire_improved_extended_validation.json
.\.venv\Scripts\python.exe scripts\validate_production_feedback.py --cases fire3 fire4 --output outputs\fire_production_validation.json
```
