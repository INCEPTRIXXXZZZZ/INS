# IBVAP test runbook

Open `http://127.0.0.1:8000`, enable alarm sound once, and use the Camera Grid. Do not browse to `0.0.0.0`.

## Media already available

| File | Use it for |
|---|---|
| `VIRAT_S_010204_05_000856_000890.mp4` | Person zone entry, polygon, tripwire, loitering, evidence, audit |
| `VIRAT_S_050201_05_000890_000944.mp4` | Vehicles, multi-object tracking, previews, source switching |
| `WhatsApp Video 2026-08-30 at 1.40.18 AM.mp4` | Your own controlled demo; inspect it before enabling a rule |

## Required controlled recordings

Record these short clips with your phone on a fixed support. They are better and safer than downloading unconsented CCTV clips.

1. `demo_zone_entry.mp4`: walk outside-to-inside through a marked 2×2 m area.
2. `demo_wrong_direction.mp4`: walk once left-to-right, then right-to-left against the configured expected vector.
3. `demo_run_and_fall.mp4`: a consenting participant safely lies down/crouches into a horizontal posture; do not stage an unsafe fall.
4. `demo_altercation.mp4`: two consenting people approach each other and make quick non-contact arm movements. This tests the *possible altercation* cue, not a claimed violence classifier.
5. `demo_plate.mp4`: your own parked car, front/rear plate filling at least 140 pixels wide, well lit and steady.
6. `demo_face.mp4`: a consenting participant facing the camera in even light. Never use bystanders for a biometric demo.

## Core dashboard test

1. Run `scripts\start.bat` from the project folder and wait for the dashboard.
2. Confirm **System Health** shows `running`, CUDA/device information, non-zero FPS, and a live tile.
3. Select **North Gate**, click **Edit virtual boundary**, draw a polygon over the walking route, then save.
4. Let a person cross into it. Expect one high `restricted_zone_entry` event, alarm, screenshot, JSON, and clip.
5. Open the event: inspect the evidence screenshot; acknowledge it; create another and mark it false-positive.
6. Open `http://127.0.0.1:8000/audit/verify`. Expect `valid: true`.

## Lines, direction, and time rules

1. In **Edit virtual boundary**, choose **Virtual tripwire** and draw a two-point line across the route.
2. Apply the **road** template, then edit the camera zone JSON if needed to set `wrong_direction_vector` to `[1,0]` for left-to-right expected movement.
3. Play `demo_wrong_direction.mp4`. The reverse traversal should produce `wrong_direction`.
4. Apply the **fence** template. Temporarily set its `after_hours.start` to `00:00` and `end` to `23:59` for an immediate daytime demonstration. A tracked person should produce `after_hours_movement`.

## Behaviour-cue test

1. Register the controlled recordings through **Register feed** → **Recorded MP4 file** → choose local video.
2. Use **Run AI on selected** for the recording under test.
3. `demo_run_and_fall.mp4`: a sustained broad/horizontal person box should produce `possible_fall`.
4. `demo_altercation.mp4`: two close people with abrupt motion should produce `possible_altercation`.
5. Treat these as review alerts. Camera angle, distance, threshold, and occlusion materially affect the geometry cues.

## Seven/eight feed command-centre test

1. Register several copies of the existing videos with unique Camera IDs, or register your six controlled recordings.
2. Keep `max_active_ai_cameras` at `2` and `preview_fps` at `1` in `configs/cameras.json`.
3. Extra tiles must read **PREVIEW ONLY**; they are not running YOLO.
4. Select any preview and click **Run AI on selected**. It must replace an AI slot while the displaced source becomes preview-only.

## Phone/RTSP resiliency test

1. Enter the phone RTSP URL in **Edit selected source**.
2. Confirm the phone and laptop share Wi-Fi and the phone app has local-network permission.
3. Expect `running`, frame size, FPS, and latency in System Health.
4. Turn off the phone stream for 15 seconds. Expect reconnecting/error state and increasing reconnect attempts, without the dashboard crashing.
5. Restore it; expect the feed to return to `running`.

## ANPR and watchlist test

1. Install optional OCR only when needed: `.venv\Scripts\python.exe -m pip install -r requirements-optional-anpr.txt`.
2. Place the approved local face weights described in `models/MODELS.md` before enabling faces. PaddleOCR downloads its OCR assets on first configured use.
3. In the feed editor, enable **Plate OCR / watchlist** for `demo_plate.mp4` and save/reconnect.
4. Use Swagger at `http://127.0.0.1:8000/docs`: call `PUT /watchlist/plates/{plate}` using the normalized test plate and a label/severity.
5. Replay the clip. A genuine OCR result creates `plate_read`; a matching registration creates high `plate_watchlist_match`; no readable plate creates silent `plate_not_visible`.

## Face and local-vision test

1. Place the YuNet/SFace weights in `models/`, restart the backend, and enable face detection for the consented clip.
2. Expect blue face boxes only. Do not claim identity matching unless a separately authorised local gallery is implemented and evaluated.
3. Create any evidence event, open it, then click **Ask local vision for a factual summary**. It invokes only `qwen3-vl:8b` on this laptop. It must never change the alert’s score/severity.
4. Do not leave Qwen loaded while operating two YOLO feeds on an 8 GB GPU.

## Automated checks

Run `python -m pytest tests -v` after restarting into the project Python environment. The suite covers polygon entry/cooldown/lines/loitering plus wrong-direction, after-hours, fall-cue and altercation-cue logic.
