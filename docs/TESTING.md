# IBVAP Test Runbook

## 1. Automated tests

From the same Python environment that starts the dashboard:

```powershell
cd "C:\Users\shaha\OneDrive\Desktop\SIH prototype\ibvap"
python -m pytest tests -v
```

Expected: all existing zone tests and Phase 2 rule tests pass.

## 2. Two-camera smoke test

1. Confirm both entries in `configs/cameras.json` have `enabled: true`.
2. Start the server: `python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`.
3. Open `http://127.0.0.1:8000`.
4. Wait up to 30 seconds for the model to load twice.
5. Pass when both tiles show moving video, a green `running` state, and independent FPS values.

## 3. Core alert test

1. Click **Enable alarm sound** once.
2. Use a video/person path that enters the configured polygon in `configs/zones.json`.
3. Pass when the relevant tile gains a red focus border, a high alert tone plays, an incident appears once, and its screenshot opens from the incident card.
4. Check `outputs/evidence/<camera-id>/<event-id>/` contains `snapshot.jpg`, `event.json`, and (after roughly five seconds) `incident.mp4`.

## 4. Rule tests

- **Loitering:** set `loiter_seconds` to 5 temporarily, keep a person in a zone, and verify one warning only.
- **Line crossing:** move the line in `zones.json` across a known walking path; verify a `line_crossing` event once per direction/cooldown.
- **Duplicate suppression:** leave a person inside a zone for 30 seconds. It must not produce 30 entry alerts.
- **Operator review:** open an incident, click Acknowledge, refresh the page, and verify its status persists.

## 5. Resilience tests

- Stop one video source by setting its file path incorrectly. The other tile must continue running and the failed tile must show `error`.
- Restart the server and verify historical incidents remain in the timeline.
- Disconnect/reconnect local Wi-Fi only for the future phone RTSP feed; confirm the recorded-camera feeds remain unaffected.

## 6. Performance record for judges

Record the displayed FPS and latency for each camera after one minute. Report the measured values and the two-camera configuration; do not extrapolate that measurement to eight full-rate cameras.
