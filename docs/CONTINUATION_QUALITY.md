# Running and audio follow-up

2026-09-08. This report supersedes the remaining running/audio findings in FEEDBACK_VERIFICATION.md; previous reports remain available as historical test evidence.

## Changes

- Both rapid-motion paths now use a short body-centre trajectory window, median person height, and coherent net displacement. Frame-to-frame foot-box jitter is no longer treated as sustained speed. Fight velocity and tracker identity are separate and unchanged by this smoothing.
- Motion alerts require a current and recent person confidence of at least 0.6 and person height of at least 60 pixels by default. Small/uncertain people are still detected and displayed, but do not receive a running label from unreliable geometry. This deliberately trades distant-person motion sensitivity for fewer false alerts.
- A repeated real-worker test found a visual-only fight false positive between separated pedestrians. That confirmation path now also requires nearby, vertically overlapping body boxes. The reciprocal-motion confirmation paths remain available.
- Quiet audio impulses can pass a local-contrast gate without meeting the old 0.65 full-scale peak threshold. The gate uses the ORIGINAL waveform, compares short-block energy with quiet blocks and the learned ambient level, and retains a crest-factor requirement.
- YAMNet classification uses bounded gain (maximum 8x) for quiet, non-silent inputs. It never boosts near-silence and never feeds the amplified waveform back into the impulse gate. Original peak/RMS and classification gain are recorded in metadata. Fireworks are explicitly mapped to a qualified explosion-like cue, not a gunshot claim.
- The old fireworks sample was genuinely quiet (original peak approximately 0.129). It now passes both semantic classification and real-time FFmpeg ingestion. No replacement model or new runtime dependency was installed.

The 16 kHz mono waveform contract follows [the official YAMNet documentation](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet). Bounded gain and the anomaly gate are application changes, not claims of an official YAMNet accuracy guarantee.

## Evidence and limits

- `outputs/continuation_tests.xml`: 171 passing automated tests, with one existing dependency deprecation warning. JS syntax and Python compilation checks pass.
- `outputs/continuation_audio_validation.json`: 9/9 checks pass: the original fireworks clip, a separate fold-2 fireworks clip, glass break, five ordinary-sound negatives (dog, birds, rain, engine, laughter), and actual real-time FFmpeg fireworks ingestion. Negative means no gunshot/explosion/glass event, not necessarily no generic audio impulse. Sources and licenses are in `data/validation/SOURCES.md`.
- `outputs/feedback_extra_validation.json`: the earlier animal/vehicle, three enhancement, and three audio checks now all pass (7/7); the old fireworks miss is superseded, not silently removed from the historical description.
- `outputs/continuation_running_media.json`: real UMN footage; initial 10 seconds clear, then both motion paths detect the escape. Explicit scene calibration uses a 35 px/s threshold and 20-pixel minimum height for this low-resolution 320x240 research video. Those settings are NOT applied to user cameras. First cues occur at video positions 18.8 and 19.1 seconds, not measured onset latency.
- `outputs/continuation_motion_final.json`: 4/4 actual CameraWorker tests pass: two normal-crowd replays produced no running/fight alerts and both supplied fight videos triggered. Unlike earlier checks, `--check-running` also treats rapid-running/rapid-movement alerts in the normal clip as failures. Earlier failures remain in `continuation_motion_validation.json`.
- The backend was restarted with the final changes. All 15 read-only running-app checks pass (`outputs/feedback_running_app.json`), including both AI-active live frames and playable incident clips. Saved camera registrations and history were retained. Browser visual QA remains unavailable, as documented in the previous audit.

These are small regression sets, not population-level accuracy estimates. There is still no real gunshot validation, dedicated trained fight-action classification, or universal running-vs-walking classification. Real deployment needs camera-specific calibration and operator verification. No dangerous sounds/actions were staged; only recorded evaluation media were used.

## Calibration knobs

For `analytics.behavior`, optional keys are `running_minimum_confidence` (default 0.6), `running_minimum_person_height_px` (60), and existing speed/persistence settings. In a zone file's `rules.rapid_movement`, corresponding keys are `minimum_confidence` and `minimum_person_height_px`. Keep both paths consistent when calibrating. These advanced values are preserved by camera edits; they are not new visible form controls.

For `analytics.audio`, `classification_auto_gain` defaults to true and `classification_max_gain` is capped at 8. `relative_peak_floor` defaults to 0.08 and `local_contrast_multiplier` to 4. Lowering these broadly can create false alarms; test ordinary background audio before deploying changes.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/validate_audio_holdout.py
.\.venv\Scripts\python.exe scripts/validate_running_media.py
.\.venv\Scripts\python.exe scripts/validate_production_feedback.py --cases normal_crowd normal_crowd fight_two fight_three --check-running --output outputs/continuation_motion_final.json
```

The complete application feature inventory and startup instructions remain in [FEEDBACK_VERIFICATION.md](FEEDBACK_VERIFICATION.md).
