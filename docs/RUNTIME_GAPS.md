# Summary, enrollment, plate and evidence follow-up

2026-09-09. This continues [the complete feature inventory](FEEDBACK_VERIFICATION.md) and [the running/audio validation](CONTINUATION_QUALITY.md). It does not claim that every scenario has a representative real-world benchmark.

## Changes

- Local summaries run as a single background job. The drawer immediately shows a labelled evidence summary, polls for the result, prevents duplicate clicks and stops polling when closed. Concurrent requests do not queue image arrays; the legacy endpoint shares the inference capacity limit. Results are bounded and cached; failures can be retried after a short cooldown.
- Model selection checks installed/warm local models and their image capabilities before sending an image. Cloud-backed models are rejected. The service never downloads a model automatically. `LOCAL_VISION_MODEL` can select an already-installed model, including one with a custom name. Inference uses a small context/image/token budget and lets Ollama select GPU placement.
- The installed `qwen3-vl:8b` digest starts with `901cae732162`, matching the published [thinking variant](https://ollama.com/library/qwen3-vl:8b-thinking). Repeated actual requests timed out or exhausted their token budget without a description, even with `think:false`. This is not evidence that all Qwen models are broken. Thinking-only Qwen3-VL weights are now excluded from this short-budget narration path; an installed non-thinking vision model can be selected instead. The fallback explains the mismatch promptly. Model reasoning is never substituted for a finished summary.
- The suggested Moondream download was not performed. The earlier approval attempt failed due to a usage limit; a new attempt was explicitly rejected by auto-review because the prior rejection requires fresh approval. No workaround was used. Installing it would add approximately 1.7 GB of public model weights to the user's Ollama storage and use local RAM/GPU during inference; it would not upload incident images or replace existing models. Actual vision narration remains **unverified/unavailable with the current installed models**.
- Face enrollment keeps the existing live quality checks. Rotation rescue now requires at least 0.80 detector confidence instead of accepting weak rotated detections at 0.60. This rejects a door/hallway texture that the real model previously accepted as an enrollment face. Upright-photo rescue retains its configured threshold.
- Plate proposals include light plate panels as well as edge morphology; previously, separated glyph contours could leave the OCR stage with no plate crop. Panel crops exclude bumper borders. High-confidence native-pixel reads are not overwritten by resizing/thresholding artifacts from that candidate. Preprocessing now preserves aspect ratio for both small and large crops. Temporal confirmation and watchlist handling are retained.
- A final live check recorded one evidence error despite playable clips. Investigation found saved `WinError 5` failures during atomic replacement of `clip-status.json`, even when the encoded MP4 existed. Evidence status/clip publication now retries short Windows permission/sharing locks with a bounded backoff (five attempts, 0.37 seconds total delay). Persistent failures remain failures; atomic publication is retained. This is consistent with [Windows rename sharing requirements](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew). The exact locking process was not identified. Historical failure files were not rewritten.
- Camera health retains the last evidence failure after later successful captures, exposes its diagnostic details, and counts new encoder failures across video loops instead of taking the maximum of reset per-loop counters. Live/worker validators now explicitly fail on evidence-write errors; a playable frame alone no longer counts as I/O-health verification.

These fixes do not lower person/face quality checks to force a positive result. Narration never changes incident severity, workflow or alarm decisions.

## Verification and limits

- `outputs/runtime_gaps_tests.xml`: full automated suite, **192 passing tests**, including background/legacy concurrency, API job lifecycle, metadata rejection, empty/reasoning-only replies, cache recovery, rotated enrollment, plate geometry/native OCR, transient/permanent file locks and cross-loop error-count regressions. One existing Starlette/httpx deprecation warning remains. JavaScript syntax and changed Python compilation checks pass.
- `outputs/identity_plate_runtime_validation.json`: three actual-model checks pass: an empty hallway is not accepted for enrollment; a controlled synthetic plate is read as `AB12CD3456` and confirmed by temporal voting; blank vehicle crops produce no plate. The plate fixture exercises real contour/OCR/voting code, **not** the vehicle detector or a real-road accuracy benchmark.
- Existing CCTV faces did not meet recognition quality requirements. A genuine positive identity-match test remains **not run**; two clear front-facing images of the same consenting person are needed. No production identities were enrolled or deleted. The test database is temporary.
- `outputs/summary_runtime_validation.json`: five running-API checks cover fast submission, responsive camera health, completed/labelled fallback, no alarm authority and unchanged event workflow. `real_vision_narration` is explicitly `not_verified`; a passing fallback test is not a successful AI-description test.
- `outputs/evidence_lock_validation.json`: two tests using real Windows file handles, not mocked file locks. A temporary lock recovers in approximately 0.08 seconds and the encoded clip decodes; a held lock remains a reported failure and retains the snapshot. Tests use temporary evidence only.
- `outputs/runtime_evidence_worker.json`: a fresh 40-second production-worker replay detects the supplied two-person fight, records audio-video fusion, has no fire event and has zero evidence-write errors. Deep evidence audit passes (18 checked files). This is an additional regression, not a new fight accuracy benchmark.
- `outputs/feedback_running_app.json`: **17/17 checks pass** after the evidence-fix restart, covering served controls, APIs, both AI-active frame decodes, worker I/O health and two playable incident clips. Both running workers report zero evidence/database-write errors. Camera registrations, enabled selections and incident history are preserved across restart. The earlier narrower check and its nonzero evidence-error counter are preserved in `outputs/runtime_before_lock_fix.json`.
- Browser visual/interaction QA remains **not run**: the Browser skill's connection and documented recovery checks returned no available browsers. HTTP responses and JS syntax do not establish that every UI interaction renders correctly.
- The existing actual-footage fight/bag/fire/smoke/crowd/fall/running/audio findings remain in the linked reports. They were not replaced by mock-only claims. Crouching/climbing/tailgating and several configured-zone rules still have controlled rule tests, not dedicated real-video validation; gunshot classification lacks real gunshot validation.

## Reproduce and use

```powershell
cd "C:\Users\shaha\OneDrive\Desktop\SIH prototype\ibvap"
.\.venv\Scripts\python.exe -m pytest -q --junitxml=outputs/runtime_gaps_tests.xml
.\.venv\Scripts\python.exe scripts/validate_identity_plate_runtime.py
.\.venv\Scripts\python.exe scripts/validate_evidence_lock.py
.\.venv\Scripts\python.exe scripts/validate_running_app.py
.\.venv\Scripts\python.exe scripts/validate_summary_runtime.py
```

The last two commands require the running server. To start it when port 8000 is free:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Open http://127.0.0.1:8000 and use Ctrl+F5 after an update. Keep the startup terminal open. Open an incident with a snapshot and choose **Ask local vision for summary**. The evidence fallback is available even without a suitable model; only a result explicitly labelled an AI description is model narration. For enrollment, use Person Gallery with consented, well-lit front-facing images; tiny CCTV faces are not reliable reference photos.

Remaining external inputs: fresh approval for the previously blocked model download, suitable consented face references, a readable real plate evaluation clip, and a browser connection for visual QA. Do not stage real violence, dangerous fires or weapon use for testing.
