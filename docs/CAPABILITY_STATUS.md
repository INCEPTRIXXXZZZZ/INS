# IBVAP capability status

The [2026-09-08 feature audit](FEATURE_AUDIT.md) separates code/regression coverage from real-footage validation. "Operational" describes implemented paths, not certified accuracy for every scene.

## Operational now

- YOLO + ByteTrack detection for people, vehicles, common animals, backpacks, handbags, and suitcases. Animals remain a separate class and cannot trigger person-intrusion rules.
- Per-camera RTSP/MJPEG/file inputs with bounded latest-frame buffering, reconnect diagnostics, preview-only capacity protection, and separate input/display/AI FPS.
- Restricted polygons, directional tripwires, after-hours motion, loitering, group loitering, rapid motion, wrong direction, stopped vehicles, crowd surge cues, and separate person/vehicle directional entry/exit counts.
- Optional animal-movement events in perimeter/wildlife/restricted zones; animals remain suppressed from every person rule.
- Conservative opt-in P2 rules for same-session repeat visits, rapid same-direction gate crossings, route-corridor deviation, and possible boundary climbing. Each states its evidence limitation and stays disabled until a matching zone/tripwire is configured.
- Selective YOLO26n 17-keypoint pose enrichment for people, feeding pose evidence into fall and boundary-climb rules without replacing temporal confirmation.
- Temporal person-safety state machine: `NORMAL -> POSSIBLE_FALL -> PERSON_DOWN -> RECOVERED`. It combines geometry, pose when visible, persistence, and motion before `possible_person_collapse` is raised.
- Temporal unattended-object cue for tracked backpacks/handbags/suitcases that remain stationary without a nearby person.
- Camera-integrity monitoring for persistent frozen frames, obstruction/view loss, severe defocus, and (for live sources) large established-view changes.
- Purpose-trained YOLOv8n fire/smoke detector with spatially matched N-of-M temporal confirmation, small-fire tile inference, confidence/box overlays, and certified-alarm limitations attached to every event.
- FFmpeg PCM extraction from file/RTSP/MJPEG sources, adaptive impulse gating, and local Google YAMNet AudioSet classification for gunshot-, explosion-, firecracker-, and glass-like candidates. Audio and related visual signals share multimodal incident metadata.
- True incident consolidation: related signals keep their individual evidence rows and also upsert one incident row with timeline, highest severity, reasons, tracks, zones, and operator workflow.
- Smart Focus on the dashboard, a forensic incident timeline, cue/box annotations, and active operational health alerts.
- Annotated snapshots and bounded pre/post clips, SQLite incident workflow, WebSocket delivery, optional C2 outbox, and SHA-256 audit-chain verification.
- Persistent face/plate sighting history supports recurrence across cameras and restarts when consented face recognition or ANPR is explicitly enabled.
- Operational events cover source/FPS/latency/drops, GPU memory, disk space, evidence writes, database writes, and configured C2 disconnection.

## Honest limitations

- Collapse, altercation, low-posture, crowd, fire, and smoke outputs are triage cues, not medical diagnoses or proof of a particular action. Operators must verify the evidence.
- Fire/smoke vision is not a certified life-safety detector; certified alarms remain authoritative.
- Gunshot/explosion labels are conservative AudioSet classifications of an anomalous impulse, not forensic source identification. Human verification is always required.
- Cross-camera recurrence requires an opted-in readable plate or consented enrolled face. Anonymous ByteTrack IDs are never treated as cross-camera identity.
- ONVIF/PTZ actuation and thermal-specific inference still require matching hardware.

## Demo-safe operating envelope

The RTX 4060 profile allows up to two active AI feeds; extra feeds should remain previews. Start with 6-12 target AI FPS per camera. Pose defaults to a 0.5-second sampling interval; fire/smoke defaults to 0.25 seconds, with tiles no more often than every 0.5 seconds. Actual rates depend on fresh frames and inference load. The latest production-worker benchmark covers one camera, not a guaranteed two-camera frame rate. Configure matching zone types before demonstrating specialized rules.
