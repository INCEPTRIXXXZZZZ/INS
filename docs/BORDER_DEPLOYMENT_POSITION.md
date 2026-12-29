# Operational Position: What This Prototype Is and Is Not

IBVAP is a local edge-video analytics prototype, not a system ready to make border-enforcement decisions. It can assist an operator by prioritising video for review, preserving evidence, and running when Internet access is unavailable. A human operator must verify every alert.

## Implemented for the prototype

- Local MP4, webcam, and RTSP input abstraction
- Local GPU inference and local SQLite event history
- Per-camera zones, tracks, explainable event rules, evidence clips, and operator acknowledgement
- Bounded active-camera configuration to protect an edge GPU from overload

## Required before real deployment

- Role-based authentication, secure credential storage, TLS, network segmentation, and audit tamper verification
- Formal camera calibration and site-specific thresholds, including low-light validation
- Health monitoring, restart supervisor, storage retention policy, encrypted evidence, backup power, and hardware burn-in testing
- Field acceptance testing for weather, glare, fog, masks, occlusion, wildlife, false positives, and RTSP reconnects
- Approved operating procedures defining escalation, retention, access, and human review

Never label an event as a confirmed intruder or “suspicious person.” The current system correctly reports observable facts such as “person entered configured restricted zone.”
