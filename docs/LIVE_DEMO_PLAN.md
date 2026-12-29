# Live Demonstration Plan (implement after Phase 2 validation)

## Recommended judge setup

Use a phone only as a local-LAN RTSP camera. The laptop remains the edge AI node: no cloud service is required. Configure a large virtual polygon at the bottom of the phone view, then have one teammate cross it. The expected story is detection, a red zone, an alert tone, an incident card, screenshot, short evidence clip, and operator acknowledgement.

Keep the recorded MP4 demo as the primary fallback. A phone stream is a high-impact secondary demonstration because Wi-Fi, codecs, and mobile-app permissions can fail.

## Multi-camera design constraint

Do not run eight independent `yolo26s` pipelines at full FPS on an 8 GB RTX 4060. It risks VRAM pressure and bad latency. The next implementation will use:

1. A 2×4 camera grid with low-rate preview frames.
2. One active full-resolution AI pipeline for the selected/alerting feed.
3. Optional round-robin inference for inactive feeds at a low configurable rate.
4. Automatic focus and a short tone for warning events; a persistent red focus card and stronger tone for high events.

The initial grid may deliberately mix one live phone stream with controlled local MP4 feeds. It must be labelled as a demonstration of a multi-camera architecture, not a claim that all eight feeds are concurrently analysed at full rate.
