# Phase 2 — Event Intelligence and Evidence

## Implemented rules

- **Restricted-zone entry:** a person track changes from outside to inside a configured polygon.
- **Loitering:** the same person remains in a zone longer than `rules.loiter_seconds`.
- **Virtual-line crossing:** a track changes side relative to a configured directed line.
- **Rapid movement:** image-plane speed exceeds `rules.rapid_motion_px_per_sec` for the configured duration.

These are deterministic, configurable rules. `rapid_movement` is deliberately not labelled as a real-world running speed: without camera calibration, pixels per second is not metres per second.

## Evidence

For every event the pipeline writes `outputs/evidence/<event-id>/`:

- `snapshot.jpg` — annotated frame at the event
- `event.json` — event metadata
- `incident.mp4` — bounded rolling clip, normally five seconds before and five seconds after the event

Video writing occurs on a separate worker thread to keep inference responsive. A clip generated immediately before shutdown can be shorter than ten seconds.

## Configuration

Edit `configs/zones.json` before starting the app. Polygon coordinates refer to the original source-frame resolution. Configure a separate file per camera in a multi-camera deployment.
