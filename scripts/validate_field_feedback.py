"""Repeatable validation for the field-feedback fire sensitivity changes."""

from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.environmental import TrainedFireSmokeDetector


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


def validate_video(relative_path: str, expected_fire: bool | None, expected_smoke: bool | None = None,
                   fire_early_required_frames: int = 3) -> dict:
    clock = Clock()
    detector = TrainedFireSmokeDetector(ROOT, {
        "inference_confidence": 0.05,
        "fire_confidence": 0.05,
        "fire_strong_confidence": 0.14,
        "fire_early_confidence": 0.075,
        "fire_early_required_frames": fire_early_required_frames,
        "smoke_confidence": 0.42,
        "sample_seconds": 0.25,
        "window_frames": 5,
        "fire_required_frames": 2,
        "required_frames": 3,
        "small_fire_tiling": True,
        "tile_interval_seconds": 0.2,
        "imgsz": 960,
    }, clock)
    capture = cv2.VideoCapture(str(ROOT / relative_path))
    if not capture.isOpened():
        return {"video": relative_path, "passed": False, "error": "Video cannot be opened"}
    frame_count = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    source_fps = max(capture.get(cv2.CAP_PROP_FPS), 1.0)
    # Cover the entire clip at a fixed media-time interval, not isolated windows.
    sample_indices = list(range(0, frame_count, max(1, round(source_fps * 0.3))))
    positive_samples = 0
    positive_timestamps = []
    event_types = []
    event_timestamps = []
    strongest_fire = 0.0
    for frame_index in sample_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            continue
        # Temporal persistence uses actual video time; sparse seeks must never
        # compress many seconds of unrelated frames into a false confirmation.
        clock.value = frame_index / source_fps
        events = detector.process(frame, Path(relative_path).stem)
        fires = [item for item in detector.last_overlays if item["label"] == "fire"]
        if fires:
            strongest = max(fires, key=lambda item: item["confidence"])
            x1, y1, x2, y2 = strongest["bbox"]
            crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            hot_ratio = 0.0
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hue, saturation, value = cv2.split(hsv)
                hot = ((hue <= 35) | (hue >= 170)) & (saturation >= 90) & (value >= 140)
                hot_ratio = float(hot.mean())
            positive_samples += 1
            positive_timestamps.append({
                "seconds": round(frame_index / source_fps, 2),
                "confidence": strongest["confidence"],
                "bbox": strongest["bbox"],
                "hot_pixel_ratio": round(hot_ratio, 3),
            })
            strongest_fire = max(strongest_fire, max(item["confidence"] for item in fires))
        event_types.extend(event.event_type for event in events)
        event_timestamps.extend({
            "seconds": round(frame_index / source_fps, 2),
            "type": event.event_type,
        } for event in events)
    capture.release()
    detected = "fire_detected" in event_types
    return {
        "video": relative_path,
        "expected_fire": expected_fire,
        "fire_detected": detected,
        "smoke_detected": "smoke_detected" in event_types,
        "expected_smoke": expected_smoke,
        "positive_samples": positive_samples,
        "positive_timestamps": positive_timestamps,
        "strongest_fire_confidence": round(strongest_fire, 3),
        "events": sorted(set(event_types)),
        "event_timestamps": event_timestamps,
        "passed": (expected_fire is None or detected == expected_fire) and (expected_smoke is None or ("smoke_detected" in event_types) == expected_smoke),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/astra_hazard_validation.json")
    parser.add_argument("--fire-early-required-frames", type=int, default=3,
                        help="Weak/medium fire confirmations required; strong proposals still use two")
    args = parser.parse_args()
    report = [
        validate_video("data/videos/fire3.mp4", True, fire_early_required_frames=args.fire_early_required_frames),
        validate_video("data/videos/fire4.mp4", True, fire_early_required_frames=args.fire_early_required_frames),
        validate_video("data/videos/Avi and Akshat fight.mp4", False, fire_early_required_frames=args.fire_early_required_frames),
        validate_video("data/videos/unidentified object left behind.mp4", False, fire_early_required_frames=args.fire_early_required_frames),
        validate_video("data/videos/VIRAT_S_010204_05_000856_000890.mp4", False, fire_early_required_frames=args.fire_early_required_frames),
        validate_video("data/videos/VIRAT_S_050201_05_000890_000944.mp4", False, fire_early_required_frames=args.fire_early_required_frames),
        validate_video("data/videos/smoke2.mp4", None, True, fire_early_required_frames=args.fire_early_required_frames),
    ]
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps([{key: value for key, value in item.items() if key not in {"positive_timestamps", "event_timestamps"}} for item in report], indent=2))
    return 0 if all(item["passed"] for item in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
