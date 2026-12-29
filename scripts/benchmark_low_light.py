"""Measure low-light preprocessing on a local video without changing a camera feed.

Usage:
  python scripts/benchmark_low_light.py data/videos/dark_clip.mp4 --method clahe
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

# Allow direct execution from the repository root on Windows and Linux.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.night_mode import LowLightProcessor
from ai.pipeline.detector import Detector


def parse_args():
    parser = argparse.ArgumentParser(description="Compare raw and enhanced YOLO inference on sampled video frames.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--method", choices=("clahe", "gamma", "normalize"), default="clahe")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open: {args.video}")
    total = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    sample_indices = {int(index * max(0, total - 1) / max(1, args.samples - 1)) for index in range(args.samples)}
    processor = LowLightProcessor({"enabled": True, "method": args.method})
    raw_detector = Detector(model_name=args.model, device=args.device, stride=1)
    enhanced_detector = Detector(model_name=args.model, device=args.device, stride=1)
    # Warm both independently so the reported per-path timings do not include
    # CUDA/model first-use cost.  Reset tracker state before measurement.
    ok, warm_frame = capture.read()
    if ok:
        warm_result = processor.enhance(warm_frame)
        raw_detector.detect(warm_frame)
        enhanced_detector.detect(warm_result.frame)
        for detector in (raw_detector, enhanced_detector):
            detector._frame_counter = 0
            detector._last_detections = []
            detector.model.predictor = None
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    rows, frame_index, raw_seconds, enhanced_seconds = [], 0, 0.0, 0.0
    started = time.perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index in sample_indices:
            enhanced = processor.enhance(frame)
            raw_started = time.perf_counter()
            raw = raw_detector.detect(frame).detections
            raw_seconds += time.perf_counter() - raw_started
            enhanced_started = time.perf_counter()
            processed = enhanced_detector.detect(enhanced.frame).detections
            enhanced_seconds += time.perf_counter() - enhanced_started
            rows.append({"frame": frame_index, "brightness": round(enhanced.brightness_before, 1),
                         "enhanced": enhanced.applied, "method": enhanced.method,
                         "raw_detections": len(raw), "enhanced_detections": len(processed)})
        frame_index += 1
    capture.release()
    elapsed = max(.001, time.perf_counter() - started)
    result = {"video": str(args.video), "method": args.method, "samples": len(rows),
              "elapsed_seconds": round(elapsed, 2), "sample_fps": round(len(rows) / elapsed, 2),
              "raw_inference_fps": round(len(rows) / max(.001, raw_seconds), 2),
              "enhanced_inference_fps": round(len(rows) / max(.001, enhanced_seconds), 2),
              "mean_brightness": round(sum(row["brightness"] for row in rows) / max(1, len(rows)), 1),
              "raw_detections": sum(row["raw_detections"] for row in rows),
              "enhanced_detections": sum(row["enhanced_detections"] for row in rows), "frames": rows}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
