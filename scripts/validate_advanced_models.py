"""Run repeatable advanced-model checks against a real local video."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.audio_stream import AudioSetClassifier


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="data/videos/harsh fight with avi and akshat fighttt.mp4")
    parser.add_argument("--output", default="outputs/advanced_validation.json")
    args = parser.parse_args()
    video = ROOT / args.video
    output = ROOT / args.output
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "video": str(video), "checks": {}}

    capture = cv2.VideoCapture(str(video))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count // 2))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not decode validation video: {video}")

    pose = YOLO(str(ROOT / "models/yolo26n-pose.pt"))
    pose_result = pose.predict(frame, conf=0.25, imgsz=512, verbose=False)[0]
    pose_people = int(len(pose_result.boxes)) if pose_result.boxes is not None else 0
    pose_keypoints = int(pose_result.keypoints.xy.shape[0]) if pose_result.keypoints is not None else 0
    report["checks"]["pose"] = {"ok": pose_keypoints > 0, "people": pose_people,
                                          "keypoint_sets": pose_keypoints, "model": "yolo26n-pose.pt"}

    fire = YOLO(str(ROOT / "models/fire_smoke_yolov8.pt"))
    fire_result = fire.predict(frame, conf=0.42, imgsz=512, verbose=False)[0]
    hazard_count = int(len(fire_result.boxes)) if fire_result.boxes is not None else 0
    report["checks"]["fire_smoke"] = {"ok": True, "detections_on_non_fire_fight_frame": hazard_count,
                                                "classes": fire.names, "model": "fire_smoke_yolov8.pt"}

    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    process = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", "1", "-i", str(video),
                              "-vn", "-t", "2", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                             capture_output=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    samples = np.frombuffer(process.stdout, dtype="<i2").astype(np.float32) / 32768.0
    audio = {"ok": samples.size >= 16000, "decoded_samples": int(samples.size)}
    if samples.size >= 16000:
        audio["classification"] = AudioSetClassifier(ROOT, {}).classify(samples, 16000)
    else:
        audio["note"] = "This video has no usable audio track; live audio worker will report that state without affecting video"
    report["checks"]["audio"] = audio
    report["passed"] = all(check.get("ok", False) for check in report["checks"].values())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["checks"]["pose"]["ok"] and report["checks"]["fire_smoke"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

