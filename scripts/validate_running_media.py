"""Independent low-resolution crowd escape with explicit scene calibration."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.behavior import SuspicionEngine
from ai.pipeline.detector import Detector
from ai.zones.zone_manager import ZoneManager


def main():
    clock = [0.]
    # UMN is only 320x240: these explicit pixel-scale settings are for this
    # research scene, not production-wide defaults or a running classifier.
    calibration = {"running_speed_px_s": 35, "running_minimum_person_height_px": 20,
                   "fighting": {"enabled": False}}
    behavior = SuspicionEngine(calibration, lambda: clock[0])
    detector = Detector("yolo26s.pt", confidence=.4, imgsz=640, device="auto", stride=1)
    capture = cv2.VideoCapture(str(ROOT / "data/validation/umn-crowd.avi"))
    if not capture.isOpened():
        raise RuntimeError("Independent crowd media unavailable")
    fps = capture.get(cv2.CAP_PROP_FPS)
    events = []
    with tempfile.TemporaryDirectory(prefix="ibvap-running-") as folder:
        config = Path(folder) / "zones.json"
        config.write_text(json.dumps({"zones": [], "lines": [], "rules": {
            "after_hours": {"enabled": False}, "rapid_movement": {"threshold_px_per_sec": 35, "minimum_person_height_px": 20}}}))
        zones = ZoneManager(str(config))
        for index in range(0, int(fps*60), max(1, round(fps/10))):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                break
            clock[0] = index/fps
            frame[:28, :180] = 0  # Do not infer from the authors' labels.
            batch = detector.detect(frame)
            emitted = behavior.evaluate(batch.detections, "umn", True)
            with patch("ai.zones.zone_manager.time.time", lambda: clock[0]):
                emitted += zones.check_intrusions(batch.detections)
            for event in emitted:
                if event.event_type in {"rapid_running", "rapid_movement"}:
                    events.append({"seconds": round(clock[0], 2), "type": event.event_type, "metadata": event.metadata})
    capture.release()
    checks = {"initial_normal_10_seconds_clear": not any(e["seconds"] < 10 for e in events),
              "behavior_escape_detected": any(e["seconds"] >= 10 and e["type"] == "rapid_running" for e in events),
              "zone_escape_detected": any(e["seconds"] >= 10 and e["type"] == "rapid_movement" for e in events)}
    report = {"source": "data/validation/umn-crowd.avi", "calibration": calibration,
              "checks": checks, "events": events, "passed": all(checks.values())}
    (ROOT / "outputs/continuation_running_media.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
