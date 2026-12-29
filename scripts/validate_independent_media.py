"""Actual inference on independent university fall and crowd demonstrations."""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.analytics import TrackStateStore
from ai.pipeline.detector import Detector
from ai.pose import PoseEstimator
from ai.safety import SafetyAnalyzer
from ai.zones.zone_manager import ZoneManager


def validate(detector, filename, is_crowd=False):
    detector.model.predictor = None
    capture = cv2.VideoCapture(str(ROOT / "data/validation" / filename))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {filename}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    clock = [0.]
    safety = SafetyAnalyzer(now_provider=lambda: clock[0])
    pose = PoseEstimator(ROOT)
    states = TrackStateStore(filename)
    events, observations, trace = [], Counter(), []
    with tempfile.TemporaryDirectory(prefix="ibvap-independent-") as folder:
        path = Path(folder) / "zones.json"
        path.write_text(json.dumps({"zones": [], "lines": [], "rules": {"crowd_surge": {"enabled": is_crowd, "scope": "scene"}}}))
        zones = ZoneManager(str(path))
        # First minute contains normal walking and crowd escape, not just a
        # hand-picked positive frame. Fall/ADL clips are processed in full.
        stop = min(total, round(fps * 60)) if is_crowd else total
        stride = max(1, round(fps / (10 if is_crowd else 15)))
        for index in range(0, stop, stride):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                break
            clock[0] = index / fps
            if not is_crowd:
                frame = frame[:, frame.shape[1] // 2:]
            else:
                frame[:28, :180] = 0  # Ignore the source authors' activity label.
            batch = detector.detect(frame)
            observations.update(d.class_name for d in batch.detections)
            track_states = states.update(batch.detections)
            with patch("ai.pose.time.monotonic", lambda: clock[0]):
                if not is_crowd:
                    pose.process(frame, batch.detections, track_states, True)
            emitted = safety.process(batch.detections, filename, True, {k: s.metadata.get("pose") for k, s in track_states.items()})
            if not is_crowd:
                trace.append({"seconds": round(clock[0], 2), "tracks": [{"id": d.track_id, "box": d.bbox,
                    "state": dict(vars(safety._people[d.track_id])) if d.track_id in safety._people else None,
                    "pose": track_states[d.track_id].metadata.get("pose", {})} for d in batch.detections if d.class_name == "person"]})
            with patch("ai.zones.zone_manager.time.time", lambda: clock[0]):
                emitted += zones.check_intrusions(batch.detections)
            if is_crowd and index % 30 == 0:
                trace.append({"seconds": round(clock[0], 2), "crowd": dict(zones.crowd_diagnostics)})
            for event in emitted:
                events.append({"seconds": round(clock[0], 2), "type": event.event_type, "metadata": event.metadata})
                cv2.imwrite(str(ROOT / "outputs/feedback" / f"{Path(filename).stem}_{event.event_type}_{index}.jpg"), frame)
        capture.release()
    types = [e["type"] for e in events]
    expected = "crowd_surge" if is_crowd else "possible_person_collapse"
    positive = is_crowd or "fall" in filename
    return {"video": filename, "source_info": "data/validation/SOURCES.md", "seconds_tested": round(stop / fps, 2),
            "observations": dict(observations), "events": events, "expected_event": expected, "positive": positive,
            "passed": (expected in types) == positive, "trace": trace}


def main():
    detector = Detector("yolo26s.pt", confidence=.4, imgsz=640, device="auto", stride=1)
    report = []
    for filename in ("urfd-fall-01.mp4", "urfd-adl-01.mp4", "umn-crowd.avi"):
        report.append(validate(detector, filename, is_crowd="crowd" in filename))
        (ROOT / "outputs/feedback_independent_validation.json").write_text(json.dumps(report, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
        print(json.dumps({k: v for k, v in report[-1].items() if k != "trace"}, indent=2, default=str), flush=True)
    return 0 if all(r["passed"] for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
