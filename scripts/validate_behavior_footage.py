"""Exercise actual person/object inference and temporal rules on local demo clips."""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.behavior import SuspicionEngine
from ai.pipeline.detector import Detector
from ai.safety import SafetyAnalyzer
from ai.semantic_correction import PortableObjectSemanticCorrector


class Clock:
    value = 0.0
    def __call__(self):
        return self.value


def validate(detector, name, required=(), prohibited=(), sample_fps=6):
    clock = Clock()
    behavior = SuspicionEngine(now_provider=clock)
    safety = SafetyAnalyzer(now_provider=clock)
    corrector = PortableObjectSemanticCorrector(now_provider=clock)
    detector.model.predictor = None
    capture = cv2.VideoCapture(str(ROOT / "data" / "videos" / name))
    if not capture.isOpened():
        return {"video": name, "passed": False, "error": "Cannot open source"}
    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / sample_fps))
    counts, types, first = Counter(), Counter(), {}
    inference_ms = []
    event_details = []
    for index in range(0, total, step):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            continue
        clock.value = index / fps
        batch = detector.detect(frame)
        detections = corrector.process(frame, batch.detections, True)
        counts.update(d.class_name for d in detections)
        events = behavior.evaluate(detections, name, True, frame) + safety.process(detections, name, True)
        for event in events:
            types[event.event_type] += 1
            first.setdefault(event.event_type, round(clock.value, 2))
            event_details.append({"video_seconds": round(clock.value, 2), "type": event.event_type, "metadata": getattr(event, "metadata", {})})
            if event.event_type == "possible_altercation":
                cv2.imwrite(str(ROOT / "outputs" / f"astra_behavior_{Path(name).stem[:30]}_{index}.jpg"), frame)
        inference_ms.append(detector.metrics.latency_ms)
    capture.release()
    return {"video": name, "detection_observations": dict(counts), "events": dict(types),
            "first_event_video_seconds": first, "required_events": list(required), "prohibited_events": list(prohibited),
            "event_details": event_details,
            "mean_primary_inference_ms": round(sum(inference_ms) / max(1, len(inference_ms)), 2),
            "passed": all(types[kind] for kind in required) and not any(types[kind] for kind in prohibited)}


def main():
    detector = Detector(model_name="yolo26s.pt", confidence=.4, imgsz=640, device="auto", stride=1)
    report = [
        validate(detector, "Avi and Akshat fight.mp4", required=("possible_altercation",)),
        validate(detector, "harsh fight with avi and akshat fighttt.mp4", required=("possible_altercation",)),
        validate(detector, "unidentified object left behind.mp4", required=("unattended_object",), prohibited=("possible_altercation",)),
        validate(detector, "VIRAT_S_010204_05_000856_000890.mp4", prohibited=("possible_altercation",)),
    ]
    (ROOT / "outputs" / "astra_behavior_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all(item["passed"] for item in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
