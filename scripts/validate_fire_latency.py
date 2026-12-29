"""Sequential media-time fire latency check using saved camera settings."""
import copy
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ai.environmental import TrainedFireSmokeDetector


class Clock:
    value = 0.0
    def __call__(self): return self.value


def validate(registry, camera_id, stop_seconds, visible_onset):
    camera = next(item for item in registry["cameras"] if item["camera_id"]==camera_id)
    settings = copy.deepcopy(camera["analytics"]["fire_smoke"])
    settings["model"] = str(ROOT/settings["model"])
    clock = Clock()
    detector = TrainedFireSmokeDetector(ROOT,settings,clock)
    capture = cv2.VideoCapture(str(ROOT/camera["source_uri"]))
    fps = capture.get(cv2.CAP_PROP_FPS)
    first_fire = None
    while capture.isOpened():
        ok,frame=capture.read()
        if not ok: break
        clock.value = capture.get(cv2.CAP_PROP_POS_FRAMES)/fps
        if clock.value > stop_seconds: break
        events=detector.process(frame,camera_id)
        if first_fire is None and any(event.event_type=="fire_detected" for event in events):
            first_fire=clock.value
            break
    capture.release()
    return {"camera_id":camera_id,"video":camera["source_uri"],
            "visually_reviewed_approximate_onset_seconds":visible_onset,
            "first_fire_event_seconds":round(first_fire,2) if first_fire is not None else None,
            "approximate_detection_delay_seconds":round(first_fire-visible_onset,2) if first_fire is not None else None,
            "settings":{key:settings.get(key) for key in ("imgsz","sample_seconds","fire_early_required_frames","fire_confidence")},
            "passed":first_fire is not None and first_fire <= stop_seconds}


def main():
    registry=json.loads((ROOT/"configs/cameras.json").read_text())
    # Onsets are approximate manual observations, not annotated ground truth.
    report=[validate(registry,"firetest3",12,4.5),validate(registry,"firetest",18,10.75)]
    (ROOT/"outputs/fire_latency_validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return 0 if all(item["passed"] for item in report) else 1


if __name__=="__main__": raise SystemExit(main())
