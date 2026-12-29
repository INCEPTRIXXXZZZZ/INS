"""Exercise saved camera analytics through the real-time production worker.

Only models/media are shared; databases, evidence and zones are isolated.
Reports and selected diagnostic screenshots are retained under outputs/feedback.
"""
import argparse
import copy
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.camera_manager import CameraWorker
from backend.app.integrity import AuditChain

CASES = {
    "bag": ("unidentified_object_left_behind", 26, ["unattended_object"], ["possible_altercation", "fire_detected"]),
    "fight_two": ("mojo6", 40, ["possible_altercation"], ["fire_detected"]),
    "fight_three": ("threepeoplefight", 23, ["possible_altercation"], ["fire_detected"]),
    "normal_crowd": ("north_gate", 34, [], ["possible_altercation", "fire_detected", "crowd_surge"]),
    "normal_building": ("check_post", 54, [], ["fire_detected", "crowd_surge"]),
    "fire3": ("firetest3", 12, ["fire_detected"], []),
    "fire4": ("firetest", 22, ["fire_detected"], []),
}


def validate(name, registry):
    camera_id, seconds, required, prohibited = CASES[name]
    saved = next(c for c in registry["cameras"] if c["camera_id"] == camera_id)
    config = copy.deepcopy(saved)
    config.update(priority="HIGH", ai_target_fps=30, record_annotated_video=False)
    config["source_uri"] = str(ROOT / config["source_uri"])
    options = config.setdefault("analytics", {})
    for feature, model in (("fire_smoke", "fire_smoke_yolov8.pt"), ("pose", "yolo26n-pose.pt")):
        options.setdefault(feature, {})["model"] = str(ROOT / "models" / model)
    options["face_detector_model"] = str(ROOT / "models/face_detection_yunet_2023mar.onnx")
    options["face_recognizer_model"] = str(ROOT / "models/face_recognition_sface_2021dec.onnx")
    options.setdefault("anpr", {})["model_directory"] = str(ROOT / "models/easyocr")
    options.setdefault("audio", {}).update(model=str(ROOT / "models/yamnet/yamnet.onnx"), labels=str(ROOT / "models/yamnet/yamnet_categories.tsv"))
    if name.startswith("normal"):
        options["crowd_surge"] = {"enabled": True}
    destination = ROOT / "outputs/feedback"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ibvap-feedback-") as folder:
        root = Path(folder)
        zones = ROOT / config.get("zone_config", "configs/zones.json")
        zone_options = json.loads(zones.read_text())
        # These footage checks must not change with the local wall-clock hour.
        # After-hours policy has separate positive/negative time-window tests;
        # enabling it here floods ordinary parked-car footage after 20:00.
        zone_options.setdefault("rules", {}).setdefault("after_hours", {})["enabled"] = False
        (root / "zones.json").write_text(json.dumps(zone_options))
        config["zone_config"] = "zones.json"
        audit = AuditChain(str(root / "audit.jsonl"))
        events, samples = [], []
        def record(event):
            events.append(event)
            print(name, event["event_type"], flush=True)
            if event["event_type"] == "possible_altercation":
                print(json.dumps(event.get("metadata", {}), default=lambda v: v.item() if hasattr(v, "item") else str(v)), flush=True)
        worker = CameraWorker(root, config, {"model_name": str(ROOT / "yolo26s.pt"), "confidence": .4,
            "imgsz": 640, "device": "auto", "database_path": "events.db"}, record, audit)
        worker.start()
        deadline, first_frame = time.monotonic() + seconds + 60, None
        maximum_faces, maximum_bag_seconds, false_fire_boxes = 0, 0, 0
        try:
            while time.monotonic() < deadline:
                state = worker.state
                if state["source_status"] == "error":
                    break
                if state.get("latest_frame_jpeg"):
                    first_frame = first_frame or time.monotonic()
                    maximum_faces = max(maximum_faces, state.get("visible_face_count", 0))
                    for progress in state.get("unattended_objects", {}).values():
                        maximum_bag_seconds = max(maximum_bag_seconds, progress["elapsed_seconds"])
                    if name.startswith("normal"):
                        false_fire_boxes += sum(h["label"] == "fire" for h in state.get("confirmed_hazards", []))
                    samples.append({key: state.get(key) for key in ("ai_fps", "display_fps", "detection_counts", "unattended_objects", "visible_face_count")})
                    if maximum_faces and not (destination / f"{name}_faces.jpg").exists():
                        (destination / f"{name}_faces.jpg").write_bytes(state["latest_frame_jpeg"])
                    if time.monotonic() - first_frame >= seconds:
                        break
                time.sleep(.15)
        finally:
            worker.stop()
        types = Counter(event["event_type"] for event in events)
        # Preserve evidence for manual review before isolated test data expires.
        for event in events:
            if event["event_type"] in required + prohibited:
                paths = list(root.glob(f"outputs/evidence/*/{event['event_id']}/snapshot.jpg"))
                if paths:
                    (destination / f"{name}_{event['event_type']}.jpg").write_bytes(paths[0].read_bytes())
        result = {"case": name, "source": saved["source_uri"], "runtime_seconds": seconds,
            "test_overrides": {"after_hours_enabled": False, "reason": "wall-clock-independent footage regression; schedule rules tested separately"},
            "events": dict(types), "event_details": events, "required": required, "prohibited": prohibited,
            "maximum_faces": maximum_faces, "maximum_bag_countdown_seconds": maximum_bag_seconds,
            "false_fire_overlay_samples": false_fire_boxes, "samples": samples[-12:],
            "analytics_status": worker.state.get("analytics_status"), "error": worker.state.get("last_error"),
            "evidence_error": worker.state.get("last_evidence_error"), "audit": audit.verify(check_files=True),
            "evidence_write_errors": worker.state.get("evidence_write_errors", 0),
            "last_evidence_failure": worker.state.get("last_evidence_failure"),
            "effective_analytics": options, "worker_stopped": not worker.thread.is_alive()}
        result["passed"] = bool(first_frame and all(types[t] for t in required) and not any(types[t] for t in prohibited)
            and not false_fire_boxes and result["worker_stopped"] and result["audit"]["valid"] and not result["error"]
            and not result["evidence_error"] and not result["evidence_write_errors"])
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--output", default="outputs/feedback_production_validation.json")
    parser.add_argument("--check-running", action="store_true", help="Also reject rapid-motion alerts in the normal crowd case")
    args = parser.parse_args()
    if args.check_running:
        CASES["normal_crowd"][3].extend(["rapid_running", "rapid_movement"])
    registry = json.loads((ROOT / "configs/cameras.json").read_text())
    results = []
    for name in args.cases:
        results.append(validate(name, registry))
        encode = lambda value: value.item() if hasattr(value, "item") else str(value)
        (ROOT / "outputs/feedback" / f"{name}_validation.json").write_text(json.dumps(results[-1], indent=2, default=encode), encoding="utf-8")
        (ROOT / args.output).write_text(json.dumps(results, indent=2, default=encode), encoding="utf-8")
        print(json.dumps({k: v for k, v in results[-1].items() if k not in {"samples", "effective_analytics", "event_details"}}, indent=2), flush=True)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
