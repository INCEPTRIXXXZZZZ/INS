"""Run the production worker with local media and isolated evidence/database files."""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.camera_manager import CameraWorker
from backend.app.integrity import AuditChain


def main():
    with tempfile.TemporaryDirectory(prefix="ibvap-worker-") as folder:
        root = Path(folder)
        (root / "zones.json").write_text(json.dumps({"zones": [{"id": "test", "name": "Test", "type": "restricted",
            "points": [[0, 0], [3000, 0], [3000, 3000], [0, 3000]]}], "lines": []}))
        audit = AuditChain(str(root / "audit.jsonl"))
        events = []
        config = {"camera_id": "validation", "name": "Validation", "source_type": "file",
                  "source_uri": str(ROOT / "data/videos/harsh fight with avi and akshat fighttt.mp4"),
                  "priority": "HIGH", "ai_target_fps": 12, "zone_config": "zones.json",
                  "analytics": {"fire_smoke": {"model": str(ROOT / "models/fire_smoke_yolov8.pt")},
                                "pose": {"model": str(ROOT / "models/yolo26n-pose.pt")},
                                "audio": {"classification_enabled": False}}}
        settings = {"model_name": str(ROOT / "yolo26s.pt"), "confidence": .4, "imgsz": 640,
                    "device": "auto", "database_path": "events.db"}
        worker = CameraWorker(root, config, settings, events.append, audit)
        worker.start()
        deadline = time.monotonic() + 40
        first_frame = None
        samples = []
        try:
            while time.monotonic() < deadline:
                state = worker.state
                if state["source_status"] == "error":
                    break
                if state.get("latest_frame_jpeg"):
                    if first_frame is None:
                        first_frame = time.monotonic()
                    samples.append({key: state.get(key) for key in ("source_status", "ai_fps", "display_fps", "latency_ms", "audio_status")})
                    if time.monotonic() - first_frame >= 8:
                        break
                time.sleep(.5)
        finally:
            worker.stop()
        clips = list(root.glob("outputs/evidence/*/*/incident.mp4"))
        result = {"frames_received": first_frame is not None, "worker_stopped": not worker.thread.is_alive(), "last_samples": samples[-5:],
                  "events": len(events), "clips": len(clips), "analytics_status": worker.state.get("analytics_status"),
                  "evidence_error": worker.state.get("last_evidence_error"), "database_error": worker.state.get("last_database_error"),
                  "worker_error": worker.state.get("last_error"), "audit": audit.verify(check_files=True)}
        result["passed"] = bool(first_frame is not None and result["worker_stopped"] and events and len(clips) == len(events) and result["audit"]["valid"]
                                and not result["evidence_error"] and not result["database_error"] and not result["worker_error"])
        (ROOT / "outputs/astra_worker_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
