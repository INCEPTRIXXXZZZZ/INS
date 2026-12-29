"""Read-only checks of the running dashboard, APIs, frames and ready clips."""
import json
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"


def get(path):
    with urlopen(BASE + path, timeout=15) as response:
        return response.read()


def main():
    report = []
    for path in ("/system/status", "/health/system", "/health/cameras", "/camera-catalog",
                 "/events?limit=15", "/incidents", "/face-gallery/persons", "/watchlist/plates", "/rule-templates"):
        try:
            json.loads(get(path))
            report.append({"check": path, "passed": True})
        except Exception as error:
            report.append({"check": path, "passed": False, "error": str(error)})
    page = get("/").decode("utf-8")
    report.append({"check": "new camera controls served", "passed": all(
        control in page for control in ("unattendedSeconds", "fightEnabled", "sceneCrowdSurgeEnabled"))})
    for camera in json.loads(get("/health/cameras")):
        if camera["source_status"] != "running":
            continue
        decoded = cv2.imdecode(np.frombuffer(get("/live/frame/" + camera["camera_id"]), np.uint8), cv2.IMREAD_COLOR)
        report.append({"check": "live frame " + camera["camera_id"], "passed": decoded is not None,
                       "ai_active": camera["ai_active"], "evidence_write_errors": camera["evidence_write_errors"],
                       "database_write_errors": camera["database_write_errors"]})
        report.append({"check": "worker I/O health " + camera["camera_id"],
                       "passed": camera["evidence_write_errors"] == 0 and camera["database_write_errors"] == 0,
                       "last_evidence_failure":camera.get("last_evidence_failure"),
                       "last_database_error":camera.get("last_database_error")})
    checked_clips = 0
    for event in json.loads(get("/events?limit=15")):
        status = json.loads(get("/events/" + event["event_id"] + "/clip-status"))
        if not status.get("ready"):
            continue
        capture = cv2.VideoCapture(BASE + status["clip_path"])
        ok, frame = capture.read()
        capture.release()
        report.append({"check": "ready incident clip", "event_type": event["event_type"], "passed": bool(ok and frame is not None)})
        checked_clips += 1
        if checked_clips == 2:
            break
    report.append({"check": "ready clips available for verification", "passed": checked_clips > 0})
    (ROOT / "outputs/feedback_running_app.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if all(item["passed"] for item in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
