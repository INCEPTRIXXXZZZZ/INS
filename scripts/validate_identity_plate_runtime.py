"""Real local models; temporary gallery only, no production identity writes."""
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.face_recognition import FaceRecognitionService, OpenCVSFaceBackend
from ai.anpr import OfflineANPRService, PlateReader, ContourPlateDetector, EasyOCRBackend
from ai.pipeline.detector import Detection
from backend.app.database import SyncDatabase


def whole_frame(frame, track=1, kind="person"):
    height, width = frame.shape[:2]
    return Detection(track, kind, .99, (0, 0, width, height), (width//2, height))


def main():
    report = []
    with tempfile.TemporaryDirectory(prefix="ibvap-identity-check-") as folder:
        db = SyncDatabase(str(Path(folder)/"test.db"))
        db.init()
        try:
            backend = OpenCVSFaceBackend(ROOT/"models/face_detection_yunet_2023mar.onnx", ROOT/"models/face_recognition_sface_2021dec.onnx")
            capture = cv2.VideoCapture(str(ROOT/"data/videos/unidentified object left behind.mp4"))
            frames = []
            for seconds in (.8, 1., 1.2, 1.4, 1.6):
                capture.set(cv2.CAP_PROP_POS_MSEC, seconds*1000)
                ok, frame = capture.read()
                if not ok:
                    continue
                for rotation in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
                    candidate = frame if rotation is None else cv2.rotate(frame, rotation)
                    observation = backend.analyze(candidate)
                    if observation.embedding is not None:
                        frames.append((seconds, rotation, candidate))
                        break
            capture.release()
            report.append({"check": "clear face frames available", "frames": [(s,r) for s,r,_ in frames],
                           "status": "available" if len(frames)>=2 else "needs_reference_photos",
                           "reason": "Existing footage lacks two recognition-quality face frames; do not weaken quality checks to manufacture a match"})
            capture = cv2.VideoCapture(str(ROOT/"data/videos/unidentified object left behind.mp4"))
            capture.set(cv2.CAP_PROP_POS_MSEC,1000)
            ok, hallway = capture.read()
            capture.release()
            observation = backend.analyze_enrollment(hallway) if ok else None
            report.append({"check": "empty hallway not accepted as enrollment face", "passed": observation is not None and observation.embedding is None})
            if len(frames)>=2:
                service = FaceRecognitionService(ROOT, db, enabled=True, model_backend=backend)
                enrollment = service.enroll_identity(frames[0][2], "temporary-demo", "Temporary supplied-demo reference", "AUTHORIZED",
                    "User-requested isolated local test; temporary gallery, no production enrollment")
                results = [service.recognize_track(frame, whole_frame(frame, i+1)).to_dict() for i,(_,_,frame) in enumerate(frames[1:])]
                report.append({"check": "SFace enrolled reference and separate video frames", "enrollment": enrollment,
                               "results": results, "passed": any(r["status"] == "AUTHORIZED" for r in results)})
                negative = service.recognize_track(np.zeros((240,320,3),np.uint8), whole_frame(np.zeros((240,320,3),np.uint8), 100))
                report.append({"check": "blank frame has no face match", "status": negative.status, "passed": negative.status=="NO_FACE"})
            # Controlled typography validates actual OCR + proposals + voting,
            # not real-road plate accuracy or the vehicle detector itself.
            image = np.full((300,600,3), 65, np.uint8)
            cv2.rectangle(image, (125,170), (480,245), (245,245,245), -1)
            cv2.putText(image, "AB12CD3456", (140,222), cv2.FONT_HERSHEY_SIMPLEX, 1.45, (5,5,5), 3, cv2.LINE_AA)
            cv2.imwrite(str(ROOT/"outputs/feedback/plate_runtime_fixture.jpg"),image)
            clock = [10.]
            service = OfflineANPRService(ROOT, db, enabled=True, clock=lambda:clock[0])
            readings = []
            for index in range(3):
                clock[0] += 1.
                readings.append(service.recognize_track(image, whole_frame(image, 1, "vehicle")).to_dict())
            report.append({"check": "synthetic plate full OCR proposal and voting", "status": service.status,
                           "readings": readings, "passed": any(r.get("plate") == "AB12CD3456" and r.get("finalized") for r in readings)})
            blank = np.full_like(image,65)
            readings = []
            for index in range(9):
                clock[0] += 1.
                readings.append(service.recognize_track(blank, whole_frame(blank, 2, "vehicle")).to_dict())
            report.append({"check": "blank vehicle crop is unreadable", "passed": not any(r.get("plate") for r in readings)})
        finally:
            db.close()
    (ROOT/"outputs/identity_plate_runtime_validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return 0 if all(r.get("passed",True) for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
