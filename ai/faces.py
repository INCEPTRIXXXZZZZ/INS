"""Local OpenCV YuNet/SFace adapter with privacy-preserving defaults."""
from pathlib import Path
import cv2
import numpy as np


class FaceAnalytics:
    def __init__(self, root: Path, config: dict | None = None):
        config = config or {}; self.enabled = bool(config.get("face_detection_enabled", False))
        self.recognition_enabled = bool(config.get("face_recognition_enabled", False))
        self.detector = self.recognizer = None; self.status = "disabled"
        if not self.enabled: return
        detector_path = root / config.get("face_detector_model", "models/face_detection_yunet_2023mar.onnx")
        recognizer_path = root / config.get("face_recognizer_model", "models/face_recognition_sface_2021dec.onnx")
        try:
            if not detector_path.exists(): self.status = f"YuNet weight missing: {detector_path.name}"; return
            options = config.get("face_detection", {})
            options = options if isinstance(options, dict) else {}
            self.threshold = max(.5, min(.95, float(options.get("confidence", .7))))
            self.detector = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320), self.threshold, .3, 5000)
            if self.recognition_enabled and recognizer_path.exists() and hasattr(cv2, "FaceRecognizerSF"):
                self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
            self.status = "ready" if self.detector else "unavailable"
        except Exception as error: self.status = f"face model error: {error}"

    def detect(self, frame: np.ndarray, detections=None) -> list[dict]:
        if not self.detector: return []
        h, w = frame.shape[:2]
        regions = [(0, 0, w, h, min(1., 960 / max(w, h)))]
        # Detect faces independently of gallery matching, including smaller
        # faces in tracked upper-body crops. Do not invent identity for them.
        for person in sorted((d for d in (detections or []) if d.class_name == "person"), key=lambda d: d.confidence, reverse=True)[:8]:
            x1, y1, x2, y2 = person.bbox
            ph = y2 - y1
            if ph < 50:
                continue
            x1, y1 = max(0, x1 - int(ph * .08)), max(0, y1 - int(ph * .05))
            x2, y2 = min(w, x2 + int(ph * .08)), min(h, y1 + int(ph * .65))
            regions.append((x1, y1, x2, y2, min(3., max(1., 240 / max(1, y2 - y1)))))
        found = []
        for x1, y1, x2, y2, scale in regions:
            crop = frame[y1:y2, x1:x2]
            if not crop.size:
                continue
            sample = cv2.resize(crop, None, fx=scale, fy=scale)
            sh, sw = sample.shape[:2]
            self.detector.setInputSize((sw, sh))
            _, faces = self.detector.detect(sample)
            for face in ([] if faces is None else faces):
                x, y, fw, fh = face[:4] / scale
                box = [max(0, int(x + x1)), max(0, int(y + y1)), max(1, int(fw)), max(1, int(fh))]
                found.append({"bbox": box, "confidence": float(face[-1])})
        kept = []
        for face in sorted(found, key=lambda f: f["confidence"], reverse=True):
            x, y, fw, fh = face["bbox"]
            duplicate = False
            for other in kept:
                ox, oy, ow, oh = other["bbox"]
                intersection = max(0, min(x + fw, ox + ow) - max(x, ox)) * max(0, min(y + fh, oy + oh) - max(y, oy))
                if intersection / max(1, fw * fh + ow * oh - intersection) > .3:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(face)
        return kept

    @staticmethod
    def draw(frame: np.ndarray, faces: list[dict]) -> None:
        for face in faces:
            x,y,w,h=face["bbox"]; label=face.get("label", "face"); status=face.get("status"); color={"AUTHORIZED":(0,190,0),"WATCHLIST":(0,0,255),"UNKNOWN":(0,190,255),"LOW_CONFIDENCE":(0,140,255)}.get(status,(255,170,0)); cv2.rectangle(frame,(x,y),(x+w,y+h),color,2); cv2.putText(frame,label,(x,max(18,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
