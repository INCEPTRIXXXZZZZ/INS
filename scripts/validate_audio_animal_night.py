"""Exercise real trained models on independent animal/audio and low-light input."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.audio import AudioAnomalyDetector
from ai.audio_stream import AudioSetClassifier
from ai.night_mode import LowLightProcessor
from ai.pipeline.detector import Detector
from ai.semantic_correction import PortableObjectSemanticCorrector
from backend.app.event_pipeline import json_safe


def main():
    report = []
    detector = Detector("yolo26s.pt", confidence=.4, imgsz=640, device="auto", stride=1)
    frame = cv2.imread(str(ROOT / "data/validation/dog.jpg"))
    corrector = PortableObjectSemanticCorrector()
    classes = []
    for _ in range(5):
        batch = detector.detect(frame)
        classes = [d.class_name for d in corrector.process(frame, batch.detections, True)]
    report.append({"feature": "animal_and_vehicle_detection", "classes": classes, "passed": "animal" in classes and "vehicle" in classes and "portable_object" not in classes})
    dark = (frame.astype(np.float32) * .18).astype(np.uint8)
    for method in ("clahe", "gamma", "normalize"):
        enhancement = LowLightProcessor({"enabled": True, "method": method, "brightness_threshold": 55}).enhance(dark)
        report.append({"feature": "low_light_" + method, "applied": enhancement.applied,
                       "before": round(float(dark.mean()), 2), "after": round(float(enhancement.frame.mean()), 2),
                       "passed": enhancement.applied and enhancement.frame.mean() > dark.mean()})
    for name in ("dog", "fireworks", "glass"):
        source = ROOT / "data/validation" / f"esc50-{name}.wav"
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(source), "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]
        decoded = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, check=True,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        pcm = np.frombuffer(decoded.stdout, np.float32)
        classifier = AudioSetClassifier(ROOT, {"classification_enabled": True})
        gate = AudioAnomalyDetector({"cooldown_seconds": 0})
        windows = []
        for start in range(0, len(pcm), 16000):
            values = pcm[start:start+32000]
            if len(values) < 15600:
                break
            prediction = classifier.classify(values, 16000)
            anomaly = gate.process(values, 16000)
            windows.append({"seconds": start / 16000, "impulse": anomaly is not None, **prediction})
        mapped = [w.get("mapped", {}).get("event_type") for w in windows if w.get("mapped") and w["impulse"]]
        report.append({"feature": "audio_" + name, "windows": windows, "emitted_classes": mapped,
            "passed": all(w["trained_model_available"] for w in windows) and
                (not mapped if name == "dog" else ("possible_explosion_like_sound" if name == "fireworks" else "possible_glass_break_sound") in mapped)})
    report = json_safe(report)
    (ROOT / "outputs/feedback_extra_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if all(r["passed"] for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
