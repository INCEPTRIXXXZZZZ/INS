"""Real AudioSet inference and FFmpeg ingestion; no camera/gallery mutations."""
import json
from pathlib import Path
import queue
import subprocess
import sys
import time

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.audio import AudioAnomalyDetector
from ai.audio_stream import AudioSetClassifier, FFmpegAudioWorker

CASES = [("esc50-fireworks.wav", "possible_explosion_like_sound"),
         ("2-117615-A-48.wav", "possible_explosion_like_sound"),
         ("esc50-glass.wav", "possible_glass_break_sound"),
         ("esc50-dog.wav", None), ("2-108760-A-14.wav", None),
         ("2-101676-A-10.wav", None), ("2-106014-A-44.wav", None), ("2-109759-A-26.wav", None)]


def main():
    classifier = AudioSetClassifier(ROOT, {})
    report = []
    for filename, expected in CASES:
        source = ROOT / "data/validation" / filename
        decoded = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(source),
            "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"], check=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        pcm = np.frombuffer(decoded.stdout, np.float32)
        gate, windows = AudioAnomalyDetector({"cooldown_seconds": 0}), []
        for start in range(0, len(pcm)-15600+1, 16000):
            samples = pcm[start:start+32000]
            result = classifier.classify(samples, 16000)
            impulse = gate.process(samples, 16000)
            windows.append({"seconds": start/16000, "impulse": impulse is not None, **result})
        emitted = [w["mapped"]["event_type"] for w in windows if w["impulse"] and w.get("mapped")]
        report.append({"file": filename, "expected": expected, "emitted_classes": emitted, "windows": windows,
            "passed": all(w["trained_model_available"] for w in windows) and (expected in emitted if expected else not emitted)})
    output = queue.Queue()
    worker = FFmpegAudioWorker(ROOT, "audio-test", str(ROOT / "data/validation/esc50-fireworks.wav"), "file", {}, output)
    worker.start()
    deadline = time.monotonic() + 15
    while worker.running and time.monotonic() < deadline:
        time.sleep(.1)
    worker.stop()
    emitted = []
    while not output.empty():
        emitted.append(output.get_nowait().event_type)
    report.append({"check": "real_time_ffmpeg_fireworks", "events": emitted,
                   "passed": "possible_explosion_like_sound" in emitted and not worker.thread.is_alive()})
    (ROOT / "outputs/continuation_audio_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps([{k:v for k,v in row.items() if k != "windows"} for row in report], indent=2))
    return 0 if all(row["passed"] for row in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
