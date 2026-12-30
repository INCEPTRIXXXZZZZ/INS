"""Non-blocking FFmpeg audio ingestion and optional trained AudioSet classification."""

from __future__ import annotations

import queue
import csv
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from ai.audio import AudioAnomalyDetector


class AudioSetClassifier:
    """Lazy Google YAMNet AudioSet classifier run only after the impulse gate."""

    LABEL_MAP = {
        "gunshot": "possible_gunshot_like_sound",
        "gunfire": "possible_gunshot_like_sound",
        "explosion": "possible_explosion_like_sound",
        "firecracker": "possible_explosion_like_sound",
        "fireworks": "possible_explosion_like_sound",
        "glass": "possible_glass_break_sound",
    }

    def __init__(self, project_root: Path, config: dict):
        self.enabled = bool(config.get("classification_enabled", True))
        self.model_path = project_root / config.get("model", "models/yamnet/yamnet.onnx")
        self.labels_path = project_root / config.get("labels", "models/yamnet/yamnet_categories.tsv")
        self.minimum_probability = float(config.get("minimum_probability", 0.25))
        self.auto_gain = bool(config.get("classification_auto_gain", True))
        self.max_gain = max(1., min(8., float(config.get("classification_max_gain", 8.))))
        self._session = None
        self._labels: list[str] = []
        self._lock = threading.Lock()

    def _load(self):
        if self._session is not None or not self.enabled:
            return
        import onnxruntime as ort
        if not self.model_path.exists() or not self.labels_path.exists():
            raise FileNotFoundError("YAMNet model or category map is missing")
        self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        with self.labels_path.open("r", encoding="utf-8", newline="") as handle:
            self._labels = [row["label"] for row in csv.DictReader(handle, delimiter="\t")]

    def classify(self, samples: np.ndarray, sample_rate: int) -> dict:
        if not self.enabled:
            return {"trained_model_available": False}
        try:
            with self._lock:
                self._load()
                if sample_rate != 16000:
                    raise ValueError("YAMNet requires 16 kHz PCM")
                input_name = self._session.get_inputs()[0].name
                waveform = np.nan_to_num(samples.astype(np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
                peak = float(np.max(np.abs(waveform))) if waveform.size else 0.
                rms = float(np.sqrt(np.mean(waveform * waveform))) if waveform.size else 0.
                gain = min(self.max_gain, .95 / peak) if self.auto_gain and .01 <= peak < .95 and rms >= .001 else 1.
                waveform = np.clip(waveform * gain, -1., 1.)
                if waveform.size < 15600:
                    waveform = np.pad(waveform, (0, 15600 - waveform.size))
                scores = self._session.run(None, {input_name: waveform})[0]
                probabilities = np.max(scores, axis=0)
                indices = np.argsort(probabilities)[-5:][::-1]
            top = [{"label": self._labels[int(i)], "probability": round(float(probabilities[int(i)]), 4)} for i in indices]
            mapped = None
            for item in top:
                lowered = item["label"].lower()
                for token, event_type in self.LABEL_MAP.items():
                    if token in lowered and item["probability"] >= self.minimum_probability:
                        mapped = {"event_type": event_type, **item}
                        break
                if mapped:
                    break
            return {"trained_model_available": True, "model": "Google YAMNet AudioSet (ONNX)",
                    "top_predictions": top, "mapped": mapped,
                    "input_peak": round(peak, 5), "input_rms": round(rms, 5), "classification_gain": round(gain, 3)}
        except Exception as error:
            return {"trained_model_available": False, "error": str(error)}


class FFmpegAudioWorker:
    """Decode mono PCM in a daemon thread without coupling audio latency to video."""

    def __init__(self, project_root: Path, camera_id: str, uri: str, source_type: str, config: dict, output: queue.Queue):
        self.project_root, self.camera_id, self.uri, self.source_type = project_root, camera_id, uri, source_type
        self.config, self.output = config, output
        self.enabled = bool(config.get("enabled", True)) and source_type in {"file", "rtsp"}
        self.sample_rate = 16000
        self.window_seconds = max(0.975, min(5.0, float(config.get("window_seconds", 2.0))))
        self.detector = AudioAnomalyDetector(config)
        self.classifier = AudioSetClassifier(project_root, config)
        self.running = False
        self.thread = None
        self.process = None
        self.status = "disabled" if not self.enabled else "ready"
        self._stop_event = threading.Event()

    def start(self):
        if not self.enabled or self.running:
            return
        self.running = True
        self._stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"audio-{self.camera_id}")
        self.thread.start()

    def stop(self):
        self.running = False
        self._stop_event.set()
        proc_lock = getattr(self, "_process_lock", None)
        if proc_lock is not None:
            with proc_lock:
                proc = self.process
        else:
            proc = self.process
        if proc is not None:
            try:
                proc.terminate()
            except OSError as exc:
                print(f"[Audio] terminate failed for {self.camera_id}: {exc}")
        if self.thread:
            self.thread.join(timeout=3)

    def _run(self):
        if not hasattr(self, "_process_lock"):
            self._process_lock = threading.Lock()
        try:
            import imageio_ffmpeg
            executable = imageio_ffmpeg.get_ffmpeg_exe()
            flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
            sample_count = max(1024, int(self.sample_rate * self.window_seconds))
            byte_count = sample_count * 2
            while self.running:
                command = [executable, "-hide_banner", "-loglevel", "error"]
                if self.source_type == "file":
                    command += ["-re"]
                else:
                    command += ["-rw_timeout", "5000000"]
                if self.source_type == "rtsp" and self.uri.lower().startswith(("rtsp://", "rtsps://")):
                    command += ["-rtsp_transport", "tcp"]
                command += ["-i", self.uri, "-vn", "-ac", "1", "-ar", str(self.sample_rate), "-f", "s16le", "pipe:1"]
                proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags)
                with self._process_lock:
                    self.process = proc
                self.status = "listening"
                decoded_windows = 0
                while self.running:
                    raw = proc.stdout.read(byte_count)
                    if not raw:
                        break
                    observed_at = time.monotonic() - len(raw) / (2 * self.sample_rate) / 2
                    raw = raw[:len(raw) - len(raw) % 2]
                    decoded_windows += 1
                    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    anomaly = self.detector.process(samples, self.sample_rate)
                    if anomaly is None:
                        continue
                    event = self.detector.to_event(self.camera_id, anomaly)
                    event.metadata.update(audio_observed_monotonic=observed_at,
                                          audio_window_seconds=len(samples) / self.sample_rate,
                                          audio_sample_rate=self.sample_rate)
                    classification = self.classifier.classify(samples, self.sample_rate)
                    event.metadata["audio_classification"] = classification
                    mapped = classification.get("mapped")
                    if mapped:
                        event.event_type = mapped["event_type"]
                        event.zone_id = mapped["event_type"]
                        event.confidence = float(mapped["probability"])
                        event.score = 86 if "gunshot" in mapped["event_type"] or "explosion" in mapped["event_type"] else 72
                        event.explanation = f"Trained AudioSet model classified an anomalous impulse as {mapped['label']} ({mapped['probability']:.0%}); verify against video immediately"
                        event.metadata["rule_id"] = mapped["event_type"]
                        event.metadata["trained_model_confirmed"] = True
                        event.metadata["claim_limit"] = "AudioSet sound-class similarity only; not proof of a weapon, explosion, or broken glass. Verify against video."
                    try:
                        self.output.put_nowait(event)
                    except queue.Full:
                        pass
                with self._process_lock:
                    proc = self.process
                    self.process = None
                if proc is not None:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=3)
                    proc.stdout.close()
                if not self.running:
                    break
                if self.source_type == "file":
                    self.status = "no audio track" if decoded_windows == 0 else "audio ended; waiting for video loop"
                    break
                self.status = "reconnecting audio"
                self._stop_event.wait(2.0)
        except Exception as error:
            self.status = f"error: {error}"
        finally:
            self.running = False
            with self._process_lock:
                proc = self.process
                self.process = None
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"[Audio] cleanup failed for {self.camera_id}: {exc}")
