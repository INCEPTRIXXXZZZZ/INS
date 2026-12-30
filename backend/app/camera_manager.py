"""Bounded multi-camera worker manager for local edge deployments."""

import json
import copy
import logging
import math
import re
import queue
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict

import cv2
import torch

from ai.analytics import AnalyticsCoordinator
from ai.audio_stream import FFmpegAudioWorker
from ai.evidence import EvidenceManager
from ai.faces import FaceAnalytics
from ai.night_mode import LowLightProcessor
from ai.pipeline.detector import Detector
from ai.sources.video_source import create_source
from ai.semantic_correction import PortableObjectSemanticCorrector
from ai.tracking.tracker import annotate_frame
from ai.zones.zone_manager import ZoneManager
from backend.app.database import SyncDatabase
from backend.app.event_pipeline import UnifiedEventPipeline
from backend.app.health_monitor import OperationalHealthMonitor
from backend.app.integrity import AuditChain


logger = logging.getLogger(__name__)
PRIORITIES = {"HIGH", "NORMAL", "PREVIEW_ONLY"}
try:
    import psutil
    _PROCESS = psutil.Process()
    _PROCESS.cpu_percent(interval=None)  # prime non-blocking process CPU sampling
    psutil.cpu_percent(interval=None)  # prime non-blocking whole-system sampling
except Exception:
    psutil = None
    _PROCESS = None

_GPU_METRICS_LOCK = threading.Lock()
_GPU_METRICS_CACHE = {"sampled_at": 0.0, "values": {}}
_RESOURCE_LOCK = threading.Lock()
_RESOURCE_CACHE = {"sampled_at": float("-inf"), "values": {}}


def _driver_gpu_metrics() -> dict:
    """Read real device utilization/VRAM from the NVIDIA driver, at most once a second."""
    now = time.monotonic()
    with _GPU_METRICS_LOCK:
        if now - float(_GPU_METRICS_CACHE["sampled_at"]) < 1.0:
            return dict(_GPU_METRICS_CACHE["values"])
        values = {}
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2, check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            first_gpu = result.stdout.strip().splitlines()[0]
            utilization, used, total = (float(value.strip()) for value in first_gpu.split(",")[:3])
            values = {
                "gpu_utilization_percent": round(utilization, 1),
                "gpu_memory_used_mb": round(used, 1),
                "gpu_total_mb": round(total, 1),
                "gpu_memory_percent": round(100.0 * used / max(1.0, total), 1),
                "gpu_metrics_source": "nvidia-smi",
            }
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            logger.debug("nvidia-smi metric sampling unavailable: %s", exc)
        _GPU_METRICS_CACHE.update(sampled_at=now, values=values)
        return dict(values)


def _priority(config: dict) -> str:
    value = str(config.get("priority", "NORMAL")).upper()
    return value if value in PRIORITIES else "NORMAL"


def _write_json_atomic(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _resource_metrics() -> dict:
    # All camera workers and HTTP callers share one measurement interval.
    with _RESOURCE_LOCK:
        now = time.monotonic()
        if now - _RESOURCE_CACHE["sampled_at"] >= 1.0:
            values = _sample_resource_metrics()
            values["sampled_at_utc"] = datetime.now(timezone.utc).isoformat()
            _RESOURCE_CACHE.update(sampled_at=now, values=values)
        return dict(_RESOURCE_CACHE["values"])


def _sample_resource_metrics() -> dict:
    """Best-effort whole-system CPU and driver-level GPU measurements."""
    metrics = {"cpu_percent": None, "ram_mb": None, "gpu_allocated_mb": None, "gpu_reserved_mb": None,
               "gpu_total_mb": None, "gpu_memory_used_mb": None, "gpu_memory_percent": None,
               "gpu_utilization_percent": None, "process_cpu_percent": None}
    if _PROCESS is not None:
        try:
            process_cpu = _PROCESS.cpu_percent(interval=None)
            metrics.update(cpu_percent=round(psutil.cpu_percent(interval=None), 1),
                           process_cpu_percent=round(process_cpu / max(1, psutil.cpu_count() or 1), 1),
                           ram_mb=round(_PROCESS.memory_info().rss / (1024 * 1024), 1))
        except Exception as exc:
            logger.debug("psutil metric sampling failed: %s", exc)
    if torch.cuda.is_available():
        try:
            allocated = torch.cuda.memory_allocated() / (1024 * 1024)
            reserved = torch.cuda.memory_reserved() / (1024 * 1024)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
            metrics.update(gpu_allocated_mb=round(allocated, 1), gpu_reserved_mb=round(reserved, 1),
                           gpu_total_mb=round(total, 1), gpu_memory_percent=round(100 * reserved / max(1, total), 1))
        except RuntimeError as exc:
            logger.debug("CUDA metric sampling failed: %s", exc)
    metrics.update(_driver_gpu_metrics())
    return metrics


def partition_camera_workloads(cameras: list[dict], max_ai_cameras: int) -> tuple[list[dict], list[dict]]:
    """Choose safe AI workers first, leaving all other enabled feeds as previews."""
    order = {"HIGH": 0, "NORMAL": 1, "PREVIEW_ONLY": 2}
    ordered = sorted(cameras, key=lambda item: order[_priority(item)])
    ai_candidates = [camera for camera in ordered if _priority(camera) != "PREVIEW_ONLY"]
    active = ai_candidates[:max(0, max_ai_cameras)]
    previews = ai_candidates[max(0, max_ai_cameras):]
    previews.extend(camera for camera in ordered if _priority(camera) == "PREVIEW_ONLY")
    return active, previews


class CameraWorker:
    """One isolated input/tracker/rule state per camera.

    Models are intentionally capped by the registry so a small edge GPU is not
    overloaded merely because the dashboard has many preview tiles.
    """

    def __init__(self, project_root: Path, config: dict, settings: dict, on_event: Callable[[dict], None], audit: AuditChain):
        self.project_root = project_root
        self.config = config
        self.settings = settings
        self.on_event = on_event
        self.camera_id = config["camera_id"]
        self.priority = _priority(config)
        self.target_ai_fps = max(0.2, float(config.get("ai_target_fps", 12 if self.priority == "HIGH" else 6)))
        self.audit = audit
        self.running = False
        self.reload_zones = threading.Event()
        self.thread = None
        self._evidence_instance = None
        self._evidence_seen_count = 0
        self.state = {
            "camera_id": self.camera_id, "name": config.get("name", self.camera_id),
            "source_type": config["source_type"], "source_uri": config["source_uri"],
            "source_status": "stopped", "latest_frame_jpeg": None, "fps": 0.0,
            "latency_ms": 0.0, "frame_count": 0, "detection_count": 0,
            "frame_width": 0, "frame_height": 0, "native_fps": 0.0,
            "model_name": settings["model_name"], "device": "unknown", "gpu_available": False,
            "ai_active": True, "preview_only": False, "reconnect_attempts": 0,
            "last_error": None, "last_frame_utc": None,
            "priority": self.priority, "target_ai_fps": self.target_ai_fps,
            "input_fps": 0.0, "display_fps": 0.0, "ai_fps": 0.0,
            "queue_size": 0, "dropped_frames": 0, "resource_metrics": _resource_metrics(),
            "health_alerts": [], "entry_exit_counts": {},
            "evidence_write_errors": 0, "database_write_errors": 0,
            "last_evidence_error": None, "last_database_error": None,
            "last_evidence_failure": None,
            "audio_status": "disabled",
            "night_mode": {"status": "disabled", "frames_low_light": 0, "frames_enhanced": 0,
                           "brightness": None, "method": "none", "processing_ms": 0.0},
        }

    def _sync_evidence_errors(self, evidence):
        if evidence is not self._evidence_instance:
            self._evidence_instance = evidence
            self._evidence_seen_count = 0
        count = evidence.error_count
        self.state["evidence_write_errors"] += max(0, count - self._evidence_seen_count)
        self._evidence_seen_count = count
        if evidence.last_error:
            self.state["last_evidence_error"] = evidence.last_error
        prior = self.state.get("last_evidence_failure") or {}
        if evidence.last_failure and evidence.last_failure["timestamp"] >= prior.get("timestamp", 0):
            self.state["last_evidence_failure"] = dict(evidence.last_failure)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"camera-{self.camera_id}")
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            # Audio teardown and queued evidence encoding finish on this thread.
            # Never start a replacement while the old worker still owns them.
            self.thread.join(timeout=45)
            if self.thread.is_alive():
                self.state.update(source_status="error", last_error="Camera shutdown timed out; retry after evidence encoding finishes")
                raise TimeoutError(self.state["last_error"])

    def _source_uri(self):
        value = self.config["source_uri"]
        return str(self.project_root / value) if self.config["source_type"] == "file" else value

    def zone_path(self) -> Path:
        return self.project_root / self.config.get("zone_config", "configs/zones.json")

    def request_zone_reload(self) -> None:
        self.reload_zones.set()

    def _open_live_source(self, uri: str):
        """Retry phone streams without allowing a transient Wi-Fi failure to kill AI."""
        while self.running:
            self.state.update(source_status="connecting")
            try:
                source = create_source(self.config["source_type"], uri)
                self.state["last_error"] = None
                return source
            except Exception as error:
                if self.config["source_type"] == "file":
                    raise
                attempts = self.state["reconnect_attempts"] + 1
                self.state.update(source_status="reconnecting", reconnect_attempts=attempts, last_error=str(error))
                time.sleep(min(5, max(1, attempts)))
        return None

    def _run(self):
        source = writer = db = evidence = audio_worker = None
        try:
            uri = self._source_uri()
            source = self._open_live_source(uri)
            if source is None:
                return
            width, height = source.get_frame_size()
            native_fps = source.get_fps() or 25.0
            self.state.update(frame_width=width, frame_height=height, native_fps=native_fps, source_status="running")
            detector = Detector(
                model_name=self.settings["model_name"], confidence=self.settings["confidence"],
                imgsz=self.settings["imgsz"], device=self.settings["device"], stride=1,
            )
            self.state.update(detector.get_device_info())
            semantic_corrector = PortableObjectSemanticCorrector()
            analytics_config = dict(self.config.get("analytics", {}))
            integrity_config = dict(analytics_config.get("camera_integrity", {}))
            integrity_config.setdefault("enabled", True)
            integrity_config.setdefault("scene_change_enabled", self.config.get("source_type") != "file")
            analytics_config["camera_integrity"] = integrity_config
            zone_path = self.zone_path()
            zones = ZoneManager(str(zone_path), camera_id=self.camera_id)
            def configure_scene_rules():
                scene_surge = analytics_config.get("crowd_surge", {})
                if isinstance(scene_surge, dict) and scene_surge.get("enabled"):
                    zones.crowd_surge_enabled = True
                    zones.crowd_surge_scene_wide = True
                self.state["crowd_surge_status"] = ("whole frame" if zones.crowd_surge_scene_wide else
                    ("configured zones" if any(z.zone_type in zones.crowd_surge_zone_types for z in zones.zones) else "needs a public/restricted zone")) if zones.crowd_surge_enabled else "disabled"
            configure_scene_rules()
            db = SyncDatabase(str(self.project_root / self.settings["database_path"]))
            db.init()
            analytics = AnalyticsCoordinator(self.project_root, self.camera_id, analytics_config, db)
            audio_events: queue.Queue = queue.Queue(maxsize=8)
            audio_worker = FFmpegAudioWorker(self.project_root, self.camera_id, uri, self.config["source_type"],
                                             {**analytics.settings.audio_config, "enabled": analytics.settings.audio_enabled}, audio_events)
            low_light = LowLightProcessor(analytics.settings.night_mode_config)
            event_pipeline = UnifiedEventPipeline(analytics.settings.event_cooldown_seconds)
            health_monitor = OperationalHealthMonitor(self.camera_id, self.target_ai_fps, disk_path=str(self.project_root))
            pending_health_events = []
            self.state.update(
                analytics_status=analytics.status,
                face_status=analytics.status.get("face_detection", "disabled"),
                anpr_status=analytics.status.get("anpr", "disabled"),
            )
            self.state["night_mode"]["status"] = low_light.status
            clip_audit = lambda path: self.audit.append("clip_encoded", path.parent.name, [path])
            evidence = EvidenceManager(str(self.project_root / "outputs" / "evidence" / self.camera_id), native_fps, public_prefix=f"/evidence/{self.camera_id}", realtime=True, on_clip_ready=clip_audit)
            # Evidence clips already retain the pre/post-event context. Continuous
            # annotated recording is optional because its full-resolution disk
            # writes can make a newly added feed appear laggy on limited hardware.
            if bool(self.config.get("record_annotated_video", False)):
                output_path = self.project_root / "outputs" / f"annotated_{self.camera_id}.mp4"
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), native_fps, (width, height))
            self.state["continuous_recording"] = writer is not None
            frame_interval = 1 / native_fps
            input_count = display_count = inference_count = 0
            fps_started = time.perf_counter()
            next_inference_at = 0.0
            prior_captured_frames = 0
            last_delivered_frame = -1
            playback_synchronized = False
            if self.config["source_type"] == "file":
                source.realtime = True
            audio_worker.start()
            while self.running:
                if self.reload_zones.is_set():
                    zones = ZoneManager(str(zone_path), camera_id=self.camera_id)
                    configure_scene_rules()
                    self.reload_zones.clear()
                    print(f"[Camera:{self.camera_id}] Reloaded boundary configuration")
                ok, frame = source.read()
                acquisition = source.get_metrics()
                if acquisition.get("frame_age_seconds", 0) > 5.0:
                    ok = False
                if not ok or frame is None:
                    # Files are a deterministic demo loop. Live feeds reconnect.
                    self.state["reconnect_attempts"] += 1
                    self.state["last_error"] = "No frame received; reconnecting source"
                    self.state["source_status"] = "reconnecting"
                    source.release()
                    if self.config["source_type"] != "file": time.sleep(min(5, self.state["reconnect_attempts"]))
                    source = self._open_live_source(uri)
                    if source is None:
                        return
                    zones.reset()
                    analytics.reset()
                    event_pipeline.reset()
                    detector._frame_counter = 0
                    detector._last_detections = []
                    detector.model.predictor = None
                    semantic_corrector.reset()
                    evidence.close()
                    self._sync_evidence_errors(evidence)
                    evidence = EvidenceManager(str(self.project_root / "outputs" / "evidence" / self.camera_id), native_fps, public_prefix=f"/evidence/{self.camera_id}", realtime=True, on_clip_ready=clip_audit)
                    audio_worker.stop()
                    while not audio_events.empty():
                        try:
                            audio_events.get_nowait()
                        except queue.Empty:
                            break
                    if self.config["source_type"] == "file":
                        source.realtime = True
                    audio_worker.start()
                    last_delivered_frame = -1
                    prior_captured_frames = 0
                    playback_synchronized = False
                    continue
                if acquisition.get("captured_frames", 0):
                    if acquisition["delivered_frames"] == last_delivered_frame:
                        time.sleep(0.005)
                        continue
                    last_delivered_frame = acquisition["delivered_frames"]
                frame_started = time.perf_counter()
                input_count += 1
                night_started = time.perf_counter()
                try:
                    low_light_result = low_light.enhance(frame)
                except Exception as error:
                    # Preprocessing is optional: keep surveillance live if it fails.
                    low_light.enabled = False
                    low_light.status = f"error; bypassed: {error}"
                    low_light_result = None
                night_elapsed = (time.perf_counter() - night_started) * 1000
                if low_light_result is None:
                    inference_frame = frame
                    self.state["night_mode"].update(status=low_light.status, method="bypassed", processing_ms=round(night_elapsed, 2))
                else:
                    inference_frame = low_light_result.frame
                    night_state = self.state["night_mode"]
                    night_state.update(status=low_light.status, brightness=(round(low_light_result.brightness_before, 1) if low_light.enabled else None),
                                       method=low_light_result.method, processing_ms=round(night_elapsed, 2))
                    if low_light.is_low_light(frame): night_state["frames_low_light"] += 1
                    if low_light_result.applied: night_state["frames_enhanced"] += 1
                now_mono = time.monotonic()
                if now_mono >= next_inference_at:
                    batch = detector.detect(inference_frame)
                    next_inference_at = now_mono + (1.0 / self.target_ai_fps)
                    if batch.inferred:
                        inference_count += 1
                else:
                    batch = detector.cached_batch()
                batch.detections = semantic_corrector.process(inference_frame, batch.detections, batch.inferred)
                analytics_result = analytics.process_tracks(inference_frame, batch.detections, batch.inferred, raw_frame=frame)
                self.state["detection_counts"] = {kind: sum(d.class_name == kind for d in batch.detections) for kind in ("person", "vehicle", "animal", "portable_object", "portable_object_candidate")}
                self.state["visible_face_count"] = len(analytics_result.overlays.get("faces", []))
                self.state["confirmed_hazards"] = analytics_result.overlays.get("hazards", [])
                for module in analytics._modules:
                    if module.name == "safety" and module.analyzer:
                        self.state["unattended_objects"] = module.analyzer.object_progress()
                events = zones.check_intrusions(batch.detections, evaluate_motion=batch.inferred, track_states=analytics_result.track_states)
                events.extend(analytics_result.events)
                while True:
                    try:
                        events.append(audio_events.get_nowait())
                    except queue.Empty:
                        break
                if pending_health_events:
                    events.extend(pending_health_events)
                    pending_health_events = []
                self.state["entry_exit_counts"] = zones.get_counts()
                annotated = annotate_frame(zones.draw_zones(frame), batch.detections, self.state["fps"])
                for detection in batch.detections:
                    progress = self.state.get("unattended_objects", {}).get(str(detection.track_id))
                    if detection.class_name == "portable_object" and progress:
                        label = (f"Unattended {progress['elapsed_seconds']:.1f}/{progress['required_seconds']:g}s"
                                 if progress["status"] == "counting" else progress["status"].replace("_", " "))
                        x1, y1, _, _ = detection.bbox
                        cv2.putText(annotated, label, (max(0, x1), max(36, y1 - 24)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 2)
                FaceAnalytics.draw(annotated, analytics_result.overlays.get("faces", []))
                for hazard in analytics_result.overlays.get("hazards", []):
                    x1, y1, x2, y2 = hazard["bbox"]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 80, 255), 3)
                    cv2.putText(annotated, f"{hazard['label'].upper()} {hazard['confidence']:.0%}",
                                (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 2)
                for pose_overlay in analytics_result.overlays.get("poses", []):
                    for point in pose_overlay.get("keypoints", []):
                        cv2.circle(annotated, (int(point["x"]), int(point["y"])), 3, (255, 210, 0), -1)
                # Keep the bounded pre/post clip annotated with track boxes and
                # zone context; event-specific reason/timestamp is added to the
                # immediate snapshot by EvidenceManager.capture.
                try:
                    evidence.add_frame(annotated)
                except Exception as error:
                    self.state["evidence_write_errors"] += 1
                    self.state["last_evidence_error"] = str(error)
                    self.state["last_evidence_failure"] = {"stage": "buffer", "error": str(error), "timestamp": time.time()}
                self._sync_evidence_errors(evidence)
                # The dashboard only needs a responsive preview. Keeping it at
                # 1280 px wide avoids repeated full-resolution JPEG encodes from
                # starving inference when a newly added 1080p/4K feed starts.
                preview = annotated
                height, width = annotated.shape[:2]
                if width > 1280:
                    preview = cv2.resize(annotated, (1280, max(1, round(height * 1280 / width))), interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    self.state["latest_frame_jpeg"] = encoded.tobytes()
                    self.state["last_frame_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    self.state["source_status"] = "running"
                    self.state["last_error"] = None
                    self.state["reconnect_attempts"] = 0
                    display_count += 1
                if writer:
                    writer.write(annotated)
                for event in events:
                    event = analytics.enrich_event(event)
                    payload = event_pipeline.prepare(event)
                    if payload is None:
                        continue
                    # Local persistence is authoritative. C2-enabled events enter
                    # the async SQLite outbox only after evidence is captured.
                    payload["sync_state"] = "PENDING" if self.settings.get("c2_sync_enabled", False) else "LOCAL_ONLY"
                    try:
                        payload["evidence_path"] = evidence.capture(payload, annotated)
                        event_dir = self.project_root / "outputs" / "evidence" / self.camera_id / payload["event_id"]
                        self.audit.append("evidence_captured", payload["event_id"], [event_dir / "snapshot.jpg", event_dir / "event.json"])
                        self.state.update(last_evidence_error=None)
                    except Exception as error:
                        self.state["evidence_write_errors"] += 1
                        self.state["last_evidence_error"] = str(error)
                        self.state["last_evidence_failure"] = {"stage": "capture", "event_id": payload["event_id"], "error": str(error), "timestamp": time.time()}
                        payload["metadata"]["evidence_capture_error"] = str(error)
                    try:
                        db.insert_event(payload)
                        self.state.update(last_database_error=None)
                    except Exception as error:
                        self.state["database_write_errors"] += 1
                        self.state["last_database_error"] = str(error)
                    analytics.record_alert(payload)
                    self.on_event(payload)
                elapsed = time.perf_counter() - fps_started
                if elapsed >= 1:
                    source_metrics = source.get_metrics()
                    captured = source_metrics["captured_frames"]
                    source_input_fps = (captured - prior_captured_frames) / elapsed if captured else input_count / elapsed
                    prior_captured_frames = captured
                    self.state.update(fps=round(display_count / elapsed, 1), input_fps=round(source_input_fps, 1),
                                      display_fps=round(display_count / elapsed, 1), ai_fps=round(inference_count / elapsed, 1),
                                      queue_size=source_metrics["queue_size"], dropped_frames=source_metrics["dropped_frames"],
                                      resource_metrics=_resource_metrics())
                    self.state["audio_status"] = audio_worker.status if audio_worker else "disabled"
                    pending_health_events, health_alerts = health_monitor.evaluate(self.state)
                    self.state["health_alerts"] = health_alerts
                    input_count = display_count = inference_count = 0
                    fps_started = time.perf_counter()
                self.state.update(latency_ms=detector.metrics.latency_ms, frame_count=detector.metrics.frame_count, detection_count=detector.metrics.detection_count)
                if not playback_synchronized and self.config["source_type"] == "file":
                    # Do this after the first complete analytics pass so lazy
                    # CUDA/model initialization cannot skip the opening event.
                    source.synchronize_playback()
                    playback_synchronized = True
                wait = frame_interval - (time.perf_counter() - frame_started)
                if wait > 0:
                    time.sleep(wait)
        except Exception as error:
            print(f"[Camera:{self.camera_id}] {error}")
            self.state["source_status"] = "error"
            self.state["last_error"] = str(error)
        finally:
            self.running = False
            for resource, method in ((source, "release"), (audio_worker, "stop"),
                                     (writer, "release"), (evidence, "close"), (db, "close")):
                if resource is None:
                    continue
                try:
                    getattr(resource, method)()
                    if resource is evidence:
                        self._sync_evidence_errors(evidence)
                except Exception as error:
                    self.state.update(source_status="error", last_error=f"Shutdown: {error}")
                    if resource is evidence:
                        self.state["last_evidence_error"] = str(error)
            if self.state["source_status"] != "error": self.state["source_status"] = "stopped"


class PreviewWorker:
    """Low-rate camera preview that consumes no detector/GPU capacity."""
    def __init__(self, project_root: Path, config: dict, preview_fps: float = 1.0):
        self.project_root, self.config, self.camera_id = project_root, config, config["camera_id"]
        self.priority = _priority(config)
        self.preview_fps, self.running, self.thread = max(0.2, preview_fps), False, None
        self.state = {"camera_id": self.camera_id, "name": config.get("name", self.camera_id),
            "source_type": config["source_type"], "source_uri": config["source_uri"], "source_status": "stopped",
            "latest_frame_jpeg": None, "fps": 0.0, "latency_ms": 0.0, "frame_count": 0,
            "detection_count": 0, "frame_width": 0, "frame_height": 0, "native_fps": 0.0,
            "model_name": "Preview only", "device": "CPU", "gpu_available": False,
            "ai_active": False, "preview_only": True, "reconnect_attempts": 0, "last_error": None, "last_frame_utc": None}
        self.state.update(priority="PREVIEW_ONLY", target_ai_fps=0.0, input_fps=0.0, display_fps=0.0,
                          ai_fps=0.0, queue_size=0, dropped_frames=0, resource_metrics=_resource_metrics())
    def _uri(self):
        value = self.config["source_uri"]
        return str(self.project_root / value) if self.config["source_type"] == "file" else value
    def start(self):
        self.running = True; self.thread = threading.Thread(target=self._run, daemon=True, name=f"preview-{self.camera_id}"); self.thread.start()
    def stop(self):
        self.running = False
        if self.thread: self.thread.join(timeout=5)
    def _run(self):
        source = None
        input_count = display_count = 0
        metrics_started = time.perf_counter()
        prior_captured_frames = 0
        try:
            while self.running:
                if source is None:
                    try:
                        source = create_source(self.config["source_type"], self._uri())
                        if self.config["source_type"] == "file":
                            source.realtime = True
                        prior_captured_frames = 0
                        width, height = source.get_frame_size()
                        self.state.update(frame_width=width, frame_height=height, native_fps=source.get_fps() or 0)
                    except Exception as open_error:
                        attempts = self.state["reconnect_attempts"] + 1
                        self.state.update(source_status="reconnecting", reconnect_attempts=attempts, last_error=str(open_error))
                        time.sleep(min(5, attempts))
                        continue
                started = time.perf_counter(); ok, frame = source.read()
                if source.get_metrics().get("frame_age_seconds", 0) > 5:
                    ok = False
                if not ok or frame is None:
                    self.state.update(source_status="reconnecting", reconnect_attempts=self.state["reconnect_attempts"] + 1, last_error="No preview frame received")
                    source.release(); source = None; time.sleep(min(5, self.state["reconnect_attempts"])); continue
                input_count += 1
                if frame.shape[1] > 1280:
                    frame = cv2.resize(frame, (1280, max(2, round(frame.shape[0] * 1280 / frame.shape[1]))))
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                if ok:
                    display_count += 1
                    self.state.update(latest_frame_jpeg=encoded.tobytes(), source_status="running", frame_count=self.state["frame_count"] + 1, fps=self.preview_fps, reconnect_attempts=0, last_error=None, last_frame_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                elapsed = time.perf_counter() - metrics_started
                if elapsed >= 1:
                    source_metrics = source.get_metrics()
                    captured = source_metrics["captured_frames"]
                    source_input_fps = (captured - prior_captured_frames) / elapsed if captured else input_count / elapsed
                    prior_captured_frames = captured
                    self.state.update(fps=round(display_count / elapsed, 1), input_fps=round(source_input_fps, 1),
                                      display_fps=round(display_count / elapsed, 1), queue_size=source_metrics["queue_size"],
                                      dropped_frames=source_metrics["dropped_frames"], resource_metrics=_resource_metrics())
                    input_count = display_count = 0; metrics_started = time.perf_counter()
                time.sleep(max(0, 1 / self.preview_fps - (time.perf_counter() - started)))
        except Exception as error:
            self.state.update(source_status="error", last_error=str(error))
        finally:
            if source: source.release()


class CameraManager:
    def __init__(self, project_root: Path, registry_path: Path, settings: dict, on_event: Callable[[dict], None], audit: AuditChain):
        self.audit = audit
        self.registry_path, self.settings, self.on_event, self.project_root = registry_path, settings, on_event, project_root
        self.registry = json.loads(registry_path.read_text(encoding="utf-8"))
        cameras = [camera for camera in self.registry.get("cameras", []) if camera.get("enabled", True)]
        limit = int(self.registry.get("max_active_ai_cameras", 2))
        active, previews = partition_camera_workloads(cameras, limit)
        ai_candidates = [camera for camera in cameras if _priority(camera) != "PREVIEW_ONLY"]
        if len(ai_candidates) > limit:
            print(f"[CameraManager] Starting {limit} AI camera(s); {len(ai_candidates) - limit} remain latest-frame previews.")
        self.workers = {camera["camera_id"]: CameraWorker(project_root, camera, settings, on_event, audit) for camera in active}
        self.preview_workers = {camera["camera_id"]: PreviewWorker(project_root, camera, float(self.registry.get("preview_fps", 1))) for camera in previews}

    @property
    def states(self) -> Dict[str, dict]:
        return {**{camera_id: worker.state for camera_id, worker in self.workers.items()}, **{camera_id: worker.state for camera_id, worker in self.preview_workers.items()}}

    def system_health(self) -> dict:
        states = self.states
        resources = _resource_metrics()
        max_ai_cameras = int(getattr(self, "registry", {}).get("max_active_ai_cameras", 2))
        resources.update(
            camera_count=len(states),
            online_cameras=sum(state.get("source_status") == "running" for state in states.values()),
            ai_camera_count=sum(bool(state.get("ai_active")) for state in states.values()),
            preview_camera_count=sum(bool(state.get("preview_only")) for state in states.values()),
            max_active_ai_cameras=max_ai_cameras,
        )
        if torch.cuda.is_available():
            resources.update(
                gpu_name=torch.cuda.get_device_name(0),
                gpu_total_mb=round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1),
            )
        else:
            resources.update(gpu_name=None, gpu_total_mb=None)
        return resources

    def health_alerts(self) -> list[dict]:
        """Current operational conditions, including workers unable to persist an event."""
        alerts: list[dict] = []
        timestamp = datetime.now(timezone.utc).isoformat()
        for camera_id, state in self.states.items():
            status = str(state.get("source_status", "unknown"))
            if status not in {"running", "connecting"}:
                alerts.append({
                    "camera_id": camera_id,
                    "type": "source_unavailable",
                    "severity": "HIGH" if status in {"error", "reconnecting"} else "MEDIUM",
                    "reason": state.get("last_error") or f"Source is {status}",
                    "timestamp_utc": timestamp,
                })
            for alert in state.get("health_alerts", []):
                item = dict(alert)
                item.update(camera_id=camera_id, timestamp_utc=timestamp)
                alerts.append(item)
        return alerts

    def start(self):
        for worker in self.workers.values(): worker.start()
        for worker in self.preview_workers.values(): worker.start()

    def stop(self):
        for worker in self.workers.values(): worker.stop()
        for worker in self.preview_workers.values(): worker.stop()

    def get_zone_config(self, camera_id: str) -> dict:
        item = self.get_camera_config(camera_id)
        return json.loads((self.project_root / item.get("zone_config", "configs/zones.json")).read_text(encoding="utf-8"))

    def save_zone_config(self, camera_id: str, config: dict) -> dict:
        item = self.get_camera_config(camera_id)
        if not isinstance(config.get("zones"), list): raise ValueError("zones must be a list")
        for zone in config["zones"]:
            points = zone.get("points", [])
            if len(points) < 3 or any(not isinstance(point, list) or len(point) != 2 for point in points):
                raise ValueError("every zone needs at least three [x, y] points")
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) for point in points for value in point):
                raise ValueError("zone coordinates must be finite numbers")
        if not isinstance(config.get("lines", []), list):
            raise ValueError("lines must be a list")
        for line in config.get("lines", []):
            points = [line.get("start"), line.get("end")]
            if any(not isinstance(point, (list, tuple)) or len(point) != 2 for point in points):
                raise ValueError("every tripwire needs start and end [x, y] points")
            if points[0] == points[1] or any(not isinstance(value, (int, float)) or not math.isfinite(value) for point in points for value in point):
                raise ValueError("tripwire endpoints must be finite and different")
        path = self.project_root / item.get("zone_config", "configs/zones.json"); path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(path, config)
        if camera_id in self.workers: self.workers[camera_id].request_zone_reload()
        return config

    def add_camera(self, camera: dict) -> dict:
        required = {"camera_id", "name", "source_type", "source_uri"}
        if not required.issubset(camera) or camera["source_type"] not in {"file", "webcam", "rtsp"}:
            raise ValueError("camera_id, name, source_type (file/webcam/rtsp), and source_uri are required")
        if any(item["camera_id"] == camera["camera_id"] for item in self.registry.get("cameras", [])):
            raise ValueError("camera_id already exists")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", str(camera["camera_id"])):
            raise ValueError("camera_id must contain 1-80 letters, digits, underscores or hyphens")
        self._validate_source(camera["source_type"], camera["source_uri"])
        camera.setdefault("zone_config", f"configs/zones/{camera['camera_id']}.json"); camera.setdefault("enabled", True)
        camera["priority"] = _priority(camera)
        camera.setdefault("ai_target_fps", 12 if camera["priority"] == "HIGH" else 6)
        try:
            camera["ai_target_fps"] = float(camera["ai_target_fps"])
        except (TypeError, ValueError):
            raise ValueError("ai_target_fps must be a number between 0.2 and 60")
        if not math.isfinite(camera["ai_target_fps"]) or not .2 <= camera["ai_target_fps"] <= 60:
            raise ValueError("ai_target_fps must be a number between 0.2 and 60")
        camera.setdefault("modality", "rgb"); camera.setdefault("ptz", {"enabled": False}); camera.setdefault("record_annotated_video", False); camera.setdefault("analytics", {
            "face_detection": {"enabled": False},
            "face_recognition": {"enabled": False},
            "anpr": {"enabled": False},
            "behavior": {
                "enabled": True,
                "fighting": {
                    "enabled": True,
                    "candidate_distance_px": 90,
                    "motion_threshold_px_s": 280,
                    "relative_motion_threshold_px_s": 126,
                    "distance_change_threshold_px_s": 56,
                    "minimum_interaction_seconds": 1.2,
                    "confirmation_frames": 6,
                    "minimum_high_motion_observations": 3,
                    "minimum_relative_motion_observations": 3,
                    "minimum_distance_reversals": 2,
                    "pair_stale_seconds": 2.0,
                    "minimum_visual_motion_observations": 3,
                    "visual_motion_interval_seconds": 0.2,
                    "visual_motion_percent_threshold": 2.0,
                    "visual_motion_pixel_delta": 20,
                    "visual_max_translation_body_heights_per_second": 0.25,
                    "incident_cooldown_seconds": 20,
                },
            },
            "safety": {
                "enabled": True,
                "collapse": {"enabled": True, "confirmation_seconds": 1.2},
                "low_posture": {"enabled": True, "duration_seconds": 1.5, "stationary_duration_seconds": 2.0},
                "unattended_object": {"enabled": True, "duration_seconds": 8, "stationary_speed_px_s": 45},
            },
            "pose": {"enabled": True, "sample_seconds": 0.5, "model": "models/yolo26n-pose.pt"},
            "camera_integrity": {"enabled": True},
            "fire_smoke": {"enabled": True, "model": "models/fire_smoke_yolov8.pt", "sample_seconds": 0.25,
                           "inference_confidence": 0.05, "fire_confidence": 0.05, "fire_strong_confidence": 0.14,
                           "fire_early_confidence": 0.075, "fire_early_required_frames": 3,
                           "smoke_confidence": 0.42, "window_frames": 5, "fire_required_frames": 2,
                           "required_frames": 3, "small_fire_tiling": True, "tile_interval_seconds": 0.5},
            "audio": {"enabled": True, "classification_enabled": True,
                      "model": "models/yamnet/yamnet.onnx", "labels": "models/yamnet/yamnet_categories.tsv"},
            "night_mode": {"enabled": False},
            "event_cooldown_seconds": 5,
        })
        if camera["modality"] not in {"rgb", "ir", "nir", "thermal"}: raise ValueError("modality must be rgb, ir, nir, or thermal")
        self.registry.setdefault("cameras", []).append(camera)
        _write_json_atomic(self.registry_path, self.registry)
        zone_file = self.project_root / camera["zone_config"]
        if not zone_file.exists():
            zone_file.parent.mkdir(parents=True, exist_ok=True)
            zone_file.write_text(json.dumps({"cooldown_seconds": 30, "rules": {"loiter_seconds": 15, "rapid_motion_px_per_sec": 300, "rapid_motion_min_seconds": 1}, "zones": [], "lines": []}, indent=2), encoding="utf-8")
        if camera["priority"] != "PREVIEW_ONLY" and len(self.workers) < int(self.registry.get("max_active_ai_cameras", 2)):
            worker = CameraWorker(self.project_root, camera, self.settings, self.on_event, self.audit)
            self.workers[camera["camera_id"]] = worker; worker.start()
            camera["activation"] = "started"
        else:
            worker = PreviewWorker(self.project_root, camera, float(self.registry.get("preview_fps", 1)))
            self.preview_workers[camera["camera_id"]] = worker; worker.start()
            camera["activation"] = "preview_started"
        return camera

    def camera_catalog(self) -> list[dict]:
        active, previews = set(self.workers), set(self.preview_workers)
        return [{"camera_id": item["camera_id"], "name": item.get("name", item["camera_id"]),
                 "source_type": item["source_type"], "source_uri": item.get("source_uri", ""),
                 "modality": item.get("modality", "rgb"), "priority": _priority(item),
                 "ai_target_fps": item.get("ai_target_fps", 12 if _priority(item) == "HIGH" else 6),
                 "enabled": item.get("enabled", True), "ai_active": item["camera_id"] in active,
                 "preview_active": item["camera_id"] in previews,
                 "status": "active" if item["camera_id"] in active else ("preview" if item["camera_id"] in previews else "saved")}
                for item in self.registry.get("cameras", [])]

    def get_camera_config(self, camera_id: str) -> dict:
        item = next((item for item in self.registry.get("cameras", []) if item["camera_id"] == camera_id), None)
        if item is None: raise KeyError(camera_id)
        return item.copy()

    def update_camera(self, camera_id: str, changes: dict) -> dict:
        original = next((item for item in self.registry.get("cameras", []) if item["camera_id"] == camera_id), None)
        if original is None: raise KeyError(camera_id)
        item = copy.deepcopy(original)
        for key in ("name", "source_type", "source_uri", "modality", "analytics", "ptz", "priority", "ai_target_fps"):
            if key in changes and changes[key] is not None:
                if key == "analytics" and isinstance(changes[key], dict):
                    def merge(old, new):
                        for name, value in new.items():
                            if isinstance(value, dict) and isinstance(old.get(name), dict):
                                merge(old[name], value)
                            else:
                                old[name] = copy.deepcopy(value)
                    merge(item.setdefault("analytics", {}), changes[key])
                else:
                    item[key] = copy.deepcopy(changes[key])
        self._validate_source(item["source_type"], item["source_uri"])
        if item.get("modality", "rgb") not in {"rgb", "ir", "nir", "thermal"}: raise ValueError("modality must be rgb, ir, nir, or thermal")
        item["priority"] = _priority(item)
        try: item["ai_target_fps"] = max(0.2, float(item.get("ai_target_fps", 12 if item["priority"] == "HIGH" else 6)))
        except (TypeError, ValueError): raise ValueError("ai_target_fps must be a positive number")
        if not math.isfinite(item["ai_target_fps"]) or item["ai_target_fps"] > 60:
            raise ValueError("ai_target_fps must be finite and at most 60")
        original.clear()
        original.update(item)
        was_active, was_preview = camera_id in self.workers, camera_id in self.preview_workers
        if was_active: self.workers[camera_id].stop(); self.workers.pop(camera_id)
        if was_preview: self.preview_workers[camera_id].stop(); self.preview_workers.pop(camera_id)
        _write_json_atomic(self.registry_path, self.registry)
        if was_active and item["priority"] != "PREVIEW_ONLY":
            worker = CameraWorker(self.project_root, item, self.settings, self.on_event, self.audit)
            self.workers[camera_id] = worker; worker.start()
        elif was_preview or was_active:
            worker = PreviewWorker(self.project_root, item, float(self.registry.get("preview_fps", 1)))
            self.preview_workers[camera_id] = worker; worker.start()
        return item

    def local_videos(self) -> list[dict]:
        folder = self.project_root / "data" / "videos"; extensions = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
        return [{"name": file.name, "source_uri": f"data/videos/{file.name}"} for file in sorted(folder.glob("*")) if file.is_file() and file.suffix.lower() in extensions]

    @staticmethod
    def _validate_source(source_type: str, source_uri: str) -> None:
        if source_type not in {"file", "webcam", "rtsp"}:
            raise ValueError("source_type must be file, webcam, or rtsp")
        cleaned = str(source_uri).strip()
        if not cleaned:
            raise ValueError("source_uri is required")
        if source_type == "file":
            p = Path(cleaned)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("file source_uri must be a relative path inside the project directory")
        if source_type == "rtsp":
            lower = cleaned.lower()
            if not lower.startswith(("rtsp://", "rtsps://", "http://", "https://", "qr_stream://")):
                raise ValueError("Phone stream URL must start with rtsp://, rtsps://, http://, https://, or qr_stream://")
            if any(blocked in lower for blocked in ("169.254.169.254", "metadata.google.internal")):
                raise ValueError("Stream URL host is not permitted")

    def test_source(self, source_type: str, source_uri: str, timeout_seconds: float = 8.0) -> dict:
        """Open one source and wait for a frame; never changes the registry."""
        self._validate_source(source_type, source_uri)
        uri = str(self.project_root / source_uri) if source_type == "file" else source_uri
        source = None
        try:
            source = create_source(source_type, uri)
            deadline = time.monotonic() + max(1.0, timeout_seconds)
            while time.monotonic() < deadline:
                ok, frame = source.read()
                if ok and frame is not None:
                    width, height = frame.shape[1], frame.shape[0]
                    return {"ok": True, "resolution": f"{width}x{height}", "fps": round(source.get_fps(), 1)}
                time.sleep(0.1)
            return {"ok": False, "detail": "Stream opened but no video frame arrived. Check the phone app is broadcasting and its URL path."}
        except Exception as error:
            return {"ok": False, "detail": str(error)}
        finally:
            if source:
                source.release()

    def activate_camera(self, camera_id: str) -> dict:
        if camera_id in self.workers: return {"camera_id": camera_id, "activation": "already_active"}
        target = next((item for item in self.registry.get("cameras", []) if item["camera_id"] == camera_id), None)
        if target is None: raise KeyError(camera_id)
        target["enabled"] = True
        if _priority(target) == "PREVIEW_ONLY":
            if camera_id not in self.preview_workers:
                worker = PreviewWorker(self.project_root, target, float(self.registry.get("preview_fps", 1)))
                self.preview_workers[camera_id] = worker; worker.start()
            _write_json_atomic(self.registry_path, self.registry)
            return {"camera_id": camera_id, "activation": "preview_started"}
        replaced_camera_id = None
        if len(self.workers) >= int(self.registry.get("max_active_ai_cameras", 2)):
            replace = next((worker for worker in self.workers.values() if worker.config["source_type"] == "file"), next(iter(self.workers.values())))
            replace.stop(); self.workers.pop(replace.camera_id)
            old_preview = PreviewWorker(self.project_root, replace.config, float(self.registry.get("preview_fps", 1)))
            self.preview_workers[replace.camera_id] = old_preview; old_preview.start()
            replaced_camera_id = replace.camera_id
        if camera_id in self.preview_workers:
            self.preview_workers[camera_id].stop(); self.preview_workers.pop(camera_id)
        _write_json_atomic(self.registry_path, self.registry)
        worker = CameraWorker(self.project_root, target, self.settings, self.on_event, self.audit)
        self.workers[camera_id] = worker; worker.start()
        return {"camera_id": camera_id, "activation": "started", "preview_replaced": replaced_camera_id}

    def restart_camera(self, camera_id: str) -> dict:
        """Restart one feed without changing its source, zone, or registry entry."""
        item = next((item for item in self.registry.get("cameras", []) if item["camera_id"] == camera_id), None)
        if item is None: raise KeyError(camera_id)
        was_active, was_preview = camera_id in self.workers, camera_id in self.preview_workers
        if was_active:
            self.workers[camera_id].stop(); self.workers.pop(camera_id)
            worker = CameraWorker(self.project_root, item, self.settings, self.on_event, self.audit)
            self.workers[camera_id] = worker; worker.start()
            return {"camera_id": camera_id, "restart": "ai_restarted"}
        if was_preview:
            self.preview_workers[camera_id].stop(); self.preview_workers.pop(camera_id)
            worker = PreviewWorker(self.project_root, item, float(self.registry.get("preview_fps", 1)))
            self.preview_workers[camera_id] = worker; worker.start()
            return {"camera_id": camera_id, "restart": "preview_restarted"}
        return self.activate_camera(camera_id)

    def deactivate_camera(self, camera_id: str) -> dict:
        """Stop a feed cleanly while retaining its saved source and boundaries."""
        item = next((item for item in self.registry.get("cameras", []) if item["camera_id"] == camera_id), None)
        if item is None: raise KeyError(camera_id)
        if camera_id in self.workers:
            self.workers[camera_id].stop(); self.workers.pop(camera_id)
        if camera_id in self.preview_workers:
            self.preview_workers[camera_id].stop(); self.preview_workers.pop(camera_id)
        item["enabled"] = False
        _write_json_atomic(self.registry_path, self.registry)
        return {"camera_id": camera_id, "activation": "stopped"}

    def remove_camera(self, camera_id: str) -> dict:
        """Remove only the registry entry; evidence and zone files are retained for audit."""
        if not any(item["camera_id"] == camera_id for item in self.registry.get("cameras", [])): raise KeyError(camera_id)
        self.deactivate_camera(camera_id)
        self.registry["cameras"] = [item for item in self.registry["cameras"] if item["camera_id"] != camera_id]
        _write_json_atomic(self.registry_path, self.registry)
        return {"camera_id": camera_id, "removed": True, "retained": "zone configuration and evidence"}
