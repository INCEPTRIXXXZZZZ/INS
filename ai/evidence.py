"""Bounded rolling evidence buffer for incident snapshots and clips."""

import json
import queue
import threading
import time
import subprocess
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import cv2
import numpy as np


class EvidenceManager:
    """Keeps a fixed memory buffer; disk writes happen on a worker thread."""

    def __init__(self, root: str, fps: float, before_seconds: int = 5, after_seconds: int = 5, public_prefix: str = "/evidence", realtime: bool = False, now_provider=None, on_clip_ready=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fps = max(1, min(12, round(fps)))
        self.realtime = realtime
        self._now = now_provider or time.monotonic
        self.after_seconds = after_seconds
        self._last_frame_at = float("-inf")
        self._deadlines = {}
        self._targets = {}
        self._closing = threading.Event()
        self.error_count = 0
        self.last_error = None
        self.last_failure = None
        self.on_clip_ready = on_clip_ready
        self.before_frames = self.fps * before_seconds
        self.after_frames = self.fps * after_seconds
        self.public_prefix = public_prefix.rstrip("/")
        self.frames = deque(maxlen=max(1, self.before_frames))
        self.pending = {}
        self.jobs = queue.Queue(maxsize=12)
        self._worker = threading.Thread(target=self._write_worker, daemon=True)
        self._worker.start()

    def add_frame(self, frame: np.ndarray) -> None:
        """Add a raw frame and finish any clips waiting for post-event frames."""
        now = self._now()
        if self.realtime and now - self._last_frame_at < 1.0 / self.fps:
            return
        self._last_frame_at = now
        height, width = frame.shape[:2]
        if width > 1280:
            frame = cv2.resize(frame, (1280, max(2, round(height * 1280 / width))))
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise OSError("Could not encode evidence buffer frame")
        # Immutable compressed frames are shared by overlapping incidents.
        item = (now, encoded.tobytes())
        self.frames.append(item)
        if self.realtime:
            while self.frames and now - self.frames[0][0] > self.before_frames / self.fps:
                self.frames.popleft()
        completed = []
        for event_id, collected in self.pending.items():
            collected.append(item)
            if (self.realtime and now >= self._deadlines[event_id]) or (not self.realtime and len(collected) >= self._targets[event_id]):
                completed.append(event_id)
        for event_id in completed:
            frames = self.pending.pop(event_id)
            self._enqueue(event_id, frames)

    def _status(self, event_id, state, error=None):
        path = self.root / event_id / "clip-status.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"state": state, "error": error}), encoding="utf-8")
        self._replace_with_retry(temporary, path)

    @staticmethod
    def _replace_with_retry(source, destination):
        # Windows readers/sync scanners may briefly deny rename/delete sharing.
        # Retain atomic publication; never truncate a status file in place.
        for attempt, delay in enumerate((0, .02, .05, .1, .2)):
            if delay:
                time.sleep(delay)
            try:
                source.replace(destination)
                return
            except PermissionError:
                if attempt == 4:
                    raise

    def _failure(self, event_id, error):
        self.error_count += 1
        self.last_error = str(error)
        self.last_failure = {"event_id": event_id, "error": str(error), "timestamp": time.time()}
        try:
            self._status(event_id, "failed", str(error))
        except OSError:
            pass

    def _enqueue(self, event_id, frames):
        self._deadlines.pop(event_id, None)
        self._targets.pop(event_id, None)
        try:
            self._status(event_id, "encoding")
            self.jobs.put_nowait((self.root / event_id / "incident.mp4", frames, self.fps))
        except (queue.Full, OSError) as error:
            self._failure(event_id, str(error) or "Clip queue is full; snapshot retained")

    def capture(self, event: dict, annotated_frame: np.ndarray) -> str:
        """Create immediate screenshot/metadata and begin collecting post-event frames."""
        event_dir = self.root / event["event_id"]
        event_dir.mkdir(parents=True, exist_ok=True)
        evidence_frame = annotated_frame.copy()
        height, width = evidence_frame.shape[:2]
        metadata = event.get("metadata", {}) or {}
        bbox = metadata.get("track_context", {}).get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            x1, y1, x2, y2 = (int(value) for value in bbox)
            cv2.rectangle(evidence_frame, (x1, y1), (x2, y2), (0, 0, 255), max(2, width // 320))
        reasons = metadata.get("priority_reasons", [])
        reason = str(reasons[0] if reasons else event.get("description") or event.get("explanation") or "Observed rule cues")
        lines = [
            f"{event.get('camera_id', 'camera')} | {event.get('timestamp_utc') or event.get('timestamp') or ''}",
            f"{event.get('severity', 'INFO')} | {event.get('event_type', 'event')} | track {event.get('track_id', '-')}",
            f"WHY: {reason[:110]}",
        ]
        font_scale = max(0.32, min(0.62, width / 1500))
        line_height = max(13, round(25 * font_scale / 0.62))
        banner_height = min(height, line_height * len(lines) + 8)
        cv2.rectangle(evidence_frame, (0, 0), (width, banner_height), (8, 10, 14), -1)
        for index, line in enumerate(lines):
            cv2.putText(evidence_frame, line, (6, min(height - 2, 5 + line_height * (index + 1))), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (245, 245, 245), 1, cv2.LINE_AA)
        if not cv2.imwrite(str(event_dir / "snapshot.jpg"), evidence_frame):
            raise OSError("Evidence snapshot write failed")
        public_path = f"{self.public_prefix}/{event['event_id']}"
        event["evidence_path"] = public_path
        event["snapshot_path"] = f"{public_path}/snapshot.jpg"
        event["clip_path"] = f"{public_path}/incident.mp4"
        payload = dict(event)
        (event_dir / "event.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if len(self.pending) >= 12:
            self._failure(event["event_id"], "Too many overlapping clips; snapshot retained")
            return public_path
        self._status(event["event_id"], "collecting")
        self.pending[event["event_id"]] = list(self.frames)
        self._deadlines[event["event_id"]] = self._now() + self.after_seconds
        self._targets[event["event_id"]] = len(self.frames) + self.after_frames
        return public_path

    def close(self) -> None:
        """Flush shorter clips created shortly before shutdown."""
        for event_id, frames in list(self.pending.items()):
            if frames:
                self._enqueue(event_id, frames)
            else:
                self._failure(event_id, "No decoded frames available")
        self.pending.clear()
        self._closing.set()
        self._worker.join(timeout=30)
        if self._worker.is_alive():
            self.last_error = "Evidence encoder is still draining after the shutdown deadline"
            self.error_count += 1
            raise TimeoutError(self.last_error)

    def _write_worker(self) -> None:
        while True:
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                if self._closing.is_set():
                    return
                continue
            output, frames, fps = job
            try:
                self._write_clip(output, frames, fps)
                if self.on_clip_ready:
                    self.on_clip_ready(output)
                self._status(output.parent.name, "ready")
                self.last_error = None
            except Exception as error:
                self._failure(output.parent.name, error)
            finally:
                self.jobs.task_done()

    def _write_clip(self, output, frames, fps):
        import imageio_ffmpeg
        if not frames:
            raise ValueError("No evidence frames")
        temporary = output.with_name(output.stem + ".part" + output.suffix)
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "image2pipe", "-framerate", str(fps), "-vcodec", "mjpeg", "-i", "pipe:0",
                   "-an", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                   "-preset", "ultrafast", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            if self.realtime:
                # Hold the last observed frame across sampling gaps so playback
                # duration follows elapsed time instead of speeding up slow feeds.
                index = 0
                count = min(fps * 120, max(1, round((frames[-1][0] - frames[0][0]) * fps) + 1))
                for step in range(count):
                    timestamp = frames[0][0] + step / fps
                    while index + 1 < len(frames) and frames[index + 1][0] <= timestamp:
                        index += 1
                    process.stdin.write(frames[index][1])
            else:
                for _, encoded in frames:
                    process.stdin.write(encoded)
            process.stdin.close()
            if process.wait(timeout=30) != 0 or not temporary.exists() or temporary.stat().st_size == 0:
                raise OSError("H.264 evidence encoding failed")
            self._replace_with_retry(temporary, output)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
