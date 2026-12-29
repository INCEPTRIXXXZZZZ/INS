"""Bounded, local-only incident narration. Never an alarm authority."""
import base64
import json
import os
import threading
import time
from urllib.request import Request, urlopen

import cv2

OLLAMA = "http://127.0.0.1:11434"
_inference_slot = threading.BoundedSemaphore(1)


def _json_get(path, timeout):
    with urlopen(OLLAMA + path, timeout=min(2., timeout)) as response:
        return json.loads(response.read())


def _vision_name(name):
    return "cloud" not in name.lower() and any(token in name.lower() for token in ("vl", "llava", "vision", "moondream", "gemma"))


def _model_problem(name, timeout):
    """Check local metadata before loading weights or sending evidence images."""
    request = Request(OLLAMA + "/api/show", data=json.dumps({"model": name}).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=min(2., timeout)) as response:
        details = json.loads(response.read())
    if details.get("remote_host") or details.get("remote_model") or "cloud" in name.lower():
        return "Cloud-backed models are disabled for incident evidence"
    capabilities = details.get("capabilities", [])
    if "vision" not in capabilities:
        return "Model does not support images"
    family = details.get("details", {}).get("family", "")
    if family == "qwen3vl" and "thinking" in capabilities:
        # Qwen3-VL's thinking-only weights are not switched to an Instruct
        # model by think:false. The installed 8b alias exhausted the short
        # budget repeatedly. Do not spend 90 seconds on a known mismatch.
        return ("Installed Qwen3-VL is a thinking variant, unsuitable for the short summary budget. "
                "Install a local non-thinking vision model (Qwen3-VL Instruct or Moondream); no model is downloaded automatically")
    return None


def _available_model(preferred, timeout, allow_cold=False):
    warm = [item.get("name", "") for item in _json_get("/api/ps", timeout).get("models", [])]
    candidates = sorted((name for name in warm if _vision_name(name) or name == preferred),
                        key=lambda name: name != preferred)
    if allow_cold:
        installed = [item for item in _json_get("/api/tags", timeout).get("models", [])
                     if (_vision_name(item.get("name", "")) or item.get("name") == preferred)
                     and 0 < item.get("size", 0) <= 8 * 1024**3]
        candidates += [item["name"] for item in sorted(installed, key=lambda item: (item["name"] != preferred, item["size"]))
                       if item["name"] not in candidates]
    problems = []
    for name in candidates[:8]:
        problem = _model_problem(name, timeout)
        if problem:
            problems.append(problem)
            continue
        if name not in warm:
            import psutil
            if psutil.virtual_memory().available < 3 * 1024**3:
                raise RuntimeError("Insufficient free RAM to load local vision safely; evidence summary retained")
        return name
    raise RuntimeError(problems[0] if problems else
                       ("No supported local vision model is installed" if allow_cold else "No warm local vision model"))


def _infer_once(frame, event_text, model, timeout, allow_cold):
    if frame is None or frame.size == 0:
        raise ValueError("No usable evidence image")
    model = _available_model(os.getenv("LOCAL_VISION_MODEL", model), timeout, allow_cold)
    scale = min(1., 512 / max(frame.shape[:2]))
    image = cv2.resize(frame, (max(1, round(frame.shape[1]*scale)), max(1, round(frame.shape[0]*scale))))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        raise ValueError("Evidence image could not be encoded")
    # Describe this single image independently of detector allegations.
    prompt = ("Describe only directly visible people, objects and positions in one short sentence, under 35 words. "
              "Ignore text labels over the image. Do not identify people or infer intent. "
              "A single image cannot establish a fight or an unattended duration.")
    payload = {"model": model, "stream": False, "think": False, "keep_alive": "2m",
               "options": {"num_predict": 80, "num_ctx": 2048, "num_thread": 2, "temperature": .1},
               "messages": [{"role": "user", "content": prompt,
                             "images": [base64.b64encode(encoded.tobytes()).decode()]}]}
    request = Request(OLLAMA + "/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read())
    summary = str(data.get("message", {}).get("content", "")).strip()
    if not summary:
        raise RuntimeError("Local vision returned no description")
    if "<think>" in summary or "</think>" in summary:
        raise RuntimeError("Local vision returned reasoning instead of a clean description")
    return {"summary": summary[:1000], "model": model, "single_frame_only": True,
            "human_verification_required": True, "alarm_authority": False}


def _infer(frame, event_text, model="qwen3-vl:8b", timeout=90, allow_cold=False):
    # The legacy synchronous endpoint and background jobs share this bound.
    if not _inference_slot.acquire(blocking=False):
        raise RuntimeError("Another local summary is running; retry shortly")
    try:
        return _infer_once(frame, event_text, model, timeout, allow_cold)
    finally:
        _inference_slot.release()


def summarize_incident(frame, event_text, model="qwen3-vl:8b", timeout=8):
    """Backward-compatible quick warm-model call; jobs handle cold starts."""
    try:
        return _infer(frame, event_text, model, timeout)
    except Exception:
        return None


class LocalSummaryJobs:
    """One active inference, bounded cached results, no queue of image arrays."""
    def __init__(self, runner=None, clock=time.monotonic, ttl=300, maximum=24):
        self.runner = runner or _infer
        self.clock, self.ttl, self.maximum = clock, ttl, max(1, maximum)
        self.lock = threading.Lock()
        self.jobs = {}
        self.active = None

    def _prune(self):
        now = self.clock()
        for key in list(self.jobs):
            ttl = min(10, self.ttl) if self.jobs[key]["result"].get("status") == "fallback" else self.ttl
            if key != self.active and now-self.jobs[key]["updated"] > ttl:
                self.jobs.pop(key, None)

    def get(self, key):
        with self.lock:
            self._prune()
            job = self.jobs.get(key)
            return dict(job["result"]) if job else None

    def start(self, key, frame, event_text, fallback):
        with self.lock:
            self._prune()
            if key in self.jobs:
                return dict(self.jobs[key]["result"])
            if self.active is not None:
                return {**fallback, "status": "busy", "reason": "Another local summary is running; retry shortly"}
            while len(self.jobs) >= self.maximum:
                self.jobs.pop(min(self.jobs, key=lambda item: self.jobs[item]["updated"]))
            initial = {**fallback, "status": "pending", "reason": "Loading or analyzing with the installed local model"}
            self.jobs[key] = {"updated": self.clock(), "result": initial}
            self.active = key
            worker = threading.Thread(target=self._run, args=(key, frame.copy(), event_text, fallback), daemon=True, name="local-summary")
            worker.start()
            return dict(initial)

    def _run(self, key, frame, event_text, fallback):
        try:
            result = self.runner(frame, event_text, timeout=90, allow_cold=True)
            result = {**result, "fallback": False, "status": "ready", "alarm_authority": False}
        except Exception as error:
            result = {**fallback, "status": "fallback", "fallback": True,
                      "alarm_authority": False, "reason": str(error)[:300]}
        with self.lock:
            self.jobs[key] = {"updated": self.clock(), "result": result}
            self.active = None


summary_jobs = LocalSummaryJobs()
