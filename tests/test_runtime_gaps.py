import json
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ai.local_vision import LocalSummaryJobs, _available_model
from ai.anpr import ContourPlateDetector, PlateReader, PlateCandidate
from ai.face_recognition import OpenCVSFaceBackend, FaceObservation


def wait_result(jobs, key):
    deadline = time.monotonic()+2
    while time.monotonic()<deadline:
        result = jobs.get(key)
        if result and result["status"] != "pending":
            return result
        time.sleep(.01)
    pytest.fail("Summary job did not finish")


def test_summary_jobs_are_nonblocking_deduplicated_and_bounded():
    release = threading.Event()
    calls = []
    def runner(*args, **kwargs):
        calls.append(1)
        release.wait(2)
        return {"summary": "A person beside a bag", "model": "test"}
    jobs = LocalSummaryJobs(runner, maximum=1)
    frame = np.zeros((20,20,3),np.uint8)
    fallback = {"summary": "Evidence only", "fallback": True, "alarm_authority": False}
    try:
        assert jobs.start("a",frame,"alert",fallback)["status"] == "pending"
        assert jobs.start("a",frame,"alert",fallback)["status"] == "pending"
        assert jobs.start("b",frame,"alert",fallback)["status"] == "busy"
    finally:
        release.set()
    assert wait_result(jobs,"a")["fallback"] is False
    assert len(calls)==1
    jobs.start("b",frame,"alert",fallback)
    assert wait_result(jobs,"b")["status"]=="ready"
    assert jobs.get("a") is None and len(jobs.jobs)==1


def test_summary_failure_retains_labelled_fallback():
    def fail(*args,**kwargs):
        raise RuntimeError("Model offline")
    jobs = LocalSummaryJobs(fail)
    jobs.start("a",np.zeros((20,20,3),np.uint8),"alert",{"summary":"Evidence","fallback":True})
    result=wait_result(jobs,"a")
    assert result["status"]=="fallback" and result["reason"]=="Model offline" and result["summary"]=="Evidence"


def test_cold_model_lookup_never_downloads_and_ignores_text_models(monkeypatch):
    calls=[]
    def get(path,timeout):
        calls.append(path)
        return {"models": []} if path=="/api/ps" else {"models":[
            {"name":"qwen3:8b","size":100}, {"name":"qwen3-vl:8b","size":6*1024**3}]}
    monkeypatch.setattr("ai.local_vision._json_get",get)
    monkeypatch.setattr("ai.local_vision._model_problem",lambda *args:None)
    monkeypatch.setattr("psutil.virtual_memory",lambda:SimpleNamespace(available=6*1024**3))
    assert _available_model("qwen3-vl:8b",10,True)=="qwen3-vl:8b"
    assert calls==["/api/ps","/api/tags"]


def test_cold_summary_respects_memory_guard(monkeypatch):
    monkeypatch.setattr("ai.local_vision._model_problem",lambda *args:None)
    monkeypatch.setattr("ai.local_vision._json_get",lambda path,t:{"models":[]} if path=="/api/ps" else {"models":[{"name":"qwen3-vl:8b","size":6*1024**3}]})
    monkeypatch.setattr("psutil.virtual_memory",lambda:SimpleNamespace(available=1024**3))
    with pytest.raises(RuntimeError,match="RAM"):
        _available_model("qwen3-vl:8b",10,True)


def test_plate_panel_proposal_exists_when_glyphs_are_separate():
    image=np.full((300,600,3),65,np.uint8)
    cv2.rectangle(image,(125,170),(480,245),(245,245,245),-1)
    cv2.putText(image,"AB12CD3456",(140,222),cv2.FONT_HERSHEY_SIMPLEX,1.45,(5,5,5),3,cv2.LINE_AA)
    proposals=ContourPlateDetector().detect(image)
    assert any(p.bbox[0]<140 and p.bbox[2]>450 and p.bbox[1]>160 for p in proposals)
    assert not ContourPlateDetector().detect(np.full_like(image,65))


def test_high_quality_native_ocr_is_not_overwritten_by_threshold_artifact():
    crop=np.zeros((75,350,3),np.uint8)
    candidate=PlateCandidate(crop,(0,0,350,75),.9)
    detector=SimpleNamespace(detect=lambda frame:[candidate])
    ocr=SimpleNamespace(recognize=lambda image:[("AB12CD3456",.91)] if image is crop else [("AB12C03456",.95)])
    assert PlateReader(detector,ocr).read(crop).plate=="AB12CD3456"


def test_rotation_enrollment_does_not_use_weak_threshold():
    backend=object.__new__(OpenCVSFaceBackend)
    backend.enrollment_detection_threshold=.6
    calls=[]
    def analyze(image,threshold=None):
        calls.append(threshold)
        return FaceObservation(None,None,0,0,"No face")
    backend.analyze=analyze
    backend.analyze_enrollment(np.zeros((30,40,3),np.uint8))
    assert calls==[None,.6,.8,.8,.8]


def test_plate_preprocessing_preserves_aspect_ratio():
    for height in (30, 150):
        for image in PlateReader.preprocess(np.zeros((height,height*4,3),np.uint8)):
            assert image.shape == (72,288)


@pytest.mark.parametrize("details,reason", [
    ({"capabilities":["completion"]}, "does not support images"),
    ({"capabilities":["vision"],"remote_host":"https://example.com"}, "Cloud-backed"),
    ({"capabilities":["vision","thinking"],"details":{"family":"qwen3vl"}}, "thinking variant"),
    ({"capabilities":["vision"],"details":{"family":"qwen3vl"}}, None),
])
def test_model_metadata_checked_before_images_are_sent(monkeypatch, details, reason):
    from contextlib import closing
    from io import BytesIO
    from ai.local_vision import _model_problem
    def open_metadata(request, **kwargs):
        assert request.full_url.endswith("/api/show")
        assert json.loads(request.data) == {"model":"local-vision"}
        return closing(BytesIO(json.dumps(details).encode()))
    monkeypatch.setattr("ai.local_vision.urlopen", open_metadata)
    problem = _model_problem("local-vision", 8)
    assert problem is None if reason is None else reason in problem


def test_unusable_warm_model_does_not_hide_usable_installed_model(monkeypatch):
    monkeypatch.setattr("ai.local_vision._json_get",lambda path,t:{"models":[{"name":"qwen3-vl:8b"}]} if path=="/api/ps" else {"models":[{"name":"moondream:latest","size":2*1024**3}]})
    monkeypatch.setattr("ai.local_vision._model_problem",lambda name,t:"thinking variant" if name=="qwen3-vl:8b" else None)
    monkeypatch.setattr("psutil.virtual_memory",lambda:SimpleNamespace(available=6*1024**3))
    assert _available_model("qwen3-vl:8b",10,True)=="moondream:latest"


@pytest.mark.parametrize("content", ["", "<think>internal reasoning</think>"])
def test_inference_never_uses_thinking_as_a_summary(monkeypatch, content):
    from contextlib import closing
    from io import BytesIO
    from ai.local_vision import _infer
    monkeypatch.setattr("ai.local_vision._available_model",lambda *args:"test-vision")
    monkeypatch.setattr("ai.local_vision.urlopen", lambda *args,**kwargs:closing(BytesIO(json.dumps(
        {"message":{"content":content,"thinking":"private reasoning"}}).encode())))
    with pytest.raises(RuntimeError):
        _infer(np.zeros((20,20,3),np.uint8),"allegation")


def test_summary_api_background_lifecycle_does_not_write_event(monkeypatch):
    from unittest.mock import AsyncMock
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend.app import routes
    release = threading.Event()
    def runner(*args, **kwargs):
        release.wait(2)
        return {"summary":"A bag beside a door", "model":"test-vision", "single_frame_only":True}
    event = SimpleNamespace(evidence_path="snapshot.jpg",camera_id="test",event_id="a",
                            event_type="unattended_object",explanation="Recorded timer",metadata={})
    database = SimpleNamespace(get_event=AsyncMock(return_value=event))
    jobs = LocalSummaryJobs(runner)
    monkeypatch.setattr(routes, "_database", database)
    monkeypatch.setattr(routes, "summary_jobs", jobs)
    monkeypatch.setattr(routes.cv2, "imread", lambda *args:np.zeros((20,20,3),np.uint8))
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        assert client.get("/events/a/local-summary").status_code == 404
        try:
            response = client.post("/events/a/local-summary?background=true")
            assert response.status_code == 200
            assert response.json()["status"] == "pending"
            assert response.json()["fallback"] and not response.json()["alarm_authority"]
            assert client.get("/events/a/local-summary").json()["status"] == "pending"
            assert client.post("/events/b/local-summary?background=true").json()["status"] == "busy"
        finally:
            release.set()
        wait_result(jobs,"a")
        response = client.get("/events/a/local-summary").json()
        assert response["status"] == "ready" and response["summary"] == "A bag beside a door"
        assert not response["alarm_authority"] and not response["fallback"]
        database.get_event.return_value = None
        assert client.get("/events/a/local-summary").status_code == 404
        assert client.post("/events/a/local-summary?background=true").status_code == 404


def test_failed_summary_can_retry_after_short_cache(monkeypatch):
    now = [0.]
    def fail(*args, **kwargs):
        raise TimeoutError("Model timed out")
    jobs = LocalSummaryJobs(fail, clock=lambda:now[0])
    jobs.start("a",np.zeros((20,20,3),np.uint8),"alert",{"summary":"Evidence"})
    result = wait_result(jobs,"a")
    assert result["fallback"] and not result["alarm_authority"]
    now[0] = 11.
    assert jobs.get("a") is None


def test_legacy_and_background_inference_share_capacity(monkeypatch):
    from ai import local_vision
    release = threading.Event()
    entered = threading.Event()
    def slow(*args):
        entered.set()
        release.wait(2)
        return {"summary":"test"}
    monkeypatch.setattr(local_vision, "_infer_once", slow)
    worker = threading.Thread(target=local_vision._infer, args=(None,"event"))
    worker.start()
    try:
        assert entered.wait(2)
        with pytest.raises(RuntimeError,match="Another local summary"):
            local_vision._infer(None,"event")
        assert local_vision.summarize_incident(None,"event") is None
    finally:
        release.set()
        worker.join(2)
    assert local_vision._infer(None,"event")["summary"] == "test"


def test_evidence_status_recovers_from_short_windows_file_lock(tmp_path, monkeypatch):
    from pathlib import Path
    from ai.evidence import EvidenceManager
    manager = EvidenceManager(str(tmp_path),2)
    original = Path.replace
    attempts = []
    def replace(path, destination):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("Windows rename sharing violation")
        return original(path, destination)
    monkeypatch.setattr(Path,"replace",replace)
    try:
        (tmp_path/"event").mkdir()
        manager._status("event","collecting")
        assert json.loads((tmp_path/"event/clip-status.json").read_text())["state"]=="collecting"
        assert len(attempts)==3 and manager.error_count==0
    finally:
        manager.close()


def test_evidence_permanent_lock_is_not_hidden(tmp_path, monkeypatch):
    from pathlib import Path
    from ai.evidence import EvidenceManager
    manager = EvidenceManager(str(tmp_path),2)
    attempts = []
    def locked(*args):
        attempts.append(1)
        raise PermissionError("Persistent file lock")
    monkeypatch.setattr(Path,"replace",locked)
    monkeypatch.setattr("ai.evidence.time.sleep",lambda *args:None)
    try:
        (tmp_path/"event").mkdir()
        with pytest.raises(PermissionError,match="Persistent file lock"):
            manager._status("event","collecting")
        assert len(attempts)==5
        manager._failure("event","Persistent file lock")
        assert manager.error_count == 1 and manager.last_failure["event_id"]=="event"
    finally:
        manager.close()


def test_evidence_counts_survive_loop_and_do_not_count_same_error_twice():
    from backend.app.camera_manager import CameraWorker
    worker = object.__new__(CameraWorker)
    worker._evidence_instance = None
    worker._evidence_seen_count = 0
    worker.state = {"evidence_write_errors":1, "last_evidence_failure":{"timestamp":20,"error":"capture failed"}}
    first = SimpleNamespace(error_count=2,last_error=None,last_failure={"timestamp":10,"error":"old encoder failure"})
    worker._sync_evidence_errors(first)
    worker._sync_evidence_errors(first)
    assert worker.state["evidence_write_errors"]==3
    assert worker.state["last_evidence_failure"]["error"]=="capture failed"
    second = SimpleNamespace(error_count=1,last_error="new failure",last_failure={"timestamp":30,"error":"new failure"})
    worker._sync_evidence_errors(second)
    assert worker.state["evidence_write_errors"]==4
    assert worker.state["last_evidence_failure"]["error"]=="new failure"
