import json
from types import SimpleNamespace

import numpy as np
import pytest

from ai.audio import AudioAnomalyDetector
from ai.audio_stream import AudioSetClassifier
from ai.behavior import SuspicionEngine
from ai.pipeline.detector import Detection
from ai.trajectory import TrajectorySpeed
from ai.zones.zone_manager import ZoneManager


def person(x, height=100):
    return Detection(1, "person", .9, (x-20, 200-height, x+20, 200), (x, 200))


@pytest.mark.parametrize("engine_kind", ["behavior", "zones"])
@pytest.mark.parametrize("speed,jitter,expected", [(50, 12, False), (350, 0, True), (0, 25, False)])
def test_sustained_motion_rejects_jitter_but_keeps_fast_travel(tmp_path, monkeypatch, engine_kind, speed, jitter, expected):
    clock = [0.]
    if engine_kind == "behavior":
        engine = SuspicionEngine(now_provider=lambda: clock[0])
        evaluate = lambda tracks: engine.evaluate(tracks, "test", True)
    else:
        path = tmp_path / "zones.json"
        path.write_text(json.dumps({"zones": [], "lines": [], "rules": {"after_hours": {"enabled": False}}}))
        engine = ZoneManager(str(path))
        monkeypatch.setattr("ai.zones.zone_manager.time.monotonic", lambda: clock[0])
        evaluate = engine.check_intrusions
    events = []
    for index in range(100):
        clock[0] = index / 30
        x = 100 + speed * clock[0] + (jitter if index % 2 else -jitter)
        events += evaluate([person(x)])
    assert any(e.event_type in {"rapid_running", "rapid_movement"} for e in events) == expected


def test_trajectory_gap_does_not_create_speed_and_reset_prunes_state():
    tracker = TrajectorySpeed()
    tracker.observe(person(0), 0.)
    assert not tracker.observe(person(500), 3.)["ready"]
    tracker.prune(5.)
    assert not tracker.tracks
    tracker.observe(person(0), 6.)
    tracker.reset()
    assert not tracker.tracks


@pytest.mark.parametrize("engine_kind", ["behavior", "zones"])
@pytest.mark.parametrize("height,confidence", [(40, .9), (100, .45)])
def test_ambiguous_fast_person_does_not_raise_running(tmp_path, monkeypatch, engine_kind, height, confidence):
    clock = [0.]
    if engine_kind == "behavior":
        engine = SuspicionEngine(now_provider=lambda: clock[0])
        evaluate = lambda tracks: engine.evaluate(tracks, "test", True)
    else:
        path = tmp_path / "zones.json"
        path.write_text(json.dumps({"zones": [], "lines": [], "rules": {"after_hours": {"enabled": False}}}))
        engine = ZoneManager(str(path))
        monkeypatch.setattr("ai.zones.zone_manager.time.time", lambda: clock[0])
        evaluate = engine.check_intrusions
    events = []
    for index in range(100):
        clock[0] = index/30
        d = person(100+350*clock[0], height)
        d.confidence = confidence
        events += evaluate([d])
    assert not any(e.event_type in {"rapid_running", "rapid_movement"} for e in events)


def test_quiet_impulse_passes_raw_signal_gate():
    values = np.random.default_rng(3).normal(0, .001, 32000).astype(np.float32)
    values[8000:8800] += .12 * np.exp(-np.arange(800) / 150)
    anomaly = AudioAnomalyDetector().process(values, 16000)
    assert anomaly is not None and anomaly.peak < .65


@pytest.mark.parametrize("kind", ["silence", "noise", "steady"])
def test_relative_audio_gate_rejects_nonimpulsive_background(kind):
    values = np.zeros(32000, np.float32)
    if kind == "noise":
        values = np.random.default_rng(4).normal(0, .02, 32000).astype(np.float32)
    elif kind == "steady":
        values = (.2 * np.sin(np.arange(32000) * 2*np.pi*400/16000)).astype(np.float32)
    assert AudioAnomalyDetector().process(values, 16000) is None


def test_classifier_gain_is_bounded_and_does_not_change_raw_samples(tmp_path):
    classifier = AudioSetClassifier(tmp_path, {})
    captured = []
    classifier._labels = ["Explosion", "Speech"]
    classifier._session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="wave")],
        run=lambda _, data: captured.append(data["wave"]) or [np.array([[.8, .1]], np.float32)])
    values = np.full(16000, .02, np.float32)
    prediction = classifier.classify(values, 16000)
    assert prediction["classification_gain"] == 8.
    assert np.all(values == .02) and np.allclose(captured[0], .16)
    assert prediction["mapped"]["event_type"] == "possible_explosion_like_sound"
    silent = classifier.classify(np.zeros(16000, np.float32), 16000)
    assert silent["classification_gain"] == 1.


@pytest.mark.parametrize("width,expected", [(20, False), (50, True)])
def test_visual_only_fight_requires_nearby_body_boxes(width, expected):
    clock = [0.]
    engine = SuspicionEngine(now_provider=lambda: clock[0])
    engine._pair_visual_motion = lambda *args: 40.
    events = []
    for step in range(20):
        clock[0] = step*.2
        tracks = [Detection(i+1, "person", .9, (x-width/2, 100, x+width/2, 200), (x, 200))
                  for i, x in enumerate((100, 145))]
        events += engine.evaluate(tracks, "test", True, np.zeros((240, 240, 3), np.uint8))
    assert any(e.event_type == "possible_altercation" for e in events) == expected
