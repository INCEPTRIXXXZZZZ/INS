"""Temporal altercation triage tests using deterministic tracked motion."""

import numpy as np

from ai.behavior import SuspicionEngine
from ai.pipeline.detector import Detection


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


def person(track_id, point):
    x, y = point
    return Detection(track_id, "person", 0.9, (x - 15, y - 60, x + 15, y), point)


def fighting_config():
    return {
        "cooldown_seconds": 60,
        "fighting": {
            "candidate_distance_px": 100,
            "visual_max_distance_body_heights": 0.75,
            "minimum_visual_person_height_px": 0,  # isolate temporal cues with tiny synthetic boxes
            "motion_threshold_px_s": 10,
            "relative_motion_threshold_px_s": 10,
            "distance_change_threshold_px_s": 5,
            "minimum_interaction_seconds": 0.3,
            "confirmation_frames": 4,
            "minimum_high_motion_observations": 3,
            "minimum_relative_motion_observations": 3,
            "minimum_distance_reversals": 1,
        },
    }


def test_close_stationary_people_do_not_raise_altercation():
    clock = Clock()
    engine = SuspicionEngine(fighting_config(), now_provider=clock)
    for _ in range(8):
        assert not engine.evaluate([person(1, (200, 250)), person(2, (240, 250))], "cam", True)
        clock.value += 0.1


def test_people_running_in_parallel_do_not_raise_altercation():
    clock = Clock()
    engine = SuspicionEngine(fighting_config(), now_provider=clock)
    for offset in range(0, 100, 20):
        assert not engine.evaluate([person(1, (200 + offset, 250)), person(2, (240 + offset, 250))], "cam", True)
        clock.value += 0.1


def test_people_walking_close_do_not_raise_altercation_from_visual_motion(monkeypatch):
    """Moving-background frame differences must not turn a normal pair into a fight."""
    clock = Clock()
    config = fighting_config()
    config["fighting"].update({
        "minimum_visual_motion_observations": 2,
        "visual_max_translation_body_heights_per_second": 0.25,
    })
    engine = SuspicionEngine(config, now_provider=clock)
    monkeypatch.setattr(engine, "_pair_visual_motion", lambda *args: 8.0)
    frame = np.zeros((400, 500, 3), dtype=np.uint8)
    events = []
    for offset in range(0, 80, 10):
        events.extend(engine.evaluate(
            [person(1, (180 + offset, 250)), person(2, (220 + offset, 250))],
            "cam", True, frame=frame,
        ))
        clock.value += 0.1
    assert not any(event.event_type == "possible_altercation" for event in events)


def test_sustained_reciprocal_motion_raises_one_review_required_alert():
    clock = Clock()
    engine = SuspicionEngine(fighting_config(), now_provider=clock)
    events = []
    for left, right in [((200, 250), (240, 250)), ((210, 250), (240, 250)), ((195, 250), (245, 250)), ((210, 250), (240, 250)), ((195, 250), (245, 250))]:
        events.extend(engine.evaluate([person(1, left), person(2, right)], "cam", True))
        clock.value += 0.1
    altercations = [event for event in events if event.event_type == "possible_altercation"]
    assert len(altercations) == 1
    assert altercations[0].metadata["track_ids"] == [1, 2]
    assert altercations[0].metadata["human_verification_required"] is True


def test_sustained_body_motion_can_confirm_fight_when_box_centres_are_stable(monkeypatch):
    clock = Clock()
    config = fighting_config()
    config["fighting"].update({
        "visual_motion_interval_seconds": 0.05,
        "minimum_interaction_seconds": 0.3,
        "minimum_visual_motion_observations": 3,
    })
    engine = SuspicionEngine(config, now_provider=clock)
    # Frame-difference extraction is covered here as the independent visual
    # signal; a deterministic score avoids fixture-specific video codecs.
    monkeypatch.setattr(engine, "_pair_visual_motion", lambda *args: 5.0)
    events = []
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    for _ in range(5):
        # Bodies are close enough for interaction, not separated pedestrians.
        events.extend(engine.evaluate([person(1, (200, 250)), person(2, (235, 250))], "cam", True, frame=frame))
        clock.value += 0.1
    assert len([event for event in events if event.event_type == "possible_altercation"]) == 1
