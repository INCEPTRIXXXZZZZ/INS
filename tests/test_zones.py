"""
IBVAP Tests — Zone logic, intrusion detection, cooldown, and event persistence.

Tests:
1. Point inside/outside polygon
2. Outside-to-inside transition creates exactly one event
3. Remaining inside does not duplicate events
4. Cooldown prevents rapid refire
5. Cooldown expiry allows new event
6. Event persistence and retrieval
"""

import os
import sys
import time
import uuid
import sqlite3
import tempfile
import json
from datetime import datetime

import pytest

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ai.zones.zone_manager import point_in_polygon, ZoneManager, Zone, IntrusionEvent
from ai.pipeline.detector import Detection


# ─── Test Fixtures ──────────────────────────────────────────────────────

SQUARE_POLYGON = [(100, 100), (500, 100), (500, 400), (100, 400)]


@pytest.fixture
def zone_config_file(tmp_path):
    """Create a temporary zone config file."""
    config = {
        "camera_id": "test_cam",
        "cooldown_seconds": 5,  # Short cooldown for testing
        "zones": [
            {
                "id": "test_zone_1",
                "name": "Test Zone",
                "type": "restricted",
                "points": [[100, 100], [500, 100], [500, 400], [100, 400]],
            }
        ],
    }
    config_path = tmp_path / "zones.json"
    config_path.write_text(json.dumps(config))
    return str(config_path)


@pytest.fixture
def zone_manager(zone_config_file):
    """Create a ZoneManager with test config."""
    return ZoneManager(zone_config_file, camera_id="test_cam")


def make_detection(track_id: int, bottom_center: tuple, class_name: str = "person", confidence: float = 0.9):
    """Helper to create a Detection object."""
    cx, cy = bottom_center
    return Detection(
        track_id=track_id,
        class_name=class_name,
        confidence=confidence,
        bbox=(cx - 25, cy - 50, cx + 25, cy),
        bottom_center=bottom_center,
    )


# ─── Test 1: Point Inside/Outside Polygon ──────────────────────────────

class TestPointInPolygon:
    def test_point_inside(self):
        """Point clearly inside the polygon returns True."""
        assert point_in_polygon((300, 250), SQUARE_POLYGON) is True

    def test_point_outside(self):
        """Point clearly outside the polygon returns False."""
        assert point_in_polygon((50, 50), SQUARE_POLYGON) is False

    def test_point_outside_right(self):
        """Point to the right of polygon returns False."""
        assert point_in_polygon((600, 250), SQUARE_POLYGON) is False

    def test_point_outside_below(self):
        """Point below the polygon returns False."""
        assert point_in_polygon((300, 500), SQUARE_POLYGON) is False

    def test_point_at_corner(self):
        """Point at polygon corner — edge case, implementation-dependent."""
        # Ray casting may or may not include exact vertices
        # Just verify it doesn't crash
        result = point_in_polygon((100, 100), SQUARE_POLYGON)
        assert isinstance(result, bool)

    def test_triangle_polygon(self):
        """Test with a triangular polygon."""
        triangle = [(200, 100), (400, 100), (300, 300)]
        assert point_in_polygon((300, 200), triangle) is True
        assert point_in_polygon((100, 100), triangle) is False


# ─── Test 2: Entry Transition Creates Exactly One Event ─────────────────

class TestEntryTransition:
    def test_outside_to_inside_creates_one_event(self, zone_manager):
        """A person moving from outside to inside creates exactly one event."""
        person_outside = make_detection(track_id=1, bottom_center=(50, 50))
        person_inside = make_detection(track_id=1, bottom_center=(300, 250))

        # First frame: person is outside
        events = zone_manager.check_intrusions([person_outside])
        assert len(events) == 0

        # Second frame: person moves inside
        events = zone_manager.check_intrusions([person_inside])
        assert len(events) == 1
        assert events[0].event_type == "restricted_zone_entry"
        assert events[0].track_id == 1
        assert "entered" in events[0].explanation

    def test_first_seen_inside_creates_event(self, zone_manager):
        """A person first seen inside (no prior outside frame) creates an event."""
        person_inside = make_detection(track_id=2, bottom_center=(300, 250))

        events = zone_manager.check_intrusions([person_inside])
        assert len(events) == 1
        assert events[0].track_id == 2


# ─── Test 3: Remaining Inside Does Not Duplicate Events ─────────────────

class TestNoDuplicates:
    def test_staying_inside_no_duplicate(self, zone_manager):
        """A person remaining inside does not generate additional events."""
        person_inside = make_detection(track_id=3, bottom_center=(300, 250))

        # First check — should generate event
        events1 = zone_manager.check_intrusions([person_inside])
        assert len(events1) == 1

        # Second check — same position, should NOT generate event
        events2 = zone_manager.check_intrusions([person_inside])
        assert len(events2) == 0

        # Third check — still inside, still no event
        person_still_inside = make_detection(track_id=3, bottom_center=(350, 300))
        events3 = zone_manager.check_intrusions([person_still_inside])
        assert len(events3) == 0

    def test_vehicle_inside_no_event(self, zone_manager):
        """Vehicles inside the zone do NOT generate intrusion events (person-only)."""
        vehicle = make_detection(track_id=10, bottom_center=(300, 250), class_name="vehicle")

        events = zone_manager.check_intrusions([vehicle])
        assert len(events) == 0


# ─── Test 4: Cooldown Behavior ──────────────────────────────────────────

class TestCooldown:
    def test_cooldown_prevents_rapid_refire(self, zone_manager):
        """Re-entry within cooldown period does not generate a new event."""
        person_inside = make_detection(track_id=4, bottom_center=(300, 250))
        person_outside = make_detection(track_id=4, bottom_center=(50, 50))

        # Enter zone
        events1 = zone_manager.check_intrusions([person_inside])
        assert len(events1) == 1

        # Leave zone
        events2 = zone_manager.check_intrusions([person_outside])
        assert len(events2) == 0

        # Re-enter immediately (within cooldown)
        events3 = zone_manager.check_intrusions([person_inside])
        assert len(events3) == 0  # Blocked by cooldown

    def test_cooldown_expiry_allows_new_event(self, zone_manager):
        """Re-entry after cooldown period generates a new event."""
        # Override cooldown to 0 seconds for this test
        zone_manager.cooldown_seconds = 0.0

        person_inside = make_detection(track_id=5, bottom_center=(300, 250))
        person_outside = make_detection(track_id=5, bottom_center=(50, 50))

        # Enter zone
        events1 = zone_manager.check_intrusions([person_inside])
        assert len(events1) == 1

        # Leave zone
        zone_manager.check_intrusions([person_outside])

        # Wait for cooldown (already 0)
        time.sleep(0.01)

        # Re-enter — should work now
        events2 = zone_manager.check_intrusions([person_inside])
        assert len(events2) == 1

    def test_multiple_tracks_independent_cooldown(self, zone_manager):
        """Different tracks have independent cooldowns."""
        person_a = make_detection(track_id=6, bottom_center=(300, 250))
        person_b = make_detection(track_id=7, bottom_center=(350, 300))

        # Both enter
        events = zone_manager.check_intrusions([person_a, person_b])
        assert len(events) == 2

        # Both stay — no new events
        events = zone_manager.check_intrusions([person_a, person_b])
        assert len(events) == 0


# ─── Test 5: Event Persistence and Retrieval ────────────────────────────

class TestEventPersistence:
    def test_sync_database_insert_and_retrieve(self, tmp_path):
        """Events are correctly persisted and retrieved from SQLite."""
        from backend.app.database import SyncDatabase

        db_path = str(tmp_path / "test_events.db")
        db = SyncDatabase(db_path)
        db.init()

        # Insert an event
        event_dict = {
            "event_id": str(uuid.uuid4()),
            "event_type": "restricted_zone_entry",
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
            "camera_id": "test_cam",
            "track_id": 7,
            "object_type": "person",
            "confidence": 0.85,
            "zone_id": "test_zone_1",
            "severity": "high",
            "explanation": "Person track 7 entered Test Zone",
        }
        db.insert_event(event_dict)

        # Retrieve directly from SQLite
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM events WHERE event_id = ?", (event_dict["event_id"],)
        ).fetchone()

        assert row is not None
        assert row["event_type"] == "restricted_zone_entry"
        assert row["track_id"] == 7
        assert row["severity"] == "high"
        assert row["explanation"] == "Person track 7 entered Test Zone"

        conn.close()
        db.close()

    def test_event_schema_fields(self):
        """IntrusionEvent has all required fields."""
        event = IntrusionEvent(
            event_id="test-123",
            event_type="restricted_zone_entry",
            timestamp_utc="2026-01-01T00:00:00+00:00",
            camera_id="cam_01",
            track_id=5,
            object_type="person",
            confidence=0.9,
            zone_id="zone_1",
            severity="high",
            explanation="Test event",
        )
        assert event.event_id == "test-123"
        assert event.event_type == "restricted_zone_entry"
        assert event.track_id == 5
        assert event.severity == "high"


# ─── Test 6: Zone Manager Config Loading ────────────────────────────────

class TestZoneConfig:
    def test_loads_zones_from_config(self, zone_manager):
        """ZoneManager correctly loads zones from JSON config."""
        assert len(zone_manager.zones) == 1
        assert zone_manager.zones[0].id == "test_zone_1"
        assert zone_manager.zones[0].name == "Test Zone"
        assert len(zone_manager.zones[0].points) == 4

    def test_cooldown_from_config(self, zone_manager):
        """Cooldown is read from config."""
        assert zone_manager.cooldown_seconds == 5.0

    def test_reset_clears_state(self, zone_manager):
        """Reset clears all tracking state."""
        person = make_detection(track_id=99, bottom_center=(300, 250))
        zone_manager.check_intrusions([person])

        zone_manager.reset()
        assert len(zone_manager._inside_state) == 0
        assert len(zone_manager._cooldown_tracker) == 0


class TestPhaseTwoRules:
    def test_loitering_fires_once_after_threshold(self, zone_manager):
        """Loitering is a one-time event while a track stays in a zone."""
        zone_manager.cooldown_seconds = 0
        zone_manager.loiter_seconds = 0
        person = make_detection(track_id=200, bottom_center=(300, 250))
        zone_manager.check_intrusions([person])
        events = zone_manager.check_intrusions([person])
        assert [event.event_type for event in events] == ["loitering"]
        assert zone_manager.check_intrusions([person]) == []

    def test_virtual_line_crossing(self, zone_config_file):
        """Crossing a configured line emits a single explainable event."""
        config = json.loads(open(zone_config_file).read())
        config["lines"] = [{"id": "line_1", "name": "Test Line", "start": [100, 200], "end": [500, 200]}]
        open(zone_config_file, "w").write(json.dumps(config))
        manager = ZoneManager(zone_config_file)
        manager.cooldown_seconds = 0
        manager.check_intrusions([make_detection(201, (150, 150))])
        events = manager.check_intrusions([make_detection(201, (150, 250))])
        assert any(event.event_type == "line_crossing" for event in events)

    def test_wrong_direction_rule(self, zone_config_file):
        config = json.loads(open(zone_config_file).read())
        config["rules"] = {
            "wrong_direction": {
                "enabled": True,
                "vector": [1, 0],
                "cosine_threshold": -0.5,
                "min_observations": 3,
                "min_duration_seconds": 0,
            }
        }
        open(zone_config_file, "w").write(json.dumps(config))
        manager = ZoneManager(zone_config_file); manager.cooldown_seconds = 0
        manager.check_intrusions([make_detection(202, (300, 250))])
        time.sleep(0.03)
        assert not any(event.event_type == "wrong_direction" for event in manager.check_intrusions([make_detection(202, (270, 250))]))
        time.sleep(0.03)
        assert not any(event.event_type == "wrong_direction" for event in manager.check_intrusions([make_detection(202, (240, 250))]))
        time.sleep(0.03)
        events = manager.check_intrusions([make_detection(202, (210, 250))])
        assert any(event.event_type == "wrong_direction" for event in events)

    def test_wrong_direction_ignores_one_bad_frame(self, zone_config_file):
        config = json.loads(open(zone_config_file).read())
        config["rules"] = {
            "wrong_direction": {
                "enabled": True,
                "vector": [1, 0],
                "cosine_threshold": -0.5,
                "min_observations": 3,
                "min_duration_seconds": 0,
            }
        }
        open(zone_config_file, "w").write(json.dumps(config))
        manager = ZoneManager(zone_config_file); manager.cooldown_seconds = 0
        manager.check_intrusions([make_detection(204, (300, 250))])
        time.sleep(0.03)
        events = manager.check_intrusions([make_detection(204, (270, 250))])
        assert not any(event.event_type == "wrong_direction" for event in events)
        time.sleep(0.03)
        events = manager.check_intrusions([make_detection(204, (300, 250))])
        assert not any(event.event_type == "wrong_direction" for event in events)

    def test_after_hours_rule(self, zone_config_file):
        config = json.loads(open(zone_config_file).read())
        config["rules"] = {"after_hours": {"enabled": True, "start": "00:00", "end": "23:59"}}
        open(zone_config_file, "w").write(json.dumps(config))
        manager = ZoneManager(zone_config_file, now_provider=lambda: datetime(2026, 1, 1, 12, 0)); manager.cooldown_seconds = 0
        events = manager.check_intrusions([make_detection(203, (300, 250))])
        assert any(event.event_type == "after_hours_movement" for event in events)

    def test_after_hours_normal_hours_no_event(self, zone_config_file):
        config = json.loads(open(zone_config_file).read())
        config["rules"] = {"after_hours": {"enabled": True, "start": "22:00", "end": "05:00"}}
        open(zone_config_file, "w").write(json.dumps(config))
        manager = ZoneManager(zone_config_file, now_provider=lambda: datetime(2026, 1, 1, 14, 0)); manager.cooldown_seconds = 0
        events = manager.check_intrusions([make_detection(205, (300, 250))])
        assert not any(event.event_type == "after_hours_movement" for event in events)

    def test_group_loitering_forms_event(self, zone_config_file):
        config = json.loads(open(zone_config_file).read())
        config["rules"] = {
            "group_loitering": {
                "enabled": True,
                "min_people": 3,
                "proximity_px": 90,
                "duration_seconds": 0,
            }
        }
        open(zone_config_file, "w").write(json.dumps(config))
        manager = ZoneManager(zone_config_file); manager.cooldown_seconds = 0
        people = [
            make_detection(210, (250, 250)),
            make_detection(211, (290, 250)),
            make_detection(212, (330, 250)),
        ]
        events = manager.check_intrusions(people)
        assert any(event.event_type == "group_loitering" for event in events)

    def test_group_loitering_dispersal_clears_state(self, zone_config_file):
        config = json.loads(open(zone_config_file).read())
        config["rules"] = {
            "group_loitering": {
                "enabled": True,
                "min_people": 3,
                "proximity_px": 90,
                "duration_seconds": 0,
            }
        }
        open(zone_config_file, "w").write(json.dumps(config))
        manager = ZoneManager(zone_config_file); manager.cooldown_seconds = 0
        grouped = [
            make_detection(220, (250, 250)),
            make_detection(221, (290, 250)),
            make_detection(222, (330, 250)),
        ]
        assert any(event.event_type == "group_loitering" for event in manager.check_intrusions(grouped))
        dispersed = [
            make_detection(220, (150, 150)),
            make_detection(221, (320, 250)),
            make_detection(222, (480, 380)),
        ]
        assert not any(event.event_type == "group_loitering" for event in manager.check_intrusions(dispersed))
        assert manager._group_started == {}


class TestBehaviourCues:
    def test_horizontal_person_is_possible_fall_after_persistence(self):
        from ai.behavior import SuspicionEngine
        engine = SuspicionEngine({"fall_aspect_ratio": 1, "fall_seconds": 0, "cooldown_seconds": 0})
        person = make_detection(301, (300, 250))
        # Make the box wide enough to satisfy the explicitly configured cue.
        person.bbox = (100, 200, 320, 250)
        events = engine.evaluate([person], "test_cam", True)
        assert any(event.event_type == "possible_fall" for event in events)

    def test_close_people_moving_in_parallel_do_not_raise_altercation(self):
        from ai.behavior import SuspicionEngine
        engine = SuspicionEngine({"fight_distance_px": 100, "fight_speed_px_s": 1, "cooldown_seconds": 0})
        left, right = make_detection(302, (200, 250)), make_detection(303, (240, 250))
        engine.evaluate([left, right], "test_cam", True)
        time.sleep(0.03)  # Production motion sampling deliberately ignores sub-20 ms jitter.
        left.bottom_center, right.bottom_center = (220,250), (260,250)
        events = engine.evaluate([left, right], "test_cam", True)
        assert not any(event.event_type == "possible_altercation" for event in events)
