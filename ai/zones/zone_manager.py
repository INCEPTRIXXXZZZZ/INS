"""Configurable spatial and temporal event rules for tracked objects."""

import json
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Set, Tuple

import cv2
import numpy as np

from ai.pipeline.detector import Detection
from ai.trajectory import TrajectorySpeed


@dataclass
class Zone:
    id: str
    name: str
    zone_type: str
    points: List[Tuple[int, int]]

    @property
    def np_points(self) -> np.ndarray:
        return np.array(self.points, dtype=np.int32)


@dataclass
class Line:
    id: str
    name: str
    start: Tuple[int, int]
    end: Tuple[int, int]
    direction: str = "any"


@dataclass
class IntrusionEvent:
    event_id: str
    event_type: str
    timestamp_utc: str
    camera_id: str
    track_id: int
    object_type: str
    confidence: float
    zone_id: str
    severity: str
    explanation: str
    status: str = "unreviewed"
    evidence_path: str | None = None
    score: int = 0


def point_in_polygon(point: Tuple[int, int], polygon: List[Tuple[int, int]]) -> bool:
    """Return true for a point inside a simple polygon (ray-casting)."""
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _side_of_line(point: Tuple[int, int], line: Line) -> float:
    (x1, y1), (x2, y2) = line.start, line.end
    x, y = point
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


class ZoneManager:
    """Evaluates zone entry, loitering, line crossing and rapid-movement rules."""

    def __init__(
        self,
        config_path: str,
        camera_id: str = "demo_cam_01",
        now_provider: Callable[[], datetime] | None = None,
    ):
        self.camera_id = camera_id
        self._now_provider = now_provider or datetime.now
        self.zones: List[Zone] = []
        self.lines: List[Line] = []
        self.cooldown_seconds = 30.0
        self.loitering_enabled = True
        self.loiter_seconds = 15.0
        self.loitering_cooldown_seconds = None
        self.loitering_severity = "warning"
        self.loitering_score = 45
        self.loitering_event_type = "loitering"
        self.rapid_motion_px_per_sec = 300.0
        self.rapid_motion_min_seconds = 1.0
        self.rapid_motion_body_heights_per_second = 1.5
        self.rapid_motion_min_confidence = .6
        self.rapid_motion_min_height = 60
        self.rapid_motion_enabled = True
        self.rapid_motion_cooldown_seconds = None
        self.rapid_motion_severity = "warning"
        self.rapid_motion_score = 35
        self.rapid_motion_event_type = "rapid_movement"
        self.wrong_direction_vector = None
        self.wrong_direction_cosine = -0.5
        self.wrong_direction_enabled = False
        self.wrong_direction_min_observations = 3
        self.wrong_direction_min_seconds = 0.5
        self.wrong_direction_cooldown_seconds = None
        self.wrong_direction_severity = "warning"
        self.wrong_direction_score = 50
        self.wrong_direction_event_type = "wrong_direction"
        self.after_hours_enabled = False
        self.after_hours_start = "22:00"
        self.after_hours_end = "06:00"
        self.after_hours_classes = {"person"}
        self.after_hours_cooldown_seconds = None
        self.after_hours_severity = "warning"
        self.after_hours_score = 40
        self.after_hours_event_type = "after_hours_movement"
        self.group_loitering_enabled = False
        self.group_loitering_min_people = 3
        self.group_loitering_proximity_px = 120.0
        self.group_loitering_seconds = 15.0
        self.group_loitering_zone_types = {"restricted"}
        self.group_loitering_cooldown_seconds = None
        self.group_loitering_severity = "warning"
        self.group_loitering_score = 55
        self.group_loitering_event_type = "group_loitering"
        self.stopped_vehicle_enabled = False
        self.stopped_vehicle_seconds = 15.0
        self.stopped_vehicle_speed = 8.0
        self.stopped_vehicle_zone_types = {"road", "loading", "no_stopping"}
        self.stopped_vehicle_cooldown_seconds = None
        self.crowd_surge_enabled = False
        self.crowd_surge_scene_wide = False
        self._surge_motion = {}
        self.crowd_diagnostics = {}
        self.crowd_surge_min_people = 4
        self.crowd_surge_proximity_px = 150.0
        self.crowd_surge_speed = 150.0
        self.crowd_surge_coherence = 0.55
        self.crowd_surge_seconds = 0.8
        self.crowd_surge_zone_types = {"restricted", "public", "concourse"}
        self.crowd_surge_cooldown_seconds = None
        self.repeat_visit_enabled = False
        self.repeat_visit_count = 3
        self.repeat_visit_window_seconds = 120.0
        self.repeat_visit_cooldown_seconds = None
        self.tailgating_enabled = False
        self.tailgating_window_seconds = 2.0
        self.tailgating_min_people = 2
        self.tailgating_cooldown_seconds = None
        self.climbing_enabled = False
        self.climbing_vertical_speed = 160.0
        self.climbing_vertical_dominance = 1.4
        self.climbing_height_change = 0.15
        self.climbing_cooldown_seconds = None
        self.route_deviation_enabled = False
        self.route_deviation_seconds = 2.0
        self.route_deviation_classes = {"person", "vehicle"}
        self.route_zone_types = {"route_corridor"}
        self.route_deviation_cooldown_seconds = None
        self.animal_movement_enabled = True
        self.animal_zone_types = {"restricted", "wildlife", "perimeter"}
        self.animal_movement_cooldown_seconds = None
        self._inside_state: Dict[Tuple[str, int], bool] = {}
        self._entered_at: Dict[Tuple[str, int], float] = {}
        self._loiter_fired: Set[Tuple[str, int]] = set()
        self._cooldown_tracker: Dict[Tuple[str, int, str], float] = {}
        self._last_position: Dict[int, Tuple[Tuple[int, int], float]] = {}
        self._rapid_started: Dict[int, float] = {}
        self._rapid_motion = TrajectorySpeed()
        self._wrong_direction_started: Dict[int, float] = {}
        self._wrong_direction_observations: Dict[int, int] = {}
        self._group_started: Dict[Tuple[str, Tuple[int, ...]], float] = {}
        self._group_fired: Set[Tuple[str, Tuple[int, ...]]] = set()
        self._last_line_side: Dict[Tuple[str, int], float] = {}
        self._line_counts: Dict[str, Dict[str, int]] = {}
        self._last_vehicle_position: Dict[int, Tuple[Tuple[int, int], float]] = {}
        self._vehicle_stopped_at: Dict[Tuple[str, int], float] = {}
        self._vehicle_stop_fired: Set[Tuple[str, int]] = set()
        self._crowd_surge_started: Dict[str, float] = {}
        self._crowd_surge_fired: Set[str] = set()
        self._visit_history: Dict[Tuple[str, int], deque[float]] = {}
        self._line_crossing_history: Dict[Tuple[str, str], deque[Tuple[float, int]]] = {}
        self._last_bbox_height: Dict[int, float] = {}
        self._route_seen_inside: Set[int] = set()
        self._route_outside_at: Dict[int, float] = {}
        self._route_fired: Set[int] = set()
        self._animal_observations: Dict[int, int] = {}
        self._animal_last_seen: Dict[int, float] = {}
        self._active_alerts: Set[str] = set()
        self._line_points = {}
        self._track_seen = {}
        self._load_config(config_path)

    def _line_transition(self, line, det):
        """Cross the drawn segment, preserving the last side through its deadband."""
        key = (line.id, det.track_id)
        side = _side_of_line(det.bottom_center, line)
        length = math.dist(line.start, line.end)
        prior = self._last_line_side.get(key)
        point = self._line_points.get(key)
        if length == 0 or abs(side) <= length * 2.0:
            return side, False, False
        self._last_line_side[key] = side
        self._line_points[key] = det.bottom_center
        crossed = prior is not None and point is not None and (side > 0) != (prior > 0)
        if crossed:
            t = prior / (prior - side)
            crossing = (point[0] + t * (det.bottom_center[0] - point[0]), point[1] + t * (det.bottom_center[1] - point[1]))
            projection = ((crossing[0] - line.start[0]) * (line.end[0] - line.start[0])
                          + (crossing[1] - line.start[1]) * (line.end[1] - line.start[1])) / (length * length)
            crossed = 0 <= projection <= 1
        allowed = line.direction == "any" or (line.direction == "positive" and side > 0) or (line.direction == "negative" and side < 0)
        return side, crossed, allowed

    def _prune_tracks(self, now):
        stale = {track for track, seen in self._track_seen.items() if now - seen > 30}
        if not stale:
            return
        for mapping in (self._track_seen, self._last_position, self._rapid_started, self._wrong_direction_started,
                        self._wrong_direction_observations, self._last_vehicle_position, self._last_bbox_height,
                        self._route_outside_at, self._animal_last_seen, self._animal_observations):
            for track in stale:
                mapping.pop(track, None)
        for mapping in (self._inside_state, self._entered_at, self._last_line_side, self._line_points,
                        self._vehicle_stopped_at, self._visit_history):
            for key in list(mapping):
                if key[1] in stale:
                    mapping.pop(key, None)
        for values in (self._loiter_fired, self._vehicle_stop_fired):
            values.difference_update(key for key in list(values) if key[1] in stale)
        self._route_seen_inside.difference_update(stale)
        self._route_fired.difference_update(stale)
        self._cooldown_tracker = {key: at for key, at in self._cooldown_tracker.items() if key[1] not in stale}

    def _load_config(self, config_path: str) -> None:
        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)
        # The camera registry owns identity; legacy configs may still include one.
        if not self.camera_id:
            self.camera_id = config.get("camera_id", "demo_cam_01")
        self.cooldown_seconds = float(config.get("cooldown_seconds", 30))
        rules = config.get("rules", {})
        loiter_rule = self._rule_config(rules, "loitering")
        self.loitering_enabled = bool(loiter_rule.get("enabled", True))
        self.loiter_seconds = float(loiter_rule.get("seconds", rules.get("loiter_seconds", 15)))
        self.loitering_cooldown_seconds = self._optional_float(loiter_rule.get("cooldown_seconds"))
        self.loitering_severity = loiter_rule.get("severity", "warning")
        self.loitering_score = int(loiter_rule.get("score", 45))
        self.loitering_event_type = loiter_rule.get("event_type", "loitering")

        rapid_rule = self._rule_config(rules, "rapid_movement")
        self.rapid_motion_enabled = bool(rapid_rule.get("enabled", True))
        self.rapid_motion_px_per_sec = float(rapid_rule.get("threshold_px_per_sec", rules.get("rapid_motion_px_per_sec", 300)))
        self.rapid_motion_min_seconds = float(rapid_rule.get("min_duration_seconds", rules.get("rapid_motion_min_seconds", 1)))
        self.rapid_motion_body_heights_per_second = float(rapid_rule.get("body_heights_per_second", 1.5))
        self.rapid_motion_min_confidence = float(rapid_rule.get("minimum_confidence", .6))
        self.rapid_motion_min_height = float(rapid_rule.get("minimum_person_height_px", 60))
        self.rapid_motion_cooldown_seconds = self._optional_float(rapid_rule.get("cooldown_seconds"))
        self.rapid_motion_severity = rapid_rule.get("severity", "warning")
        self.rapid_motion_score = int(rapid_rule.get("score", 35))
        self.rapid_motion_event_type = rapid_rule.get("event_type", "rapid_movement")

        direction_rule = self._rule_config(rules, "wrong_direction")
        direction = direction_rule.get("vector", rules.get("wrong_direction_vector"))
        self.wrong_direction_vector = tuple(direction) if isinstance(direction, list) and len(direction) == 2 else None
        self.wrong_direction_enabled = bool(direction_rule.get("enabled", self.wrong_direction_vector is not None))
        self.wrong_direction_cosine = float(direction_rule.get("cosine_threshold", rules.get("wrong_direction_cosine", -0.5)))
        self.wrong_direction_min_observations = int(direction_rule.get("min_observations", 3))
        self.wrong_direction_min_seconds = float(direction_rule.get("min_duration_seconds", 0.5))
        self.wrong_direction_cooldown_seconds = self._optional_float(direction_rule.get("cooldown_seconds"))
        self.wrong_direction_severity = direction_rule.get("severity", "warning")
        self.wrong_direction_score = int(direction_rule.get("score", 50))
        self.wrong_direction_event_type = direction_rule.get("event_type", "wrong_direction")

        after_hours = rules.get("after_hours", {})
        self.after_hours_enabled = bool(after_hours.get("enabled", False))
        self.after_hours_start = after_hours.get("start", "22:00")
        self.after_hours_end = after_hours.get("end", "06:00")
        self.after_hours_classes = set(after_hours.get("object_classes", ["person"]))
        self.after_hours_cooldown_seconds = self._optional_float(after_hours.get("cooldown_seconds"))
        self.after_hours_severity = after_hours.get("severity", "warning")
        self.after_hours_score = int(after_hours.get("score", 40))
        self.after_hours_event_type = after_hours.get("event_type", "after_hours_movement")

        group_rule = self._rule_config(rules, "group_loitering")
        self.group_loitering_enabled = bool(group_rule.get("enabled", False))
        self.group_loitering_min_people = int(group_rule.get("min_people", 3))
        self.group_loitering_proximity_px = float(group_rule.get("proximity_px", 120))
        self.group_loitering_seconds = float(group_rule.get("duration_seconds", 15))
        self.group_loitering_zone_types = set(group_rule.get("zone_types", ["restricted"]))
        self.group_loitering_cooldown_seconds = self._optional_float(group_rule.get("cooldown_seconds"))
        self.group_loitering_severity = group_rule.get("severity", "warning")
        self.group_loitering_score = int(group_rule.get("score", 55))
        self.group_loitering_event_type = group_rule.get("event_type", "group_loitering")

        stopped_rule = self._rule_config(rules, "stopped_vehicle")
        self.stopped_vehicle_enabled = bool(stopped_rule.get("enabled", False))
        self.stopped_vehicle_seconds = float(stopped_rule.get("duration_seconds", 15))
        self.stopped_vehicle_speed = float(stopped_rule.get("stationary_speed_px_s", 8))
        self.stopped_vehicle_zone_types = set(stopped_rule.get("zone_types", ["road", "loading", "no_stopping"]))
        self.stopped_vehicle_cooldown_seconds = self._optional_float(stopped_rule.get("cooldown_seconds"))

        surge_rule = self._rule_config(rules, "crowd_surge")
        self.crowd_surge_enabled = bool(surge_rule.get("enabled", False))
        self.crowd_surge_scene_wide = surge_rule.get("scope") == "scene"
        self.crowd_surge_min_people = max(3, int(surge_rule.get("min_people", 4)))
        self.crowd_surge_proximity_px = float(surge_rule.get("proximity_px", 150))
        self.crowd_surge_speed = float(surge_rule.get("mean_speed_px_s", 150))
        self.crowd_surge_coherence = float(surge_rule.get("direction_coherence", 0.55))
        self.crowd_surge_seconds = float(surge_rule.get("duration_seconds", 0.8))
        self.crowd_surge_zone_types = set(surge_rule.get("zone_types", ["restricted", "public", "concourse"]))
        self.crowd_surge_cooldown_seconds = self._optional_float(surge_rule.get("cooldown_seconds"))

        repeat_rule = self._rule_config(rules, "repeat_visit")
        self.repeat_visit_enabled = bool(repeat_rule.get("enabled", False))
        self.repeat_visit_count = max(2, int(repeat_rule.get("visit_count", 3)))
        self.repeat_visit_window_seconds = float(repeat_rule.get("window_seconds", 120))
        self.repeat_visit_cooldown_seconds = self._optional_float(repeat_rule.get("cooldown_seconds"))

        tailgating_rule = self._rule_config(rules, "tailgating")
        self.tailgating_enabled = bool(tailgating_rule.get("enabled", False))
        self.tailgating_window_seconds = float(tailgating_rule.get("window_seconds", 2))
        self.tailgating_min_people = max(2, int(tailgating_rule.get("min_people", 2)))
        self.tailgating_cooldown_seconds = self._optional_float(tailgating_rule.get("cooldown_seconds"))

        climbing_rule = self._rule_config(rules, "climbing")
        self.climbing_enabled = bool(climbing_rule.get("enabled", False))
        self.climbing_vertical_speed = float(climbing_rule.get("vertical_speed_px_s", 160))
        self.climbing_vertical_dominance = float(climbing_rule.get("vertical_dominance", 1.4))
        self.climbing_height_change = float(climbing_rule.get("bbox_height_change_ratio", 0.15))
        self.climbing_cooldown_seconds = self._optional_float(climbing_rule.get("cooldown_seconds"))

        route_rule = self._rule_config(rules, "route_deviation")
        self.route_deviation_enabled = bool(route_rule.get("enabled", False))
        self.route_deviation_seconds = float(route_rule.get("duration_seconds", 2))
        self.route_deviation_classes = set(route_rule.get("object_classes", ["person", "vehicle"]))
        self.route_zone_types = set(route_rule.get("zone_types", ["route_corridor"]))
        self.route_deviation_cooldown_seconds = self._optional_float(route_rule.get("cooldown_seconds"))

        animal_rule = self._rule_config(rules, "animal_movement")
        self.animal_movement_enabled = bool(animal_rule.get("enabled", True))
        self.animal_zone_types = set(animal_rule.get("zone_types", ["restricted", "wildlife", "perimeter"]))
        self.animal_movement_cooldown_seconds = self._optional_float(animal_rule.get("cooldown_seconds"))

        self.zones = [Zone(z["id"], z["name"], z.get("type", "restricted"), [tuple(p) for p in z["points"]]) for z in config.get("zones", [])]
        self.lines = [Line(l["id"], l["name"], tuple(l["start"]), tuple(l["end"]), l.get("direction", "any")) for l in config.get("lines", [])]
        self._line_counts = {line.id: {"entries": 0, "exits": 0, "total": 0,
                                      "person_entries": 0, "person_exits": 0,
                                      "vehicle_entries": 0, "vehicle_exits": 0} for line in self.lines}
        print(f"[ZoneManager] Loaded {len(self.zones)} zone(s), {len(self.lines)} line(s)")

    @staticmethod
    def _rule_config(rules: Dict[str, Any], name: str) -> Dict[str, Any]:
        value = rules.get(name, {})
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        return None if value is None else float(value)

    def _can_fire(self, rule_id: str, track_id: int, event_type: str, now: float, cooldown_seconds: float | None = None) -> bool:
        key = (rule_id, track_id, event_type)
        last = self._cooldown_tracker.get(key, float("-inf"))
        cooldown = self.cooldown_seconds if cooldown_seconds is None else cooldown_seconds
        if now - last < cooldown:
            return False
        self._cooldown_tracker[key] = now
        return True

    def _event(self, event_type: str, det: Detection, rule_id: str, severity: str, score: int, explanation: str) -> IntrusionEvent:
        return IntrusionEvent(str(uuid.uuid4()), event_type, datetime.now(timezone.utc).isoformat(), self.camera_id, det.track_id, det.class_name, round(det.confidence, 3), rule_id, severity, explanation, score=score)

    def _is_after_hours(self) -> bool:
        if not self.after_hours_enabled: return False
        now = self._now_provider().time(); start = datetime.strptime(self.after_hours_start, "%H:%M").time(); end = datetime.strptime(self.after_hours_end, "%H:%M").time()
        return start <= now <= end if start <= end else now >= start or now <= end

    def _evaluate_wrong_direction(self, det: Detection, dx: int, dy: int, now: float) -> IntrusionEvent | None:
        if not self.wrong_direction_enabled or not self.wrong_direction_vector or math.hypot(dx, dy) <= 5:
            self._wrong_direction_started.pop(det.track_id, None)
            self._wrong_direction_observations.pop(det.track_id, None)
            return None
        vx, vy = self.wrong_direction_vector
        denom = math.hypot(dx, dy) * math.hypot(vx, vy)
        cosine = (dx * vx + dy * vy) / denom if denom else 1
        if cosine > self.wrong_direction_cosine:
            self._wrong_direction_started.pop(det.track_id, None)
            self._wrong_direction_observations.pop(det.track_id, None)
            return None
        self._wrong_direction_started.setdefault(det.track_id, now)
        self._wrong_direction_observations[det.track_id] = self._wrong_direction_observations.get(det.track_id, 0) + 1
        persistent = (
            self._wrong_direction_observations[det.track_id] >= self.wrong_direction_min_observations
            and now - self._wrong_direction_started[det.track_id] >= self.wrong_direction_min_seconds
        )
        if persistent and self._can_fire("direction", det.track_id, self.wrong_direction_event_type, now, self.wrong_direction_cooldown_seconds):
            return self._event(self.wrong_direction_event_type, det, "direction", self.wrong_direction_severity, self.wrong_direction_score, f"Person track {det.track_id} persistently moved against configured direction")
        return None

    def _group_components(self, people: List[Detection]) -> List[List[Detection]]:
        remaining = set(range(len(people)))
        components: List[List[Detection]] = []
        while remaining:
            seed = remaining.pop()
            queue = [seed]
            component = [seed]
            while queue:
                current = queue.pop()
                cx, cy = people[current].bottom_center
                nearby = []
                for idx in remaining:
                    px, py = people[idx].bottom_center
                    if math.hypot(px - cx, py - cy) <= self.group_loitering_proximity_px:
                        nearby.append(idx)
                for idx in nearby:
                    remaining.remove(idx)
                    queue.append(idx)
                    component.append(idx)
            components.append([people[idx] for idx in component])
        return components

    def _evaluate_group_loitering(self, zone_people: Dict[str, List[Detection]], zones_by_id: Dict[str, Zone], now: float) -> List[IntrusionEvent]:
        if not self.group_loitering_enabled:
            self._group_started.clear()
            self._group_fired.clear()
            return []
        events: List[IntrusionEvent] = []
        active_groups: Set[Tuple[str, Tuple[int, ...]]] = set()
        for zone_id, people in zone_people.items():
            zone = zones_by_id[zone_id]
            if zone.zone_type not in self.group_loitering_zone_types:
                continue
            for component in self._group_components(people):
                if len(component) < self.group_loitering_min_people:
                    continue
                track_ids = tuple(sorted(det.track_id for det in component))
                group_key = (zone_id, track_ids)
                active_groups.add(group_key)
                self._group_started.setdefault(group_key, now)
                if group_key in self._group_fired:
                    continue
                if now - self._group_started[group_key] < self.group_loitering_seconds:
                    continue
                representative = min(component, key=lambda det: det.track_id)
                cooldown_track_id = representative.track_id
                if self._can_fire(zone_id, cooldown_track_id, self.group_loitering_event_type, now, self.group_loitering_cooldown_seconds):
                    event = self._event(
                        self.group_loitering_event_type,
                        representative,
                        zone_id,
                        self.group_loitering_severity,
                        self.group_loitering_score,
                        f"{len(component)} person tracks stayed close together inside {zone.name}",
                    )
                    self._group_fired.add(group_key)
                    events.append(event)
        for group_key in list(self._group_started):
            if group_key not in active_groups:
                self._group_started.pop(group_key, None)
                self._group_fired.discard(group_key)
        return events

    def _evaluate_stopped_vehicle(self, det: Detection, now: float) -> List[IntrusionEvent]:
        if not self.stopped_vehicle_enabled:
            return []
        events: List[IntrusionEvent] = []
        matching = [
            zone for zone in self.zones
            if zone.zone_type in self.stopped_vehicle_zone_types and point_in_polygon(det.bottom_center, zone.points)
        ]
        previous = self._last_vehicle_position.get(det.track_id)
        self._last_vehicle_position[det.track_id] = (det.bottom_center, now)
        active_keys = {(zone.id, det.track_id) for zone in matching}
        for key in list(self._vehicle_stopped_at):
            if key[1] == det.track_id and key not in active_keys:
                self._vehicle_stopped_at.pop(key, None)
                self._vehicle_stop_fired.discard(key)
        if previous is None or now - previous[1] <= 0.01:
            return events
        speed = math.dist(previous[0], det.bottom_center) / (now - previous[1])
        for zone in matching:
            key = (zone.id, det.track_id)
            if speed > self.stopped_vehicle_speed:
                self._vehicle_stopped_at.pop(key, None)
                self._vehicle_stop_fired.discard(key)
                continue
            self._vehicle_stopped_at.setdefault(key, now)
            duration = now - self._vehicle_stopped_at[key]
            if duration < self.stopped_vehicle_seconds or key in self._vehicle_stop_fired:
                continue
            if self._can_fire(zone.id, det.track_id, "stopped_vehicle", now, self.stopped_vehicle_cooldown_seconds):
                event = self._event(
                    "stopped_vehicle", det, zone.id, "warning", 60,
                    f"Vehicle track {det.track_id} remained stationary in {zone.name} for {duration:.1f} seconds",
                )
                event.metadata = {
                    "rule_id": "temporal_stopped_vehicle",
                    "cues": {"speed_px_s": round(speed, 1), "stationary_seconds": round(duration, 2), "zone_type": zone.zone_type},
                    "human_verification_required": True,
                }
                events.append(event)
                self._vehicle_stop_fired.add(key)
        return events

    def _evaluate_crowd_surge(
        self,
        zone_people: Dict[str, List[Detection]],
        zones_by_id: Dict[str, Zone],
        velocities: Dict[int, Tuple[float, float]],
        now: float,
    ) -> List[IntrusionEvent]:
        if not self.crowd_surge_enabled:
            self._crowd_surge_started.clear()
            self._crowd_surge_fired.clear()
            return []
        events: List[IntrusionEvent] = []
        active_zones: Set[str] = set()
        original_proximity = self.group_loitering_proximity_px
        self.group_loitering_proximity_px = self.crowd_surge_proximity_px
        try:
            for zone_id, people in zone_people.items():
                zone = zones_by_id[zone_id]
                if zone.zone_type not in self.crowd_surge_zone_types:
                    continue
                components = [item for item in self._group_components(people) if len(item) >= self.crowd_surge_min_people]
                if not components:
                    continue
                group = max(components, key=len)
                vectors = [velocities.get(det.track_id, (0.0, 0.0)) for det in group]
                speeds = [math.hypot(*vector) for vector in vectors]
                mean_speed = sum(speeds) / len(speeds)
                unit_x = sum(vector[0] / speed for vector, speed in zip(vectors, speeds) if speed > 1)
                unit_y = sum(vector[1] / speed for vector, speed in zip(vectors, speeds) if speed > 1)
                moving_count = sum(speed > 1 for speed in speeds)
                coherence = math.hypot(unit_x, unit_y) / max(1, moving_count)
                mean_height = sum(max(1, d.bbox[3] - d.bbox[1]) for d in group) / len(group)
                speed_threshold = min(self.crowd_surge_speed, max(12., mean_height * .9))
                moving_fast = sum(speed >= speed_threshold * 0.5 for speed in speeds)
                moving_fraction = moving_fast / max(1, len(speeds))
                center = tuple(sum(d.bottom_center[i] for d in group) / len(group) for i in (0, 1))
                outward = 0
                for detection, vector, speed in zip(group, vectors, speeds):
                    rx, ry = detection.bottom_center[0] - center[0], detection.bottom_center[1] - center[1]
                    radius = math.hypot(rx, ry)
                    if radius > 5 and speed > speed_threshold * .5 and (rx * vector[0] + ry * vector[1]) / (radius * max(1., speed)) > .55:
                        outward += 1
                dispersing = outward / len(group) >= .65
                self.crowd_diagnostics[zone_id] = {"people": len(group), "speed": round(mean_speed, 1), "threshold": round(speed_threshold, 1), "mean_height": round(mean_height, 1), "coherence": round(coherence, 2), "moving_fraction": round(moving_fraction, 2), "outward_fraction": round(outward / len(group), 2)}
                if mean_speed < speed_threshold or not (coherence >= self.crowd_surge_coherence or dispersing) or moving_fraction < 0.75:
                    continue
                active_zones.add(zone_id)
                self._crowd_surge_started.setdefault(zone_id, now)
                duration = now - self._crowd_surge_started[zone_id]
                if duration < self.crowd_surge_seconds or zone_id in self._crowd_surge_fired:
                    continue
                representative = min(group, key=lambda item: item.track_id)
                if self._can_fire(zone_id, representative.track_id, "crowd_surge", now, self.crowd_surge_cooldown_seconds):
                    event = self._event(
                        "crowd_surge", representative, zone_id, "high", 82,
                        f"{len(group)} nearby people showed {'rapid outward dispersal' if dispersing else 'rapid coordinated movement'} inside {zone.name}",
                    )
                    event.metadata = {
                        "rule_id": "temporal_crowd_surge",
                        "motion_pattern": "dispersal" if dispersing else "coordinated",
                        "track_ids": sorted(det.track_id for det in group),
                        "cues": {"person_count": len(group), "mean_speed_px_s": round(mean_speed, 1), "direction_coherence": round(coherence, 2), "moving_fraction": round(moving_fraction, 2), "persistence_seconds": round(duration, 2)},
                        "human_verification_required": True,
                    }
                    events.append(event)
                    self._crowd_surge_fired.add(zone_id)
        finally:
            self.group_loitering_proximity_px = original_proximity
        for zone_id in list(self._crowd_surge_started):
            if zone_id not in active_zones:
                self._crowd_surge_started.pop(zone_id, None)
                self._crowd_surge_fired.discard(zone_id)
        return events

    def _evaluate_route_deviation(self, det: Detection, now: float) -> IntrusionEvent | None:
        if not self.route_deviation_enabled or det.class_name not in self.route_deviation_classes:
            return None
        corridors = [zone for zone in self.zones if zone.zone_type in self.route_zone_types]
        if not corridors:
            return None
        inside = any(point_in_polygon(det.bottom_center, zone.points) for zone in corridors)
        if inside:
            self._route_seen_inside.add(det.track_id)
            self._route_outside_at.pop(det.track_id, None)
            self._route_fired.discard(det.track_id)
            return None
        if det.track_id not in self._route_seen_inside:
            return None
        self._route_outside_at.setdefault(det.track_id, now)
        duration = now - self._route_outside_at[det.track_id]
        if duration < self.route_deviation_seconds or det.track_id in self._route_fired:
            return None
        if not self._can_fire("route_corridor", det.track_id, "route_deviation", now, self.route_deviation_cooldown_seconds):
            return None
        self._route_fired.add(det.track_id)
        event = self._event(
            "route_deviation", det, "route_corridor", "warning", 55,
            f"{det.class_name.title()} track {det.track_id} remained outside the configured route corridor for {duration:.1f} seconds",
        )
        event.metadata = {
            "rule_id": "temporal_route_deviation",
            "cues": {"outside_seconds": round(duration, 2), "corridor_zone_types": sorted(self.route_zone_types)},
            "human_verification_required": True,
        }
        return event

    def _repeat_visit_event(self, zone: Zone, det: Detection, now: float) -> IntrusionEvent | None:
        if not self.repeat_visit_enabled:
            return None
        key = (zone.id, det.track_id)
        history = self._visit_history.setdefault(key, deque())
        while history and now - history[0] > self.repeat_visit_window_seconds:
            history.popleft()
        history.append(now)
        if len(history) < self.repeat_visit_count:
            return None
        if not self._can_fire(zone.id, det.track_id, "repeat_visit_pattern", now, self.repeat_visit_cooldown_seconds):
            return None
        event = self._event(
            "repeat_visit_pattern", det, zone.id, "warning", 52,
            f"Person track {det.track_id} entered {zone.name} {len(history)} times within {self.repeat_visit_window_seconds:.0f} seconds",
        )
        event.metadata = {
            "rule_id": "temporal_repeat_visit",
            "cues": {"visit_count": len(history), "window_seconds": self.repeat_visit_window_seconds},
            "human_verification_required": True,
            "claim_limit": "Same ByteTrack session only; this is not biometric re-identification",
        }
        return event

    def _tailgating_event(self, line: Line, direction: str, det: Detection, now: float) -> IntrusionEvent | None:
        if not self.tailgating_enabled:
            return None
        key = (line.id, direction)
        history = self._line_crossing_history.setdefault(key, deque())
        while history and now - history[0][0] > self.tailgating_window_seconds:
            history.popleft()
        history.append((now, det.track_id))
        tracks = sorted({track_id for _, track_id in history})
        if len(tracks) < self.tailgating_min_people:
            return None
        if not self._can_fire(line.id, det.track_id, "possible_gate_tailgating", now, self.tailgating_cooldown_seconds):
            return None
        event = self._event(
            "possible_gate_tailgating", det, line.id, "warning", 62,
            f"{len(tracks)} person tracks crossed {line.name} in the same direction within {self.tailgating_window_seconds:.1f} seconds",
        )
        event.metadata = {
            "rule_id": "temporal_gate_tailgating",
            "track_ids": tracks,
            "cues": {"crossing_direction": direction, "person_count": len(tracks), "window_seconds": self.tailgating_window_seconds},
            "human_verification_required": True,
            "claim_limit": "Rapid same-direction gate crossings; authorization status is unknown",
        }
        return event

    def check_intrusions(self, detections: List[Detection], evaluate_motion: bool = True, track_states: dict | None = None) -> List[IntrusionEvent]:
        """Evaluate rules. Motion rules only run on fresh detector outputs."""
        if not evaluate_motion:
            return []
        now = time.time()
        self._rapid_motion.prune(now)
        self._prune_tracks(now)
        self._track_seen.update({det.track_id: now for det in detections})
        events: List[IntrusionEvent] = []
        self._active_alerts.clear()
        zone_people: Dict[str, List[Detection]] = {}
        person_velocities: Dict[int, Tuple[float, float]] = {}
        zones_by_id = {zone.id: zone for zone in self.zones}
        for det in detections:
            if det.class_name == "animal":
                if evaluate_motion:
                    self._animal_observations[det.track_id] = self._animal_observations.get(det.track_id, 0) + 1
                    self._animal_last_seen[det.track_id] = now
                if det.confidence < 0.70 and self._animal_observations.get(det.track_id, 0) < 3:
                    continue
                if self.animal_movement_enabled:
                    matched = next((zone for zone in self.zones if zone.zone_type in self.animal_zone_types and point_in_polygon(det.bottom_center, zone.points)), None)
                    rule_id = matched.id if matched else "animal_movement"
                    if (matched or not self.zones) and self._can_fire(rule_id, det.track_id, "animal_movement", now, self.animal_movement_cooldown_seconds):
                        event = self._event("animal_movement", det, rule_id, "low", 32,
                                            f"Animal track {det.track_id} moved through {matched.name if matched else 'the monitored scene'}")
                        event.metadata = {"rule_id": "animal_movement", "zone_type": matched.zone_type if matched else None,
                                          "suppressed_from_person_alerts": True}
                        events.append(event)
                continue
            if det.class_name not in {"person", "vehicle"}:
                continue
            if self._is_after_hours() and det.class_name in self.after_hours_classes and self._can_fire("after_hours", det.track_id, self.after_hours_event_type, now, self.after_hours_cooldown_seconds):
                events.append(self._event(self.after_hours_event_type, det, "after_hours", self.after_hours_severity, self.after_hours_score, f"{det.class_name.title()} track {det.track_id} detected during configured after-hours window"))
            route_event = self._evaluate_route_deviation(det, now) if evaluate_motion else None
            if route_event is not None:
                events.append(route_event)
            if det.class_name == "vehicle":
                if evaluate_motion:
                    events.extend(self._evaluate_stopped_vehicle(det, now))
                    for line in self.lines:
                        key = (line.id, det.track_id)
                        side, crossed, allowed = self._line_transition(line, det)
                        if crossed and allowed and self._can_fire(line.id, det.track_id, "vehicle_line_crossing", now):
                            direction = "entries" if side > 0 else "exits"
                            counts = self._line_counts.setdefault(line.id, {"entries": 0, "exits": 0, "total": 0,
                                                                         "person_entries": 0, "person_exits": 0,
                                                                         "vehicle_entries": 0, "vehicle_exits": 0})
                            counts[direction] += 1
                            counts[f"vehicle_{direction}"] += 1
                            counts["total"] += 1
                            event = self._event("vehicle_line_crossing", det, line.id, "info", 28,
                                                f"{(det.vehicle_type or 'Vehicle').title()} track {det.track_id} crossed {line.name}")
                            event.metadata = {"rule_id": "vehicle_entry_exit", "crossing_direction": direction[:-1],
                                              "vehicle_type": det.vehicle_type, "line_counts": dict(counts)}
                            event.metadata["crossing_direction"] = "entry" if side > 0 else "exit"
                            events.append(event)
                continue
            if det.class_name != "person":
                continue
            for zone in self.zones:
                inside = point_in_polygon(det.bottom_center, zone.points)
                key = (zone.id, det.track_id)
                was_inside = self._inside_state.get(key, False)
                self._inside_state[key] = inside
                if inside:
                    zone_people.setdefault(zone.id, []).append(det)
                    self._active_alerts.add(zone.id)
                    if not was_inside:
                        self._entered_at[key] = now
                        self._loiter_fired.discard(key)
                        repeat_event = self._repeat_visit_event(zone, det, now)
                        if repeat_event is not None:
                            events.append(repeat_event)
                        if zone.zone_type == "restricted" and self._can_fire(zone.id, det.track_id, "restricted_zone_entry", now):
                            events.append(self._event("restricted_zone_entry", det, zone.id, "high", 70, f"Person track {det.track_id} entered {zone.name}"))
                    elif self.loitering_enabled and evaluate_motion and key not in self._loiter_fired and now - self._entered_at.get(key, now) >= self.loiter_seconds:
                        self._loiter_fired.add(key)
                        if self._can_fire(zone.id, det.track_id, self.loitering_event_type, now, self.loitering_cooldown_seconds):
                            events.append(self._event(self.loitering_event_type, det, zone.id, self.loitering_severity, self.loitering_score, f"Person track {det.track_id} remained in {zone.name} for {int(now - self._entered_at[key])} seconds"))
                elif was_inside:
                    self._entered_at.pop(key, None)
                    self._loiter_fired.discard(key)
            if not evaluate_motion:
                continue
            previous = self._last_position.get(det.track_id)
            previous_bbox_height = self._last_bbox_height.get(det.track_id)
            if previous:
                (px, py), previous_time = previous
                elapsed = now - previous_time
                if elapsed > 0.01:
                    speed = math.hypot(det.bottom_center[0] - px, det.bottom_center[1] - py) / elapsed
                    dx, dy = det.bottom_center[0] - px, det.bottom_center[1] - py
                    person_velocities[det.track_id] = (dx / elapsed, dy / elapsed)
                    wrong_direction_event = self._evaluate_wrong_direction(det, dx, dy, now)
                    if wrong_direction_event is not None:
                        events.append(wrong_direction_event)
                    motion = self._rapid_motion.observe(det, now)
                    person_height = float(motion["height"])
                    perspective_threshold = max(100.0, person_height * self.rapid_motion_body_heights_per_second)
                    rapid_threshold = min(self.rapid_motion_px_per_sec, perspective_threshold)
                    rapid_speed = motion["speed"]
                    reliable_runner = (min(det.confidence, motion["confidence"]) >= self.rapid_motion_min_confidence
                                       and min(det.bbox[3]-det.bbox[1], person_height) >= self.rapid_motion_min_height)
                    if self.rapid_motion_enabled and motion["ready"] and reliable_runner and motion["coherence"] >= .7 and rapid_speed >= rapid_threshold:
                        self._rapid_started.setdefault(det.track_id, now)
                        if now - self._rapid_started[det.track_id] >= self.rapid_motion_min_seconds and self._can_fire("motion", det.track_id, self.rapid_motion_event_type, now, self.rapid_motion_cooldown_seconds):
                            event = self._event(self.rapid_motion_event_type, det, "motion", self.rapid_motion_severity, self.rapid_motion_score, f"Person track {det.track_id} sustained rapid image-plane movement ({int(rapid_speed)} px/s)")
                            event.metadata = {"rule_id": "sustained_rapid_movement", "cues": {"speed_px_s": round(rapid_speed, 1), "threshold_px_s": round(rapid_threshold, 1), "body_heights_per_second": round(rapid_speed / person_height, 2), "motion_window_seconds": round(motion["window_seconds"], 2), "motion_coherence": round(motion["coherence"], 2), "persistence_seconds": round(now - self._rapid_started[det.track_id], 2)}, "human_verification_required": True}
                            events.append(event)
                    else:
                        self._rapid_started.pop(det.track_id, None)
            self._last_position[det.track_id] = (det.bottom_center, now)
            for line in self.lines:
                key = (line.id, det.track_id)
                side, crossed, allowed = self._line_transition(line, det)
                if crossed and allowed and self._can_fire(line.id, det.track_id, "line_crossing", now):
                    direction = "entries" if side > 0 else "exits"
                    counts = self._line_counts.setdefault(line.id, {"entries": 0, "exits": 0, "total": 0,
                                                                 "person_entries": 0, "person_exits": 0,
                                                                 "vehicle_entries": 0, "vehicle_exits": 0})
                    counts[direction] += 1
                    counts[f"person_{direction}"] += 1
                    counts["total"] += 1
                    event = self._event("line_crossing", det, line.id, "warning", 50, f"Person track {det.track_id} crossed {line.name}")
                    event.metadata = {"rule_id": "line_crossing", "crossing_direction": "entry" if side > 0 else "exit", "line_counts": dict(counts)}
                    events.append(event)
                    tailgate = self._tailgating_event(line, direction[:-1], det, now)
                    if tailgate is not None:
                        events.append(tailgate)
                    velocity = person_velocities.get(det.track_id, (0.0, 0.0))
                    current_height = max(1.0, float(det.bbox[3] - det.bbox[1]))
                    height_change = abs(current_height - previous_bbox_height) / previous_bbox_height if previous_bbox_height else 0.0
                    vertical_dominant = abs(velocity[1]) >= max(self.climbing_vertical_speed, abs(velocity[0]) * self.climbing_vertical_dominance)
                    state = (track_states or {}).get(det.track_id)
                    pose = state.metadata.get("pose") if state is not None else None
                    pose_climb = bool(pose and pose.get("wrists_above_shoulders") and pose.get("knees_near_or_above_hips"))
                    if (
                        self.climbing_enabled and (pose_climb or (vertical_dominant and height_change >= self.climbing_height_change))
                        and self._can_fire(line.id, det.track_id, "possible_boundary_climb", now, self.climbing_cooldown_seconds)
                    ):
                        climb = self._event(
                            "possible_boundary_climb", det, line.id, "high", 72,
                            f"Person track {det.track_id} crossed {line.name} with strong vertical motion and rapid scale change; verify possible climbing",
                        )
                        climb.metadata = {
                            "rule_id": "temporal_boundary_climb",
                            "cues": {"vertical_speed_px_s": round(abs(velocity[1]), 1), "horizontal_speed_px_s": round(abs(velocity[0]), 1), "bbox_height_change_ratio": round(height_change, 2), "pose_climb_cue": pose_climb},
                            "pose": pose,
                            "human_verification_required": True,
                            "claim_limit": "Image-plane climbing cue; perspective motion can look similar",
                        }
                        events.append(climb)
            self._last_bbox_height[det.track_id] = max(1.0, float(det.bbox[3] - det.bbox[1]))
        if evaluate_motion:
            events.extend(self._evaluate_group_loitering(zone_people, zones_by_id, now))
            surge_people, surge_zones = zone_people, zones_by_id
            if self.crowd_surge_scene_wide:
                surge_people = {"whole_frame": [d for d in detections if d.class_name == "person"]}
                surge_zones = {"whole_frame": Zone("whole_frame", "Whole frame", "public", [])}
            smoothed = {}
            for person in (d for d in detections if d.class_name == "person"):
                history = self._surge_motion.setdefault(person.track_id, deque(maxlen=60))
                history.append((now, person.bottom_center))
                while len(history) > 2 and now - history[0][0] > .5:
                    history.popleft()
                elapsed = now - history[0][0]
                if .01 < elapsed < 1:
                    smoothed[person.track_id] = tuple((a - b) / elapsed for a, b in zip(person.bottom_center, history[0][1]))
            self._surge_motion = {k: v for k, v in self._surge_motion.items() if now - v[-1][0] < 2}
            events.extend(self._evaluate_crowd_surge(surge_people, surge_zones, smoothed, now))
            for track_id, last_seen in list(self._animal_last_seen.items()):
                if now - last_seen > 5.0:
                    self._animal_last_seen.pop(track_id, None)
                    self._animal_observations.pop(track_id, None)
        return events

    def get_counts(self) -> Dict[str, Dict[str, int]]:
        return {line_id: dict(counts) for line_id, counts in self._line_counts.items()}

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        overlay = frame.copy()
        for zone in self.zones:
            color = (0, 0, 255) if zone.id in self._active_alerts else (0, 190, 0)
            cv2.fillPoly(overlay, [zone.np_points], color)
            cv2.polylines(frame, [zone.np_points], True, color, 2)
            cv2.putText(frame, zone.name + (" [ALERT]" if zone.id in self._active_alerts else ""), (zone.points[0][0] + 5, max(20, zone.points[0][1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        for line in self.lines:
            cv2.line(frame, line.start, line.end, (0, 180, 255), 2)
            cv2.putText(frame, line.name, line.start, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        return frame

    def reset(self) -> None:
        self._surge_motion.clear()
        self._line_points.clear()
        self._track_seen.clear()
        self._inside_state.clear(); self._entered_at.clear(); self._loiter_fired.clear(); self._cooldown_tracker.clear()
        self._last_position.clear(); self._rapid_started.clear(); self._wrong_direction_started.clear(); self._wrong_direction_observations.clear()
        self._rapid_motion.reset()
        self._group_started.clear(); self._group_fired.clear(); self._last_line_side.clear(); self._active_alerts.clear()
        self._last_vehicle_position.clear(); self._vehicle_stopped_at.clear(); self._vehicle_stop_fired.clear()
        self._crowd_surge_started.clear(); self._crowd_surge_fired.clear()
        self._visit_history.clear(); self._line_crossing_history.clear(); self._last_bbox_height.clear()
        self._animal_observations.clear(); self._animal_last_seen.clear()
        self._route_seen_inside.clear(); self._route_outside_at.clear(); self._route_fired.clear()
