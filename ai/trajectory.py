"""Short-window body-centre motion, isolated from fight/tracker velocity."""
from collections import deque
import math
from statistics import median


class TrajectorySpeed:
    def __init__(self, window_seconds=.6, minimum_seconds=.3, stale_seconds=1.):
        self.window_seconds = window_seconds
        self.minimum_seconds = minimum_seconds
        self.stale_seconds = stale_seconds
        self.tracks = {}

    def observe(self, detection, now):
        points = self.tracks.setdefault(detection.track_id, deque(maxlen=64))
        if points and (now <= points[-1][0] or now - points[-1][0] > self.stale_seconds):
            points.clear()
        x1, y1, x2, y2 = detection.bbox
        points.append((now, ((x1+x2)/2, (y1+y2)/2), max(1, y2-y1), float(detection.confidence)))
        while len(points) > 2 and now - points[1][0] >= self.window_seconds:
            points.popleft()
        duration = now - points[0][0]
        distance = math.dist(points[0][1], points[-1][1])
        path = sum(math.dist(a[1], b[1]) for a, b in zip(points, list(points)[1:]))
        return {"ready": len(points) >= 3 and duration >= self.minimum_seconds,
                "speed": distance / max(.02, duration), "coherence": distance / max(1., path),
                "height": median(p[2] for p in points), "confidence": median(p[3] for p in points), "window_seconds": duration}

    def prune(self, now):
        for key in list(self.tracks):
            if not self.tracks[key] or now - self.tracks[key][-1][0] > self.stale_seconds:
                self.tracks.pop(key, None)

    def reset(self):
        self.tracks.clear()
