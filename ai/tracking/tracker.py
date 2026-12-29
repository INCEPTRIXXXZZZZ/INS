"""
IBVAP Object Tracking — ByteTrack adapter.

ByteTrack is integrated via Ultralytics' model.track() in the detector.
This module provides the TrackedObject dataclass and annotation utilities.
"""

import cv2
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass

# Import Detection from pipeline
from ai.pipeline.detector import Detection


# Color palette for tracking visualization
COLORS = [
    (255, 107, 107),   # Red
    (78, 205, 196),    # Teal
    (255, 195, 0),     # Yellow
    (162, 155, 254),   # Purple
    (0, 184, 148),     # Green
    (253, 121, 168),   # Pink
    (108, 92, 231),    # Indigo
    (0, 206, 209),     # Cyan
    (255, 159, 67),    # Orange
    (46, 213, 115),    # Lime
]


def get_track_color(track_id: int) -> Tuple[int, int, int]:
    """Get a consistent color for a track ID."""
    return COLORS[track_id % len(COLORS)]


def annotate_frame(
    frame: np.ndarray,
    detections: List[Detection],
    fps: float = 0.0,
) -> np.ndarray:
    """
    Draw bounding boxes, labels, and tracking IDs on a frame.
    
    Args:
        frame: BGR image
        detections: List of Detection objects
        fps: Current processing FPS
        
    Returns:
        Annotated frame (copy)
    """
    annotated = frame.copy()

    for det in detections:
        color = get_track_color(det.track_id)
        x1, y1, x2, y2 = det.bbox

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Label with class, ID, and confidence
        label = f"{det.class_name} #{det.track_id} {det.confidence:.2f}"
        
        # Background for label
        (label_w, label_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            annotated,
            (x1, y1 - label_h - baseline - 4),
            (x1 + label_w, y1),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )

        # Draw bottom-center point (used for zone detection)
        cv2.circle(annotated, det.bottom_center, 4, color, -1)

    # FPS overlay
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(
        annotated,
        fps_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
    )

    return annotated
