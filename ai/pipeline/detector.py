"""
IBVAP CV Pipeline — YOLO26 Detection with GPU support.
Handles model loading, GPU diagnostics, and detection with stride.
"""

import time
import sys
import os
from typing import List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import torch
from ultralytics import YOLO


# COCO IDs needed by safety/operations rules.  Animals are retained as their
# own class so they cannot become person-intrusion false positives.
PERSON_CLASS_ID = 0
VEHICLE_CLASS_IDS = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
ANIMAL_CLASS_IDS = list(range(14, 24))
PORTABLE_OBJECT_CLASS_IDS = [24, 26, 28]  # backpack, handbag, suitcase
ALL_TARGET_CLASSES = [PERSON_CLASS_ID] + VEHICLE_CLASS_IDS + ANIMAL_CLASS_IDS + PORTABLE_OBJECT_CLASS_IDS

# Map COCO class IDs to our labels
CLASS_MAP = {
    0: "person",
    1: "vehicle",  # bicycle
    2: "vehicle",  # car
    3: "vehicle",  # motorcycle
    5: "vehicle",  # bus
    7: "vehicle",  # truck
    **{class_id: "animal" for class_id in ANIMAL_CLASS_IDS},
    **{class_id: "portable_object" for class_id in PORTABLE_OBJECT_CLASS_IDS},
}
VEHICLE_TYPE_MAP = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class Detection:
    """A single detected and tracked object."""
    track_id: int
    class_name: str  # person, vehicle, animal, or portable_object
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    bottom_center: Tuple[int, int]  # (cx, y2) — used for zone checks
    vehicle_type: str | None = None
    raw_class_id: int | None = None
    raw_class_name: str | None = None
    semantic_correction: dict | None = None


@dataclass
class DetectionBatch:
    """Detections returned for one frame, including whether inference ran."""
    detections: List[Detection]
    inferred: bool


@dataclass
class PipelineMetrics:
    """Runtime metrics for the pipeline."""
    fps: float = 0.0
    latency_ms: float = 0.0
    frame_count: int = 0
    detection_count: int = 0
    last_inference_time: float = 0.0


class Detector:
    """
    YOLO26 detector with ByteTrack integration.
    
    Uses Ultralytics' built-in model.track() with ByteTrack for persistent
    object tracking. Supports detection stride (run inference every N frames)
    while preserving tracking state.
    """

    def __init__(
        self,
        model_name: str = "yolo26s.pt",
        confidence: float = 0.4,
        imgsz: int = 640,
        device: str = "auto",
        stride: int = 2,
    ):
        self.model_name = model_name
        self.confidence = confidence
        self.secondary_confidence = min(confidence, 0.30)
        self.imgsz = imgsz
        self.stride = stride
        self.metrics = PipelineMetrics()

        # Resolve device
        self.device = self._resolve_device(device)

        # Print startup diagnostics
        self._print_diagnostics()

        # Load model
        import threading
        if not hasattr(Detector, "_model_lock"):
            Detector._model_lock = threading.Lock()
        
        with Detector._model_lock:
            self.model = YOLO(model_name)
            self.model.to(self.device)

        # Track state
        self._frame_counter = 0
        self._last_detections: List[Detection] = []

    def _resolve_device(self, device: str) -> str:
        """Resolve 'auto' device to cuda/cpu."""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        return device

    def _print_diagnostics(self):
        """Print clear startup diagnostic."""
        print("\n" + "=" * 60)
        print("  IBVAP — Startup Diagnostics")
        print("=" * 60)
        print(f"  Model:          {self.model_name}")
        print(f"  Inference Size: {self.imgsz}")
        print(f"  Confidence:     {self.confidence}")
        print(f"  Det. Stride:    {self.stride}")
        print(f"  Device:         {self.device}")

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"  GPU:            {gpu_name}")
            print(f"  GPU Memory:     {gpu_mem:.1f} GB")
            print(f"  CUDA Version:   {torch.version.cuda}")
        else:
            print("  GPU:            Not available (using CPU)")

        print(f"  PyTorch:        {torch.__version__}")
        print(f"  Python:         {sys.version.split()[0]}")
        print("=" * 60 + "\n")

    def detect(self, frame: np.ndarray) -> DetectionBatch:
        """
        Run detection + tracking on a frame.
        
        Uses detection stride: runs full inference every N frames,
        returns cached detections on skipped frames.
        Tracking state is preserved across all frames via persist=True.
        
        Args:
            frame: BGR image as numpy array
            
        Returns:
            List of Detection objects with persistent track IDs
        """
        self._frame_counter += 1

        # Always run tracking to maintain ByteTrack state,
        # but only run full detection on stride frames
        run_detection = (self._frame_counter % self.stride == 0) or self._frame_counter == 1

        if not run_detection:
            return DetectionBatch(self._last_detections, inferred=False)

        start_time = time.perf_counter()

        # Run YOLO with ByteTrack
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=ALL_TARGET_CLASSES,
            conf=getattr(self, "secondary_confidence", self.confidence),
            imgsz=self.imgsz,
            verbose=False,
        )

        inference_time = time.perf_counter() - start_time
        self.metrics.last_inference_time = inference_time
        self.metrics.latency_ms = inference_time * 1000

        detections: List[Detection] = []

        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    track_id = int(boxes.id[i].item())
                    conf = float(boxes.conf[i].item())
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)

                    class_name = CLASS_MAP.get(cls_id, "unknown")
                    if class_name == "unknown":
                        continue
                    minimum_confidence = self.confidence if class_name in {"person", "vehicle"} else getattr(self, "secondary_confidence", self.confidence)
                    if conf < minimum_confidence:
                        continue

                    # Bottom-center point for zone detection
                    cx = int((x1 + x2) / 2)
                    bottom_center = (cx, int(y2))

                    detections.append(Detection(
                        track_id=track_id,
                        class_name=class_name,
                        confidence=conf,
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        bottom_center=bottom_center,
                        vehicle_type=VEHICLE_TYPE_MAP.get(cls_id),
                        raw_class_id=cls_id,
                        raw_class_name=str(getattr(result, "names", {}).get(cls_id, cls_id)),
                    ))

        self._last_detections = detections
        self.metrics.detection_count = len(detections)
        self.metrics.frame_count = self._frame_counter

        return DetectionBatch(detections, inferred=True)

    def cached_batch(self) -> DetectionBatch:
        """Return the last tracked objects when a worker intentionally skips AI.

        The camera worker uses this for its bounded per-camera inference rate;
        it never queues stale frames or pretends the result is fresh tracking.
        """
        return DetectionBatch(self._last_detections, inferred=False)

    def get_device_info(self) -> dict:
        """Return device/model info for status endpoint."""
        info = {
            "model_name": self.model_name,
            "device": self.device,
            "gpu_available": torch.cuda.is_available(),
            "imgsz": self.imgsz,
            "confidence": self.confidence,
            "stride": self.stride,
        }
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 1
            )
        return info
