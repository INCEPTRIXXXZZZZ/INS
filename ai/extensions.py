"""Explicit extension contracts for optional, locally deployed analytics.

These interfaces keep unvalidated biometric/action/thermal models out of the
core RGB security pipeline. A provider must return `None` when uncertain.
"""
from dataclasses import dataclass
from typing import Protocol
import numpy as np

@dataclass
class AnalysisResult:
    kind: str
    confidence: float
    label: str | None = None
    bbox: tuple[int, int, int, int] | None = None

class FrameAnalyzer(Protocol):
    name: str
    def analyze(self, frame: np.ndarray) -> list[AnalysisResult]: ...

class FaceDetector(FrameAnalyzer, Protocol):
    """Detection only; implementations must not infer identity by default."""

class ReIdentifier(Protocol):
    """Returns an anonymous similarity score, never a claimed identity."""
    def compare(self, crop_a: np.ndarray, crop_b: np.ndarray) -> float | None: ...

class ActionRecognizer(FrameAnalyzer, Protocol):
    """Requires a validated temporal action model and a defined confidence threshold."""

class ThermalAnalyzer(FrameAnalyzer, Protocol):
    """Must be paired with thermal-trained weights; RGB weights are invalid here."""

class PTZController(Protocol):
    def move(self, pan: float, tilt: float, zoom: float) -> bool: ...
    def goto_preset(self, preset: str) -> bool: ...
