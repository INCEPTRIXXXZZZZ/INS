"""Optional FastALPR (ONNX) adapter for high-speed multi-country plate OCR."""

from __future__ import annotations

from typing import Any
from integrations.adapters.base import IntegrationAdapter


class FastALPRAdapter(IntegrationAdapter):
    integration_id = "fast_alpr"
    pip_package = "fast-alpr"

    def __init__(self, detector_model: str = "yolo-v9-t-384-license-plate-end2end", ocr_model: str = "global-plates-mobile-vit-v2-model"):
        self.detector_model = detector_model
        self.ocr_model = ocr_model
        self._engine = None

    def is_available(self) -> bool:
        return self.has_module("fast_alpr")

    def _load(self):
        if self._engine is None:
            if not self.is_available():
                raise RuntimeError("fast-alpr is not installed. Run: pip install fast-alpr[onnx-gpu] (or fast-alpr[onnx]).")
            from fast_alpr import ALPR  # type: ignore

            self._engine = ALPR(detector_model=self.detector_model, ocr_model=self.ocr_model)
        return self._engine

    def predict(self, frame_bgr: Any) -> list[dict[str, Any]]:
        engine = self._load()
        results = engine.predict(frame_bgr)
        out = []
        for r in results:
            ocr = getattr(r, "ocr", None)
            det = getattr(r, "detection", None)
            out.append({
                "text": getattr(ocr, "text", None),
                "confidence": float(getattr(ocr, "confidence", 0.0) or 0.0),
                "bbox": getattr(det, "bounding_box", None),
            })
        return out
