"""Optional PPE (hardhat, vest, gloves, mask, fall) YOLO adapter."""

from __future__ import annotations

from typing import Any
from integrations.adapters.base import IntegrationAdapter


class PPEAdapter(IntegrationAdapter):
    integration_id = "ppe_detection"
    pip_package = "ultralytics"
    hf_model = "Hexmon/vyra-yolo-ppe-detection"

    def __init__(self, weights: str = "hf://Hexmon/vyra-yolo-ppe-detection/best.pt", conf: float = 0.45):
        self.weights = weights
        self.conf = conf
        self._model = None

    def is_available(self) -> bool:
        return self.has_module("ultralytics")

    def detect(self, frame_bgr: Any) -> list[dict[str, Any]]:
        if not self.is_available():
            raise RuntimeError("ultralytics is not installed.")
        if self._model is None:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(self.weights)
        results = self._model.predict(frame_bgr, conf=self.conf, verbose=False)
        out = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            out.append({
                "class_name": results[0].names.get(cls_id, str(cls_id)),
                "confidence": float(box.conf[0]),
                "bbox": [round(float(x), 1) for x in box.xyxy[0].tolist()],
            })
        return out
