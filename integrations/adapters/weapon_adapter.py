"""Optional Weapon (gun/knife) detection adapter with high-confidence gating."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from integrations.adapters.base import IntegrationAdapter


class WeaponAdapter(IntegrationAdapter):
    integration_id = "weapon_yolov11"
    pip_package = "ultralytics"

    def __init__(self, weights: str | Path = "models/weapon_yolo.pt", conf: float = 0.65):
        self.weights = Path(weights)
        self.conf = conf
        self._model = None

    def is_available(self) -> bool:
        return self.has_module("ultralytics") and self.weights.is_file()

    def detect(self, frame_bgr: Any) -> list[dict[str, Any]]:
        if not self.is_available():
            return []
        if self._model is None:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(str(self.weights))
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
