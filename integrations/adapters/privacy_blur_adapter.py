"""Optional PII privacy-blur adapter (faces & license plates)."""

from __future__ import annotations

from typing import Any
from integrations.adapters.base import IntegrationAdapter


class PrivacyBlurAdapter(IntegrationAdapter):
    integration_id = "egoblur"
    pip_package = "cv2"

    def is_available(self) -> bool:
        return self.has_module("cv2")

    def blur_boxes(self, frame_bgr: Any, boxes: list[tuple[int, int, int, int]], ksize: int = 35) -> Any:
        if not boxes or not self.is_available():
            return frame_bgr
        import cv2  # type: ignore

        k = ksize if ksize % 2 == 1 else ksize + 1
        out = frame_bgr.copy()
        h, w = out.shape[:2]
        for x1, y1, x2, y2 in boxes:
            xa, ya = max(0, int(x1)), max(0, int(y1))
            xb, yb = min(w, int(x2)), min(h, int(y2))
            if xb > xa and yb > ya:
                roi = out[ya:yb, xa:xb]
                out[ya:yb, xa:xb] = cv2.GaussianBlur(roi, (k, k), 0)
        return out
