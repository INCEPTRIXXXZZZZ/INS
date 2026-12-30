"""Optional Zero-DCE++ / low-light neural enhancer adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from integrations.adapters.base import IntegrationAdapter


class ZeroDCEAdapter(IntegrationAdapter):
    integration_id = "zero_dce"
    pip_package = "onnxruntime"

    def __init__(self, model_path: str | Path = "models/zero_dce_plus.onnx"):
        self.model_path = Path(model_path)
        self._session = None

    def is_available(self) -> bool:
        return self.has_module("onnxruntime") and self.model_path.is_file()

    def enhance(self, frame_bgr: Any) -> Any:
        if not self.is_available():
            return frame_bgr
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore

        if self._session is None:
            self._session = ort.InferenceSession(str(self.model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        inp = frame_bgr[:, :, ::-1].astype("float32") / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        name = self._session.get_inputs()[0].name
        out = self._session.run(None, {name: inp})[0][0]
        out = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype("uint8")
        return out[:, :, ::-1]
