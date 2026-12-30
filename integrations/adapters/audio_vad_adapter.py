"""Optional Silero-VAD audio gating adapter (drops silence before YAMNet/PANNs)."""

from __future__ import annotations

from typing import Any
from integrations.adapters.base import IntegrationAdapter


class AudioVADAdapter(IntegrationAdapter):
    integration_id = "silero_vad"
    pip_package = "silero-vad"

    def __init__(self, sample_rate: int = 16000, threshold: float = 0.5):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self._model = None

    def is_available(self) -> bool:
        return self.has_module("silero_vad") and self.has_module("torch")

    def has_activity(self, audio_pcm_float32: Any) -> bool:
        if not self.is_available():
            return True  # fail-open so audio alerts never get silently dropped
        if self._model is None:
            from silero_vad import load_silero_vad  # type: ignore

            self._model = load_silero_vad()
        import torch  # type: ignore

        tensor = torch.as_tensor(audio_pcm_float32, dtype=torch.float32)
        prob = float(self._model(tensor, self.sample_rate).item())
        return prob >= self.threshold
