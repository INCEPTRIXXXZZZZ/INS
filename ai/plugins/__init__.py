"""Unified optional plugin hub exposing all 36 CCTV/AI integrations to `ai/`.

All adapters are lazy-loaded and fail-safe: missing optional packages or model
weights never crash the core `ai/` pipeline or `cloud_app.py`.
"""

from __future__ import annotations

from integrations.adapters.base import IntegrationAdapter
from integrations.adapters.catalog_adapters import build_all_adapters
from integrations.adapters.registry_status import get_integrations_status


class AIPluginHub:
    """Single entry point inside `ai/` for all 36 CCTV intelligence modules."""

    def __init__(self) -> None:
        self.adapters: dict[str, IntegrationAdapter] = build_all_adapters()
        # Convenient direct attributes for core runtime adapters
        self.fast_alpr = self.adapters.get("fast_alpr")
        self.night_enhance = self.adapters.get("zero_dce")
        self.ppe = self.adapters.get("ppe_detection")
        self.weapon = self.adapters.get("weapon_yolov11")
        self.privacy_blur = self.adapters.get("egoblur")
        self.audio_vad = self.adapters.get("silero_vad")
        self.semantic_search = self.adapters.get("semantic_video_search")

    def get(self, integration_id: str) -> IntegrationAdapter | None:
        return self.adapters.get(integration_id)

    def adapter_statuses(self) -> dict[str, dict]:
        return {iid: adapter.status() for iid, adapter in self.adapters.items()}

    def full_registry_status(self) -> dict:
        status = get_integrations_status()
        status["adapter_count"] = len(self.adapters)
        return status


plugin_hub = AIPluginHub()

__all__ = ["AIPluginHub", "plugin_hub"]
