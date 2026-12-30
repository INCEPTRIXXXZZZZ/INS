"""Unified optional plugin hub exposing external CCTV/AI adapters to `ai/`.

All adapters are lazy-loaded and fail-safe: missing optional packages or model
weights never crash the core `ai/` pipeline or `cloud_app.py`.
"""

from integrations.adapters.audio_vad_adapter import AudioVADAdapter
from integrations.adapters.fast_alpr_adapter import FastALPRAdapter
from integrations.adapters.ppe_adapter import PPEAdapter
from integrations.adapters.privacy_blur_adapter import PrivacyBlurAdapter
from integrations.adapters.registry_status import get_integrations_status
from integrations.adapters.semantic_search_adapter import SemanticSearchAdapter
from integrations.adapters.weapon_adapter import WeaponAdapter
from integrations.adapters.zero_dce_adapter import ZeroDCEAdapter


class AIPluginHub:
    """Single entry point inside `ai/` for all optional CCTV intelligence modules."""

    def __init__(self) -> None:
        self.fast_alpr = FastALPRAdapter()
        self.night_enhance = ZeroDCEAdapter()
        self.ppe = PPEAdapter()
        self.weapon = WeaponAdapter()
        self.privacy_blur = PrivacyBlurAdapter()
        self.audio_vad = AudioVADAdapter()
        self.semantic_search = SemanticSearchAdapter()

    def adapter_statuses(self) -> dict[str, dict]:
        return {
            "fast_alpr": self.fast_alpr.status(),
            "night_enhance": self.night_enhance.status(),
            "ppe": self.ppe.status(),
            "weapon": self.weapon.status(),
            "privacy_blur": self.privacy_blur.status(),
            "audio_vad": self.audio_vad.status(),
            "semantic_search": self.semantic_search.status(),
        }

    def full_registry_status(self) -> dict:
        return get_integrations_status()


plugin_hub = AIPluginHub()

__all__ = ["AIPluginHub", "plugin_hub"]
