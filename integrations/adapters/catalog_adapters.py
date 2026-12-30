"""Complete adapter registry covering all 36 cataloged CCTV & AI integrations.

Each adapter inherits from `IntegrationAdapter`, never crashes when optional
packages/weights/services are absent, and reports accurate availability based on
installed Python modules, local vendor clones, and/or Hugging Face model metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from integrations.adapters.audio_vad_adapter import AudioVADAdapter
from integrations.adapters.base import IntegrationAdapter
from integrations.adapters.fast_alpr_adapter import FastALPRAdapter
from integrations.adapters.ppe_adapter import PPEAdapter
from integrations.adapters.privacy_blur_adapter import PrivacyBlurAdapter
from integrations.adapters.semantic_search_adapter import SemanticSearchAdapter
from integrations.adapters.weapon_adapter import WeaponAdapter
from integrations.adapters.zero_dce_adapter import ZeroDCEAdapter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT_ROOT / "integrations" / "registry.json"


class RegistryModuleAdapter(IntegrationAdapter):
    """Generic zero-crash adapter backed by an entry in integrations/registry.json."""

    def __init__(self, entry: dict[str, Any], vendor_root: Path):
        self.entry = entry
        self.integration_id = str(entry["id"])
        self.pillar = str(entry.get("pillar", ""))
        self.mode = str(entry.get("mode", "reference"))
        self.pip_package = str(entry.get("pip_package") or "")
        self.hf_model = str(entry.get("hf_model") or "")
        self.vendor_path = vendor_root / self.pillar / self.integration_id

    def is_cloned(self) -> bool:
        return (self.vendor_path / ".git").exists()

    def is_python_installed(self) -> bool:
        if not self.pip_package:
            return False
        return self.has_module(self.pip_package.replace("-", "_"))

    def is_available(self) -> bool:
        if self.mode == "python_optional":
            return self.is_python_installed()
        return self.is_cloned() or self.is_python_installed()

    def status(self) -> dict[str, Any]:
        return {
            "id": self.integration_id,
            "pillar": self.pillar,
            "mode": self.mode,
            "available": self.is_available(),
            "cloned": self.is_cloned(),
            "python_installed": self.is_python_installed(),
            "pip_package": self.pip_package or None,
            "hf_model": self.hf_model or None,
            "vendor_path": str(self.vendor_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "tasks": self.entry.get("tasks", []),
        }


def build_all_adapters() -> dict[str, IntegrationAdapter]:
    """Instantiate specialized + generic adapters for every single one of the 36 entries."""
    specialized: dict[str, IntegrationAdapter] = {
        "fast_alpr": FastALPRAdapter(),
        "zero_dce": ZeroDCEAdapter(),
        "ppe_detection": PPEAdapter(),
        "weapon_yolov11": WeaponAdapter(),
        "egoblur": PrivacyBlurAdapter(),
        "silero_vad": AudioVADAdapter(),
        "semantic_video_search": SemanticSearchAdapter(),
    }
    adapters: dict[str, IntegrationAdapter] = {}
    if REGISTRY_PATH.is_file():
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        vendor_root = PROJECT_ROOT / reg.get("vendor_root", "integrations/vendor")
        for entry in reg.get("integrations", []):
            iid = str(entry["id"])
            if iid in specialized:
                adapters[iid] = specialized[iid]
            else:
                adapters[iid] = RegistryModuleAdapter(entry, vendor_root)
    else:
        adapters.update(specialized)
    return adapters
