"""Base interface for zero-crash, lazy-loaded CCTV/AI integration adapters."""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from typing import Any


class IntegrationAdapter(ABC):
    """Every external model/library adapter inherits from this class.

    Guarantees:
    - Never raises ImportError at app startup when optional packages are missing.
    - Reports exact availability & install hint via `.status()`.
    """

    integration_id: str = ""
    pip_package: str = ""
    hf_model: str = ""

    def has_module(self, module_name: str) -> bool:
        return importlib.util.find_spec(module_name) is not None

    @abstractmethod
    def is_available(self) -> bool:
        """Return True only if all runtime dependencies are importable."""

    def status(self) -> dict[str, Any]:
        return {
            "id": self.integration_id,
            "available": self.is_available(),
            "pip_package": self.pip_package or None,
            "hf_model": self.hf_model or None,
        }
