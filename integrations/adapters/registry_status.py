"""Safe status inspection for all cataloged CCTV/AI integrations."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT_ROOT / "integrations" / "registry.json"


def _module_installed(pip_name: str | None) -> bool:
    if not pip_name:
        return False
    mod_name = pip_name.replace("-", "_")
    return importlib.util.find_spec(mod_name) is not None


def get_integrations_status() -> dict[str, Any]:
    """Return non-destructive status for every integration in registry.json."""
    if not REGISTRY_PATH.is_file():
        return {"total": 0, "pillars": {}, "integrations": []}
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    vendor_root = PROJECT_ROOT / registry.get("vendor_root", "integrations/vendor")
    items: list[dict[str, Any]] = []
    pillar_counts: dict[str, int] = {}

    for entry in registry.get("integrations", []):
        pillar = entry.get("pillar", "other")
        pillar_counts[pillar] = pillar_counts.get(pillar, 0) + 1
        dest = vendor_root / pillar / entry["id"]
        cloned = (dest / ".git").exists()
        pip_ok = _module_installed(entry.get("pip_package"))
        items.append({
            "id": entry["id"],
            "name": entry.get("name", entry["id"]),
            "pillar": pillar,
            "mode": entry.get("mode", "reference"),
            "license": entry.get("license", "Check repo"),
            "commercial_ok": bool(entry.get("commercial_ok", False)),
            "tasks": entry.get("tasks", []),
            "hf_model": entry.get("hf_model"),
            "pip_package": entry.get("pip_package"),
            "cloned": cloned,
            "python_installed": pip_ok,
        })

    return {
        "total": len(items),
        "cloned_count": sum(1 for x in items if x["cloned"]),
        "python_installed_count": sum(1 for x in items if x["python_installed"]),
        "pillars": pillar_counts,
        "integrations": items,
    }
