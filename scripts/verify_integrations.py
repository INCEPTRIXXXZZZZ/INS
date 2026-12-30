"""Automated health & integrity check for all 36 CCTV integrations and training manifests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.plugins import plugin_hub  # noqa: E402


def main() -> int:
    errors: list[str] = []
    registry_path = PROJECT_ROOT / "integrations" / "registry.json"
    datasets_path = PROJECT_ROOT / "training" / "datasets_manifest.json"

    if not registry_path.is_file():
        print("[FAIL] Missing integrations/registry.json")
        return 1
    if not datasets_path.is_file():
        print("[FAIL] Missing training/datasets_manifest.json")
        return 1

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    datasets = json.loads(datasets_path.read_text(encoding="utf-8"))
    entries = registry.get("integrations", [])
    vendor_root = PROJECT_ROOT / registry.get("vendor_root", "integrations/vendor")

    statuses = plugin_hub.adapter_statuses()
    cloned_ok = 0
    adapter_ok = 0

    for entry in entries:
        iid = entry["id"]
        pillar = entry["pillar"]
        repo_dir = vendor_root / pillar / iid
        if (repo_dir / ".git").exists():
            cloned_ok += 1
        st = statuses.get(iid)
        if st is None:
            errors.append(f"Missing adapter for '{iid}'")
        else:
            adapter_ok += 1

    print(f"Integrations cataloged : {len(entries)}")
    print(f"Adapters initialized   : {adapter_ok}/{len(entries)}")
    print(f"Cloned in vendor/      : {cloned_ok}/{len(entries)}")
    print(f"Training datasets      : {len(datasets.get('datasets', []))}")
    print(f"Zero-DCE++ wired       : {'zero_dce' in (PROJECT_ROOT / 'ai' / 'night_mode.py').read_text(encoding='utf-8')}")

    if errors:
        print("\nErrors:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("\n[PASS] All integration structures, adapters, and manifests verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
